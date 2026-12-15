import bench.dist.moe.moe_reduce_rs.Proofs.OtherGeomA2A

/-!
# D4 (`moe_reduce_rs`) Issue #1590 Part 4: Parametric All-to-All Invariant Preservation

Proves `a2aInv_step` and `a2aInv_run` for `a2aLaunch` at arbitrary `G : D4Geom`
(`numRanks ≥ 2`, `tokensPerRank ≥ 1`, `topk ≥ 1`, `nChunks ≥ 1`, `nPerChunk ≥ 1`,
`numProdPerChunk ≥ 1`, `numA2ACtas ≥ 1`), both `persist = false/true`, and any `reach`.
-/

namespace VeriTile.Bench.MoeReduceRS.OtherGeomA2A

open VeriTile VeriTile.Triton VeriTile.Dist
open VeriTile.Bench.MoeReduceRS.OtherGeom
open VeriTile.Bench.MoeReduceRS.OtherGeom.D4Geom
open VeriTile.Bench.MoeReduceRS.OtherGeomRing (prodCta prodAgent prodAgent_inj decodeGemm
  decodeGemm_eq_some_iff prodStoreSeg prodResetSeg prodWriteSet prodResetSet)
open scoped BigOperators

noncomputable section

/-! ## Generic List / Finset / Cursor Helpers -/

private theorem getElem?_append_old {α : Type} {l : List α} {x : α} {i : Nat}
    (h : i < l.length) : (l ++ [x])[i]? = l[i]? := List.getElem?_append_left h

private theorem getElem?_append_new {α : Type} (l : List α) (x : α) :
    (l ++ [x])[l.length]? = some x := by simp

private theorem getElem?_append_some_iff {α : Type} {l : List α} {x y : α} {i : Nat} :
    (l ++ [x])[i]? = some y ↔ (i < l.length ∧ l[i]? = some y) ∨ (i = l.length ∧ y = x) := by
  by_cases hlt : i < l.length
  · rw [List.getElem?_append_left hlt]
    exact ⟨fun h => Or.inl ⟨hlt, h⟩, fun h => by rcases h with ⟨_, h⟩ | ⟨he, _⟩; exact h; omega⟩
  · by_cases heq : i = l.length
    · subst heq; simp [eq_comm]
    · rw [List.getElem?_eq_none (by simp; omega)]
      exact ⟨fun h => (by cases h), fun h => by rcases h with ⟨h1, _⟩ | ⟨h2, _⟩; exact (hlt h1).elim; exact (heq h2).elim⟩

private theorem getElem?_append2_some_iff {α : Type} {l : List α} {x₁ x₂ y : α} {i : Nat} :
    (l ++ [x₁, x₂])[i]? = some y ↔
      (i < l.length ∧ l[i]? = some y) ∨ (i = l.length ∧ y = x₁) ∨ (i = l.length + 1 ∧ y = x₂) := by
  have heq : l ++ [x₁, x₂] = (l ++ [x₁]) ++ [x₂] := by simp
  rw [heq, getElem?_append_some_iff]
  simp only [List.length_append, List.length_singleton]
  constructor
  · rintro (⟨hlt, h1⟩ | ⟨rfl, rfl⟩)
    · rcases getElem?_append_some_iff.mp h1 with ⟨h2, h3⟩ | ⟨rfl, rfl⟩
      · exact Or.inl ⟨h2, h3⟩
      · exact Or.inr (Or.inl ⟨rfl, rfl⟩)
    · exact Or.inr (Or.inr ⟨rfl, rfl⟩)
  · rintro (⟨h1, h2⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩)
    · exact Or.inl ⟨by omega, by rw [List.getElem?_append_left h1]; exact h2⟩
    · exact Or.inl ⟨by omega, by simp⟩
    · exact Or.inr ⟨rfl, rfl⟩

private theorem exists_append_old {α : Type} {l : List α} {x y : α}
    (h : ∃ i : Nat, l[i]? = some y) : ∃ i : Nat, (l ++ [x])[i]? = some y := by
  obtain ⟨i, hi⟩ := h
  exact ⟨i, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hi).1]; exact hi⟩

private theorem exists_append2_old {α : Type} {l : List α} {x₁ x₂ y : α}
    (h : ∃ i : Nat, l[i]? = some y) : ∃ i : Nat, (l ++ [x₁, x₂])[i]? = some y := by
  have heq : l ++ [x₁, x₂] = (l ++ [x₁]) ++ [x₂] := by simp
  rw [heq]; exact exists_append_old (exists_append_old h)

private theorem forall_ne_append {α : Type} {l : List α} {x y : α}
    (h : ∀ i : Nat, l[i]? ≠ some y) (hne : y ≠ x) :
    ∀ i : Nat, (l ++ [x])[i]? ≠ some y := fun i hi => by
  rcases getElem?_append_some_iff.mp hi with ⟨_, h1⟩ | ⟨_, h2⟩
  · exact h i h1
  · exact hne h2

private theorem forall_ne_append2 {α : Type} {l : List α} {x₁ x₂ y : α}
    (h : ∀ i : Nat, l[i]? ≠ some y) (hne₁ : y ≠ x₁) (hne₂ : y ≠ x₂) :
    ∀ i : Nat, (l ++ [x₁, x₂])[i]? ≠ some y := fun i hi => by
  rcases getElem?_append2_some_iff.mp hi with ⟨_, h1⟩ | ⟨_, h2⟩ | ⟨_, h3⟩
  · exact h i h1
  · exact hne₁ h2
  · exact hne₂ h3

private theorem uniq_append_ne {α : Type} {l : List α} {x y : α}
    (h : ∀ i j : Nat, l[i]? = some y → l[j]? = some y → i = j) (hne : y ≠ x) :
    ∀ i j : Nat, (l ++ [x])[i]? = some y → (l ++ [x])[j]? = some y → i = j := fun i j hi hj => by
  rcases getElem?_append_some_iff.mp hi with ⟨_, h1⟩ | ⟨_, h2⟩
  · rcases getElem?_append_some_iff.mp hj with ⟨_, h3⟩ | ⟨_, h4⟩
    · exact h i j h1 h3
    · exact (hne h4).elim
  · exact (hne h2).elim

private theorem uniq_append2_ne {α : Type} {l : List α} {x₁ x₂ y : α}
    (h : ∀ i j : Nat, l[i]? = some y → l[j]? = some y → i = j) (hne₁ : y ≠ x₁) (hne₂ : y ≠ x₂) :
    ∀ i j : Nat, (l ++ [x₁, x₂])[i]? = some y → (l ++ [x₁, x₂])[j]? = some y → i = j := fun i j hi hj => by
  have heq : l ++ [x₁, x₂] = (l ++ [x₁]) ++ [x₂] := by simp
  rw [heq] at hi hj
  exact uniq_append_ne (uniq_append_ne h hne₁) hne₂ i j hi hj

private theorem uniq_append_fresh {α : Type} {l : List α} {x : α}
    (h : ∀ i : Nat, l[i]? ≠ some x) :
    ∀ i j : Nat, (l ++ [x])[i]? = some x → (l ++ [x])[j]? = some x → i = j := fun i j hi hj => by
  rcases getElem?_append_some_iff.mp hi with ⟨_, h1⟩ | ⟨rfl, _⟩
  · exact (h i h1).elim
  · rcases getElem?_append_some_iff.mp hj with ⟨_, h2⟩ | ⟨rfl, _⟩
    · exact (h j h2).elim
    · rfl

private theorem card_filter_update_inc {α : Type} [Fintype α] [DecidableEq α]
    (f : α → Nat) (x : α) (v thr : Nat) (hnot : ¬ thr ≤ f x) (hv : thr ≤ v) :
    (Finset.univ.filter fun a => thr ≤ if a = x then v else f a).card =
      (Finset.univ.filter fun a => thr ≤ f a).card + 1 := by
  have hmem : x ∉ Finset.univ.filter (fun a => thr ≤ f a) := by simp [hnot]
  have heq : (Finset.univ.filter fun a => thr ≤ if a = x then v else f a) =
      insert x (Finset.univ.filter fun a => thr ≤ f a) := by
    ext a; by_cases hax : a = x
    · subst hax; simp [hv]
    · simp [hax]
  rw [heq, Finset.card_insert_of_notMem hmem]

private theorem forall_of_card_filter_eq {α : Type} [Fintype α] [DecidableEq α]
    (P : α → Prop) [DecidablePred P] (h : (Finset.univ.filter P).card = Fintype.card α) :
    ∀ a, P a := by
  have heq : Finset.univ.filter P = Finset.univ := Finset.eq_univ_of_card _ h
  intro a; have : a ∈ Finset.univ.filter P := by rw [heq]; exact Finset.mem_univ a
  exact (Finset.mem_filter.mp this).2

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

private theorem a2aWho?_prod {G : D4Geom} (r : Fin G.numRanks) (ch : Fin G.nChunks) (p : Fin G.numProdPerChunk) :
    a2aWho? G (prodAgent G r ch p) = some (.prod r ch p) := a2aWho?_agent (A2AWho.prod r ch p)

private theorem a2aWho?_a2a {G : D4Geom} (r : Fin G.numRanks) (pid : Fin G.numA2ACtas) :
    a2aWho? G (a2aAgent G r pid) = some (.a2a r pid) := a2aWho?_agent (A2AWho.a2a r pid)

private theorem empty_ne_nonempty {α : Type} {S : Set α} (h : S.Nonempty) : (∅ : Set α) ≠ S := by
  intro heq; obtain ⟨x, hx⟩ := h; rw [← heq] at hx; exact hx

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

private theorem singleton_fireGroup_inv {P : Type} {l : Launch P} {a : Agent} {m final : Machine}
    {e : Emission} {vs : List (Option MemCell)}
    (fg : FireGroup l a m [e] final vs) :
    ∃ mem' pend' v, Fire l m e mem' pend' v ∧
      final = ⟨mem', m.history ++ [.issued a e], pend'⟩ ∧ vs = [v] := by
  cases fg with
  | cons _ _ _ fstep rest =>
    cases rest with
    | nil => exact ⟨_, _, _, fstep, rfl, rfl⟩

private theorem cas_fireGroup_inv {P : Type} {l : Launch P} {a : Agent} {m final : Machine}
    {e₁ e₂ : Emission} {vs : List (Option MemCell)}
    (fg : FireGroup l a m [e₁, e₂] final vs) :
    ∃ mem₁ pend₁ v₁ mem₂ pend₂ v₂,
      Fire l m e₁ mem₁ pend₁ v₁ ∧
      Fire l ⟨mem₁, m.history ++ [.issued a e₁], pend₁⟩ e₂ mem₂ pend₂ v₂ ∧
      final = ⟨mem₂, m.history ++ [.issued a e₁, .issued a e₂], pend₂⟩ ∧
      vs = [v₁, v₂] := by
  cases fg with
  | cons _ _ _ f1 rest1 =>
    cases rest1 with
    | cons _ _ _ f2 rest2 =>
      cases rest2 with
      | nil => exact ⟨_, _, _, _, _, _, f1, f2, by simp, rfl⟩

/-! ## `a2aCursorAt` Evaluation & Decomposition Lemmas -/

theorem a2aCursorAt_scatter (G : D4Geom) (r : Fin G.numRanks) (pid : Fin G.numA2ACtas)
    (ch : Fin G.nChunks) :
    a2aCursorAt G r pid (2 * ch.val + 2) = some (.ready (.a2aScatter ch)) := by
  unfold a2aCursorAt a2aBarThresh
  have hlt : 2 * ch.val + 2 < 2 * G.nChunks + 2 := by have := ch.isLt; omega
  have hdiv : (2 * ch.val + 2 - 2) / 2 = ch.val := by omega
  have hmod : (2 * ch.val + 2 - 2) % 2 = 0 := by omega
  simp only [show 2 * ch.val + 2 ≠ 0 by omega, show 2 * ch.val + 2 ≠ 1 by omega, hlt,
    ↓reduceIte, ↓reduceDIte, hdiv, hmod, Fin.eta]

theorem a2aCursorAt_afterScatter (G : D4Geom) (r : Fin G.numRanks) (pid : Fin G.numA2ACtas)
    (ch : Fin G.nChunks) :
    a2aCursorAt G r pid (2 * ch.val + 3) =
      if h : ch.val + 1 < G.nChunks then
        some (.waiting (a2aWaitFlagEm G r pid ⟨ch.val + 1, h⟩) [] (fun _ => .a2aScatter ⟨ch.val + 1, h⟩))
      else
        some (.waiting (a2aBarAddEm G r pid) [] (a2aBarAddCont G pid)) := by
  unfold a2aCursorAt a2aBarThresh
  have hlt : 2 * ch.val + 3 < 2 * G.nChunks + 2 := by have := ch.isLt; omega
  have hdiv : (2 * ch.val + 3 - 2) / 2 = ch.val := by omega
  have hmod : (2 * ch.val + 3 - 2) % 2 = 1 := by omega
  simp only [show 2 * ch.val + 3 ≠ 0 by omega, show 2 * ch.val + 3 ≠ 1 by omega, hlt,
    ↓reduceIte, ↓reduceDIte, hdiv, hmod, show (1 : Nat) ≠ 0 by omega]

theorem a2aCursorAt_barSet (G : D4Geom) (r : Fin G.numRanks) (pid : Fin G.numA2ACtas) :
    a2aCursorAt G r pid (a2aBarThresh G) = some (.ready .a2aBarSetFlag) := by
  unfold a2aCursorAt a2aBarThresh; simp

theorem a2aCursorAt_barSetW (G : D4Geom) (r : Fin G.numRanks) (pid : Fin G.numA2ACtas) :
    a2aCursorAt G r pid (a2aBarThresh G + 1) =
      some (.waiting (a2aBarSetEm G r pid) [] (fun _ => if pid.val == 0 then .a2aBarWait else .a2aDone)) := by
  unfold a2aCursorAt a2aBarThresh; simp

theorem a2aCursorAt_barWait (G : D4Geom) (r : Fin G.numRanks) (pid : Fin G.numA2ACtas) :
    a2aCursorAt G r pid (a2aBarThresh G + 2) = some (.ready .a2aBarWait) := by
  unfold a2aCursorAt a2aBarThresh; simp

theorem a2aCursorAt_barWaitW (G : D4Geom) (r : Fin G.numRanks) (pid : Fin G.numA2ACtas) :
    a2aCursorAt G r pid (a2aBarThresh G + 3) =
      some (.waiting (a2aBarWaitEm G r pid) [] (fun _ => .a2aK11Set ⟨0, G.numRanks_pos⟩)) := by
  unfold a2aCursorAt a2aBarThresh; simp

theorem a2aCursorAt_k11Set (G : D4Geom) (r : Fin G.numRanks) (pid : Fin G.numA2ACtas) (q : Fin G.numRanks) :
    a2aCursorAt G r pid (a2aBarThresh G + 4 + 2 * q.val) = some (.ready (.a2aK11Set q)) := by
  unfold a2aCursorAt
  have h8 : a2aBarThresh G + 4 + 2 * q.val < a2aBarThresh G + 4 + 2 * G.numRanks := by have := q.isLt; omega
  have hdiv : (a2aBarThresh G + 4 + 2 * q.val - (a2aBarThresh G + 4)) / 2 = q.val := by omega
  have hmod : (a2aBarThresh G + 4 + 2 * q.val - (a2aBarThresh G + 4)) % 2 = 0 := by omega
  simp only [show a2aBarThresh G + 4 + 2 * q.val ≠ 0 by omega,
    show a2aBarThresh G + 4 + 2 * q.val ≠ 1 by omega,
    show ¬ a2aBarThresh G + 4 + 2 * q.val < a2aBarThresh G by omega,
    show a2aBarThresh G + 4 + 2 * q.val ≠ a2aBarThresh G by omega,
    show a2aBarThresh G + 4 + 2 * q.val ≠ a2aBarThresh G + 1 by omega,
    show a2aBarThresh G + 4 + 2 * q.val ≠ a2aBarThresh G + 2 by omega,
    show a2aBarThresh G + 4 + 2 * q.val ≠ a2aBarThresh G + 3 by omega,
    h8, ↓reduceIte, ↓reduceDIte, hdiv, hmod, Fin.eta]

theorem a2aCursorAt_k11SetW (G : D4Geom) (r : Fin G.numRanks) (pid : Fin G.numA2ACtas) (q : Fin G.numRanks) :
    a2aCursorAt G r pid (a2aBarThresh G + 4 + 2 * q.val + 1) =
      some (.waiting (k11SetHead G r pid q) [k11SetTail G r pid q] (fun _ => a2aNextK11SetPC G q)) := by
  unfold a2aCursorAt
  have h8 : a2aBarThresh G + 4 + 2 * q.val + 1 < a2aBarThresh G + 4 + 2 * G.numRanks := by have := q.isLt; omega
  have hdiv : (a2aBarThresh G + 4 + 2 * q.val + 1 - (a2aBarThresh G + 4)) / 2 = q.val := by omega
  have hmod : (a2aBarThresh G + 4 + 2 * q.val + 1 - (a2aBarThresh G + 4)) % 2 = 1 := by omega
  simp only [show a2aBarThresh G + 4 + 2 * q.val + 1 ≠ 0 by omega,
    show a2aBarThresh G + 4 + 2 * q.val + 1 ≠ 1 by omega,
    show ¬ a2aBarThresh G + 4 + 2 * q.val + 1 < a2aBarThresh G by omega,
    show a2aBarThresh G + 4 + 2 * q.val + 1 ≠ a2aBarThresh G by omega,
    show a2aBarThresh G + 4 + 2 * q.val + 1 ≠ a2aBarThresh G + 1 by omega,
    show a2aBarThresh G + 4 + 2 * q.val + 1 ≠ a2aBarThresh G + 2 by omega,
    show a2aBarThresh G + 4 + 2 * q.val + 1 ≠ a2aBarThresh G + 3 by omega,
    h8, ↓reduceIte, ↓reduceDIte, hdiv, hmod, show (1 : Nat) ≠ 0 by omega, Fin.eta]

theorem a2aCursorAt_k11Clr (G : D4Geom) (r : Fin G.numRanks) (pid : Fin G.numA2ACtas) (q : Fin G.numRanks) :
    a2aCursorAt G r pid (a2aBarThresh G + 4 + 2 * G.numRanks + 2 * q.val) = some (.ready (.a2aK11Clear q)) := by
  unfold a2aCursorAt
  have h9 : a2aBarThresh G + 4 + 2 * G.numRanks + 2 * q.val < a2aHostSumStage G := by
    unfold a2aHostSumStage; have := q.isLt; omega
  have hdiv : (a2aBarThresh G + 4 + 2 * G.numRanks + 2 * q.val - (a2aBarThresh G + 4 + 2 * G.numRanks)) / 2 = q.val := by omega
  have hmod : (a2aBarThresh G + 4 + 2 * G.numRanks + 2 * q.val - (a2aBarThresh G + 4 + 2 * G.numRanks)) % 2 = 0 := by omega
  simp only [show a2aBarThresh G + 4 + 2 * G.numRanks + 2 * q.val ≠ 0 by omega,
    show a2aBarThresh G + 4 + 2 * G.numRanks + 2 * q.val ≠ 1 by omega,
    show ¬ a2aBarThresh G + 4 + 2 * G.numRanks + 2 * q.val < a2aBarThresh G by omega,
    show a2aBarThresh G + 4 + 2 * G.numRanks + 2 * q.val ≠ a2aBarThresh G by omega,
    show a2aBarThresh G + 4 + 2 * G.numRanks + 2 * q.val ≠ a2aBarThresh G + 1 by omega,
    show a2aBarThresh G + 4 + 2 * G.numRanks + 2 * q.val ≠ a2aBarThresh G + 2 by omega,
    show a2aBarThresh G + 4 + 2 * G.numRanks + 2 * q.val ≠ a2aBarThresh G + 3 by omega,
    show ¬ a2aBarThresh G + 4 + 2 * G.numRanks + 2 * q.val < a2aBarThresh G + 4 + 2 * G.numRanks by omega,
    h9, ↓reduceIte, ↓reduceDIte, hdiv, hmod, Fin.eta]

theorem a2aCursorAt_k11ClrW (G : D4Geom) (r : Fin G.numRanks) (pid : Fin G.numA2ACtas) (q : Fin G.numRanks) :
    a2aCursorAt G r pid (a2aBarThresh G + 4 + 2 * G.numRanks + 2 * q.val + 1) =
      some (.waiting (k11ClrHead G r pid q) [k11ClrTail G r pid q] (fun _ => a2aNextK11ClrPC G q)) := by
  unfold a2aCursorAt
  have h9 : a2aBarThresh G + 4 + 2 * G.numRanks + 2 * q.val + 1 < a2aHostSumStage G := by
    unfold a2aHostSumStage; have := q.isLt; omega
  have hdiv : (a2aBarThresh G + 4 + 2 * G.numRanks + 2 * q.val + 1 - (a2aBarThresh G + 4 + 2 * G.numRanks)) / 2 = q.val := by omega
  have hmod : (a2aBarThresh G + 4 + 2 * G.numRanks + 2 * q.val + 1 - (a2aBarThresh G + 4 + 2 * G.numRanks)) % 2 = 1 := by omega
  simp only [show a2aBarThresh G + 4 + 2 * G.numRanks + 2 * q.val + 1 ≠ 0 by omega,
    show a2aBarThresh G + 4 + 2 * G.numRanks + 2 * q.val + 1 ≠ 1 by omega,
    show ¬ a2aBarThresh G + 4 + 2 * G.numRanks + 2 * q.val + 1 < a2aBarThresh G by omega,
    show a2aBarThresh G + 4 + 2 * G.numRanks + 2 * q.val + 1 ≠ a2aBarThresh G by omega,
    show a2aBarThresh G + 4 + 2 * G.numRanks + 2 * q.val + 1 ≠ a2aBarThresh G + 1 by omega,
    show a2aBarThresh G + 4 + 2 * G.numRanks + 2 * q.val + 1 ≠ a2aBarThresh G + 2 by omega,
    show a2aBarThresh G + 4 + 2 * G.numRanks + 2 * q.val + 1 ≠ a2aBarThresh G + 3 by omega,
    show ¬ a2aBarThresh G + 4 + 2 * G.numRanks + 2 * q.val + 1 < a2aBarThresh G + 4 + 2 * G.numRanks by omega,
    h9, ↓reduceIte, ↓reduceDIte, hdiv, hmod, show (1 : Nat) ≠ 0 by omega, Fin.eta]

theorem a2aCursorAt_hostSum (G : D4Geom) (r : Fin G.numRanks) (pid : Fin G.numA2ACtas) :
    a2aCursorAt G r pid (a2aHostSumStage G) = some (.ready .a2aHostSum) := by
  unfold a2aCursorAt
  simp only [show a2aHostSumStage G ≠ 0 by unfold a2aHostSumStage; omega,
    show a2aHostSumStage G ≠ 1 by unfold a2aHostSumStage; omega,
    show ¬ a2aHostSumStage G < a2aBarThresh G by unfold a2aHostSumStage; omega,
    show a2aHostSumStage G ≠ a2aBarThresh G by unfold a2aHostSumStage; omega,
    show a2aHostSumStage G ≠ a2aBarThresh G + 1 by unfold a2aHostSumStage; omega,
    show a2aHostSumStage G ≠ a2aBarThresh G + 2 by unfold a2aHostSumStage; omega,
    show a2aHostSumStage G ≠ a2aBarThresh G + 3 by unfold a2aHostSumStage; omega,
    show ¬ a2aHostSumStage G < a2aBarThresh G + 4 + 2 * G.numRanks by unfold a2aHostSumStage; omega,
    lt_irrefl, ↓reduceIte, ↓reduceDIte]

theorem a2aCursorAt_done (G : D4Geom) (r : Fin G.numRanks) (pid : Fin G.numA2ACtas) :
    a2aCursorAt G r pid (a2aDoneStage G) = some (.ready .a2aDone) := by
  unfold a2aCursorAt
  simp only [show a2aDoneStage G ≠ 0 by unfold a2aDoneStage a2aHostSumStage; omega,
    show a2aDoneStage G ≠ 1 by unfold a2aDoneStage a2aHostSumStage; omega,
    show ¬ a2aDoneStage G < a2aBarThresh G by unfold a2aDoneStage a2aHostSumStage; omega,
    show a2aDoneStage G ≠ a2aBarThresh G by unfold a2aDoneStage a2aHostSumStage; omega,
    show a2aDoneStage G ≠ a2aBarThresh G + 1 by unfold a2aDoneStage a2aHostSumStage; omega,
    show a2aDoneStage G ≠ a2aBarThresh G + 2 by unfold a2aDoneStage a2aHostSumStage; omega,
    show a2aDoneStage G ≠ a2aBarThresh G + 3 by unfold a2aDoneStage a2aHostSumStage; omega,
    show ¬ a2aDoneStage G < a2aBarThresh G + 4 + 2 * G.numRanks by unfold a2aDoneStage a2aHostSumStage; omega,
    show ¬ a2aDoneStage G < a2aHostSumStage G by unfold a2aDoneStage; omega,
    show a2aDoneStage G ≠ a2aHostSumStage G by unfold a2aDoneStage; omega,
    ↓reduceIte, ↓reduceDIte]

theorem a2aCursorAt_none (G : D4Geom) (r : Fin G.numRanks) (pid : Fin G.numA2ACtas) :
    a2aCursorAt G r pid (a2aEndStage G) = none := by
  unfold a2aCursorAt
  simp only [show a2aEndStage G ≠ 0 by unfold a2aEndStage a2aHostSumStage; omega,
    show a2aEndStage G ≠ 1 by unfold a2aEndStage a2aHostSumStage; omega,
    show ¬ a2aEndStage G < a2aBarThresh G by unfold a2aEndStage a2aHostSumStage; omega,
    show a2aEndStage G ≠ a2aBarThresh G by unfold a2aEndStage a2aHostSumStage; omega,
    show a2aEndStage G ≠ a2aBarThresh G + 1 by unfold a2aEndStage a2aHostSumStage; omega,
    show a2aEndStage G ≠ a2aBarThresh G + 2 by unfold a2aEndStage a2aHostSumStage; omega,
    show a2aEndStage G ≠ a2aBarThresh G + 3 by unfold a2aEndStage a2aHostSumStage; omega,
    show ¬ a2aEndStage G < a2aBarThresh G + 4 + 2 * G.numRanks by unfold a2aEndStage a2aHostSumStage; omega,
    show ¬ a2aEndStage G < a2aHostSumStage G by unfold a2aEndStage; omega,
    show a2aEndStage G ≠ a2aHostSumStage G by unfold a2aEndStage; omega,
    show a2aEndStage G ≠ a2aDoneStage G by unfold a2aEndStage a2aDoneStage; omega,
    ↓reduceIte, ↓reduceDIte]

theorem a2aCursorAt_ready_cases {G : D4Geom} {r : Fin G.numRanks} {pid : Fin G.numA2ACtas}
    {k : Nat} {pc : A2APC G} (hcur : a2aCursorAt G r pid k = some (.ready pc)) :
    (k = 0 ∧ pc = .a2aInit) ∨
    (∃ ch : Fin G.nChunks, k = 2 * ch.val + 2 ∧ pc = .a2aScatter ch) ∨
    (k = a2aBarThresh G ∧ pc = .a2aBarSetFlag) ∨
    (k = a2aBarThresh G + 2 ∧ pc = .a2aBarWait) ∨
    (∃ q : Fin G.numRanks, k = a2aBarThresh G + 4 + 2 * q.val ∧ pc = .a2aK11Set q) ∨
    (∃ q : Fin G.numRanks, k = a2aBarThresh G + 4 + 2 * G.numRanks + 2 * q.val ∧ pc = .a2aK11Clear q) ∨
    (k = a2aHostSumStage G ∧ pc = .a2aHostSum) ∨
    (k = a2aDoneStage G ∧ pc = .a2aDone) := by
  unfold a2aCursorAt at hcur
  split at hcur
  · cases hcur; exact Or.inl ⟨by assumption, rfl⟩
  · split at hcur
    · cases hcur
    · split at hcur
      · dsimp only at hcur; split at hcur
        · cases hcur; exact Or.inr (Or.inl ⟨_, by dsimp; omega, rfl⟩)
        · split at hcur <;> cases hcur
      · split at hcur
        · cases hcur; exact Or.inr (Or.inr (Or.inl ⟨by assumption, rfl⟩))
        · split at hcur
          · cases hcur
          · split at hcur
            · cases hcur; exact Or.inr (Or.inr (Or.inr (Or.inl ⟨by assumption, rfl⟩)))
            · split at hcur
              · cases hcur
              · split at hcur
                · dsimp only at hcur; split at hcur
                  · cases hcur; exact (fun h => Or.inr (Or.inr h)) (Or.inr (Or.inr (Or.inl ⟨_, by dsimp; omega, rfl⟩)))
                  · cases hcur
                · split at hcur
                  · dsimp only at hcur; split at hcur
                    · cases hcur; exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨_, by dsimp; omega, rfl⟩)))))
                    · cases hcur
                  · split at hcur
                    · cases hcur; exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨by assumption, rfl⟩))))))
                    · split at hcur
                      · cases hcur; exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr ⟨by assumption, rfl⟩))))))
                      · cases hcur

set_option maxHeartbeats 400000 in
theorem a2aCursorAt_waiting_cases {G : D4Geom} {r : Fin G.numRanks} {pid : Fin G.numA2ACtas}
    {k : Nat} {e : Emission} {es : List Emission} {cont : List (Option MemCell) → A2APC G}
    (hcur : a2aCursorAt G r pid k = some (.waiting e es cont)) :
    (∃ ch : Fin G.nChunks, k = 2 * ch.val + 1 ∧
      e = a2aWaitFlagEm G r pid ch ∧ es = [] ∧ cont = fun _ => .a2aScatter ch) ∨
    (k = 2 * G.nChunks + 1 ∧ e = a2aBarAddEm G r pid ∧ es = [] ∧ cont = a2aBarAddCont G pid) ∨
    (k = a2aBarThresh G + 1 ∧ e = a2aBarSetEm G r pid ∧ es = [] ∧
      cont = fun _ => if pid.val == 0 then .a2aBarWait else .a2aDone) ∨
    (k = a2aBarThresh G + 3 ∧ e = a2aBarWaitEm G r pid ∧ es = [] ∧
      cont = fun _ => .a2aK11Set ⟨0, G.numRanks_pos⟩) ∨
    (∃ q : Fin G.numRanks, k = a2aBarThresh G + 4 + 2 * q.val + 1 ∧
      e = k11SetHead G r pid q ∧ es = [k11SetTail G r pid q] ∧ cont = fun _ => a2aNextK11SetPC G q) ∨
    (∃ q : Fin G.numRanks, k = a2aBarThresh G + 4 + 2 * G.numRanks + 2 * q.val + 1 ∧
      e = k11ClrHead G r pid q ∧ es = [k11ClrTail G r pid q] ∧ cont = fun _ => a2aNextK11ClrPC G q) := by
  unfold a2aCursorAt at hcur
  split at hcur
  · cases hcur
  · split at hcur
    · cases hcur; exact Or.inl ⟨⟨0, G.nChunks_pos⟩, by simp; assumption, rfl, rfl, rfl⟩
    · split at hcur
      · dsimp only at hcur; split at hcur
        · cases hcur
        · split at hcur
          · cases hcur; exact Or.inl ⟨_, by dsimp; omega, rfl, rfl, rfl⟩
          · cases hcur; rename_i h0 h1 hlt hmod hnext
            unfold a2aBarThresh at hlt
            exact Or.inr (Or.inl ⟨by omega, rfl, rfl, rfl⟩)
      · split at hcur
        · cases hcur
        · split at hcur
          · cases hcur; exact Or.inr (Or.inr (Or.inl ⟨by assumption, rfl, rfl, rfl⟩))
          · split at hcur
            · cases hcur
            · split at hcur
              · cases hcur; exact Or.inr (Or.inr (Or.inr (Or.inl ⟨by assumption, rfl, rfl, rfl⟩)))
              · split at hcur
                · dsimp only at hcur; split at hcur
                  · cases hcur
                  · cases hcur; exact (fun h => Or.inr (Or.inr h)) (Or.inr (Or.inr (Or.inl ⟨_, by dsimp; omega, rfl, rfl, rfl⟩)))
                · split at hcur
                  · dsimp only at hcur; split at hcur
                    · cases hcur
                    · cases hcur; exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr ⟨_, by dsimp; omega, rfl, rfl, rfl⟩))))
                  · split at hcur
                    · cases hcur
                    · split at hcur <;> cases hcur

/-! ## Preservation Helper Lemmas -/

private theorem a2aProdState_unchanged {G : D4Geom} {persist : Bool} {vals s₀ c ps as}
    (inv : A2AInvAt G persist vals s₀ c ps as)
    {r : Fin G.numRanks} {ch : Fin G.nChunks}
    {ps' : Fin G.numRanks → Fin G.nChunks → Fin G.numProdPerChunk → Nat}
    {mem' : DistState} {ext : List Occurrence}
    (hps : ∀ p, ps' r ch p = ps r ch p)
    (hcnt : mem'.cell (G.cntAddr r ch) = c.mem.cell (G.cntAddr r ch))
    (hflg : mem'.cell (G.flagAddr r ch) = c.mem.cell (G.flagAddr r ch))
    (hext : ∀ y ∈ ext, y.extendsRelease (.word (G.cntAddr r ch)))
    (hnoflag : ∀ y ∈ ext, ∀ p, y ≠ Occurrence.issued (prodAgent G r ch p) (a2aFlagSetEm G persist r ch p)) :
    let h' := c.history ++ ext
    let doneCount := (Finset.univ.filter fun p : Fin G.numProdPerChunk => 2 ≤ ps' r ch p).card
    (doneCount < G.numProdPerChunk ∧
      (∀ p, ps' r ch p = 0 ∨ ps' r ch p = 1 ∨ ps' r ch p = 5 ∨ ps' r ch p = 6) ∧
      mem'.cell (G.cntAddr r ch) = .of .nat doneCount ∧
      mem'.cell (G.flagAddr r ch) = .of .nat 0 ∧
      (∀ (k : Nat) (y : Occurrence), h'[k]? = some y → y.extendsRelease (.word (G.cntAddr r ch))) ∧
      (∀ p (k : Nat), h'[k]? ≠ some (Occurrence.issued (prodAgent G r ch p) (a2aFlagSetEm G persist r ch p)))) ∨
    (doneCount = G.numProdPerChunk ∧
      ∃ pLast : Fin G.numProdPerChunk,
        (ps' r ch pLast = 2 ∨ ps' r ch pLast = 3 ∨ ps' r ch pLast = 4 ∨ ps' r ch pLast = 7) ∧
        (∀ p, p ≠ pLast → ps' r ch p = 5 ∨ ps' r ch p = 6) ∧
        mem'.cell (G.cntAddr r ch) = .of .nat (if ps' r ch pLast = 7 then 0 else G.numProdPerChunk) ∧
        mem'.cell (G.flagAddr r ch) = .of .nat (if ps' r ch pLast = 4 ∨ ps' r ch pLast = 7 then 1 else 0) ∧
        (∃ iLast : Nat, h'[iLast]? = some (Occurrence.issued (prodAgent G r ch pLast) (a2aCntRmwEm G r ch pLast)) ∧
          (∀ (k : Nat) (y : Occurrence), k ≤ iLast → h'[k]? = some y → y.extendsRelease (.word (G.cntAddr r ch))) ∧
          (∀ p', ∃ j : Nat, j ≤ iLast ∧ h'[j]? = some (Occurrence.issued (prodAgent G r ch p') (a2aCntRmwEm G r ch p')))) ∧
        (ps' r ch pLast ≠ 7 → ∀ (k : Nat) (y : Occurrence), h'[k]? = some y → y.extendsRelease (.word (G.cntAddr r ch))) ∧
        ((ps' r ch pLast = 4 ∨ ps' r ch pLast = 7) →
          ∃ iFlag : Nat, h'[iFlag]? = some (Occurrence.issued (prodAgent G r ch pLast) (a2aFlagSetEm G persist r ch pLast)) ∧
            ∀ p' (k : Nat), h'[k]? = some (Occurrence.issued (prodAgent G r ch p') (a2aFlagSetEm G persist r ch p')) → k = iFlag) ∧
        (¬ (ps' r ch pLast = 4 ∨ ps' r ch pLast = 7) →
          ∀ p' (k : Nat), h'[k]? ≠ some (Occurrence.issued (prodAgent G r ch p') (a2aFlagSetEm G persist r ch p')))) := by
  have hmem_app : ∀ {k y}, (c.history ++ ext)[k]? = some y →
      (k < c.history.length ∧ c.history[k]? = some y) ∨ y ∈ ext := fun {k y} hk => by
    by_cases hlt : k < c.history.length
    · rw [List.getElem?_append_left hlt] at hk; exact Or.inl ⟨hlt, hk⟩
    · rw [List.getElem?_append_right (by omega)] at hk; exact Or.inr (List.mem_of_getElem? hk)
  dsimp only
  simp only [hps, hcnt, hflg]
  rcases inv.prodState r ch with
    ⟨hdone, hvals, hmc, hmf, hrel, hnf⟩ |
    ⟨hdone, pLast, hpl, hoth, hmc, hmf, ⟨iLast, hiL, hrelL, hallL⟩, hrel7, hflYes, hflNo⟩
  · refine Or.inl ⟨hdone, hvals, hmc, hmf, fun k y hky => ?_, fun p k hk => ?_⟩
    · rcases hmem_app hky with ⟨_, h1⟩ | hy
      · exact hrel k y h1
      · exact hext y hy
    · rcases hmem_app hk with ⟨_, h1⟩ | hy
      · exact hnf p k h1
      · exact hnoflag _ hy p rfl
  · have hiL_lt := (List.getElem?_eq_some_iff.mp hiL).1
    refine Or.inr ⟨hdone, pLast, hpl, hoth, hmc, hmf, ?_, ?_, ?_, ?_⟩
    · refine ⟨iLast, by rw [List.getElem?_append_left hiL_lt]; exact hiL, fun k y hkle hky => ?_, fun p' => ?_⟩
      · rw [List.getElem?_append_left (Nat.lt_of_le_of_lt hkle hiL_lt)] at hky; exact hrelL k y hkle hky
      · obtain ⟨j, hjle, hj⟩ := hallL p'
        exact ⟨j, hjle, by rw [List.getElem?_append_left (Nat.lt_of_le_of_lt hjle hiL_lt)]; exact hj⟩
    · intro hne7 k y hky
      rcases hmem_app hky with ⟨_, h1⟩ | hy
      · exact hrel7 hne7 k y h1
      · exact hext y hy
    · intro h47
      obtain ⟨iFlag, hiF, huniq⟩ := hflYes h47
      have hiF_lt := (List.getElem?_eq_some_iff.mp hiF).1
      refine ⟨iFlag, by rw [List.getElem?_append_left hiF_lt]; exact hiF, fun p' k hk => ?_⟩
      rcases hmem_app hk with ⟨_, h1⟩ | hy
      · exact huniq p' k h1
      · exact (hnoflag _ hy p' rfl).elim
    · intro hn47 p' k hk
      rcases hmem_app hk with ⟨_, h1⟩ | hy
      · exact hflNo hn47 p' k h1
      · exact hnoflag _ hy p' rfl

private theorem a2aBarState_unchanged {G : D4Geom} {persist : Bool} {vals s₀ c ps as}
    (inv : A2AInvAt G persist vals s₀ c ps as)
    {r : Fin G.numRanks} {as' : Fin G.numRanks → Fin G.numA2ACtas → Nat}
    {mem' : DistState} {ext : List Occurrence}
    (hth : ∀ pid, (a2aBarThresh G ≤ as' r pid) ↔ (a2aBarThresh G ≤ as r pid))
    (hth2 : ∀ pid, (a2aBarThresh G + 2 ≤ as' r pid) ↔ (a2aBarThresh G + 2 ≤ as r pid))
    (hcnt : mem'.cell (a2aBarCntAddr G r) = c.mem.cell (a2aBarCntAddr G r))
    (hflg : mem'.cell (a2aBarFlagAddr G r) = c.mem.cell (a2aBarFlagAddr G r))
    (hnobar : ∀ y ∈ ext, ∀ pid, y ≠ Occurrence.issued (a2aAgent G r pid) (a2aBarSetEm G r pid)) :
    let h' := c.history ++ ext
    let th := a2aBarThresh G
    let doneCount := (Finset.univ.filter fun pid : Fin G.numA2ACtas => th ≤ as' r pid).card
    (doneCount < G.numA2ACtas ∧
      (∀ pid, as' r pid < th ∨ th + 2 ≤ as' r pid) ∧
      mem'.cell (a2aBarCntAddr G r) = .of .nat doneCount ∧
      mem'.cell (a2aBarFlagAddr G r) = .of .nat 0 ∧
      (∀ pid (k : Nat), h'[k]? ≠ some (Occurrence.issued (a2aAgent G r pid) (a2aBarSetEm G r pid)))) ∨
    (doneCount = G.numA2ACtas ∧
      ∃ pidLast : Fin G.numA2ACtas,
        (∀ pid, pid ≠ pidLast → th + 2 ≤ as' r pid) ∧
        mem'.cell (a2aBarCntAddr G r) = .of .nat G.numA2ACtas ∧
        (∃ iLast : Nat, h'[iLast]? = some (Occurrence.issued (a2aAgent G r pidLast) (a2aBarAddEm G r pidLast)) ∧
          ∀ pid', ∃ j : Nat, j ≤ iLast ∧ h'[j]? = some (Occurrence.issued (a2aAgent G r pid') (a2aBarAddEm G r pid'))) ∧
        ((as' r pidLast < th + 2 ∧
          mem'.cell (a2aBarFlagAddr G r) = .of .nat 0 ∧
          ∀ pid (k : Nat), h'[k]? ≠ some (Occurrence.issued (a2aAgent G r pid) (a2aBarSetEm G r pid))) ∨
         (th + 2 ≤ as' r pidLast ∧
          mem'.cell (a2aBarFlagAddr G r) = .of .nat 1 ∧
          ∃ iBar : Nat, h'[iBar]? = some (Occurrence.issued (a2aAgent G r pidLast) (a2aBarSetEm G r pidLast)) ∧
            ∀ pid (k : Nat), h'[k]? = some (Occurrence.issued (a2aAgent G r pid) (a2aBarSetEm G r pid)) → k = iBar))) := by
  have hmem_app : ∀ {k y}, (c.history ++ ext)[k]? = some y →
      (k < c.history.length ∧ c.history[k]? = some y) ∨ y ∈ ext := fun {k y} hk => by
    by_cases hlt : k < c.history.length
    · rw [List.getElem?_append_left hlt] at hk; exact Or.inl ⟨hlt, hk⟩
    · rw [List.getElem?_append_right (by omega)] at hk; exact Or.inr (List.mem_of_getElem? hk)
  have hfilt : (Finset.univ.filter fun pid : Fin G.numA2ACtas => a2aBarThresh G ≤ as' r pid) =
      Finset.univ.filter fun pid : Fin G.numA2ACtas => a2aBarThresh G ≤ as r pid := by
    congr 1; funext pid; exact propext (hth pid)
  dsimp only
  rw [hfilt, hcnt, hflg]
  rcases inv.barState r with
    ⟨hdone, hgap, hmc, hmf, hnb⟩ |
    ⟨hdone, pidLast, hoth, hmc, ⟨iLast, hiL, hallL⟩, hfl⟩
  · refine Or.inl ⟨hdone, fun pid => ?_, hmc, hmf, fun pid k hk => ?_⟩
    · rcases hgap pid with h1 | h2
      · exact Or.inl (Nat.lt_of_not_le fun hle => Nat.not_le.mpr h1 ((hth pid).mp hle))
      · exact Or.inr ((hth2 pid).mpr h2)
    · rcases hmem_app hk with ⟨_, h1⟩ | hy
      · exact hnb pid k h1
      · exact hnobar _ hy pid rfl
  · have hiL_lt := (List.getElem?_eq_some_iff.mp hiL).1
    refine Or.inr ⟨hdone, pidLast, fun pid hne => (hth2 pid).mpr (hoth pid hne), hmc,
      ⟨iLast, by rw [List.getElem?_append_left hiL_lt]; exact hiL, fun pid' =>
        let ⟨j, hjle, hj⟩ := hallL pid'
        ⟨j, hjle, by rw [List.getElem?_append_left (Nat.lt_of_le_of_lt hjle hiL_lt)]; exact hj⟩⟩, ?_⟩
    rcases hfl with ⟨hlt, hmf, hnb⟩ | ⟨hge, hmf, iBar, hiB, huniq⟩
    · refine Or.inl ⟨Nat.lt_of_not_le fun hle => Nat.not_le.mpr hlt ((hth2 pidLast).mp hle), hmf, fun pid k hk => ?_⟩
      rcases hmem_app hk with ⟨_, h1⟩ | hy
      · exact hnb pid k h1
      · exact hnobar _ hy pid rfl
    · have hiB_lt := (List.getElem?_eq_some_iff.mp hiB).1
      refine Or.inr ⟨(hth2 pidLast).mpr hge, hmf, iBar, by rw [List.getElem?_append_left hiB_lt]; exact hiB, fun pid k hk => ?_⟩
      rcases hmem_app hk with ⟨_, h1⟩ | hy
      · exact huniq pid k h1
      · exact (hnobar _ hy pid rfl).elim

private theorem a2aK11State_unchanged {G : D4Geom} {persist : Bool} {vals s₀ c ps as}
    (inv : A2AInvAt G persist vals s₀ c ps as)
    {dst src : Fin G.numRanks} {as' : Fin G.numRanks → Fin G.numA2ACtas → Nat}
    {mem' : DistState} {ext : List Occurrence}
    (hset : (a2aBarThresh G + 4 + 2 * dst.val + 2 ≤ as' src ⟨0, G.hA2ACtas⟩) ↔
            (a2aBarThresh G + 4 + 2 * dst.val + 2 ≤ as src ⟨0, G.hA2ACtas⟩))
    (hclr : (a2aBarThresh G + 4 + 2 * G.numRanks + 2 * src.val + 2 ≤ as' dst ⟨0, G.hA2ACtas⟩) ↔
            (a2aBarThresh G + 4 + 2 * G.numRanks + 2 * src.val + 2 ≤ as dst ⟨0, G.hA2ACtas⟩))
    (hcell : mem'.cell (G.k11Addr dst src) = c.mem.cell (G.k11Addr dst src))
    (hext : ∀ y ∈ ext, y.extendsRelease (.word (G.k11Addr dst src)))
    (hnoset : ∀ y ∈ ext, y ≠ Occurrence.issued (a2aAgent G src ⟨0, G.hA2ACtas⟩) (k11SetTail G src ⟨0, G.hA2ACtas⟩ dst)) :
    let h' := c.history ++ ext
    let setDone := a2aBarThresh G + 4 + 2 * dst.val + 2 ≤ as' src ⟨0, G.hA2ACtas⟩
    let clrDone := a2aBarThresh G + 4 + 2 * G.numRanks + 2 * src.val + 2 ≤ as' dst ⟨0, G.hA2ACtas⟩
    (clrDone → setDone) ∧
    mem'.cell (G.k11Addr dst src) = .of .nat (if setDone ∧ ¬ clrDone then 1 else 0) ∧
    (setDone →
      ∃ iSet : Nat, h'[iSet]? = some (Occurrence.issued (a2aAgent G src ⟨0, G.hA2ACtas⟩) (k11SetTail G src ⟨0, G.hA2ACtas⟩ dst)) ∧
        (∀ (k : Nat), h'[k]? = some (Occurrence.issued (a2aAgent G src ⟨0, G.hA2ACtas⟩) (k11SetTail G src ⟨0, G.hA2ACtas⟩ dst)) → k = iSet) ∧
        (¬ clrDone → ∀ (k : Nat) (y : Occurrence), iSet < k → h'[k]? = some y → y.extendsRelease (.word (G.k11Addr dst src)))) ∧
    (¬ setDone → ∀ (k : Nat), h'[k]? ≠ some (Occurrence.issued (a2aAgent G src ⟨0, G.hA2ACtas⟩) (k11SetTail G src ⟨0, G.hA2ACtas⟩ dst))) ∧
    (clrDone → ∃ iClr : Nat, h'[iClr]? = some (Occurrence.issued (a2aAgent G dst ⟨0, G.hA2ACtas⟩) (k11ClrHead G dst ⟨0, G.hA2ACtas⟩ src))) := by
  have hmem_app : ∀ {k y}, (c.history ++ ext)[k]? = some y →
      (k < c.history.length ∧ c.history[k]? = some y) ∨ y ∈ ext := fun {k y} hk => by
    by_cases hlt : k < c.history.length
    · rw [List.getElem?_append_left hlt] at hk; exact Or.inl ⟨hlt, hk⟩
    · rw [List.getElem?_append_right (by omega)] at hk; exact Or.inr (List.mem_of_getElem? hk)
  obtain ⟨himp, hmc, hsetY, hsetN, hclrY⟩ := inv.k11State dst src
  dsimp only
  rw [hcell]
  refine ⟨fun h => hset.mpr (himp (hclr.mp h)), ?_, fun hs => ?_, fun hns k hk => ?_, fun hc => ?_⟩
  · have hiff : (a2aBarThresh G + 4 + 2 * dst.val + 2 ≤ as' src ⟨0, G.hA2ACtas⟩ ∧
        ¬ a2aBarThresh G + 4 + 2 * G.numRanks + 2 * src.val + 2 ≤ as' dst ⟨0, G.hA2ACtas⟩) ↔
        (a2aBarThresh G + 4 + 2 * dst.val + 2 ≤ as src ⟨0, G.hA2ACtas⟩ ∧
        ¬ a2aBarThresh G + 4 + 2 * G.numRanks + 2 * src.val + 2 ≤ as dst ⟨0, G.hA2ACtas⟩) := by
      rw [hset, hclr]
    simp only [hiff]; exact hmc
  · obtain ⟨iSet, hiS, huniq, hrel⟩ := hsetY (hset.mp hs)
    have hiS_lt := (List.getElem?_eq_some_iff.mp hiS).1
    refine ⟨iSet, by rw [List.getElem?_append_left hiS_lt]; exact hiS, fun k hk => ?_, fun hnc k y hgt hky => ?_⟩
    · rcases hmem_app hk with ⟨_, h1⟩ | hy
      · exact huniq k h1
      · exact (hnoset _ hy rfl).elim
    · rcases hmem_app hky with ⟨_, h1⟩ | hy
      · exact hrel (fun h => hnc (hclr.mpr h)) k y hgt h1
      · exact hext y hy
  · rcases hmem_app hk with ⟨_, h1⟩ | hy
    · exact hsetN (fun h => hns (hset.mpr h)) k h1
    · exact hnoset _ hy rfl
  · obtain ⟨iClr, hiC⟩ := hclrY (hclr.mp hc)
    exact ⟨iClr, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hiC).1]; exact hiC⟩

private theorem a2aProdMilestones_append {G : D4Geom} {persist : Bool} {vals s₀ c ps as}
    (inv : A2AInvAt G persist vals s₀ c ps as)
    {r : Fin G.numRanks} {ch : Fin G.nChunks} {p : Fin G.numProdPerChunk} {ext : List Occurrence}
    (hne_st : (prodWriteSet G r ch p).Nonempty → ∀ y ∈ ext, y ≠ Occurrence.segment (prodAgent G r ch p) ∅ (prodWriteSet G r ch p))
    (hne_rmw : ∀ y ∈ ext, y ≠ Occurrence.issued (prodAgent G r ch p) (a2aCntRmwEm G r ch p))
    (hne_rst : ∀ y ∈ ext, y ≠ Occurrence.segment (prodAgent G r ch p) ∅ (prodResetSet G r ch)) :
    let h' := c.history ++ ext
    (1 ≤ ps r ch p → ∃ i : Nat, h'[i]? = some (Occurrence.segment (prodAgent G r ch p) ∅ (prodWriteSet G r ch p))) ∧
    ((prodWriteSet G r ch p).Nonempty → ps r ch p = 0 → ∀ i : Nat, h'[i]? ≠ some (Occurrence.segment (prodAgent G r ch p) ∅ (prodWriteSet G r ch p))) ∧
    ((prodWriteSet G r ch p).Nonempty → ∀ i j : Nat, h'[i]? = some (Occurrence.segment (prodAgent G r ch p) ∅ (prodWriteSet G r ch p)) →
      h'[j]? = some (Occurrence.segment (prodAgent G r ch p) ∅ (prodWriteSet G r ch p)) → i = j) ∧
    (2 ≤ ps r ch p → ∃ i : Nat, h'[i]? = some (Occurrence.issued (prodAgent G r ch p) (a2aCntRmwEm G r ch p))) ∧
    (ps r ch p < 2 → ∀ i : Nat, h'[i]? ≠ some (Occurrence.issued (prodAgent G r ch p) (a2aCntRmwEm G r ch p))) ∧
    (∀ i j : Nat, h'[i]? = some (Occurrence.issued (prodAgent G r ch p) (a2aCntRmwEm G r ch p)) →
      h'[j]? = some (Occurrence.issued (prodAgent G r ch p) (a2aCntRmwEm G r ch p)) → i = j) ∧
    (ps r ch p ≠ 7 → ∀ i : Nat, h'[i]? ≠ some (Occurrence.segment (prodAgent G r ch p) ∅ (prodResetSet G r ch))) ∧
    (∀ i j : Nat, h'[i]? = some (Occurrence.segment (prodAgent G r ch p) ∅ (prodResetSet G r ch)) →
      h'[j]? = some (Occurrence.segment (prodAgent G r ch p) ∅ (prodResetSet G r ch)) → i = j) := by
  have hm := inv.prodMilestones r ch p
  have ex_old : ∀ {y}, (∃ i : Nat, c.history[i]? = some y) → ∃ i : Nat, (c.history ++ ext)[i]? = some y := fun ⟨i, hi⟩ =>
    ⟨i, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hi).1]; exact hi⟩
  have hmem_app : ∀ {k y}, (c.history ++ ext)[k]? = some y →
      (k < c.history.length ∧ c.history[k]? = some y) ∨ y ∈ ext := fun {k y} hk => by
    by_cases hlt : k < c.history.length
    · rw [List.getElem?_append_left hlt] at hk; exact Or.inl ⟨hlt, hk⟩
    · rw [List.getElem?_append_right (by omega)] at hk; exact Or.inr (List.mem_of_getElem? hk)
  refine ⟨fun h => ex_old (hm.1 h),
    fun hne h0 i hi => by rcases hmem_app hi with ⟨_, h1⟩ | hy; exact hm.2.1 hne h0 i h1; exact hne_st hne _ hy rfl,
    fun hne i j hi hj => by
      rcases hmem_app hi with ⟨_, h1⟩ | hy; · rcases hmem_app hj with ⟨_, h2⟩ | hy2; exact hm.2.2.1 hne i j h1 h2; exact (hne_st hne _ hy2 rfl).elim
      · exact (hne_st hne _ hy rfl).elim,
    fun h => ex_old (hm.2.2.2.1 h),
    fun h i hi => by rcases hmem_app hi with ⟨_, h1⟩ | hy; exact hm.2.2.2.2.1 h i h1; exact hne_rmw _ hy rfl,
    fun i j hi hj => by
      rcases hmem_app hi with ⟨_, h1⟩ | hy; · rcases hmem_app hj with ⟨_, h2⟩ | hy2; exact hm.2.2.2.2.2.1 i j h1 h2; exact (hne_rmw _ hy2 rfl).elim
      · exact (hne_rmw _ hy rfl).elim,
    fun h i hi => by rcases hmem_app hi with ⟨_, h1⟩ | hy; exact hm.2.2.2.2.2.2.1 h i h1; exact hne_rst _ hy rfl,
    fun i j hi hj => by
      rcases hmem_app hi with ⟨_, h1⟩ | hy; · rcases hmem_app hj with ⟨_, h2⟩ | hy2; exact hm.2.2.2.2.2.2.2 i j h1 h2; exact (hne_rst _ hy2 rfl).elim
      · exact (hne_rst _ hy rfl).elim⟩

private theorem a2aMilestones_append {G : D4Geom} {persist : Bool} {vals s₀ c ps as}
    (inv : A2AInvAt G persist vals s₀ c ps as)
    {r : Fin G.numRanks} {pid : Fin G.numA2ACtas} {ext : List Occurrence}
    (hne_sc : ∀ ch, (a2aScatterWriteSet G r pid ch).Nonempty →
      ∀ y ∈ ext, y ≠ Occurrence.segment (a2aAgent G r pid) (a2aScatterReadSet G r pid ch) (a2aScatterWriteSet G r pid ch))
    (hne_bar : ∀ y ∈ ext, y ≠ Occurrence.issued (a2aAgent G r pid) (a2aBarAddEm G r pid)) :
    let h' := c.history ++ ext
    (∀ ch : Fin G.nChunks,
      (2 * ch.val + 2 ≤ as r pid → ∃ i : Nat, h'[i]? = some (Occurrence.issued (a2aAgent G r pid) (a2aWaitFlagEm G r pid ch))) ∧
      (2 * ch.val + 3 ≤ as r pid → ∃ i : Nat, h'[i]? = some (Occurrence.segment (a2aAgent G r pid) (a2aScatterReadSet G r pid ch) (a2aScatterWriteSet G r pid ch))) ∧
      ((a2aScatterWriteSet G r pid ch).Nonempty → as r pid < 2 * ch.val + 3 →
        ∀ i : Nat, h'[i]? ≠ some (Occurrence.segment (a2aAgent G r pid) (a2aScatterReadSet G r pid ch) (a2aScatterWriteSet G r pid ch))) ∧
      ((a2aScatterWriteSet G r pid ch).Nonempty → ∀ i j : Nat,
        h'[i]? = some (Occurrence.segment (a2aAgent G r pid) (a2aScatterReadSet G r pid ch) (a2aScatterWriteSet G r pid ch)) →
        h'[j]? = some (Occurrence.segment (a2aAgent G r pid) (a2aScatterReadSet G r pid ch) (a2aScatterWriteSet G r pid ch)) → i = j)) ∧
    (a2aBarThresh G ≤ as r pid → ∃ i : Nat, h'[i]? = some (Occurrence.issued (a2aAgent G r pid) (a2aBarAddEm G r pid))) ∧
    (as r pid < a2aBarThresh G → ∀ i : Nat, h'[i]? ≠ some (Occurrence.issued (a2aAgent G r pid) (a2aBarAddEm G r pid))) ∧
    (∀ i j : Nat, h'[i]? = some (Occurrence.issued (a2aAgent G r pid) (a2aBarAddEm G r pid)) →
      h'[j]? = some (Occurrence.issued (a2aAgent G r pid) (a2aBarAddEm G r pid)) → i = j) := by
  have hm := inv.a2aMilestones r pid
  have ex_old : ∀ {y}, (∃ i : Nat, c.history[i]? = some y) → ∃ i : Nat, (c.history ++ ext)[i]? = some y := fun ⟨i, hi⟩ =>
    ⟨i, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hi).1]; exact hi⟩
  have hmem_app : ∀ {k y}, (c.history ++ ext)[k]? = some y →
      (k < c.history.length ∧ c.history[k]? = some y) ∨ y ∈ ext := fun {k y} hk => by
    by_cases hlt : k < c.history.length
    · rw [List.getElem?_append_left hlt] at hk; exact Or.inl ⟨hlt, hk⟩
    · rw [List.getElem?_append_right (by omega)] at hk; exact Or.inr (List.mem_of_getElem? hk)
  refine ⟨fun ch => ⟨fun h => ex_old ((hm.1 ch).1 h), fun h => ex_old ((hm.1 ch).2.1 h),
    fun hne hlt i hi => by rcases hmem_app hi with ⟨_, h1⟩ | hy; exact (hm.1 ch).2.2.1 hne hlt i h1; exact hne_sc ch hne _ hy rfl,
    fun hne i j hi hj => by
      rcases hmem_app hi with ⟨_, h1⟩ | hy
      · rcases hmem_app hj with ⟨_, h2⟩ | hy2; exact (hm.1 ch).2.2.2 hne i j h1 h2; exact (hne_sc ch hne _ hy2 rfl).elim
      · exact (hne_sc ch hne _ hy rfl).elim⟩,
    fun h => ex_old (hm.2.1 h),
    fun hlt i hi => by rcases hmem_app hi with ⟨_, h1⟩ | hy; exact hm.2.2.1 hlt i h1; exact hne_bar _ hy rfl,
    fun i j hi hj => by
      rcases hmem_app hi with ⟨_, h1⟩ | hy
      · rcases hmem_app hj with ⟨_, h2⟩ | hy2; exact hm.2.2.2 i j h1 h2; exact (hne_bar _ hy2 rfl).elim
      · exact (hne_bar _ hy rfl).elim⟩

private theorem a2aZeroMilestones_append {G : D4Geom} {persist : Bool} {vals s₀ c ps as}
    (inv : A2AInvAt G persist vals s₀ c ps as) {r : Fin G.numRanks} {ext : List Occurrence}
    (hne_hs : ∀ y ∈ ext, y ≠ Occurrence.segment (a2aAgent G r ⟨0, G.hA2ACtas⟩) (a2aHostSumReadSet G r) (a2aHostSumWriteSet G r)) :
    let h' := c.history ++ ext
    (a2aBarThresh G + 4 ≤ as r ⟨0, G.hA2ACtas⟩ →
      ∃ i : Nat, h'[i]? = some (Occurrence.issued (a2aAgent G r ⟨0, G.hA2ACtas⟩) (a2aBarWaitEm G r ⟨0, G.hA2ACtas⟩))) ∧
    (as r ⟨0, G.hA2ACtas⟩ < a2aEndStage G →
      ∀ i : Nat, h'[i]? ≠ some (Occurrence.segment (a2aAgent G r ⟨0, G.hA2ACtas⟩) (a2aHostSumReadSet G r) (a2aHostSumWriteSet G r))) ∧
    (∀ i j : Nat,
      h'[i]? = some (Occurrence.segment (a2aAgent G r ⟨0, G.hA2ACtas⟩) (a2aHostSumReadSet G r) (a2aHostSumWriteSet G r)) →
      h'[j]? = some (Occurrence.segment (a2aAgent G r ⟨0, G.hA2ACtas⟩) (a2aHostSumReadSet G r) (a2aHostSumWriteSet G r)) → i = j) := by
  have hm := inv.zeroMilestones r
  have hmem_app : ∀ {k y}, (c.history ++ ext)[k]? = some y →
      (k < c.history.length ∧ c.history[k]? = some y) ∨ y ∈ ext := fun {k y} hk => by
    by_cases hlt : k < c.history.length
    · rw [List.getElem?_append_left hlt] at hk; exact Or.inl ⟨hlt, hk⟩
    · rw [List.getElem?_append_right (by omega)] at hk; exact Or.inr (List.mem_of_getElem? hk)
  refine ⟨fun h => let ⟨i, hi⟩ := hm.1 h; ⟨i, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hi).1]; exact hi⟩,
    fun hlt i hi => by rcases hmem_app hi with ⟨_, h1⟩ | hy; exact hm.2.1 hlt i h1; exact hne_hs _ hy rfl,
    fun i j hi hj => by
      rcases hmem_app hi with ⟨_, h1⟩ | hy
      · rcases hmem_app hj with ⟨_, h2⟩ | hy2; exact hm.2.2 i j h1 h2; exact (hne_hs _ hy2 rfl).elim
      · exact (hne_hs _ hy rfl).elim⟩

private theorem a2aHostSumWriteSet_nonempty (G : D4Geom) (r : Fin G.numRanks) :
    (a2aHostSumWriteSet G r).Nonempty :=
  ⟨G.outAddr r ⟨0, G.hTokens⟩ ⟨0, G.nChunks_pos⟩ ⟨0, G.hNPerChunk⟩,
   by change (decodeA2AOut G r _).isSome = true
      rw [decodeA2AOut_eq_some_iff.mpr rfl]; rfl⟩

/-! ## All-Producers-Done & All-Scattered-Done Extraction Lemmas -/

private theorem a2a_all_prod_of_flag_one {G : D4Geom} {persist : Bool} {vals s₀ c ps as}
    (inv : A2AInvAt G persist vals s₀ c ps as) {r : Fin G.numRanks} {ch : Fin G.nChunks}
    (hfl : c.mem.cell (G.flagAddr r ch) = .of .nat 1) :
    (∀ p, 2 ≤ ps r ch p) ∧
    ∃ (pLast : Fin G.numProdPerChunk) (iFlag : Nat), c.history[iFlag]? = some (Occurrence.issued (prodAgent G r ch pLast) (a2aFlagSetEm G persist r ch pLast)) := by
  rcases inv.prodState r ch with ⟨_, _, _, hm, _⟩ | ⟨hdone, pL, hpl, _, _, hm, _, _, hflYes, _⟩
  · rw [hm] at hfl; cases hfl
  · have h47 : ps r ch pL = 4 ∨ ps r ch pL = 7 := by
      by_contra hn; simp [hn] at hm; rw [hm] at hfl; cases hfl
    obtain ⟨iFlag, hiF, _⟩ := hflYes h47
    exact ⟨forall_of_card_filter_eq (fun p : Fin G.numProdPerChunk => 2 ≤ ps r ch p) (by simpa using hdone), pL, iFlag, hiF⟩

private theorem a2a_all_prod_of_waitFlag {G : D4Geom} {persist : Bool} {vals s₀ c ps as}
    (inv : A2AInvAt G persist vals s₀ c ps as) {r : Fin G.numRanks} {pid : Fin G.numA2ACtas}
    {ch : Fin G.nChunks} (hge : 2 * ch.val + 2 ≤ as r pid) :
    ∀ p, 2 ≤ ps r ch p := by
  obtain ⟨iWF, hiWF⟩ := ((inv.a2aMilestones r pid).1 ch).1 hge
  have hcl := inv.histClass iWF _ hiWF
  have hfl_ex : ∃ (pL : Fin G.numProdPerChunk) (iF : Nat), c.history[iF]? = some (Occurrence.issued (prodAgent G r ch pL) (a2aFlagSetEm G persist r ch pL)) := by
    rcases hcl with
      ⟨_, _, _, h⟩ | ⟨_, _, _, h, _⟩ | ⟨_, _, _, h, _⟩ | ⟨_, _, _, h, _⟩ |
      ⟨r1, pid1, ch1, h, pL, iF, _, hiF⟩ | ⟨_, _, _, h, _⟩ | ⟨_, _, h, _⟩ |
      ⟨_, _, h, _⟩ | ⟨_, h, _⟩ | ⟨_, _, h⟩ | ⟨_, _, h, _⟩ | ⟨_, _, h, _⟩ |
      ⟨_, _, h⟩ | ⟨_, h, _⟩ | ⟨_, h⟩
    · cases h
    · simp [Occurrence.issued.injEq, a2aWaitFlagEm, a2aCntRmwEm] at h
    · simp [Occurrence.issued.injEq, a2aWaitFlagEm, a2aFlagSetEm] at h
    · cases h
    · obtain ⟨ha, he⟩ := Occurrence.issued.inj h
      obtain ⟨rfl, rfl⟩ := a2aAgent_inj ha
      have hev := congrArg Emission.event he
      simp only [a2aWaitFlagEm, Event.wait.injEq, Counter.word.injEq] at hev
      obtain ⟨_, rfl⟩ := G.flagAddr_inj hev.1
      exact ⟨pL, iF, hiF⟩
    · cases h
    · simp [Occurrence.issued.injEq, a2aWaitFlagEm, a2aBarAddEm] at h
    · simp [Occurrence.issued.injEq, a2aWaitFlagEm, a2aBarSetEm] at h
    · simp [Occurrence.issued.injEq, a2aWaitFlagEm, a2aBarWaitEm] at h
      have := congrArg Addr.region h.2; simp [flagAddr, a2aBarFlagAddr] at this
    · simp [Occurrence.issued.injEq, a2aWaitFlagEm, k11SetHead] at h
    · simp [Occurrence.issued.injEq, a2aWaitFlagEm, k11SetTail] at h
    · simp [Occurrence.issued.injEq, a2aWaitFlagEm, k11ClrHead] at h
    · simp [Occurrence.issued.injEq, a2aWaitFlagEm, k11ClrTail] at h
    · cases h
    · cases h
  obtain ⟨pL, iF, hiF⟩ := hfl_ex
  rcases inv.prodState r ch with ⟨_, _, _, _, _, hnf⟩ | ⟨hdone, _⟩
  · exact (hnf pL iF hiF).elim
  · exact forall_of_card_filter_eq (fun p : Fin G.numProdPerChunk => 2 ≤ ps r ch p) (by simpa using hdone)

private theorem a2a_all_bar_of_barFlag_one {G : D4Geom} {persist : Bool} {vals s₀ c ps as}
    (inv : A2AInvAt G persist vals s₀ c ps as) {r : Fin G.numRanks}
    (hfl : c.mem.cell (a2aBarFlagAddr G r) = .of .nat 1) :
    (∀ pid, a2aBarThresh G ≤ as r pid) ∧
    ∃ (pidLast : Fin G.numA2ACtas) (iBar : Nat), c.history[iBar]? = some (Occurrence.issued (a2aAgent G r pidLast) (a2aBarSetEm G r pidLast)) := by
  rcases inv.barState r with ⟨_, _, _, hm, _⟩ | ⟨hdone, pidL, _, _, _, (⟨_, hm, _⟩ | ⟨_, _, iBar, hiB, _⟩)⟩
  · rw [hm] at hfl; cases hfl
  · rw [hm] at hfl; cases hfl
  · exact ⟨forall_of_card_filter_eq (fun pid : Fin G.numA2ACtas => a2aBarThresh G ≤ as r pid) (by simpa using hdone), pidL, iBar, hiB⟩

private theorem a2a_all_scattered_of_barWait {G : D4Geom} {persist : Bool} {vals s₀ c ps as}
    (inv : A2AInvAt G persist vals s₀ c ps as) {r : Fin G.numRanks}
    (hge : a2aBarThresh G + 4 ≤ as r ⟨0, G.hA2ACtas⟩) :
    ∀ pid, a2aBarThresh G ≤ as r pid := by
  obtain ⟨iBW, hiBW⟩ := (inv.zeroMilestones r).1 hge
  have hcl := inv.histClass iBW _ hiBW
  have hbar_ex : ∃ (pidL : Fin G.numA2ACtas) (iB : Nat), c.history[iB]? = some (Occurrence.issued (a2aAgent G r pidL) (a2aBarSetEm G r pidL)) := by
    rcases hcl with
      ⟨_, _, _, h⟩ | ⟨_, _, _, h, _⟩ | ⟨_, _, _, h, _⟩ | ⟨_, _, _, h, _⟩ |
      ⟨_, _, _, h, _⟩ | ⟨_, _, _, h, _⟩ | ⟨_, _, h, _⟩ | ⟨_, _, h, _⟩ |
      ⟨r1, h, pidL, iB, _, hiB⟩ | ⟨_, _, h⟩ | ⟨_, _, h, _⟩ | ⟨_, _, h, _⟩ |
      ⟨_, _, h⟩ | ⟨_, h, _⟩ | ⟨_, h⟩
    · cases h
    · simp [Occurrence.issued.injEq, a2aBarWaitEm, a2aCntRmwEm] at h
    · simp [Occurrence.issued.injEq, a2aBarWaitEm, a2aFlagSetEm] at h
    · cases h
    · simp [Occurrence.issued.injEq, a2aBarWaitEm, a2aWaitFlagEm] at h
      have := congrArg Addr.region h.2; simp [flagAddr, a2aBarFlagAddr] at this
    · cases h
    · simp [Occurrence.issued.injEq, a2aBarWaitEm, a2aBarAddEm] at h
    · simp [Occurrence.issued.injEq, a2aBarWaitEm, a2aBarSetEm] at h
    · obtain ⟨rfl, _⟩ := a2aAgent_inj (Occurrence.issued.inj h).1; exact ⟨pidL, iB, hiB⟩
    · simp [Occurrence.issued.injEq, a2aBarWaitEm, k11SetHead] at h
    · simp [Occurrence.issued.injEq, a2aBarWaitEm, k11SetTail] at h
    · simp [Occurrence.issued.injEq, a2aBarWaitEm, k11ClrHead] at h
    · simp [Occurrence.issued.injEq, a2aBarWaitEm, k11ClrTail] at h
    · cases h
    · cases h
  obtain ⟨pidL, iB, hiB⟩ := hbar_ex
  rcases inv.barState r with ⟨_, _, _, _, hnb⟩ | ⟨hdone, _⟩
  · exact (hnb pidL iB hiB).elim
  · exact forall_of_card_filter_eq (fun pid : Fin G.numA2ACtas => a2aBarThresh G ≤ as r pid) (by simpa using hdone)

/-! ## Idle Step Helpers (Producer & A2A) -/

private theorem a2aInv_idle_prod {G : D4Geom} {persist : Bool} {vals s₀ c ps as}
    (inv : A2AInvAt G persist vals s₀ c ps as)
    {r₀ : Fin G.numRanks} {ch₀ : Fin G.nChunks} {p₀ : Fin G.numProdPerChunk} {vNew : Nat}
    (hv : (ps r₀ ch₀ p₀ = 2 ∧ vNew = 3) ∨ (ps r₀ ch₀ p₀ = 5 ∧ vNew = 6))
    {pc' : Agent → Option (Cursor (A2APC G))}
    (hpc_self : pc' (prodAgent G r₀ ch₀ p₀) = a2aProdCursorAt G persist r₀ ch₀ p₀ vNew)
    (hpc_other : ∀ a, a ≠ prodAgent G r₀ ch₀ p₀ → pc' a = c.pc a) :
    A2AInv G persist vals s₀
      { c with history := c.history ++ [Occurrence.segment (prodAgent G r₀ ch₀ p₀) ∅ ∅], pc := pc' } := by
  let ps' := fun r ch p => if r = r₀ ∧ ch = ch₀ ∧ p = p₀ then vNew else ps r ch p
  let occ := Occurrence.segment (prodAgent G r₀ ch₀ p₀) ∅ ∅
  refine ⟨ps', as, {
    noPending := inv.noPending
    otherNone := fun a hnone => by
      have hne : a ≠ prodAgent G r₀ ch₀ p₀ := fun h => by subst h; rw [a2aWho?_prod] at hnone; cases hnone
      dsimp only; rw [hpc_other a hne]; exact inv.otherNone a hnone
    psBound := fun r ch p => by dsimp only [ps']; split <;> [rcases hv with ⟨_, rfl⟩ | ⟨_, rfl⟩ <;> omega; exact inv.psBound r ch p]
    asBound := inv.asBound
    nonZeroNoK11 := inv.nonZeroNoK11
    zeroNoDone := inv.zeroNoDone
    prodPC := fun r ch p => by
      dsimp only; by_cases heq : r = r₀ ∧ ch = ch₀ ∧ p = p₀
      · obtain ⟨rfl, rfl, rfl⟩ := heq; simp [ps', hpc_self]
      · have hne : prodAgent G r ch p ≠ prodAgent G r₀ ch₀ p₀ := fun h => by
          obtain ⟨rfl, rfl, rfl⟩ := prodAgent_inj h; exact heq ⟨rfl, rfl, rfl⟩
        simp [ps', heq, hpc_other _ hne, inv.prodPC r ch p]
    a2aPC := fun r pid => by
      dsimp only; rw [hpc_other _ (prodAgent_ne_a2aAgent r₀ ch₀ p₀ r pid).symm]; exact inv.a2aPC r pid
    prodState := fun r ch => by
      by_cases hrc : r = r₀ ∧ ch = ch₀
      · obtain ⟨rfl, rfl⟩ := hrc
        have hfilt : (Finset.univ.filter fun p : Fin G.numProdPerChunk => 2 ≤ ps' r ch p) =
            Finset.univ.filter fun p : Fin G.numProdPerChunk => 2 ≤ ps r ch p := by
          congr 1; funext p; dsimp only [ps']; by_cases hp : p = p₀
          · subst hp; rcases hv with ⟨h1, rfl⟩ | ⟨h1, rfl⟩ <;> simp [h1]
          · simp [hp]
        dsimp only; rw [hfilt]
        rcases inv.prodState r ch with
          ⟨hdone, hvals, hmc, hmf, hrel, hnf⟩ |
          ⟨hdone, pLast, hpl, hoth, hmc, hmf, ⟨iLast, hiL, hrelL, hallL⟩, hrel7, hflYes, hflNo⟩
        · refine Or.inl ⟨hdone, fun p => ?_, hmc, hmf, fun k y hky => ?_, fun p => forall_ne_append (hnf p) (by intro h; cases h)⟩
          · dsimp only [ps']; by_cases hp : p = p₀
            · subst hp; rcases hv with ⟨h1, rfl⟩ | ⟨_, rfl⟩
              · have := hvals p; omega
              · simp
            · simp [hp]; exact hvals p
          · rcases getElem?_append_some_iff.mp hky with ⟨_, h1⟩ | ⟨_, rfl⟩
            · exact hrel k y h1
            · exact extendsRelease_empty_seg _ _
        · have hiL_lt := (List.getElem?_eq_some_iff.mp hiL).1
          have hpl_same : (ps' r ch pLast = 7 ↔ ps r ch pLast = 7) ∧
              ((ps' r ch pLast = 4 ∨ ps' r ch pLast = 7) ↔ (ps r ch pLast = 4 ∨ ps r ch pLast = 7)) := by
            dsimp only [ps']; by_cases hp : pLast = p₀
            · subst hp; rcases hv with ⟨h1, rfl⟩ | ⟨h1, rfl⟩ <;> simp [h1]
            · simp [hp]
          refine Or.inr ⟨hdone, pLast, ?_, ?_, by simp only [hpl_same.1]; exact hmc, by simp only [hpl_same.2]; exact hmf,
            ⟨iLast, by rw [getElem?_append_old hiL_lt]; exact hiL,
             fun k y hkle hky => by rw [getElem?_append_old (Nat.lt_of_le_of_lt hkle hiL_lt)] at hky; exact hrelL k y hkle hky,
             fun p' => let ⟨j, hjle, hj⟩ := hallL p'; ⟨j, hjle, by rw [getElem?_append_old (Nat.lt_of_le_of_lt hjle hiL_lt)]; exact hj⟩⟩,
            fun hne7 k y hky => by
              rcases getElem?_append_some_iff.mp hky with ⟨_, h1⟩ | ⟨_, rfl⟩
              · exact hrel7 (fun h => hne7 (hpl_same.1.mpr h)) k y h1
              · exact extendsRelease_empty_seg _ _,
            fun h47 => let ⟨iF, hiF, hu⟩ := hflYes (hpl_same.2.mp h47)
              ⟨iF, by rw [getElem?_append_old (List.getElem?_eq_some_iff.mp hiF).1]; exact hiF, fun p' k hk => by
                rcases getElem?_append_some_iff.mp hk with ⟨_, h1⟩ | ⟨_, h2⟩; exact hu p' k h1; cases h2⟩,
            fun hn47 p' => forall_ne_append (hflNo (fun h => hn47 (hpl_same.2.mpr h)) p') (by intro h; cases h)⟩
          · dsimp only [ps']; by_cases hp : pLast = p₀
            · subst hp; simp only [and_self, ↓reduceIte]; rcases hv with ⟨_, rfl⟩ | ⟨h1, rfl⟩; exact Or.inr (Or.inl rfl); omega
            · simp [hp]; exact hpl
          · intro p hne; dsimp only [ps']; by_cases hp : p = p₀
            · subst hp; simp only [and_self, ↓reduceIte]; rcases hv with ⟨h1, rfl⟩ | ⟨_, rfl⟩
              · have := hoth p hne; omega
              · exact Or.inr rfl
            · simp [hp]; exact hoth p hne
      · exact a2aProdState_unchanged inv (ps' := ps') (ext := [occ])
          (fun p => by dsimp only [ps']; have hnot : ¬ (r = r₀ ∧ ch = ch₀ ∧ p = p₀) := fun ⟨h1, h2, _⟩ => hrc ⟨h1, h2⟩; simp [hnot])
          rfl rfl (fun y hy => by simp at hy; subst hy; exact extendsRelease_empty_seg _ _)
          (fun y hy _ h => by simp at hy; subst hy; dsimp only [occ] at h; cases h)
    prodMilestones := fun r ch p => by
      have hbase := a2aProdMilestones_append inv (r := r) (ch := ch) (p := p) (ext := [occ])
        (fun hne y hy h => by simp at hy; subst hy; exact empty_ne_nonempty hne (Occurrence.segment.inj h).2.2)
        (fun y hy h => by simp at hy; subst hy; dsimp only [occ] at h; cases h)
        (fun y hy h => by simp at hy; subst hy; exact empty_ne_nonempty ⟨G.cntAddr r ch, by simp [prodResetSet]⟩ (Occurrence.segment.inj h).2.2)
      by_cases heq : r = r₀ ∧ ch = ch₀ ∧ p = p₀
      · obtain ⟨rfl, rfl, rfl⟩ := heq; simp only [ps', and_self, ↓reduceIte]
        rcases hv with ⟨h1, rfl⟩ | ⟨h1, rfl⟩ <;>
          exact ⟨fun _ => hbase.1 (by omega), fun _ h => by omega, hbase.2.2.1,
            fun _ => hbase.2.2.2.1 (by omega), fun h => by omega, hbase.2.2.2.2.2.1,
            fun _ => hbase.2.2.2.2.2.2.1 (by omega), hbase.2.2.2.2.2.2.2⟩
      · simp only [ps', heq, ↓reduceIte]; exact hbase
    barState := fun r => a2aBarState_unchanged inv (fun _ => Iff.rfl) (fun _ => Iff.rfl) rfl rfl
      (fun y hy _ h => by simp at hy; subst hy; cases h)
    k11State := fun dst src => a2aK11State_unchanged inv Iff.rfl Iff.rfl rfl
      (fun y hy => by simp at hy; subst hy; exact extendsRelease_empty_seg _ _)
      (fun y hy h => by simp at hy; subst hy; cases h)
    a2aMilestones := fun r pid => a2aMilestones_append inv
      (fun ch hne y hy h => by simp at hy; subst hy; exact empty_ne_nonempty hne (Occurrence.segment.inj h).2.2)
      (fun y hy h => by simp at hy; subst hy; cases h)
    zeroMilestones := fun r => a2aZeroMilestones_append inv
      (fun y hy h => by simp at hy; subst hy; exact empty_ne_nonempty (a2aHostSumWriteSet_nonempty G r) (Occurrence.segment.inj h).2.2)
    histClass := fun i x hix => by
      rcases getElem?_append_some_iff.mp hix with ⟨hlt, h1⟩ | ⟨_, rfl⟩
      · exact (inv.histClass i x h1).append hlt
      · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr ⟨_, rfl⟩)))))))))))))
    gemmVal := fun r seg t slot ch cl h1 => by
      apply inv.gemmVal r seg t slot ch cl
      dsimp only [ps'] at h1; split at h1
      · rename_i heq; obtain ⟨rfl, rfl, hown⟩ := heq; rw [hown]; rcases hv with ⟨h2, _⟩ | ⟨h2, _⟩ <;> omega
      · exact h1
    symmVal := inv.symmVal
    outVal := inv.outVal
    frame := inv.frame }⟩

private theorem a2aInv_idle_a2a {G : D4Geom} {persist : Bool} {vals s₀ c ps as}
    (inv : A2AInvAt G persist vals s₀ c ps as)
    {r₀ : Fin G.numRanks} {pid₀ : Fin G.numA2ACtas} {vNew : Nat}
    (hbd' : vNew ≤ a2aEndStage G)
    (hnz' : pid₀.val ≠ 0 → vNew ≤ a2aBarThresh G + 1 ∨ vNew = a2aDoneStage G ∨ vNew = a2aEndStage G)
    (hznd' : pid₀.val = 0 → vNew ≠ a2aDoneStage G)
    (hch_wf : ∀ ch : Fin G.nChunks, (2 * ch.val + 2 ≤ vNew) ↔ (2 * ch.val + 2 ≤ as r₀ pid₀))
    (hch_sc : ∀ ch : Fin G.nChunks, (2 * ch.val + 3 ≤ vNew) ↔ (2 * ch.val + 3 ≤ as r₀ pid₀))
    (hbar_th : (a2aBarThresh G ≤ vNew) ↔ (a2aBarThresh G ≤ as r₀ pid₀))
    (hbar_th2 : (a2aBarThresh G + 2 ≤ vNew) ↔ (a2aBarThresh G + 2 ≤ as r₀ pid₀))
    (hbar_w : pid₀.val = 0 → ((a2aBarThresh G + 4 ≤ vNew) ↔ (a2aBarThresh G + 4 ≤ as r₀ pid₀)))
    (hk11_set : pid₀.val = 0 → ∀ dst : Fin G.numRanks,
      (a2aBarThresh G + 4 + 2 * dst.val + 2 ≤ vNew) ↔ (a2aBarThresh G + 4 + 2 * dst.val + 2 ≤ as r₀ pid₀))
    (hk11_clr : pid₀.val = 0 → ∀ src : Fin G.numRanks,
      (a2aBarThresh G + 4 + 2 * G.numRanks + 2 * src.val + 2 ≤ vNew) ↔ (a2aBarThresh G + 4 + 2 * G.numRanks + 2 * src.val + 2 ≤ as r₀ pid₀))
    (hend : pid₀.val = 0 → ((a2aEndStage G ≤ vNew) ↔ (a2aEndStage G ≤ as r₀ pid₀)))
    {pc' : Agent → Option (Cursor (A2APC G))}
    (hpc_self : pc' (a2aAgent G r₀ pid₀) = a2aCursorAt G r₀ pid₀ vNew)
    (hpc_other : ∀ a, a ≠ a2aAgent G r₀ pid₀ → pc' a = c.pc a) :
    A2AInv G persist vals s₀
      { c with history := c.history ++ [Occurrence.segment (a2aAgent G r₀ pid₀) ∅ ∅], pc := pc' } := by
  let as' := fun r pid => if r = r₀ ∧ pid = pid₀ then vNew else as r pid
  let occ := Occurrence.segment (a2aAgent G r₀ pid₀) ∅ ∅
  refine ⟨ps, as', {
    noPending := inv.noPending
    otherNone := fun a hnone => by
      have hne : a ≠ a2aAgent G r₀ pid₀ := fun h => by subst h; rw [a2aWho?_a2a] at hnone; cases hnone
      dsimp only; rw [hpc_other a hne]; exact inv.otherNone a hnone
    psBound := inv.psBound
    asBound := fun r pid => by dsimp only [as']; split <;> [exact hbd'; exact inv.asBound r pid]
    nonZeroNoK11 := fun r pid hnz => by
      dsimp only [as']; split
      · rename_i heq; obtain ⟨rfl, rfl⟩ := heq; exact hnz' hnz
      · exact inv.nonZeroNoK11 r pid hnz
    zeroNoDone := fun r => by
      dsimp only [as']; split
      · rename_i heq; obtain ⟨rfl, hp⟩ := heq; exact hznd' (by rw [← hp])
      · exact inv.zeroNoDone r
    prodPC := fun r ch p => by
      dsimp only; rw [hpc_other _ (prodAgent_ne_a2aAgent r ch p r₀ pid₀)]; exact inv.prodPC r ch p
    a2aPC := fun r pid => by
      dsimp only; by_cases heq : r = r₀ ∧ pid = pid₀
      · obtain ⟨rfl, rfl⟩ := heq; simp [as', hpc_self]
      · have hne : a2aAgent G r pid ≠ a2aAgent G r₀ pid₀ := fun h => by
          obtain ⟨rfl, rfl⟩ := a2aAgent_inj h; exact heq ⟨rfl, rfl⟩
        simp [as', heq, hpc_other _ hne, inv.a2aPC r pid]
    prodState := fun r ch => a2aProdState_unchanged inv (fun _ => rfl) rfl rfl
      (fun y hy => by simp at hy; subst hy; exact extendsRelease_empty_seg _ _)
      (fun y hy _ h => by simp at hy; subst hy; cases h)
    prodMilestones := fun r ch p => a2aProdMilestones_append inv
      (fun hne y hy h => by simp at hy; subst hy; exact empty_ne_nonempty hne (Occurrence.segment.inj h).2.2)
      (fun y hy h => by simp at hy; subst hy; cases h)
      (fun y hy h => by simp at hy; subst hy; exact empty_ne_nonempty ⟨G.cntAddr r ch, by simp [prodResetSet]⟩ (Occurrence.segment.inj h).2.2)
    barState := fun r => a2aBarState_unchanged inv (as' := as')
      (fun pid => by
        dsimp only [as']; split
        · rename_i h; obtain ⟨rfl, rfl⟩ := h; exact hbar_th
        · exact Iff.rfl)
      (fun pid => by
        dsimp only [as']; split
        · rename_i h; obtain ⟨rfl, rfl⟩ := h; exact hbar_th2
        · exact Iff.rfl)
      rfl rfl (fun y hy _ h => by simp at hy; subst hy; cases h)
    k11State := fun dst src => a2aK11State_unchanged inv (as' := as')
      (by
        dsimp only [as']; split
        · rename_i h; obtain ⟨rfl, hp⟩ := h; rw [hp]; exact hk11_set (congrArg Fin.val hp.symm) dst
        · exact Iff.rfl)
      (by
        dsimp only [as']; split
        · rename_i h; obtain ⟨rfl, hp⟩ := h; rw [hp]; exact hk11_clr (congrArg Fin.val hp.symm) src
        · exact Iff.rfl)
      rfl (fun y hy => by simp at hy; subst hy; exact extendsRelease_empty_seg _ _)
      (fun y hy h => by simp at hy; subst hy; cases h)
    a2aMilestones := fun r pid => by
      have hbase := a2aMilestones_append inv (r := r) (pid := pid) (ext := [occ])
        (fun ch hne y hy h => by simp at hy; subst hy; exact empty_ne_nonempty hne (Occurrence.segment.inj h).2.2)
        (fun y hy h => by simp at hy; subst hy; dsimp only [occ] at h; cases h)
      by_cases heq : r = r₀ ∧ pid = pid₀
      · obtain ⟨rfl, rfl⟩ := heq; simp only [as', and_self, ↓reduceIte]
        exact ⟨fun ch => ⟨fun h => (hbase.1 ch).1 ((hch_wf ch).mp h), fun h => (hbase.1 ch).2.1 ((hch_sc ch).mp h),
            fun hne hlt => (hbase.1 ch).2.2.1 hne (Nat.lt_of_not_le fun hle => Nat.not_le.mpr hlt ((hch_sc ch).mpr hle)),
            (hbase.1 ch).2.2.2⟩,
          fun h => hbase.2.1 (hbar_th.mp h),
          fun hlt => hbase.2.2.1 (Nat.lt_of_not_le fun hle => Nat.not_le.mpr hlt (hbar_th.mpr hle)),
          hbase.2.2.2⟩
      · simp only [as', heq, ↓reduceIte]; exact hbase
    zeroMilestones := fun r => by
      have hbase := a2aZeroMilestones_append inv (r := r) (ext := [occ])
        (fun y hy h => by simp at hy; subst hy; exact empty_ne_nonempty (a2aHostSumWriteSet_nonempty G r) (Occurrence.segment.inj h).2.2)
      by_cases heq : r = r₀ ∧ (⟨0, G.hA2ACtas⟩ : Fin G.numA2ACtas) = pid₀
      · obtain ⟨rfl, hp⟩ := heq
        have hz0 : pid₀.val = 0 := congrArg Fin.val hp.symm
        have hif : as' r ⟨0, G.hA2ACtas⟩ = vNew := by simp [as', hp]
        rw [hif]
        exact ⟨fun h => hbase.1 (by rw [hp]; exact (hbar_w hz0).mp h),
          fun hlt => hbase.2.1 (Nat.lt_of_not_le fun hle => Nat.not_le.mpr hlt ((hend hz0).mpr (by rw [← hp]; exact hle))),
          hbase.2.2⟩
      · simp only [as', heq, ↓reduceIte]; exact hbase
    histClass := fun i x hix => by
      rcases getElem?_append_some_iff.mp hix with ⟨hlt, h1⟩ | ⟨_, rfl⟩
      · exact (inv.histClass i x h1).append hlt
      · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr ⟨_, rfl⟩)))))))))))))
    gemmVal := inv.gemmVal
    symmVal := fun r pid ch peer t cl hown hge => by
      apply inv.symmVal r pid ch peer t cl hown
      dsimp only [as'] at hge; split at hge
      · rename_i heq; obtain ⟨rfl, rfl⟩ := heq; exact (hch_sc ch).mp hge
      · exact hge
    outVal := fun r t ch cl hge => by
      apply inv.outVal r t ch cl
      dsimp only [as'] at hge; split at hge
      · rename_i heq; obtain ⟨rfl, hp⟩ := heq; rw [hp]; exact (hend (congrArg Fin.val hp.symm)).mp hge
      · exact hge
    frame := inv.frame }⟩

/-! ## Inductive Step (`a2aInv_step`) & Run (`a2aInv_run`) -/

private theorem a2aInv_step_prod_segment {G : D4Geom} {persist : Bool} {reach : ShmemReach} {w : CellWrites}
    {vals s₀ c ps as} (inv : A2AInvAt G persist vals s₀ c ps as)
    {r₀ : Fin G.numRanks} {ch₀ : Fin G.nChunks} {p₀ : Fin G.numProdPerChunk}
    {pc : A2APC G} {seg : Segment} {mem' : DistState}
    (atPC : c.pc (prodAgent G r₀ ch₀ p₀) = some (.ready pc))
    (hseg_eq : seg = ((a2aLaunch G persist reach w vals).program (prodAgent G r₀ ch₀ p₀)).segment pc)
    (hrun : seg.run c.mem = some mem') :
    A2AInv G persist vals s₀
      { c with mem := mem', history := c.history ++ [.segment (prodAgent G r₀ ch₀ p₀) (seg.reads c.mem) (seg.writes c.mem)],
               pc := Function.update c.pc (prodAgent G r₀ ch₀ p₀) (((a2aLaunch G persist reach w vals).program (prodAgent G r₀ ch₀ p₀)).next pc c.mem).cursor } := by
  have hpc := inv.prodPC r₀ ch₀ p₀; rw [atPC] at hpc
  have hps_cases : (ps r₀ ch₀ p₀ = 0 ∧ pc = .prodStore) ∨
      (ps r₀ ch₀ p₀ = 2 ∧ pc = .prodSetFlag) ∨
      (ps r₀ ch₀ p₀ = 4 ∧ pc = .prodResetCnt) ∨
      (ps r₀ ch₀ p₀ = 5 ∧ pc = .prodDone) := by
    rcases hval : ps r₀ ch₀ p₀ with _ | _ | _ | _ | _ | _ | _ <;>
      (rw [hval] at hpc; simp [a2aProdCursorAt] at hpc)
    · exact Or.inl ⟨rfl, hpc⟩
    · exact Or.inr (Or.inl ⟨rfl, hpc⟩)
    · exact Or.inr (Or.inr (Or.inl ⟨rfl, hpc⟩))
    · exact Or.inr (Or.inr (Or.inr ⟨rfl, hpc⟩))
  rcases hps_cases with ⟨hps0, rfl⟩ | ⟨hps2, rfl⟩ | ⟨hps4, rfl⟩ | ⟨hps5, rfl⟩
  · -- Producer Store (0 → 1)
    have hseg' : seg = prodStoreSeg G vals r₀ ch₀ p₀ := by rw [hseg_eq, a2aLaunch_prog_prod]; rfl
    subst hseg'
    let cell' : Addr → MemCell := fun a =>
      Option.elim (decodeGemm G r₀ ch₀ p₀ a) (c.mem.cell a)
        (fun u => .of .fp16 (some (vals r₀ u.1 u.2.1 u.2.2.1 ch₀ u.2.2.2)))
    have hmem' : mem' = { c.mem with cell := cell' } := by
      simp only [prodStoreSeg, mkGlobalSeg, Option.some.injEq] at hrun
      rw [← hrun]; congr 1; funext a; dsimp only [cell']
      cases decodeGemm G r₀ ch₀ p₀ a <;> simp
    have hcell_other : ∀ a, a.region ≠ ("gemm_out" : RegionName) → mem'.cell a = c.mem.cell a := by
      intro a hreg; rw [hmem']; dsimp only [cell']
      have hnone : decodeGemm G r₀ ch₀ p₀ a = none := by unfold decodeGemm; simp [hreg]
      simp [hnone]
    let ps' := fun r ch p => if r = r₀ ∧ ch = ch₀ ∧ p = p₀ then 1 else ps r ch p
    let occ := Occurrence.segment (prodAgent G r₀ ch₀ p₀) ∅ (prodWriteSet G r₀ ch₀ p₀)
    have hocc_eq : Occurrence.segment (prodAgent G r₀ ch₀ p₀)
        ((prodStoreSeg G vals r₀ ch₀ p₀).reads c.mem)
        ((prodStoreSeg G vals r₀ ch₀ p₀).writes c.mem) = occ := rfl
    refine ⟨ps', as, {
      noPending := inv.noPending
      otherNone := fun a' hnone => by
        have hne : a' ≠ prodAgent G r₀ ch₀ p₀ := fun h => by subst h; rw [a2aWho?_prod] at hnone; cases hnone
        simp [Function.update_of_ne hne, inv.otherNone a' hnone]
      psBound := fun r ch p => by dsimp only [ps']; split <;> [omega; exact inv.psBound r ch p]
      asBound := inv.asBound
      nonZeroNoK11 := inv.nonZeroNoK11
      zeroNoDone := inv.zeroNoDone
      prodPC := fun r ch p => by
        by_cases heq : r = r₀ ∧ ch = ch₀ ∧ p = p₀
        · obtain ⟨rfl, rfl, rfl⟩ := heq
          simp [ps', Function.update_self, a2aLaunch_prog_prod, a2aProdProg, Next.cursor, a2aProdCursorAt]
        · have hne : prodAgent G r ch p ≠ prodAgent G r₀ ch₀ p₀ := fun h => by
            obtain ⟨rfl, rfl, rfl⟩ := prodAgent_inj h; exact heq ⟨rfl, rfl, rfl⟩
          simp [ps', heq, Function.update_of_ne hne, inv.prodPC r ch p]
      a2aPC := fun r pid => by
        simp [Function.update_of_ne (prodAgent_ne_a2aAgent r₀ ch₀ p₀ r pid).symm, inv.a2aPC r pid]
      prodState := fun r ch => by
        rw [hocc_eq]
        by_cases hrc : r = r₀ ∧ ch = ch₀
        · obtain ⟨rfl, rfl⟩ := hrc
          have hfilt : (Finset.univ.filter fun p : Fin G.numProdPerChunk => 2 ≤ ps' r ch p) =
              Finset.univ.filter fun p : Fin G.numProdPerChunk => 2 ≤ ps r ch p := by
            congr 1; funext p; dsimp only [ps']; by_cases hp : p = p₀
            · subst hp; simp [hps0]
            · simp [hp]
          dsimp only; rw [hfilt, hcell_other _ (by simp [cntAddr]), hcell_other _ (by simp [flagAddr])]
          rcases inv.prodState r ch with ⟨hdone, hvals, hmc, hmf, hrel, hnf⟩ | ⟨hdone, _⟩
          · refine Or.inl ⟨hdone, fun p => ?_, hmc, hmf, fun k y hky => ?_, fun p => forall_ne_append (hnf p) (by intro h; dsimp only [occ] at h; cases h)⟩
            · dsimp only [ps']; by_cases hp : p = p₀
              · subst hp; simp
              · simp [hp]; exact hvals p
            · rcases getElem?_append_some_iff.mp hky with ⟨_, h1⟩ | ⟨_, rfl⟩
              · exact hrel k y h1
              · exact extendsRelease_seg_of_not_mem _ _ _ _ (by intro hm; change (decodeGemm G r ch p₀ (G.cntAddr r ch)).isSome = true at hm; simp [decodeGemm, cntAddr] at hm)
          · have := forall_of_card_filter_eq (fun p : Fin G.numProdPerChunk => 2 ≤ ps r ch p) (by simpa using hdone) p₀; omega
        · exact a2aProdState_unchanged inv (ps' := ps') (ext := [occ])
            (fun p => by dsimp only [ps']; have hnot : ¬ (r = r₀ ∧ ch = ch₀ ∧ p = p₀) := fun ⟨h1, h2, _⟩ => hrc ⟨h1, h2⟩; simp [hnot])
            (hcell_other _ (by simp [cntAddr])) (hcell_other _ (by simp [flagAddr]))
            (fun y hy => by simp at hy; subst hy; exact extendsRelease_seg_of_not_mem _ _ _ _ (by intro hm; change (decodeGemm G r₀ ch₀ p₀ (G.cntAddr r ch)).isSome = true at hm; simp [decodeGemm, cntAddr] at hm))
            (fun y hy _ h => by simp at hy; subst hy; dsimp only [occ] at h; cases h)
      prodMilestones := fun r ch p => by
        rw [hocc_eq]
        have hm := inv.prodMilestones r ch p
        by_cases heq : r = r₀ ∧ ch = ch₀ ∧ p = p₀
        · obtain ⟨rfl, rfl, rfl⟩ := heq; simp only [ps', and_self, ↓reduceIte]
          exact ⟨fun _ => ⟨c.history.length, getElem?_append_new _ _⟩, fun _ h => by omega,
            fun hne => uniq_append_fresh (hm.2.1 hne hps0),
            fun h => by omega, fun _ => forall_ne_append (hm.2.2.2.2.1 (by omega)) (by intro h; dsimp only [occ] at h; cases h),
            uniq_append_ne hm.2.2.2.2.2.1 (by intro h; dsimp only [occ] at h; cases h),
            fun _ => forall_ne_append (hm.2.2.2.2.2.2.1 (by omega)) (fun h => by
              have hws := (Occurrence.segment.inj h).2.2
              have : G.cntAddr r ch ∈ prodWriteSet G r ch p := by rw [← hws]; simp [prodResetSet]
              change (decodeGemm G r ch p (G.cntAddr r ch)).isSome = true at this; simp [decodeGemm, cntAddr] at this),
            uniq_append_ne hm.2.2.2.2.2.2.2 (fun h => by
              have hws := (Occurrence.segment.inj h).2.2
              have : G.cntAddr r ch ∈ prodWriteSet G r ch p := by rw [← hws]; simp [prodResetSet]
              change (decodeGemm G r ch p (G.cntAddr r ch)).isSome = true at this; simp [decodeGemm, cntAddr] at this)⟩
        · have hne_ag : prodAgent G r ch p ≠ prodAgent G r₀ ch₀ p₀ := fun h => by
            obtain ⟨rfl, rfl, rfl⟩ := prodAgent_inj h; exact heq ⟨rfl, rfl, rfl⟩
          simp only [ps', heq, ↓reduceIte]
          exact a2aProdMilestones_append inv (ext := [occ])
            (fun _ y hy h => by simp at hy; subst hy; exact hne_ag (Occurrence.segment.inj h).1.symm)
            (fun y hy h => by simp at hy; subst hy; dsimp only [occ] at h; cases h)
            (fun y hy h => by simp at hy; subst hy; exact hne_ag (Occurrence.segment.inj h).1.symm)
      barState := fun r => by
        rw [hocc_eq]
        exact a2aBarState_unchanged inv (fun _ => Iff.rfl) (fun _ => Iff.rfl)
          (hcell_other _ (by simp [a2aBarCntAddr])) (hcell_other _ (by simp [a2aBarFlagAddr]))
          (fun y hy _ h => by simp at hy; subst hy; dsimp only [occ] at h; cases h)
      k11State := fun dst src => by
        rw [hocc_eq]
        exact a2aK11State_unchanged inv Iff.rfl Iff.rfl (hcell_other _ (by simp [k11Addr]))
          (fun y hy => by simp at hy; subst hy; exact extendsRelease_seg_of_not_mem _ _ _ _ (by intro hm; change (decodeGemm G r₀ ch₀ p₀ (G.k11Addr dst src)).isSome = true at hm; simp [decodeGemm, k11Addr] at hm))
          (fun y hy h => by simp at hy; subst hy; dsimp only [occ] at h; cases h)
      a2aMilestones := fun r pid => by
        rw [hocc_eq]
        exact a2aMilestones_append inv (ext := [occ])
          (fun _ _ y hy h => by simp at hy; subst hy; exact prodAgent_ne_a2aAgent r₀ ch₀ p₀ r pid (Occurrence.segment.inj h).1)
          (fun y hy h => by simp at hy; subst hy; dsimp only [occ] at h; cases h)
      zeroMilestones := fun r => by
        rw [hocc_eq]
        exact a2aZeroMilestones_append inv (ext := [occ])
          (fun y hy h => by simp at hy; subst hy; exact prodAgent_ne_a2aAgent r₀ ch₀ p₀ r ⟨0, G.hA2ACtas⟩ (Occurrence.segment.inj h).1)
      histClass := fun i x hix => by
        rw [hocc_eq] at hix ⊢
        rcases getElem?_append_some_iff.mp hix with ⟨hlt, h1⟩ | ⟨_, rfl⟩
        · exact (inv.histClass i x h1).append hlt
        · exact Or.inl ⟨r₀, ch₀, p₀, rfl⟩
      gemmVal := fun r seg t slot ch cl h1 => by
        rw [hmem']; dsimp only [cell']
        by_cases heq : r = r₀ ∧ ch = ch₀ ∧ G.prodOwnerCta seg t slot cl = p₀
        · obtain ⟨rfl, rfl, hown⟩ := heq
          have hd : decodeGemm G r ch p₀ (G.gemmAddr r seg t slot ch cl) = some (seg, t, slot, cl) :=
            decodeGemm_eq_some_iff.mpr ⟨rfl, hown⟩
          simp [hd]
        · have hnone : decodeGemm G r₀ ch₀ p₀ (G.gemmAddr r seg t slot ch cl) = none := by
            cases hd : decodeGemm G r₀ ch₀ p₀ (G.gemmAddr r seg t slot ch cl) with
            | none => rfl
            | some u =>
              obtain ⟨haddr, hown⟩ := decodeGemm_eq_some_iff.mp hd
              obtain ⟨rfl, rfl, rfl, rfl, rfl, rfl⟩ := G.gemmAddr_inj haddr
              exact (heq ⟨rfl, rfl, hown⟩).elim
          simp only [hnone, Option.elim_none]
          apply inv.gemmVal r seg t slot ch cl
          dsimp only [ps'] at h1; simp [heq] at h1; exact h1
      symmVal := fun r pid ch peer t cl hown hge => by
        rw [hcell_other _ (by simp [symmBufAddr])]; exact inv.symmVal r pid ch peer t cl hown hge
      outVal := fun r t ch cl hge => by
        rw [hcell_other _ (by simp [outAddr])]; exact inv.outVal r t ch cl hge
      frame := fun p hna => by
        rw [hmem']; dsimp only [cell']
        have hnone : decodeGemm G r₀ ch₀ p₀ p = none := by
          cases hd : decodeGemm G r₀ ch₀ p₀ p with
          | none => rfl
          | some u => exact (hna (Or.inl (Or.inl ⟨r₀, u.1, u.2.1, u.2.2.1, ch₀, u.2.2.2, (decodeGemm_eq_some_iff.mp hd).1⟩))).elim
        simp only [hnone, Option.elim_none]; exact inv.frame p hna }⟩
  · -- Producer SetFlag idle (2 → 3)
    have hseg' : seg = idleSeg (prodCta G r₀ ch₀ p₀) := by rw [hseg_eq, a2aLaunch_prog_prod]; rfl
    subst hseg'
    have hmem' : mem' = c.mem := by simp [idleSeg, mkGlobalSeg] at hrun; exact hrun.symm
    subst hmem'
    rw [idleSeg_reads, idleSeg_writes]
    apply a2aInv_idle_prod (r₀ := r₀) (ch₀ := ch₀) (p₀ := p₀) inv (Or.inl ⟨hps2, rfl⟩)
    · simp [Function.update_self, a2aLaunch_prog_prod, a2aProdProg, Next.cursor, a2aProdCursorAt]
    · intro a hne; simp [Function.update_of_ne hne]
  · -- Producer ResetCnt (4 → 7)
    have hseg' : seg = prodResetSeg G r₀ ch₀ p₀ := by rw [hseg_eq, a2aLaunch_prog_prod]; rfl
    subst hseg'
    have hmem' : mem' = { c.mem with cell := fun a =>
        if (a == G.cntAddr r₀ ch₀) = true then .of .nat 0 else c.mem.cell a } := by
      simp only [prodResetSeg, mkGlobalSeg, Option.some.injEq] at hrun; exact hrun.symm
    have hcell_ne : ∀ a, a ≠ G.cntAddr r₀ ch₀ → mem'.cell a = c.mem.cell a := fun a hne => by rw [hmem']; simp [hne]
    have hcell_self : mem'.cell (G.cntAddr r₀ ch₀) = .of .nat 0 := by rw [hmem']; simp
    rcases inv.prodState r₀ ch₀ with ⟨_, hvals, _⟩ | ⟨hdone0, pLast0, hpl0, hoth0, _, hmf0, ⟨iLast0, hiL0, hrelL0, hallL0⟩, _, hflYes0, _⟩
    · have := hvals p₀; omega
    have hp0_eq : p₀ = pLast0 := by by_contra hne; have := hoth0 p₀ hne; omega
    subst hp0_eq
    let ps' := fun r ch p => if r = r₀ ∧ ch = ch₀ ∧ p = p₀ then 7 else ps r ch p
    let occ := Occurrence.segment (prodAgent G r₀ ch₀ p₀) ∅ (prodResetSet G r₀ ch₀)
    have hocc_eq : Occurrence.segment (prodAgent G r₀ ch₀ p₀)
        ((prodResetSeg G r₀ ch₀ p₀).reads c.mem)
        ((prodResetSeg G r₀ ch₀ p₀).writes c.mem) = occ := rfl
    refine ⟨ps', as, {
      noPending := inv.noPending
      otherNone := fun a' hnone => by
        have hne : a' ≠ prodAgent G r₀ ch₀ p₀ := fun h => by subst h; rw [a2aWho?_prod] at hnone; cases hnone
        simp [Function.update_of_ne hne, inv.otherNone a' hnone]
      psBound := fun r ch p => by dsimp only [ps']; split <;> [omega; exact inv.psBound r ch p]
      asBound := inv.asBound
      nonZeroNoK11 := inv.nonZeroNoK11
      zeroNoDone := inv.zeroNoDone
      prodPC := fun r ch p => by
        by_cases heq : r = r₀ ∧ ch = ch₀ ∧ p = p₀
        · obtain ⟨rfl, rfl, rfl⟩ := heq
          simp [ps', Function.update_self, a2aLaunch_prog_prod, a2aProdProg, Next.cursor, a2aProdCursorAt]
        · have hne : prodAgent G r ch p ≠ prodAgent G r₀ ch₀ p₀ := fun h => by
            obtain ⟨rfl, rfl, rfl⟩ := prodAgent_inj h; exact heq ⟨rfl, rfl, rfl⟩
          simp [ps', heq, Function.update_of_ne hne, inv.prodPC r ch p]
      a2aPC := fun r pid => by
        simp [Function.update_of_ne (prodAgent_ne_a2aAgent r₀ ch₀ p₀ r pid).symm, inv.a2aPC r pid]
      prodState := fun r ch => by
        rw [hocc_eq]
        by_cases hrc : r = r₀ ∧ ch = ch₀
        · obtain ⟨rfl, rfl⟩ := hrc
          have hfilt : (Finset.univ.filter fun p : Fin G.numProdPerChunk => 2 ≤ ps' r ch p) =
              Finset.univ.filter fun p : Fin G.numProdPerChunk => 2 ≤ ps r ch p := by
            congr 1; funext p; dsimp only [ps']; by_cases hp : p = p₀
            · subst hp; simp [hps4]
            · simp [hp]
          dsimp only; rw [hfilt, hcell_self, hcell_ne _ (fun h => by have := congrArg Addr.region h; simp [flagAddr, cntAddr] at this)]
          have hiL_lt := (List.getElem?_eq_some_iff.mp hiL0).1
          obtain ⟨iFlag, hiF, huniq⟩ := hflYes0 (Or.inl hps4)
          have hiF_lt := (List.getElem?_eq_some_iff.mp hiF).1
          refine Or.inr ⟨hdone0, p₀, by simp [ps'], fun p hne => by simp [ps', hne]; exact hoth0 p hne,
            by simp [ps'], by simp [ps', hps4] at hmf0 ⊢; exact hmf0,
            ⟨iLast0, by rw [getElem?_append_old hiL_lt]; exact hiL0, fun k y hkle hky => by
                rw [getElem?_append_old (Nat.lt_of_le_of_lt hkle hiL_lt)] at hky; exact hrelL0 k y hkle hky,
             fun p' => let ⟨j, hjle, hj⟩ := hallL0 p'; ⟨j, hjle, by rw [getElem?_append_old (Nat.lt_of_le_of_lt hjle hiL_lt)]; exact hj⟩⟩,
            fun hne7 => by simp [ps'] at hne7,
            fun _ => ⟨iFlag, by rw [getElem?_append_old hiF_lt]; exact hiF, fun p' k hk => by
              rcases getElem?_append_some_iff.mp hk with ⟨_, h1⟩ | ⟨_, h2⟩; exact huniq p' k h1; dsimp only [occ] at h2; cases h2⟩,
            fun hn47 => by simp [ps'] at hn47⟩
        · have hne_cnt : G.cntAddr r ch ≠ G.cntAddr r₀ ch₀ := fun h => by obtain ⟨rfl, rfl⟩ := G.cntAddr_inj h; exact hrc ⟨rfl, rfl⟩
          exact a2aProdState_unchanged inv (ps' := ps') (ext := [occ])
            (fun p => by dsimp only [ps']; have hnot : ¬ (r = r₀ ∧ ch = ch₀ ∧ p = p₀) := fun ⟨h1, h2, _⟩ => hrc ⟨h1, h2⟩; simp [hnot])
            (hcell_ne _ hne_cnt) (hcell_ne _ (fun h => by have := congrArg Addr.region h; simp [flagAddr, cntAddr] at this))
            (fun y hy => by simp at hy; subst hy; exact extendsRelease_seg_of_not_mem _ _ _ _ (by simp [prodResetSet, hne_cnt]))
            (fun y hy _ h => by simp at hy; subst hy; dsimp only [occ] at h; cases h)
      prodMilestones := fun r ch p => by
        rw [hocc_eq]
        have hm := inv.prodMilestones r ch p
        by_cases heq : r = r₀ ∧ ch = ch₀ ∧ p = p₀
        · obtain ⟨rfl, rfl, rfl⟩ := heq; simp only [ps', and_self, ↓reduceIte]
          have hne_st : occ ≠ Occurrence.segment (prodAgent G r ch p) ∅ (prodWriteSet G r ch p) := fun h => by
            have hws := (Occurrence.segment.inj h).2.2
            have : G.cntAddr r ch ∈ prodWriteSet G r ch p := by rw [← hws]; simp [prodResetSet]
            change (decodeGemm G r ch p (G.cntAddr r ch)).isSome = true at this; simp [decodeGemm, cntAddr] at this
          exact ⟨fun _ => exists_append_old (hm.1 (by omega)), fun _ h => by omega,
            fun hne => uniq_append_ne (hm.2.2.1 hne) (Ne.symm hne_st),
            fun _ => exists_append_old (hm.2.2.2.1 (by omega)), fun h => by omega,
            uniq_append_ne hm.2.2.2.2.2.1 (by intro h; dsimp only [occ] at h; cases h),
            fun h => (h rfl).elim, uniq_append_fresh (hm.2.2.2.2.2.2.1 (by omega))⟩
        · have hne_ag : prodAgent G r ch p ≠ prodAgent G r₀ ch₀ p₀ := fun h => by
            obtain ⟨rfl, rfl, rfl⟩ := prodAgent_inj h; exact heq ⟨rfl, rfl, rfl⟩
          simp only [ps', heq, ↓reduceIte]
          exact a2aProdMilestones_append inv (ext := [occ])
            (fun _ y hy h => by simp at hy; subst hy; exact hne_ag (Occurrence.segment.inj h).1.symm)
            (fun y hy h => by simp at hy; subst hy; dsimp only [occ] at h; cases h)
            (fun y hy h => by simp at hy; subst hy; exact hne_ag (Occurrence.segment.inj h).1.symm)
      barState := fun r => by
        rw [hocc_eq]
        exact a2aBarState_unchanged inv (fun _ => Iff.rfl) (fun _ => Iff.rfl)
          (hcell_ne _ (fun h => by have := congrArg Addr.region h; simp [a2aBarCntAddr, cntAddr] at this))
          (hcell_ne _ (fun h => by have := congrArg Addr.region h; simp [a2aBarFlagAddr, cntAddr] at this))
          (fun y hy _ h => by simp at hy; subst hy; dsimp only [occ] at h; cases h)
      k11State := fun dst src => by
        rw [hocc_eq]
        exact a2aK11State_unchanged inv Iff.rfl Iff.rfl
          (hcell_ne _ (fun h => by have := congrArg Addr.region h; simp [k11Addr, cntAddr] at this))
          (fun y hy => by simp at hy; subst hy; exact extendsRelease_seg_of_not_mem _ _ _ _ (by simp [prodResetSet]; intro h; have := congrArg Addr.region h; simp [k11Addr, cntAddr] at this))
          (fun y hy h => by simp at hy; subst hy; dsimp only [occ] at h; cases h)
      a2aMilestones := fun r pid => by
        rw [hocc_eq]
        exact a2aMilestones_append inv (ext := [occ])
          (fun _ _ y hy h => by simp at hy; subst hy; exact prodAgent_ne_a2aAgent r₀ ch₀ p₀ r pid (Occurrence.segment.inj h).1)
          (fun y hy h => by simp at hy; subst hy; dsimp only [occ] at h; cases h)
      zeroMilestones := fun r => by
        rw [hocc_eq]
        exact a2aZeroMilestones_append inv (ext := [occ])
          (fun y hy h => by simp at hy; subst hy; exact prodAgent_ne_a2aAgent r₀ ch₀ p₀ r ⟨0, G.hA2ACtas⟩ (Occurrence.segment.inj h).1)
      histClass := fun i x hix => by
        rw [hocc_eq] at hix ⊢
        rcases getElem?_append_some_iff.mp hix with ⟨hlt, h1⟩ | ⟨rfl, rfl⟩
        · exact (inv.histClass i x h1).append hlt
        · have hiL_lt := (List.getElem?_eq_some_iff.mp hiL0).1
          refine Or.inr (Or.inr (Or.inr (Or.inl ⟨r₀, ch₀, p₀, rfl, iLast0, hiL_lt,
            by rw [getElem?_append_old hiL_lt]; exact hiL0, ?_, fun p' => ?_⟩)))
          · intro k y hkle hky; rw [getElem?_append_old (Nat.lt_of_le_of_lt hkle hiL_lt)] at hky; exact hrelL0 k y hkle hky
          · obtain ⟨j, hjle, hj⟩ := hallL0 p'; exact ⟨j, hjle, by rw [getElem?_append_old (Nat.lt_of_le_of_lt hjle hiL_lt)]; exact hj⟩
      gemmVal := fun r seg t slot ch cl h1 => by
        rw [hcell_ne _ (fun h => by have := congrArg Addr.region h; simp [gemmAddr, cntAddr] at this)]
        apply inv.gemmVal r seg t slot ch cl
        dsimp only [ps'] at h1; split at h1
        · rename_i heq; obtain ⟨rfl, rfl, hown⟩ := heq; rw [hown]; omega
        · exact h1
      symmVal := fun r pid ch peer t cl hown hge => by
        rw [hcell_ne _ (fun h => by have := congrArg Addr.region h; simp [symmBufAddr, cntAddr] at this)]
        exact inv.symmVal r pid ch peer t cl hown hge
      outVal := fun r t ch cl hge => by
        rw [hcell_ne _ (fun h => by have := congrArg Addr.region h; simp [outAddr, cntAddr] at this)]
        exact inv.outVal r t ch cl hge
      frame := fun p hna => by
        rw [hcell_ne _ (fun h => hna (Or.inl (Or.inr (Or.inl ⟨r₀, ch₀, h⟩))))]; exact inv.frame p hna }⟩
  · -- Producer Done idle (5 → 6)
    have hseg' : seg = idleSeg (prodCta G r₀ ch₀ p₀) := by rw [hseg_eq, a2aLaunch_prog_prod]; rfl
    subst hseg'
    have hmem' : mem' = c.mem := by simp [idleSeg, mkGlobalSeg] at hrun; exact hrun.symm
    subst hmem'
    rw [idleSeg_reads, idleSeg_writes]
    apply a2aInv_idle_prod (r₀ := r₀) (ch₀ := ch₀) (p₀ := p₀) inv (Or.inr ⟨hps5, rfl⟩)
    · simp [Function.update_self, a2aLaunch_prog_prod, a2aProdProg, Next.cursor, a2aProdCursorAt]
    · intro a hne; simp [Function.update_of_ne hne]

private theorem a2aInv_step_a2a_segment {G : D4Geom} {persist : Bool} {reach : ShmemReach} {w : CellWrites}
    {vals s₀ c ps as} (inv : A2AInvAt G persist vals s₀ c ps as)
    {r₀ : Fin G.numRanks} {pid₀ : Fin G.numA2ACtas}
    {pc : A2APC G} {seg : Segment} {mem' : DistState}
    (atPC : c.pc (a2aAgent G r₀ pid₀) = some (.ready pc))
    (hseg_eq : seg = ((a2aLaunch G persist reach w vals).program (a2aAgent G r₀ pid₀)).segment pc)
    (hrun : seg.run c.mem = some mem') :
    A2AInv G persist vals s₀
      { c with mem := mem', history := c.history ++ [.segment (a2aAgent G r₀ pid₀) (seg.reads c.mem) (seg.writes c.mem)],
               pc := Function.update c.pc (a2aAgent G r₀ pid₀) (((a2aLaunch G persist reach w vals).program (a2aAgent G r₀ pid₀)).next pc c.mem).cursor } := by
  have hpc := inv.a2aPC r₀ pid₀; rw [atPC] at hpc
  rcases a2aCursorAt_ready_cases hpc.symm with
    ⟨has0, rfl⟩ | ⟨ch₀, has0, rfl⟩ | ⟨has0, rfl⟩ | ⟨has0, rfl⟩ |
    ⟨q₀, has0, rfl⟩ | ⟨q₀, has0, rfl⟩ | ⟨has0, rfl⟩ | ⟨has0, rfl⟩
  · -- a2aInit (0 → 1, idle)
    have hseg' : seg = idleSeg (a2aCta G r₀ pid₀) := by rw [hseg_eq, a2aLaunch_prog_a2a]; rfl
    subst hseg'
    have hmem' : mem' = c.mem := by simp [idleSeg, mkGlobalSeg] at hrun; exact hrun.symm
    subst hmem'
    rw [idleSeg_reads, idleSeg_writes]
    apply a2aInv_idle_a2a (r₀ := r₀) (pid₀ := pid₀) (vNew := 1) inv
      (by unfold a2aEndStage a2aHostSumStage a2aBarThresh; omega)
      (fun _ => Or.inl (by unfold a2aBarThresh; omega))
      (fun _ => by unfold a2aDoneStage a2aHostSumStage a2aBarThresh; omega)
      (fun ch => by omega) (fun ch => by omega)
      (by unfold a2aBarThresh; omega) (by unfold a2aBarThresh; omega)
      (fun _ => by unfold a2aBarThresh; omega)
      (fun _ dst => by unfold a2aBarThresh; omega)
      (fun _ src => by unfold a2aBarThresh; omega)
      (fun _ => by unfold a2aEndStage a2aHostSumStage a2aBarThresh; omega)
    · simp [Function.update_self, a2aLaunch_prog_a2a, a2aConsumerProg, Next.cursor, a2aCursorAt]
    · intro a hne; simp [Function.update_of_ne hne]
  · -- a2aScatter ch₀ (2*ch₀ + 2 → 2*ch₀ + 3, writes symmBufAddr peer r₀ t ch₀ cl)
    have hseg' : seg = a2aScatterSeg G r₀ pid₀ ch₀ := by rw [hseg_eq, a2aLaunch_prog_a2a]; rfl
    subst hseg'
    let cell' : Addr → MemCell := fun a =>
      Option.elim (decodeA2ASymm G r₀ ch₀ pid₀ a) (c.mem.cell a)
        (fun u => .of .fp16 (some (∑ slot : Fin G.topk, fp16Real (c.mem.cell (G.gemmAddr r₀ u.1 u.2.1 slot ch₀ u.2.2)))))
    have hmem' : mem' = { c.mem with cell := cell' } := by
      simp only [a2aScatterSeg, mkGlobalSeg, Option.some.injEq] at hrun
      rw [← hrun]; congr 1; funext a; dsimp only [cell']
      cases decodeA2ASymm G r₀ ch₀ pid₀ a <;> simp
    have hcell_other : ∀ a, a.region ≠ ("symm_reduced_topk" : RegionName) → mem'.cell a = c.mem.cell a := by
      intro a hreg; rw [hmem']; dsimp only [cell']
      have hnone : decodeA2ASymm G r₀ ch₀ pid₀ a = none := by
        unfold decodeA2ASymm; cases a.space <;> simp [hreg]
      simp [hnone]
    have hprod_all := a2a_all_prod_of_waitFlag inv (r := r₀) (pid := pid₀) (ch := ch₀) (by omega)
    have hsum_eq : ∀ peer t cl,
        (∑ slot : Fin G.topk, fp16Real (c.mem.cell (G.gemmAddr r₀ peer t slot ch₀ cl))) =
          ∑ slot : Fin G.topk, vals r₀ peer t slot ch₀ cl := fun peer t cl =>
      Finset.sum_congr rfl fun slot _ => by
        have h1 : 1 ≤ ps r₀ ch₀ (G.prodOwnerCta peer t slot cl) := by have := hprod_all (G.prodOwnerCta peer t slot cl); omega
        rw [inv.gemmVal r₀ peer t slot ch₀ cl h1, fp16Real_of]
    let as' := fun r pid => if r = r₀ ∧ pid = pid₀ then 2 * ch₀.val + 3 else as r pid
    let occ := Occurrence.segment (a2aAgent G r₀ pid₀) (a2aScatterReadSet G r₀ pid₀ ch₀) (a2aScatterWriteSet G r₀ pid₀ ch₀)
    have hocc_eq : Occurrence.segment (a2aAgent G r₀ pid₀)
        ((a2aScatterSeg G r₀ pid₀ ch₀).reads c.mem)
        ((a2aScatterSeg G r₀ pid₀ ch₀).writes c.mem) = occ := rfl
    have hlt_bar : 2 * ch₀.val + 3 < a2aBarThresh G := by unfold a2aBarThresh; have := ch₀.isLt; omega
    refine ⟨ps, as', {
      noPending := inv.noPending
      otherNone := fun a' hnone => by
        have hne : a' ≠ a2aAgent G r₀ pid₀ := fun h => by subst h; rw [a2aWho?_a2a] at hnone; cases hnone
        simp [Function.update_of_ne hne, inv.otherNone a' hnone]
      psBound := inv.psBound
      asBound := fun r pid => by dsimp only [as']; split <;> [unfold a2aEndStage a2aHostSumStage; exact inv.asBound r pid]; omega
      nonZeroNoK11 := fun r pid hnz => by dsimp only [as']; split <;> [exact Or.inl (by omega); exact inv.nonZeroNoK11 r pid hnz]
      zeroNoDone := fun r => by dsimp only [as']; split <;> [unfold a2aDoneStage a2aHostSumStage; exact inv.zeroNoDone r]; omega
      prodPC := fun r ch p => by
        simp [Function.update_of_ne (prodAgent_ne_a2aAgent r ch p r₀ pid₀), inv.prodPC r ch p]
      a2aPC := fun r pid => by
        by_cases heq : r = r₀ ∧ pid = pid₀
        · obtain ⟨rfl, rfl⟩ := heq
          simp only [as', and_self, ↓reduceIte, Function.update_self, a2aLaunch_prog_a2a, a2aConsumerProg]
          rw [a2aCursorAt_afterScatter]
          split <;> rfl
        · have hne : a2aAgent G r pid ≠ a2aAgent G r₀ pid₀ := fun h => by
            obtain ⟨rfl, rfl⟩ := a2aAgent_inj h; exact heq ⟨rfl, rfl⟩
          simp [as', heq, Function.update_of_ne hne, inv.a2aPC r pid]
      prodState := fun r ch => by
        rw [hocc_eq]
        exact a2aProdState_unchanged inv (ext := [occ]) (fun _ => rfl)
          (hcell_other _ (by simp [cntAddr])) (hcell_other _ (by simp [flagAddr]))
          (fun y hy => by simp at hy; subst hy; exact extendsRelease_seg_of_not_mem _ _ _ _ (by intro hm; change (decodeA2ASymm G r₀ ch₀ pid₀ (G.cntAddr r ch)).isSome = true at hm; simp [decodeA2ASymm, cntAddr] at hm))
          (fun y hy _ h => by simp at hy; subst hy; dsimp only [occ] at h; cases h)
      prodMilestones := fun r ch p => by
        rw [hocc_eq]
        exact a2aProdMilestones_append inv (ext := [occ])
          (fun _ y hy h => by simp at hy; subst hy; exact prodAgent_ne_a2aAgent r ch p r₀ pid₀ (Occurrence.segment.inj h).1.symm)
          (fun y hy h => by simp at hy; subst hy; dsimp only [occ] at h; cases h)
          (fun y hy h => by simp at hy; subst hy; exact prodAgent_ne_a2aAgent r ch p r₀ pid₀ (Occurrence.segment.inj h).1.symm)
      barState := fun r => by
        rw [hocc_eq]
        exact a2aBarState_unchanged inv (as' := as') (ext := [occ])
          (fun pid => by
            dsimp only [as']; split
            · rename_i h; obtain ⟨rfl, rfl⟩ := h; omega
            · exact Iff.rfl)
          (fun pid => by
            dsimp only [as']; split
            · rename_i h; obtain ⟨rfl, rfl⟩ := h; omega
            · exact Iff.rfl)
          (hcell_other _ (by simp [a2aBarCntAddr])) (hcell_other _ (by simp [a2aBarFlagAddr]))
          (fun y hy _ h => by simp at hy; subst hy; dsimp only [occ] at h; cases h)
      k11State := fun dst src => by
        rw [hocc_eq]
        exact a2aK11State_unchanged inv (as' := as') (ext := [occ])
          (by
            dsimp only [as']; split
            · rename_i h; obtain ⟨rfl, rfl⟩ := h; omega
            · exact Iff.rfl)
          (by
            dsimp only [as']; split
            · rename_i h; obtain ⟨rfl, rfl⟩ := h; omega
            · exact Iff.rfl)
          (hcell_other _ (by simp [k11Addr]))
          (fun y hy => by simp at hy; subst hy; exact extendsRelease_seg_of_not_mem _ _ _ _ (by intro hm; change (decodeA2ASymm G r₀ ch₀ pid₀ (G.k11Addr dst src)).isSome = true at hm; simp [decodeA2ASymm, k11Addr] at hm))
          (fun y hy h => by simp at hy; subst hy; dsimp only [occ] at h; cases h)
      a2aMilestones := fun r pid => by
        rw [hocc_eq]
        have hm := inv.a2aMilestones r pid
        by_cases heq : r = r₀ ∧ pid = pid₀
        · obtain ⟨rfl, rfl⟩ := heq; simp only [as', and_self, ↓reduceIte]
          refine ⟨fun ch => ?_, fun h => by omega, fun _ => forall_ne_append (hm.2.2.1 (by omega)) (by intro h; dsimp only [occ] at h; cases h),
            uniq_append_ne hm.2.2.2 (by intro h; dsimp only [occ] at h; cases h)⟩
          by_cases hch : ch = ch₀
          · subst hch
            exact ⟨fun _ => exists_append_old ((hm.1 ch).1 (by omega)),
              fun _ => ⟨c.history.length, getElem?_append_new _ _⟩,
              fun _ h => by omega,
              fun hne => uniq_append_fresh ((hm.1 ch).2.2.1 hne (by omega))⟩
          · have hne_sc : (a2aScatterWriteSet G r pid ch).Nonempty →
                occ ≠ Occurrence.segment (a2aAgent G r pid) (a2aScatterReadSet G r pid ch) (a2aScatterWriteSet G r pid ch) := fun hne h => by
              obtain ⟨a, ha⟩ := hne
              have hws := (Occurrence.segment.inj h).2.2
              have ha0 : a ∈ a2aScatterWriteSet G r pid ch₀ := by rw [hws]; exact ha
              change (decodeA2ASymm G r ch pid a).isSome = true at ha
              change (decodeA2ASymm G r ch₀ pid a).isSome = true at ha0
              cases hd1 : decodeA2ASymm G r ch pid a with
              | none => simp [hd1] at ha
              | some u1 =>
                cases hd0 : decodeA2ASymm G r ch₀ pid a with
                | none => simp [hd0] at ha0
                | some u0 =>
                  have haeq := (decodeA2ASymm_eq_some_iff.mp hd1).1.symm.trans (decodeA2ASymm_eq_some_iff.mp hd0).1
                  exact hch (G.symmBufAddr_inj haeq).2.2.2.1
            have hne_val : ch.val ≠ ch₀.val := Fin.val_ne_of_ne hch
            exact ⟨fun h => exists_append_old ((hm.1 ch).1 (by omega)),
              fun h => exists_append_old ((hm.1 ch).2.1 (by omega)),
              fun hne hlt => forall_ne_append ((hm.1 ch).2.2.1 hne (by omega)) (Ne.symm (hne_sc hne)),
              fun hne => uniq_append_ne ((hm.1 ch).2.2.2 hne) (Ne.symm (hne_sc hne))⟩
        · have hne_ag : a2aAgent G r pid ≠ a2aAgent G r₀ pid₀ := fun h => by
            obtain ⟨rfl, rfl⟩ := a2aAgent_inj h; exact heq ⟨rfl, rfl⟩
          simp only [as', heq, ↓reduceIte]
          exact a2aMilestones_append inv (ext := [occ])
            (fun _ _ y hy h => by simp at hy; subst hy; exact hne_ag (Occurrence.segment.inj h).1.symm)
            (fun y hy h => by simp at hy; subst hy; dsimp only [occ] at h; cases h)
      zeroMilestones := fun r => by
        rw [hocc_eq]
        have hbase := a2aZeroMilestones_append inv (r := r) (ext := [occ]) (fun y hy h => by
          simp at hy; subst hy
          have hws := (Occurrence.segment.inj h).2.2
          obtain ⟨a, ha⟩ := a2aHostSumWriteSet_nonempty G r
          have ha0 : a ∈ a2aScatterWriteSet G r₀ pid₀ ch₀ := by rw [hws]; exact ha
          change (decodeA2AOut G r a).isSome = true at ha
          change (decodeA2ASymm G r₀ ch₀ pid₀ a).isSome = true at ha0
          cases hd1 : decodeA2AOut G r a with
          | none => simp [hd1] at ha
          | some u1 => rw [decodeA2AOut_eq_some_iff.mp hd1] at ha0; simp [decodeA2ASymm, outAddr] at ha0)
        dsimp only [as']; split
        · rename_i heq; obtain ⟨rfl, hp⟩ := heq
          exact ⟨fun h => by omega, fun _ => hbase.2.1 (by rw [hp]; unfold a2aEndStage a2aHostSumStage; omega), hbase.2.2⟩
        · exact hbase
      histClass := fun i x hix => by
        rw [hocc_eq] at hix ⊢
        rcases getElem?_append_some_iff.mp hix with ⟨hlt, h1⟩ | ⟨rfl, rfl⟩
        · exact (inv.histClass i x h1).append hlt
        · obtain ⟨iWF, hiWF⟩ := ((inv.a2aMilestones r₀ pid₀).1 ch₀).1 (by omega)
          have hiWF_lt := (List.getElem?_eq_some_iff.mp hiWF).1
          exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨r₀, pid₀, ch₀, rfl, iWF, hiWF_lt, by rw [getElem?_append_old hiWF_lt]; exact hiWF⟩)))))
      gemmVal := fun r seg t slot ch cl h1 => by
        rw [hcell_other _ (by simp [gemmAddr])]; exact inv.gemmVal r seg t slot ch cl h1
      symmVal := fun r pid ch peer t cl hown hge => by
        rw [hmem']; dsimp only [cell']
        by_cases heq : r = r₀ ∧ pid = pid₀ ∧ ch = ch₀
        · obtain ⟨rfl, rfl, rfl⟩ := heq
          have hd : decodeA2ASymm G r ch pid (G.symmBufAddr peer r t ch cl) = some (peer, t, cl) :=
            decodeA2ASymm_eq_some_iff.mpr ⟨rfl, hown⟩
          simp only [hd, Option.elim_some]
          exact congrArg (fun x => MemCell.of .fp16 (some x)) (hsum_eq peer t cl)
        · have hnone : decodeA2ASymm G r₀ ch₀ pid₀ (G.symmBufAddr peer r t ch cl) = none := by
            cases hd : decodeA2ASymm G r₀ ch₀ pid₀ (G.symmBufAddr peer r t ch cl) with
            | none => rfl
            | some u =>
              obtain ⟨haddr, hown'⟩ := decodeA2ASymm_eq_some_iff.mp hd
              obtain ⟨rfl, rfl, rfl, rfl, rfl⟩ := G.symmBufAddr_inj haddr
              exact (heq ⟨rfl, hown.symm.trans hown', rfl⟩).elim
          simp only [hnone, Option.elim_none]
          apply inv.symmVal r pid ch peer t cl hown
          dsimp only [as'] at hge; split at hge
          · rename_i hrp; obtain ⟨rfl, rfl⟩ := hrp
            have hne_ch : ch.val ≠ ch₀.val := Fin.val_ne_of_ne (fun h => heq ⟨rfl, rfl, h⟩)
            omega
          · exact hge
      outVal := fun r t ch cl hge => by
        rw [hcell_other _ (by simp [outAddr])]
        apply inv.outVal r t ch cl
        dsimp only [as'] at hge; split at hge
        · unfold a2aEndStage a2aHostSumStage at hge; omega
        · exact hge
      frame := fun p hna => by
        rw [hmem']; dsimp only [cell']
        have hnone : decodeA2ASymm G r₀ ch₀ pid₀ p = none := by
          cases hd : decodeA2ASymm G r₀ ch₀ pid₀ p with
          | none => rfl
          | some u => exact (hna (Or.inl (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨u.1, r₀, u.2.1, ch₀, u.2.2, (decodeA2ASymm_eq_some_iff.mp hd).1⟩))))))))).elim
        simp only [hnone, Option.elim_none]; exact inv.frame p hna }⟩
  · -- a2aBarSetFlag (barThresh → barThresh + 1, idle)
    have hseg' : seg = idleSeg (a2aCta G r₀ pid₀) := by rw [hseg_eq, a2aLaunch_prog_a2a]; rfl
    subst hseg'
    have hmem' : mem' = c.mem := by simp [idleSeg, mkGlobalSeg] at hrun; exact hrun.symm
    subst hmem'
    rw [idleSeg_reads, idleSeg_writes]
    apply a2aInv_idle_a2a (r₀ := r₀) (pid₀ := pid₀) (vNew := a2aBarThresh G + 1) inv
      (by unfold a2aEndStage a2aHostSumStage; omega) (fun _ => Or.inl (le_refl _))
      (fun _ => by unfold a2aDoneStage a2aHostSumStage; omega)
      (fun ch => by unfold a2aBarThresh at has0 ⊢; have := ch.isLt; omega)
      (fun ch => by unfold a2aBarThresh at has0 ⊢; have := ch.isLt; omega)
      (by omega) (by omega) (fun _ => by omega) (fun _ dst => by omega) (fun _ src => by omega)
      (fun _ => by unfold a2aEndStage a2aHostSumStage; omega)
    · rw [a2aCursorAt_barSetW]; simp [Function.update_self, a2aLaunch_prog_a2a, a2aConsumerProg, Next.cursor]
    · intro a hne; simp [Function.update_of_ne hne]
  · -- a2aBarWait (barThresh + 2 → barThresh + 3, idle, pid₀ = 0 only!)
    have hpid0 : pid₀.val = 0 := by
      by_contra hnz; rcases inv.nonZeroNoK11 r₀ pid₀ hnz with h1 | h2 | h3
      · omega
      · unfold a2aDoneStage a2aHostSumStage at h2; omega
      · unfold a2aEndStage a2aHostSumStage at h3; omega
    have hseg' : seg = idleSeg (a2aCta G r₀ pid₀) := by rw [hseg_eq, a2aLaunch_prog_a2a]; rfl
    subst hseg'
    have hmem' : mem' = c.mem := by simp [idleSeg, mkGlobalSeg] at hrun; exact hrun.symm
    subst hmem'
    rw [idleSeg_reads, idleSeg_writes]
    apply a2aInv_idle_a2a (r₀ := r₀) (pid₀ := pid₀) (vNew := a2aBarThresh G + 3) inv
      (by unfold a2aEndStage a2aHostSumStage; omega) (fun hnz => (hnz hpid0).elim)
      (fun _ => by unfold a2aDoneStage a2aHostSumStage; omega)
      (fun ch => by unfold a2aBarThresh at has0 ⊢; have := ch.isLt; omega)
      (fun ch => by unfold a2aBarThresh at has0 ⊢; have := ch.isLt; omega)
      (by omega) (by omega) (fun _ => by omega) (fun _ dst => by omega) (fun _ src => by omega)
      (fun _ => by unfold a2aEndStage a2aHostSumStage; omega)
    · rw [a2aCursorAt_barWaitW]; simp [Function.update_self, a2aLaunch_prog_a2a, a2aConsumerProg, Next.cursor]
    · intro a hne; simp [Function.update_of_ne hne]
  · -- a2aK11Set q₀ (+0 → +1, idle, pid₀ = 0 only!)
    have hpid0 : pid₀.val = 0 := by
      by_contra hnz; rcases inv.nonZeroNoK11 r₀ pid₀ hnz with h1 | h2 | h3
      · omega
      · unfold a2aDoneStage a2aHostSumStage at h2; have := q₀.isLt; omega
      · unfold a2aEndStage a2aHostSumStage at h3; have := q₀.isLt; omega
    have hseg' : seg = idleSeg (a2aCta G r₀ pid₀) := by rw [hseg_eq, a2aLaunch_prog_a2a]; rfl
    subst hseg'
    have hmem' : mem' = c.mem := by simp [idleSeg, mkGlobalSeg] at hrun; exact hrun.symm
    subst hmem'
    rw [idleSeg_reads, idleSeg_writes]
    apply a2aInv_idle_a2a (r₀ := r₀) (pid₀ := pid₀) (vNew := a2aBarThresh G + 4 + 2 * q₀.val + 1) inv
      (by unfold a2aEndStage a2aHostSumStage; have := q₀.isLt; omega) (fun hnz => (hnz hpid0).elim)
      (fun _ => by unfold a2aDoneStage a2aHostSumStage; have := q₀.isLt; omega)
      (fun ch => by unfold a2aBarThresh at has0 ⊢; have := ch.isLt; omega)
      (fun ch => by unfold a2aBarThresh at has0 ⊢; have := ch.isLt; omega)
      (by omega) (by omega) (fun _ => by omega) (fun _ dst => by omega)
      (fun _ src => by have := q₀.isLt; omega)
      (fun _ => by unfold a2aEndStage a2aHostSumStage; have := q₀.isLt; omega)
    · rw [a2aCursorAt_k11SetW]; simp [Function.update_self, a2aLaunch_prog_a2a, a2aConsumerProg, Next.cursor]
    · intro a hne; simp [Function.update_of_ne hne]
  · -- a2aK11Clear q₀ (+0 → +1, idle, pid₀ = 0 only!)
    have hpid0 : pid₀.val = 0 := by
      by_contra hnz; rcases inv.nonZeroNoK11 r₀ pid₀ hnz with h1 | h2 | h3
      · omega
      · unfold a2aDoneStage a2aHostSumStage at h2; have := q₀.isLt; omega
      · unfold a2aEndStage a2aHostSumStage at h3; have := q₀.isLt; omega
    have hseg' : seg = idleSeg (a2aCta G r₀ pid₀) := by rw [hseg_eq, a2aLaunch_prog_a2a]; rfl
    subst hseg'
    have hmem' : mem' = c.mem := by simp [idleSeg, mkGlobalSeg] at hrun; exact hrun.symm
    subst hmem'
    rw [idleSeg_reads, idleSeg_writes]
    apply a2aInv_idle_a2a (r₀ := r₀) (pid₀ := pid₀) (vNew := a2aBarThresh G + 4 + 2 * G.numRanks + 2 * q₀.val + 1) inv
      (by unfold a2aEndStage a2aHostSumStage; have := q₀.isLt; omega) (fun hnz => (hnz hpid0).elim)
      (fun _ => by unfold a2aDoneStage a2aHostSumStage; have := q₀.isLt; omega)
      (fun ch => by unfold a2aBarThresh at has0 ⊢; have := ch.isLt; omega)
      (fun ch => by unfold a2aBarThresh at has0 ⊢; have := ch.isLt; omega)
      (by omega) (by omega) (fun _ => by omega)
      (fun _ dst => by have := dst.isLt; omega) (fun _ src => by omega)
      (fun _ => by unfold a2aEndStage a2aHostSumStage; have := q₀.isLt; omega)
    · rw [a2aCursorAt_k11ClrW]; simp [Function.update_self, a2aLaunch_prog_a2a, a2aConsumerProg, Next.cursor]
    · intro a hne; simp [Function.update_of_ne hne]
  · -- a2aHostSum (hostSumStage → endStage, pid₀ = 0 only! Writes all outAddr r₀ t ch cl!)
    have hpid0 : pid₀ = ⟨0, G.hA2ACtas⟩ := Fin.ext (by
      by_contra hnz; rcases inv.nonZeroNoK11 r₀ pid₀ hnz with h1 | h2 | h3
      · unfold a2aHostSumStage at has0; omega
      · unfold a2aDoneStage at h2; omega
      · unfold a2aEndStage at h3; omega)
    subst hpid0
    have hseg' : seg = a2aHostSumSeg G r₀ ⟨0, G.hA2ACtas⟩ := by rw [hseg_eq, a2aLaunch_prog_a2a]; rfl
    subst hseg'
    let cell' : Addr → MemCell := fun a =>
      Option.elim (decodeA2AOut G r₀ a) (c.mem.cell a)
        (fun u => .of .fp16 (some (∑ q : Fin G.numRanks, fp16Real (c.mem.cell (G.symmBufAddr r₀ q u.1 u.2.1 u.2.2)))))
    have hmem' : mem' = { c.mem with cell := cell' } := by
      simp only [a2aHostSumSeg, mkGlobalSeg, Option.some.injEq] at hrun
      rw [← hrun]; congr 1; funext a; dsimp only [cell']
      cases decodeA2AOut G r₀ a <;> simp
    have hcell_other : ∀ a, a.region ≠ ("moe_out" : RegionName) → mem'.cell a = c.mem.cell a := by
      intro a hreg; rw [hmem']; dsimp only [cell']
      have hnone : decodeA2AOut G r₀ a = none := by unfold decodeA2AOut; simp [hreg]
      simp [hnone]
    -- Every rank q has completed K11 set to r₀ ⇒ barWait on q ⇒ all CTAs on q completed scatter!
    have hsym_val : ∀ q t ch cl, c.mem.cell (G.symmBufAddr r₀ q t ch cl) =
        .of .fp16 (some (∑ slot : Fin G.topk, vals q r₀ t slot ch cl)) := fun q t ch cl => by
      have hclr : a2aBarThresh G + 4 + 2 * G.numRanks + 2 * q.val + 2 ≤ as r₀ ⟨0, G.hA2ACtas⟩ := by
        rw [has0]; unfold a2aHostSumStage; have := q.isLt; omega
      have hset : a2aBarThresh G + 4 + 2 * r₀.val + 2 ≤ as q ⟨0, G.hA2ACtas⟩ :=
        (inv.k11State r₀ q).1 hclr
      have hbar_all := a2a_all_scattered_of_barWait inv (r := q) (by omega)
      have hsc_ge : 2 * ch.val + 3 ≤ as q (G.a2aOwnerCta r₀ t cl) := by
        have := hbar_all (G.a2aOwnerCta r₀ t cl); unfold a2aBarThresh at this; have := ch.isLt; omega
      exact inv.symmVal q (G.a2aOwnerCta r₀ t cl) ch r₀ t cl rfl hsc_ge
    let as' := fun r pid => if r = r₀ ∧ pid = ⟨0, G.hA2ACtas⟩ then a2aEndStage G else as r pid
    let occ := Occurrence.segment (a2aAgent G r₀ ⟨0, G.hA2ACtas⟩) (a2aHostSumReadSet G r₀) (a2aHostSumWriteSet G r₀)
    have hocc_eq : Occurrence.segment (a2aAgent G r₀ ⟨0, G.hA2ACtas⟩)
        ((a2aHostSumSeg G r₀ ⟨0, G.hA2ACtas⟩).reads c.mem)
        ((a2aHostSumSeg G r₀ ⟨0, G.hA2ACtas⟩).writes c.mem) = occ := rfl
    refine ⟨ps, as', {
      noPending := inv.noPending
      otherNone := fun a' hnone => by
        have hne : a' ≠ a2aAgent G r₀ ⟨0, G.hA2ACtas⟩ := fun h => by subst h; rw [a2aWho?_a2a] at hnone; cases hnone
        simp [Function.update_of_ne hne, inv.otherNone a' hnone]
      psBound := inv.psBound
      asBound := fun r pid => by dsimp only [as']; split <;> [exact le_refl _; exact inv.asBound r pid]
      nonZeroNoK11 := fun r pid hnz => by
        dsimp only [as']; split
        · rename_i heq; obtain ⟨_, hp⟩ := heq; exact (hnz (by rw [hp])).elim
        · exact inv.nonZeroNoK11 r pid hnz
      zeroNoDone := fun r => by dsimp only [as']; split <;> [unfold a2aEndStage a2aDoneStage; exact inv.zeroNoDone r]; omega
      prodPC := fun r ch p => by
        simp [Function.update_of_ne (prodAgent_ne_a2aAgent r ch p r₀ ⟨0, G.hA2ACtas⟩), inv.prodPC r ch p]
      a2aPC := fun r pid => by
        by_cases heq : r = r₀ ∧ pid = ⟨0, G.hA2ACtas⟩
        · obtain ⟨rfl, rfl⟩ := heq
          simp [as', Function.update_self, a2aLaunch_prog_a2a, a2aConsumerProg, Next.cursor, a2aCursorAt_none]
        · have hne : a2aAgent G r pid ≠ a2aAgent G r₀ ⟨0, G.hA2ACtas⟩ := fun h => by
            obtain ⟨rfl, rfl⟩ := a2aAgent_inj h; exact heq ⟨rfl, rfl⟩
          simp [as', heq, Function.update_of_ne hne, inv.a2aPC r pid]
      prodState := fun r ch => by
        rw [hocc_eq]
        exact a2aProdState_unchanged inv (ext := [occ]) (fun _ => rfl)
          (hcell_other _ (by simp [cntAddr])) (hcell_other _ (by simp [flagAddr]))
          (fun y hy => by simp at hy; subst hy; exact extendsRelease_seg_of_not_mem _ _ _ _ (by intro hm; change (decodeA2AOut G r₀ (G.cntAddr r ch)).isSome = true at hm; simp [decodeA2AOut, cntAddr] at hm))
          (fun y hy _ h => by simp at hy; subst hy; dsimp only [occ] at h; cases h)
      prodMilestones := fun r ch p => by
        rw [hocc_eq]
        exact a2aProdMilestones_append inv (ext := [occ])
          (fun _ y hy h => by simp at hy; subst hy; exact prodAgent_ne_a2aAgent r ch p r₀ ⟨0, G.hA2ACtas⟩ (Occurrence.segment.inj h).1.symm)
          (fun y hy h => by simp at hy; subst hy; dsimp only [occ] at h; cases h)
          (fun y hy h => by simp at hy; subst hy; exact prodAgent_ne_a2aAgent r ch p r₀ ⟨0, G.hA2ACtas⟩ (Occurrence.segment.inj h).1.symm)
      barState := fun r => by
        rw [hocc_eq]
        exact a2aBarState_unchanged inv (as' := as') (ext := [occ])
          (fun pid => by
            dsimp only [as']; split
            · rename_i h; obtain ⟨rfl, rfl⟩ := h; unfold a2aEndStage a2aHostSumStage; unfold a2aHostSumStage at has0; omega
            · exact Iff.rfl)
          (fun pid => by
            dsimp only [as']; split
            · rename_i h; obtain ⟨rfl, rfl⟩ := h; unfold a2aEndStage a2aHostSumStage; unfold a2aHostSumStage at has0; omega
            · exact Iff.rfl)
          (hcell_other _ (by simp [a2aBarCntAddr])) (hcell_other _ (by simp [a2aBarFlagAddr]))
          (fun y hy _ h => by simp at hy; subst hy; dsimp only [occ] at h; cases h)
      k11State := fun dst src => by
        rw [hocc_eq]
        exact a2aK11State_unchanged inv (as' := as') (ext := [occ])
          (by
            dsimp only [as']; split
            · rename_i h; obtain ⟨rfl, _⟩ := h; unfold a2aEndStage a2aHostSumStage; unfold a2aHostSumStage at has0; have := dst.isLt; omega
            · exact Iff.rfl)
          (by
            dsimp only [as']; split
            · rename_i h; obtain ⟨rfl, _⟩ := h; unfold a2aEndStage a2aHostSumStage; unfold a2aHostSumStage at has0; have := src.isLt; omega
            · exact Iff.rfl)
          (hcell_other _ (by simp [k11Addr]))
          (fun y hy => by simp at hy; subst hy; exact extendsRelease_seg_of_not_mem _ _ _ _ (by intro hm; change (decodeA2AOut G r₀ (G.k11Addr dst src)).isSome = true at hm; simp [decodeA2AOut, k11Addr] at hm))
          (fun y hy h => by simp at hy; subst hy; dsimp only [occ] at h; cases h)
      a2aMilestones := fun r pid => by
        rw [hocc_eq]
        have hbase := a2aMilestones_append inv (r := r) (pid := pid) (ext := [occ])
          (fun ch hne y hy h => by
            simp at hy; subst hy
            obtain ⟨a, ha⟩ := hne
            have hws := (Occurrence.segment.inj h).2.2
            have ha0 : a ∈ a2aHostSumWriteSet G r₀ := by rw [hws]; exact ha
            change (decodeA2ASymm G r ch pid a).isSome = true at ha
            change (decodeA2AOut G r₀ a).isSome = true at ha0
            cases hd : decodeA2AOut G r₀ a with
            | none => simp [hd] at ha0
            | some u => rw [decodeA2AOut_eq_some_iff.mp hd] at ha; simp [decodeA2ASymm, outAddr] at ha)
          (fun y hy h => by simp at hy; subst hy; dsimp only [occ] at h; cases h)
        by_cases heq : r = r₀ ∧ pid = ⟨0, G.hA2ACtas⟩
        · obtain ⟨rfl, rfl⟩ := heq; simp only [as', and_self, ↓reduceIte]
          exact ⟨fun ch => ⟨fun _ => (hbase.1 ch).1 (by unfold a2aHostSumStage a2aBarThresh at has0; have := ch.isLt; omega),
              fun _ => (hbase.1 ch).2.1 (by unfold a2aHostSumStage a2aBarThresh at has0; have := ch.isLt; omega),
              fun _ h => by unfold a2aEndStage a2aHostSumStage a2aBarThresh at h; have := ch.isLt; omega,
              (hbase.1 ch).2.2.2⟩,
            fun _ => hbase.2.1 (by unfold a2aHostSumStage at has0; omega),
            fun h => by unfold a2aEndStage a2aHostSumStage at h; omega, hbase.2.2.2⟩
        · simp only [as', heq, ↓reduceIte]; exact hbase
      zeroMilestones := fun r => by
        rw [hocc_eq]
        have hm := inv.zeroMilestones r
        by_cases hr : r = r₀
        · subst hr; simp only [as', and_self, ↓reduceIte]
          exact ⟨fun _ => exists_append_old (hm.1 (by unfold a2aHostSumStage at has0; omega)),
            fun h => by omega, uniq_append_fresh (hm.2.1 (by unfold a2aEndStage; omega))⟩
        · simp only [as', hr, false_and, ↓reduceIte]
          exact a2aZeroMilestones_append inv (ext := [occ])
            (fun y hy h => by simp at hy; subst hy; exact hr (a2aAgent_inj (Occurrence.segment.inj h).1).1.symm)
      histClass := fun i x hix => by
        rw [hocc_eq] at hix ⊢
        rcases getElem?_append_some_iff.mp hix with ⟨hlt, h1⟩ | ⟨rfl, rfl⟩
        · exact (inv.histClass i x h1).append hlt
        · refine Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨r₀, rfl, fun q => ?_⟩)))))))))))))
          obtain ⟨iClr, hiC⟩ := (inv.k11State r₀ q).2.2.2.2 (by rw [has0]; unfold a2aHostSumStage; have := q.isLt; omega)
          have hiC_lt := (List.getElem?_eq_some_iff.mp hiC).1
          exact ⟨iClr, hiC_lt, by rw [getElem?_append_old hiC_lt]; exact hiC⟩
      gemmVal := fun r seg t slot ch cl h1 => by
        rw [hcell_other _ (by simp [gemmAddr])]; exact inv.gemmVal r seg t slot ch cl h1
      symmVal := fun r pid ch peer t cl hown hge => by
        rw [hcell_other _ (by simp [symmBufAddr])]
        apply inv.symmVal r pid ch peer t cl hown
        dsimp only [as'] at hge; split at hge
        · rename_i heq; obtain ⟨rfl, rfl⟩ := heq; unfold a2aHostSumStage a2aBarThresh at has0; have := ch.isLt; omega
        · exact hge
      outVal := fun r t ch cl hge => by
        rw [hmem']; dsimp only [cell']
        by_cases hr : r = r₀
        · subst hr
          have hd : decodeA2AOut G r (G.outAddr r t ch cl) = some (t, ch, cl) := decodeA2AOut_eq_some_iff.mpr rfl
          simp only [hd, Option.elim_some]
          congr 2; refine Finset.sum_congr rfl fun q _ => by rw [hsym_val q t ch cl, fp16Real_of]
        · have hnone : decodeA2AOut G r₀ (G.outAddr r t ch cl) = none := by
            cases hd : decodeA2AOut G r₀ (G.outAddr r t ch cl) with
            | none => rfl
            | some u => exact (hr (G.outAddr_inj (decodeA2AOut_eq_some_iff.mp hd)).1).elim
          simp only [hnone, Option.elim_none]
          apply inv.outVal r t ch cl
          dsimp only [as'] at hge; simp [hr] at hge; exact hge
      frame := fun p hna => by
        rw [hmem']; dsimp only [cell']
        have hnone : decodeA2AOut G r₀ p = none := by
          cases hd : decodeA2AOut G r₀ p with
          | none => rfl
          | some u => exact (hna (Or.inl (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr ⟨r₀, u.1, u.2.1, u.2.2, decodeA2AOut_eq_some_iff.mp hd⟩))))))))).elim
        simp only [hnone, Option.elim_none]; exact inv.frame p hna }⟩
  · -- a2aDone (doneStage → endStage, idle, pid₀ > 0 only!)
    have hnz0 : pid₀.val ≠ 0 := fun hz => inv.zeroNoDone r₀ (by have hp : pid₀ = ⟨0, G.hA2ACtas⟩ := Fin.ext hz; rw [← hp]; exact has0)
    have hseg' : seg = idleSeg (a2aCta G r₀ pid₀) := by rw [hseg_eq, a2aLaunch_prog_a2a]; rfl
    subst hseg'
    have hmem' : mem' = c.mem := by simp [idleSeg, mkGlobalSeg] at hrun; exact hrun.symm
    subst hmem'
    rw [idleSeg_reads, idleSeg_writes]
    apply a2aInv_idle_a2a (r₀ := r₀) (pid₀ := pid₀) (vNew := a2aEndStage G) inv
      (le_refl _) (fun _ => Or.inr (Or.inr rfl)) (fun hz => (hnz0 hz).elim)
      (fun ch => by unfold a2aEndStage a2aHostSumStage a2aBarThresh; unfold a2aDoneStage a2aHostSumStage a2aBarThresh at has0; have := ch.isLt; omega)
      (fun ch => by unfold a2aEndStage a2aHostSumStage a2aBarThresh; unfold a2aDoneStage a2aHostSumStage a2aBarThresh at has0; have := ch.isLt; omega)
      (by unfold a2aEndStage a2aHostSumStage; unfold a2aDoneStage a2aHostSumStage at has0; omega)
      (by unfold a2aEndStage a2aHostSumStage; unfold a2aDoneStage a2aHostSumStage at has0; omega)
      (fun hz => (hnz0 hz).elim) (fun hz _ => (hnz0 hz).elim) (fun hz _ => (hnz0 hz).elim) (fun hz => (hnz0 hz).elim)
    · simp [Function.update_self, a2aLaunch_prog_a2a, a2aConsumerProg, Next.cursor, a2aCursorAt_none]
    · intro a hne; simp [Function.update_of_ne hne]

private theorem a2aInv_step_prod_fire {G : D4Geom} {persist : Bool} {reach : ShmemReach} {w : CellWrites}
    {vals s₀ c ps as} (inv : A2AInvAt G persist vals s₀ c ps as)
    {r₀ : Fin G.numRanks} {ch₀ : Fin G.nChunks} {p₀ : Fin G.numProdPerChunk}
    {e : Emission} {es : List Emission} {cont : List (Option MemCell) → A2APC G}
    {final : Machine} {vals' : List (Option MemCell)}
    (atPC : c.pc (prodAgent G r₀ ch₀ p₀) = some (.waiting e es cont))
    (events : FireGroup (a2aLaunch G persist reach w vals) (prodAgent G r₀ ch₀ p₀) c.toMachine (e :: es) final vals') :
    A2AInv G persist vals s₀ { final with pc := Function.update c.pc (prodAgent G r₀ ch₀ p₀) (some (.ready (cont vals'))) } := by
  have hpc := inv.prodPC r₀ ch₀ p₀; rw [atPC] at hpc
  have hps_cases : (ps r₀ ch₀ p₀ = 1 ∧ e = a2aCntRmwEm G r₀ ch₀ p₀ ∧ es = [] ∧ cont = a2aProdCntCont G) ∨
      (ps r₀ ch₀ p₀ = 3 ∧ e = a2aFlagSetEm G persist r₀ ch₀ p₀ ∧ es = [] ∧ cont = fun _ => .prodResetCnt) := by
    rcases hval : ps r₀ ch₀ p₀ with _ | _ | _ | _ | _ | _ | _ <;>
      (rw [hval] at hpc; simp [a2aProdCursorAt] at hpc)
    · exact Or.inl ⟨rfl, hpc.1, hpc.2.1, hpc.2.2⟩
    · exact Or.inr ⟨rfl, hpc.1, hpc.2.1, hpc.2.2⟩
  rcases hps_cases with ⟨hps1, rfl, rfl, rfl⟩ | ⟨hps3, rfl, rfl, rfl⟩
  · -- Producer Fire 1: cntRmwEm (1 → 2 if last, else 5)
    obtain ⟨mem', pend', vret, fstep, hfin, hvs⟩ := singleton_fireGroup_inv events
    cases fstep with
    | bump _ _ old hread =>
      rcases inv.prodState r₀ ch₀ with ⟨hdone, hvals, hmc, hmf, hrel, hnf⟩ | ⟨hdone, _⟩
      swap
      · have := forall_of_card_filter_eq (fun p : Fin G.numProdPerChunk => 2 ≤ ps r₀ ch₀ p) (by simpa using hdone) p₀; omega
      have hold : old = (Finset.univ.filter fun p : Fin G.numProdPerChunk => 2 ≤ ps r₀ ch₀ p).card := by
        have hr := hread rfl; simp [Machine.count?, hmc] at hr; exact hr.symm
      let mem' := w.put c.mem (G.cntAddr r₀ ch₀) (.of .nat (old + 1))
      have hcell_ne : ∀ a, a ≠ G.cntAddr r₀ ch₀ → mem'.cell a = c.mem.cell a := fun a hne => w.read_other c.mem _ a _ hne
      have hcell_self : mem'.cell (G.cntAddr r₀ ch₀) = .of .nat (old + 1) := w.read_same _ _ _
      let isLast := old + 1 == G.numProdPerChunk
      let vNew := if isLast then 2 else 5
      let ps' := fun r ch p => if r = r₀ ∧ ch = ch₀ ∧ p = p₀ then vNew else ps r ch p
      let occ := Occurrence.issued (prodAgent G r₀ ch₀ p₀) (a2aCntRmwEm G r₀ ch₀ p₀)
      have hfin_hist : final.history = c.history ++ [occ] := by rw [hfin]
      have hfin_mem : final.mem = mem' := by rw [hfin]; rfl
      have hfin_pend : final.pending = [] := by rw [hfin]; exact inv.noPending
      have hhext : ∀ p, occ.extendsRelease (.word p) := fun p =>
        extendsRelease_issued_ne _ _ _ (fun k m hacc _ => by
          simp only [a2aCntRmwEm, Event.accesses, Bump.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
          exact ⟨hacc.1, .gpu, .acqRel, hacc.2.2⟩)
      have hcard_inc : (Finset.univ.filter fun p : Fin G.numProdPerChunk => 2 ≤ ps' r₀ ch₀ p).card = old + 1 := by
        rw [hold]
        have hvge : 2 ≤ vNew := by dsimp only [vNew]; split <;> omega
        have h := card_filter_update_inc (fun p => ps r₀ ch₀ p) p₀ vNew 2 (by dsimp only; omega) hvge
        convert h using 2; ext p; simp [ps']
      refine ⟨ps', as, {
        noPending := hfin_pend
        otherNone := fun a' hnone => by
          have hne : a' ≠ prodAgent G r₀ ch₀ p₀ := fun h => by subst h; rw [a2aWho?_prod] at hnone; cases hnone
          simp [Function.update_of_ne hne, inv.otherNone a' hnone]
        psBound := fun r ch p => by dsimp only [ps', vNew]; split <;> [split <;> omega; exact inv.psBound r ch p]
        asBound := inv.asBound
        nonZeroNoK11 := inv.nonZeroNoK11
        zeroNoDone := inv.zeroNoDone
        prodPC := fun r ch p => by
          by_cases heq : r = r₀ ∧ ch = ch₀ ∧ p = p₀
          · obtain ⟨rfl, rfl, rfl⟩ := heq
            have hvs' : vals' = [some (.of .nat old)] := by simpa using hvs
            by_cases hl : old + 1 = G.numProdPerChunk <;>
              simp [ps', Function.update_self, hvs', MemCell.of, a2aProdCntCont, vNew, isLast, hl, a2aProdCursorAt]
          · have hne : prodAgent G r ch p ≠ prodAgent G r₀ ch₀ p₀ := fun h => by
              obtain ⟨rfl, rfl, rfl⟩ := prodAgent_inj h; exact heq ⟨rfl, rfl, rfl⟩
            simp [ps', heq, Function.update_of_ne hne, inv.prodPC r ch p]
        a2aPC := fun r pid => by
          simp [Function.update_of_ne (prodAgent_ne_a2aAgent r₀ ch₀ p₀ r pid).symm, inv.a2aPC r pid]
        prodState := fun r ch => by
          rw [hfin_hist, hfin_mem]
          by_cases hrc : r = r₀ ∧ ch = ch₀
          · obtain ⟨rfl, rfl⟩ := hrc; dsimp only
            rw [hcard_inc, hcell_self, hcell_ne _ (fun h => by have := congrArg Addr.region h; simp [flagAddr, cntAddr] at this)]
            by_cases hl : old + 1 = G.numProdPerChunk
            · have hv2 : vNew = 2 := by simp [vNew, isLast, hl]
              have hall_ps' := forall_of_card_filter_eq (fun p : Fin G.numProdPerChunk => 2 ≤ ps' r ch p) (by simpa [hl] using hcard_inc)
              refine Or.inr ⟨hl, p₀, by simp [ps', hv2], fun p hne => ?_, by simp [ps', hv2, hl], by simp [ps', hv2, hmf],
                ⟨c.history.length, getElem?_append_new _ _,
                 fun k y _ hky => by rcases getElem?_append_some_iff.mp hky with ⟨_, h1⟩ | ⟨_, rfl⟩; exact hrel k y h1; exact hhext _,
                 fun p' => by
                   by_cases hp' : p' = p₀
                   · subst hp'; exact ⟨c.history.length, le_refl _, getElem?_append_new _ _⟩
                   · have hge2 : 2 ≤ ps r ch p' := by have := hall_ps' p'; dsimp only [ps'] at this; simp [hp'] at this; exact this
                     obtain ⟨j, hj⟩ := (inv.prodMilestones r ch p').2.2.2.1 hge2
                     have hjlt := (List.getElem?_eq_some_iff.mp hj).1
                     exact ⟨j, Nat.le_of_lt hjlt, by rw [getElem?_append_old hjlt]; exact hj⟩⟩,
                fun _ k y hky => by rcases getElem?_append_some_iff.mp hky with ⟨_, h1⟩ | ⟨_, rfl⟩; exact hrel k y h1; exact hhext _,
                fun h47 => by simp [ps', hv2] at h47,
                fun _ p' => forall_ne_append (hnf p') (by intro h; dsimp only [occ] at h; simp [Occurrence.issued.injEq, a2aFlagSetEm, a2aCntRmwEm] at h)⟩
              · have hge2 : 2 ≤ ps r ch p := by have := hall_ps' p; dsimp only [ps'] at this; simp [hne] at this; exact this
                have hvp := hvals p; simp only [ps', hne, and_false, ↓reduceIte]; omega
            · have hv5 : vNew = 5 := by simp [vNew, isLast, hl]
              refine Or.inl ⟨by have hlt : old < G.numProdPerChunk := hold ▸ hdone; omega, fun p => ?_, rfl, hmf,
                fun k y hky => by rcases getElem?_append_some_iff.mp hky with ⟨_, h1⟩ | ⟨_, rfl⟩; exact hrel k y h1; exact hhext _,
                fun p => forall_ne_append (hnf p) (by intro h; dsimp only [occ] at h; simp [Occurrence.issued.injEq, a2aFlagSetEm, a2aCntRmwEm] at h)⟩
              · dsimp only [ps']; by_cases hp : p = p₀
                · subst hp; simp [hv5]
                · simp [hp]; exact hvals p
          · exact a2aProdState_unchanged inv (ps' := ps') (ext := [occ])
              (fun p => by dsimp only [ps']; have hnot : ¬ (r = r₀ ∧ ch = ch₀ ∧ p = p₀) := fun ⟨h1, h2, _⟩ => hrc ⟨h1, h2⟩; simp [hnot])
              (hcell_ne _ (fun h => by obtain ⟨rfl, rfl⟩ := G.cntAddr_inj h; exact hrc ⟨rfl, rfl⟩))
              (hcell_ne _ (fun h => by have := congrArg Addr.region h; simp [flagAddr, cntAddr] at this))
              (fun y hy => by simp at hy; subst hy; exact hhext _)
              (fun y hy _ h => by simp at hy; subst hy; dsimp only [occ] at h; simp [Occurrence.issued.injEq, a2aCntRmwEm, a2aFlagSetEm] at h)
        prodMilestones := fun r ch p => by
          rw [hfin_hist]
          have hm := inv.prodMilestones r ch p
          by_cases heq : r = r₀ ∧ ch = ch₀ ∧ p = p₀
          · obtain ⟨rfl, rfl, rfl⟩ := heq; simp only [ps', and_self, ↓reduceIte]
            have hv2 : 2 ≤ vNew ∧ vNew ≠ 7 := by dsimp only [vNew]; split <;> omega
            exact ⟨fun _ => exists_append_old (hm.1 (by omega)), fun _ h => by omega,
              fun hne => uniq_append_ne (hm.2.2.1 hne) (by intro h; dsimp only [occ] at h; cases h),
              fun _ => ⟨c.history.length, getElem?_append_new _ _⟩, fun h => by omega,
              uniq_append_fresh (hm.2.2.2.2.1 (by omega)),
              fun _ => forall_ne_append (hm.2.2.2.2.2.2.1 (by omega)) (by intro h; dsimp only [occ] at h; cases h),
              uniq_append_ne hm.2.2.2.2.2.2.2 (by intro h; dsimp only [occ] at h; cases h)⟩
          · have hne_ag : prodAgent G r ch p ≠ prodAgent G r₀ ch₀ p₀ := fun h => by
              obtain ⟨rfl, rfl, rfl⟩ := prodAgent_inj h; exact heq ⟨rfl, rfl, rfl⟩
            simp only [ps', heq, ↓reduceIte]
            exact a2aProdMilestones_append inv (ext := [occ])
              (fun _ y hy h => by simp at hy; subst hy; dsimp only [occ] at h; cases h)
              (fun y hy h => by simp at hy; subst hy; exact hne_ag (Occurrence.issued.inj h).1.symm)
              (fun y hy h => by simp at hy; subst hy; dsimp only [occ] at h; cases h)
        barState := fun r => by
          rw [hfin_hist, hfin_mem]
          exact a2aBarState_unchanged inv (fun _ => Iff.rfl) (fun _ => Iff.rfl)
            (hcell_ne _ (fun h => by have := congrArg Addr.region h; simp [a2aBarCntAddr, cntAddr] at this))
            (hcell_ne _ (fun h => by have := congrArg Addr.region h; simp [a2aBarFlagAddr, cntAddr] at this))
            (fun y hy _ h => by simp at hy; subst hy; exact prodAgent_ne_a2aAgent r₀ ch₀ p₀ r _ (Occurrence.issued.inj h).1)
        k11State := fun dst src => by
          rw [hfin_hist, hfin_mem]
          exact a2aK11State_unchanged inv Iff.rfl Iff.rfl
            (hcell_ne _ (fun h => by have := congrArg Addr.region h; simp [k11Addr, cntAddr] at this))
            (fun y hy => by simp at hy; subst hy; exact hhext _)
            (fun y hy h => by simp at hy; subst hy; exact prodAgent_ne_a2aAgent r₀ ch₀ p₀ src _ (Occurrence.issued.inj h).1)
        a2aMilestones := fun r pid => by
          rw [hfin_hist]
          exact a2aMilestones_append inv (ext := [occ])
            (fun _ _ y hy h => by simp at hy; subst hy; dsimp only [occ] at h; cases h)
            (fun y hy h => by simp at hy; subst hy; exact prodAgent_ne_a2aAgent r₀ ch₀ p₀ r pid (Occurrence.issued.inj h).1)
        zeroMilestones := fun r => by
          rw [hfin_hist]
          exact a2aZeroMilestones_append inv (ext := [occ]) (fun y hy h => by simp at hy; subst hy; dsimp only [occ] at h; cases h)
        histClass := fun i x hix => by
          rw [hfin_hist] at hix ⊢
          rcases getElem?_append_some_iff.mp hix with ⟨hlt, h1⟩ | ⟨rfl, rfl⟩
          · exact (inv.histClass i x h1).append hlt
          · obtain ⟨iSt, hiSt⟩ := (inv.prodMilestones r₀ ch₀ p₀).1 (by omega)
            have hiSt_lt := (List.getElem?_eq_some_iff.mp hiSt).1
            exact Or.inr (Or.inl ⟨r₀, ch₀, p₀, rfl, iSt, hiSt_lt, by rw [getElem?_append_old hiSt_lt]; exact hiSt⟩)
        gemmVal := fun r seg t slot ch cl h1 => by
          rw [hfin_mem, hcell_ne _ (fun h => by have := congrArg Addr.region h; simp [gemmAddr, cntAddr] at this)]
          apply inv.gemmVal r seg t slot ch cl
          dsimp only [ps'] at h1; split at h1
          · rename_i heq; obtain ⟨rfl, rfl, hown⟩ := heq; rw [hown]; omega
          · exact h1
        symmVal := fun r pid ch peer t cl hown hge => by
          rw [hfin_mem, hcell_ne _ (fun h => by have := congrArg Addr.region h; simp [symmBufAddr, cntAddr] at this)]
          exact inv.symmVal r pid ch peer t cl hown hge
        outVal := fun r t ch cl hge => by
          rw [hfin_mem, hcell_ne _ (fun h => by have := congrArg Addr.region h; simp [outAddr, cntAddr] at this)]
          exact inv.outVal r t ch cl hge
        frame := fun p hna => by
          rw [hfin_mem, hcell_ne _ (fun h => hna (Or.inl (Or.inr (Or.inl ⟨r₀, ch₀, h⟩))))]; exact inv.frame p hna }⟩
  · -- Producer Fire 3: flagSetEm (3 → 4)
    obtain ⟨mem', pend', vret, fstep, hfin, hvs⟩ := singleton_fireGroup_inv events
    cases fstep with
    | bump _ _ old _ =>
      let mem' := w.put c.mem (G.flagAddr r₀ ch₀) (.of .nat 1)
      have hcell_ne : ∀ a, a ≠ G.flagAddr r₀ ch₀ → mem'.cell a = c.mem.cell a := fun a hne => w.read_other c.mem _ a _ hne
      have hcell_self : mem'.cell (G.flagAddr r₀ ch₀) = .of .nat 1 := w.read_same _ _ _
      rcases inv.prodState r₀ ch₀ with ⟨_, hvals, _⟩ | ⟨hdone0, pLast0, hpl0, hoth0, hmc0, _, ⟨iLast0, hiL0, hrelL0, hallL0⟩, hrel70, _, hflNo0⟩
      · have := hvals p₀; omega
      have hp0_eq : p₀ = pLast0 := by by_contra hne; have := hoth0 p₀ hne; omega
      subst hp0_eq
      let ps' := fun r ch p => if r = r₀ ∧ ch = ch₀ ∧ p = p₀ then 4 else ps r ch p
      let occ := Occurrence.issued (prodAgent G r₀ ch₀ p₀) (a2aFlagSetEm G persist r₀ ch₀ p₀)
      have hfin_hist : final.history = c.history ++ [occ] := by rw [hfin]
      have hfin_mem : final.mem = mem' := by rw [hfin]; rfl
      have hfin_pend : final.pending = [] := by rw [hfin]; exact inv.noPending
      have hhext : ∀ p, p.region ≠ ("gemm_done_flag" : RegionName) → occ.extendsRelease (.word p) := fun p hreg =>
        extendsRelease_issued_ne _ _ _ (fun k m hacc _ => by
          simp [a2aFlagSetEm, Event.accesses, Bump.accesses] at hacc
          have := congrArg Addr.region hacc.2.1; simp [flagAddr] at this; exact (hreg this).elim)
      refine ⟨ps', as, {
        noPending := hfin_pend
        otherNone := fun a' hnone => by
          have hne : a' ≠ prodAgent G r₀ ch₀ p₀ := fun h => by subst h; rw [a2aWho?_prod] at hnone; cases hnone
          simp [Function.update_of_ne hne, inv.otherNone a' hnone]
        psBound := fun r ch p => by dsimp only [ps']; split <;> [omega; exact inv.psBound r ch p]
        asBound := inv.asBound
        nonZeroNoK11 := inv.nonZeroNoK11
        zeroNoDone := inv.zeroNoDone
        prodPC := fun r ch p => by
          by_cases heq : r = r₀ ∧ ch = ch₀ ∧ p = p₀
          · obtain ⟨rfl, rfl, rfl⟩ := heq; simp [ps', Function.update_self, a2aProdCursorAt]
          · have hne : prodAgent G r ch p ≠ prodAgent G r₀ ch₀ p₀ := fun h => by
              obtain ⟨rfl, rfl, rfl⟩ := prodAgent_inj h; exact heq ⟨rfl, rfl, rfl⟩
            simp [ps', heq, Function.update_of_ne hne, inv.prodPC r ch p]
        a2aPC := fun r pid => by
          simp [Function.update_of_ne (prodAgent_ne_a2aAgent r₀ ch₀ p₀ r pid).symm, inv.a2aPC r pid]
        prodState := fun r ch => by
          rw [hfin_hist, hfin_mem]
          by_cases hrc : r = r₀ ∧ ch = ch₀
          · obtain ⟨rfl, rfl⟩ := hrc
            have hfilt : (Finset.univ.filter fun p : Fin G.numProdPerChunk => 2 ≤ ps' r ch p) =
                Finset.univ.filter fun p : Fin G.numProdPerChunk => 2 ≤ ps r ch p := by
              congr 1; funext p; dsimp only [ps']; by_cases hp : p = p₀
              · subst hp; simp [hps3]
              · simp [hp]
            dsimp only; rw [hfilt, hcell_self, hcell_ne _ (fun h => by have := congrArg Addr.region h; simp [cntAddr, flagAddr] at this)]
            have hiL_lt := (List.getElem?_eq_some_iff.mp hiL0).1
            refine Or.inr ⟨hdone0, p₀, by simp [ps'], fun p hne => by simp [ps', hne]; exact hoth0 p hne,
              by simp [ps', hps3] at hmc0 ⊢; exact hmc0, by simp [ps'],
              ⟨iLast0, by rw [getElem?_append_old hiL_lt]; exact hiL0, fun k y hkle hky => by
                  rw [getElem?_append_old (Nat.lt_of_le_of_lt hkle hiL_lt)] at hky; exact hrelL0 k y hkle hky,
               fun p' => let ⟨j, hjle, hj⟩ := hallL0 p'; ⟨j, hjle, by rw [getElem?_append_old (Nat.lt_of_le_of_lt hjle hiL_lt)]; exact hj⟩⟩,
              fun _ k y hky => by
                rcases getElem?_append_some_iff.mp hky with ⟨_, h1⟩ | ⟨_, rfl⟩
                · exact hrel70 (by omega) k y h1
                · exact hhext _ (by simp [cntAddr]),
              fun _ => ⟨c.history.length, getElem?_append_new _ _, fun p' k hk => by
                rcases getElem?_append_some_iff.mp hk with ⟨_, h1⟩ | ⟨rfl, _⟩
                · exact (hflNo0 (by omega) p' k h1).elim
                · rfl⟩,
              fun hn47 => by simp [ps'] at hn47⟩
          · exact a2aProdState_unchanged inv (ps' := ps') (ext := [occ])
              (fun p => by dsimp only [ps']; have hnot : ¬ (r = r₀ ∧ ch = ch₀ ∧ p = p₀) := fun ⟨h1, h2, _⟩ => hrc ⟨h1, h2⟩; simp [hnot])
              (hcell_ne _ (fun h => by have := congrArg Addr.region h; simp [cntAddr, flagAddr] at this))
              (hcell_ne _ (fun h => by obtain ⟨rfl, rfl⟩ := G.flagAddr_inj h; exact hrc ⟨rfl, rfl⟩))
              (fun y hy => by simp at hy; subst hy; exact hhext _ (by simp [cntAddr]))
              (fun y hy _ h => by simp at hy; subst hy; obtain ⟨rfl, rfl, _⟩ := prodAgent_inj (Occurrence.issued.inj h).1; exact hrc ⟨rfl, rfl⟩)
        prodMilestones := fun r ch p => by
          rw [hfin_hist]
          have hbase := a2aProdMilestones_append inv (r := r) (ch := ch) (p := p) (ext := [occ])
            (fun _ y hy h => by simp at hy; subst hy; dsimp only [occ] at h; cases h)
            (fun y hy h => by simp at hy; subst hy; dsimp only [occ] at h; simp [Occurrence.issued.injEq, a2aFlagSetEm, a2aCntRmwEm] at h)
            (fun y hy h => by simp at hy; subst hy; dsimp only [occ] at h; cases h)
          by_cases heq : r = r₀ ∧ ch = ch₀ ∧ p = p₀
          · obtain ⟨rfl, rfl, rfl⟩ := heq; simp only [ps', and_self, ↓reduceIte]
            exact ⟨fun _ => hbase.1 (by omega), fun _ h => by omega, hbase.2.2.1,
              fun _ => hbase.2.2.2.1 (by omega), fun h => by omega, hbase.2.2.2.2.2.1,
              fun _ => hbase.2.2.2.2.2.2.1 (by omega), hbase.2.2.2.2.2.2.2⟩
          · simp only [ps', heq, ↓reduceIte]; exact hbase
        barState := fun r => by
          rw [hfin_hist, hfin_mem]
          exact a2aBarState_unchanged inv (fun _ => Iff.rfl) (fun _ => Iff.rfl)
            (hcell_ne _ (fun h => by have := congrArg Addr.region h; simp [a2aBarCntAddr, flagAddr] at this))
            (hcell_ne _ (fun h => by have := congrArg Addr.region h; simp [a2aBarFlagAddr, flagAddr] at this))
            (fun y hy _ h => by simp at hy; subst hy; exact prodAgent_ne_a2aAgent r₀ ch₀ p₀ r _ (Occurrence.issued.inj h).1)
        k11State := fun dst src => by
          rw [hfin_hist, hfin_mem]
          exact a2aK11State_unchanged inv Iff.rfl Iff.rfl
            (hcell_ne _ (fun h => by have := congrArg Addr.region h; simp [k11Addr, flagAddr] at this))
            (fun y hy => by simp at hy; subst hy; exact hhext _ (by simp [k11Addr]))
            (fun y hy h => by simp at hy; subst hy; exact prodAgent_ne_a2aAgent r₀ ch₀ p₀ src _ (Occurrence.issued.inj h).1)
        a2aMilestones := fun r pid => by
          rw [hfin_hist]
          exact a2aMilestones_append inv (ext := [occ])
            (fun _ _ y hy h => by simp at hy; subst hy; dsimp only [occ] at h; cases h)
            (fun y hy h => by simp at hy; subst hy; exact prodAgent_ne_a2aAgent r₀ ch₀ p₀ r pid (Occurrence.issued.inj h).1)
        zeroMilestones := fun r => by
          rw [hfin_hist]
          exact a2aZeroMilestones_append inv (ext := [occ]) (fun y hy h => by simp at hy; subst hy; dsimp only [occ] at h; cases h)
        histClass := fun i x hix => by
          rw [hfin_hist] at hix ⊢
          rcases getElem?_append_some_iff.mp hix with ⟨hlt, h1⟩ | ⟨rfl, rfl⟩
          · exact (inv.histClass i x h1).append hlt
          · have hiL_lt := (List.getElem?_eq_some_iff.mp hiL0).1
            refine Or.inr (Or.inr (Or.inl ⟨r₀, ch₀, p₀, rfl, iLast0, hiL_lt,
              by rw [getElem?_append_old hiL_lt]; exact hiL0, ?_, fun p' => ?_⟩))
            · intro k y hkle hky; rw [getElem?_append_old (Nat.lt_of_le_of_lt hkle hiL_lt)] at hky; exact hrelL0 k y hkle hky
            · obtain ⟨j, hjle, hj⟩ := hallL0 p'; exact ⟨j, hjle, by rw [getElem?_append_old (Nat.lt_of_le_of_lt hjle hiL_lt)]; exact hj⟩
        gemmVal := fun r seg t slot ch cl h1 => by
          rw [hfin_mem, hcell_ne _ (fun h => by have := congrArg Addr.region h; simp [gemmAddr, flagAddr] at this)]
          apply inv.gemmVal r seg t slot ch cl
          dsimp only [ps'] at h1; split at h1
          · rename_i heq; obtain ⟨rfl, rfl, hown⟩ := heq; rw [hown]; omega
          · exact h1
        symmVal := fun r pid ch peer t cl hown hge => by
          rw [hfin_mem, hcell_ne _ (fun h => by have := congrArg Addr.region h; simp [symmBufAddr, flagAddr] at this)]
          exact inv.symmVal r pid ch peer t cl hown hge
        outVal := fun r t ch cl hge => by
          rw [hfin_mem, hcell_ne _ (fun h => by have := congrArg Addr.region h; simp [outAddr, flagAddr] at this)]
          exact inv.outVal r t ch cl hge
        frame := fun p hna => by
          rw [hfin_mem, hcell_ne _ (fun h => hna (Or.inl (Or.inr (Or.inr (Or.inl ⟨r₀, ch₀, h⟩)))))]; exact inv.frame p hna }⟩

set_option maxHeartbeats 600000 in
private theorem a2aInv_step_a2a_fire {G : D4Geom} {persist : Bool} {reach : ShmemReach} {w : CellWrites}
    {vals s₀ c ps as} (inv : A2AInvAt G persist vals s₀ c ps as)
    {r₀ : Fin G.numRanks} {pid₀ : Fin G.numA2ACtas}
    {e : Emission} {es : List Emission} {cont : List (Option MemCell) → A2APC G}
    {final : Machine} {vals' : List (Option MemCell)}
    (atPC : c.pc (a2aAgent G r₀ pid₀) = some (.waiting e es cont))
    (events : FireGroup (a2aLaunch G persist reach w vals) (a2aAgent G r₀ pid₀) c.toMachine (e :: es) final vals') :
    A2AInv G persist vals s₀ { final with pc := Function.update c.pc (a2aAgent G r₀ pid₀) (some (.ready (cont vals'))) } := by
  have hpc := inv.a2aPC r₀ pid₀; rw [atPC] at hpc
  rcases a2aCursorAt_waiting_cases hpc.symm with
    ⟨ch₀, has0, rfl, rfl, rfl⟩ | ⟨has0, rfl, rfl, rfl⟩ | ⟨has0, rfl, rfl, rfl⟩ |
    ⟨has0, rfl, rfl, rfl⟩ | ⟨q₀, has0, rfl, rfl, rfl⟩ | ⟨q₀, has0, rfl, rfl, rfl⟩
  · -- A2A Fire WaitFlag ch₀ (2*ch₀ + 1 → 2*ch₀ + 2)
    obtain ⟨mem', pend', vret, fstep, hfin, hvs⟩ := singleton_fireGroup_inv events
    cases fstep with
    | wait _ _ _ _ _ old hread hen =>
      have hold1 : old = 1 := by simp [Cmp.holds] at hen; exact hen
      have hfl1 : c.mem.cell (G.flagAddr r₀ ch₀) = .of .nat 1 := by rw [hold1] at hread; exact memCell_eq_of_readAs_nat hread
      obtain ⟨_, pLast, iFlag, hiFlag⟩ := a2a_all_prod_of_flag_one inv hfl1
      let as' := fun r pid => if r = r₀ ∧ pid = pid₀ then 2 * ch₀.val + 2 else as r pid
      let occ := Occurrence.issued (a2aAgent G r₀ pid₀) (a2aWaitFlagEm G r₀ pid₀ ch₀)
      have hfin_hist : final.history = c.history ++ [occ] := by rw [hfin]
      have hfin_mem : final.mem = c.mem := by rw [hfin]
      have hfin_pend : final.pending = [] := by rw [hfin]; exact inv.noPending
      have hhext : ∀ p, occ.extendsRelease (.word p) := fun p =>
        extendsRelease_issued_ne _ _ _ (fun k m hacc hw => by
          simp only [a2aWaitFlagEm, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
          rw [hacc.1] at hw; cases hw)
      have hlt_bar : 2 * ch₀.val + 2 < a2aBarThresh G := by unfold a2aBarThresh; have := ch₀.isLt; omega
      refine ⟨ps, as', {
        noPending := hfin_pend
        otherNone := fun a' hnone => by
          have hne : a' ≠ a2aAgent G r₀ pid₀ := fun h => by subst h; rw [a2aWho?_a2a] at hnone; cases hnone
          simp [Function.update_of_ne hne, inv.otherNone a' hnone]
        psBound := inv.psBound
        asBound := fun r pid => by dsimp only [as']; split <;> [unfold a2aEndStage a2aHostSumStage; exact inv.asBound r pid]; omega
        nonZeroNoK11 := fun r pid hnz => by dsimp only [as']; split <;> [exact Or.inl (by omega); exact inv.nonZeroNoK11 r pid hnz]
        zeroNoDone := fun r => by dsimp only [as']; split <;> [unfold a2aDoneStage a2aHostSumStage; exact inv.zeroNoDone r]; omega
        prodPC := fun r ch p => by simp [Function.update_of_ne (prodAgent_ne_a2aAgent r ch p r₀ pid₀), inv.prodPC r ch p]
        a2aPC := fun r pid => by
          by_cases heq : r = r₀ ∧ pid = pid₀
          · obtain ⟨rfl, rfl⟩ := heq; simp only [as', and_self, ↓reduceIte, Function.update_self]; exact (a2aCursorAt_scatter G r pid ch₀).symm
          · have hne : a2aAgent G r pid ≠ a2aAgent G r₀ pid₀ := fun h => by obtain ⟨rfl, rfl⟩ := a2aAgent_inj h; exact heq ⟨rfl, rfl⟩
            simp [as', heq, Function.update_of_ne hne, inv.a2aPC r pid]
        prodState := fun r ch => by
          rw [hfin_hist, hfin_mem]
          exact a2aProdState_unchanged inv (ext := [occ]) (fun _ => rfl) rfl rfl
            (fun y hy => by simp at hy; subst hy; exact hhext _)
            (fun y hy _ h => by simp at hy; subst hy; exact prodAgent_ne_a2aAgent r ch _ r₀ pid₀ (Occurrence.issued.inj h).1.symm)
        prodMilestones := fun r ch p => by
          rw [hfin_hist]
          exact a2aProdMilestones_append inv (ext := [occ])
            (fun _ y hy h => by simp at hy; subst hy; dsimp only [occ] at h; cases h)
            (fun y hy h => by simp at hy; subst hy; exact prodAgent_ne_a2aAgent r ch p r₀ pid₀ (Occurrence.issued.inj h).1.symm)
            (fun y hy h => by simp at hy; subst hy; dsimp only [occ] at h; cases h)
        barState := fun r => by
          rw [hfin_hist, hfin_mem]
          exact a2aBarState_unchanged inv (as' := as') (ext := [occ])
            (fun pid => by
              dsimp only [as']; split
              · rename_i h; obtain ⟨rfl, rfl⟩ := h; omega
              · exact Iff.rfl)
            (fun pid => by
              dsimp only [as']; split
              · rename_i h; obtain ⟨rfl, rfl⟩ := h; omega
              · exact Iff.rfl)
            rfl rfl (fun y hy _ h => by simp at hy; subst hy; dsimp only [occ] at h; simp [Occurrence.issued.injEq, a2aWaitFlagEm, a2aBarSetEm] at h)
        k11State := fun dst src => by
          rw [hfin_hist, hfin_mem]
          exact a2aK11State_unchanged inv (as' := as') (ext := [occ])
            (by
              dsimp only [as']; split
              · rename_i h; obtain ⟨rfl, rfl⟩ := h; omega
              · exact Iff.rfl)
            (by
              dsimp only [as']; split
              · rename_i h; obtain ⟨rfl, rfl⟩ := h; omega
              · exact Iff.rfl)
            rfl (fun y hy => by simp at hy; subst hy; exact hhext _)
            (fun y hy h => by simp at hy; subst hy; dsimp only [occ] at h; simp [Occurrence.issued.injEq, a2aWaitFlagEm, k11SetTail] at h)
        a2aMilestones := fun r pid => by
          rw [hfin_hist]
          have hbase := a2aMilestones_append inv (r := r) (pid := pid) (ext := [occ])
            (fun _ _ y hy h => by simp at hy; subst hy; dsimp only [occ] at h; cases h)
            (fun y hy h => by simp at hy; subst hy; dsimp only [occ] at h; simp [Occurrence.issued.injEq, a2aWaitFlagEm, a2aBarAddEm] at h)
          by_cases heq : r = r₀ ∧ pid = pid₀
          · obtain ⟨rfl, rfl⟩ := heq; simp only [as', and_self, ↓reduceIte]
            refine ⟨fun ch => ?_, fun h => by omega, fun _ => hbase.2.2.1 (by omega), hbase.2.2.2⟩
            by_cases hch : ch = ch₀
            · subst hch
              exact ⟨fun _ => ⟨c.history.length, getElem?_append_new _ _⟩,
                fun h => by omega, fun hne _ => (hbase.1 ch).2.2.1 hne (by omega), (hbase.1 ch).2.2.2⟩
            · have hne_v : ch.val ≠ ch₀.val := Fin.val_ne_of_ne hch
              exact ⟨fun h => (hbase.1 ch).1 (by omega), fun h => (hbase.1 ch).2.1 (by omega),
                fun hne hlt => (hbase.1 ch).2.2.1 hne (by omega), (hbase.1 ch).2.2.2⟩
          · simp only [as', heq, ↓reduceIte]; exact hbase
        zeroMilestones := fun r => by
          rw [hfin_hist]
          have hbase := a2aZeroMilestones_append inv (r := r) (ext := [occ]) (fun y hy h => by simp at hy; subst hy; dsimp only [occ] at h; cases h)
          dsimp only [as']; split
          · rename_i heq; obtain ⟨rfl, rfl⟩ := heq; exact ⟨fun h => by omega, fun _ => hbase.2.1 (by unfold a2aEndStage a2aHostSumStage; omega), hbase.2.2⟩
          · exact hbase
        histClass := fun i x hix => by
          rw [hfin_hist] at hix ⊢
          rcases getElem?_append_some_iff.mp hix with ⟨hlt, h1⟩ | ⟨rfl, rfl⟩
          · exact (inv.histClass i x h1).append hlt
          · have hiF_lt := (List.getElem?_eq_some_iff.mp hiFlag).1
            exact (fun h => Or.inr (Or.inr h)) (Or.inr (Or.inr (Or.inl ⟨r₀, pid₀, ch₀, rfl, pLast, iFlag, hiF_lt, by rw [getElem?_append_old hiF_lt]; exact hiFlag⟩)))
        gemmVal := by rw [hfin_mem]; exact inv.gemmVal
        symmVal := fun r pid ch peer t cl hown hge => by
          rw [hfin_mem]; apply inv.symmVal r pid ch peer t cl hown
          dsimp only [as'] at hge; split at hge
          · rename_i heq; obtain ⟨rfl, rfl⟩ := heq; omega
          · exact hge
        outVal := fun r t ch cl hge => by
          rw [hfin_mem]; apply inv.outVal r t ch cl
          dsimp only [as'] at hge; split at hge
          · unfold a2aEndStage a2aHostSumStage at hge; omega
          · exact hge
        frame := by rw [hfin_mem]; exact inv.frame }⟩
  · -- A2A Fire BarAdd (2*nChunks + 1 → barThresh if last, else barThresh+2 if pid₀=0, else doneStage)
    obtain ⟨mem', pend', vret, fstep, hfin, hvs⟩ := singleton_fireGroup_inv events
    cases fstep with
    | bump _ _ old hread =>
      have hlt_th : as r₀ pid₀ < a2aBarThresh G := by unfold a2aBarThresh; omega
      rcases inv.barState r₀ with ⟨hdone, hgap, hmc, hmf, hnb⟩ | ⟨hdone, _⟩
      swap
      · have := forall_of_card_filter_eq (fun pid : Fin G.numA2ACtas => a2aBarThresh G ≤ as r₀ pid) (by simpa using hdone) pid₀; omega
      have hold : old = (Finset.univ.filter fun pid : Fin G.numA2ACtas => a2aBarThresh G ≤ as r₀ pid).card := by
        have hr := hread rfl; simp [Machine.count?, hmc] at hr; exact hr.symm
      let mem' := w.put c.mem (a2aBarCntAddr G r₀) (.of .nat (old + 1))
      have hcell_ne : ∀ a, a ≠ a2aBarCntAddr G r₀ → mem'.cell a = c.mem.cell a := fun a hne => w.read_other c.mem _ a _ hne
      have hcell_self : mem'.cell (a2aBarCntAddr G r₀) = .of .nat (old + 1) := w.read_same _ _ _
      let isLast := old + 1 == G.numA2ACtas
      let vNew := if isLast then a2aBarThresh G else if pid₀.val == 0 then a2aBarThresh G + 2 else a2aDoneStage G
      let as' := fun r pid => if r = r₀ ∧ pid = pid₀ then vNew else as r pid
      let occ := Occurrence.issued (a2aAgent G r₀ pid₀) (a2aBarAddEm G r₀ pid₀)
      have hfin_hist : final.history = c.history ++ [occ] := by rw [hfin]
      have hfin_mem : final.mem = mem' := by rw [hfin]; rfl
      have hfin_pend : final.pending = [] := by rw [hfin]; exact inv.noPending
      have hv_ge : a2aBarThresh G ≤ vNew ∧ vNew < a2aEndStage G := by
        dsimp only [vNew]; unfold a2aEndStage a2aDoneStage a2aHostSumStage
        split <;> [omega; split <;> omega]
      have hcard_inc : (Finset.univ.filter fun pid : Fin G.numA2ACtas => a2aBarThresh G ≤ as' r₀ pid).card = old + 1 := by
        rw [hold]
        have h := card_filter_update_inc (fun pid => as r₀ pid) pid₀ vNew (a2aBarThresh G) (by dsimp only; omega) hv_ge.1
        convert h using 2; ext pid; simp [as']
      have hhext : ∀ p, occ.extendsRelease (.word p) := fun p =>
        extendsRelease_issued_ne _ _ _ (fun k m hacc _ => by
          simp only [a2aBarAddEm, Event.accesses, Bump.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
          exact ⟨hacc.1, .gpu, .acqRel, hacc.2.2⟩)
      refine ⟨ps, as', {
        noPending := hfin_pend
        otherNone := fun a' hnone => by
          have hne : a' ≠ a2aAgent G r₀ pid₀ := fun h => by subst h; rw [a2aWho?_a2a] at hnone; cases hnone
          simp [Function.update_of_ne hne, inv.otherNone a' hnone]
        psBound := inv.psBound
        asBound := fun r pid => by dsimp only [as']; split <;> [omega; exact inv.asBound r pid]
        nonZeroNoK11 := fun r pid hnz => by
          dsimp only [as']; split
          · rename_i heq; obtain ⟨rfl, rfl⟩ := heq; dsimp only [vNew]
            by_cases hl : isLast = true
            · simp [hl]
            · simp [hl, hnz]
          · exact inv.nonZeroNoK11 r pid hnz
        zeroNoDone := fun r => by
          dsimp only [as']; split
          · rename_i heq; obtain ⟨rfl, hp⟩ := heq; dsimp only [vNew]
            have hz : pid₀.val = 0 := by rw [← hp]
            unfold a2aDoneStage a2aHostSumStage
            by_cases hl : isLast = true <;> simp [hl, hz] <;> omega
          · exact inv.zeroNoDone r
        prodPC := fun r ch p => by simp [Function.update_of_ne (prodAgent_ne_a2aAgent r ch p r₀ pid₀), inv.prodPC r ch p]
        a2aPC := fun r pid => by
          by_cases heq : r = r₀ ∧ pid = pid₀
          · obtain ⟨rfl, rfl⟩ := heq
            have hvs' : vals' = [some (.of .nat old)] := by simpa using hvs
            by_cases hl : old + 1 = G.numA2ACtas
            · simp only [as', and_self, ↓reduceIte, Function.update_self, hvs', MemCell.of, a2aBarAddCont, vNew, isLast, beq_iff_eq, hl, ↓reduceIte]
              exact (a2aCursorAt_barSet G r pid).symm
            · by_cases hz : pid.val = 0
              · simp only [as', and_self, ↓reduceIte, Function.update_self, hvs', MemCell.of, a2aBarAddCont, vNew, isLast, beq_iff_eq, hl, hz, ↓reduceIte]
                exact (a2aCursorAt_barWait G r pid).symm
              · simp only [as', and_self, ↓reduceIte, Function.update_self, hvs', MemCell.of, a2aBarAddCont, vNew, isLast, beq_iff_eq, hl, hz, ↓reduceIte]
                exact (a2aCursorAt_done G r pid).symm
          · have hne : a2aAgent G r pid ≠ a2aAgent G r₀ pid₀ := fun h => by obtain ⟨rfl, rfl⟩ := a2aAgent_inj h; exact heq ⟨rfl, rfl⟩
            simp [as', heq, Function.update_of_ne hne, inv.a2aPC r pid]
        prodState := fun r ch => by
          rw [hfin_hist, hfin_mem]
          exact a2aProdState_unchanged inv (ext := [occ]) (fun _ => rfl)
            (hcell_ne _ (fun h => by have := congrArg Addr.region h; simp [cntAddr, a2aBarCntAddr] at this))
            (hcell_ne _ (fun h => by have := congrArg Addr.region h; simp [flagAddr, a2aBarCntAddr] at this))
            (fun y hy => by simp at hy; subst hy; exact hhext _)
            (fun y hy _ h => by simp at hy; subst hy; exact prodAgent_ne_a2aAgent r ch _ r₀ pid₀ (Occurrence.issued.inj h).1.symm)
        prodMilestones := fun r ch p => by
          rw [hfin_hist]
          exact a2aProdMilestones_append inv (ext := [occ])
            (fun _ y hy h => by simp at hy; subst hy; dsimp only [occ] at h; cases h)
            (fun y hy h => by simp at hy; subst hy; exact prodAgent_ne_a2aAgent r ch p r₀ pid₀ (Occurrence.issued.inj h).1.symm)
            (fun y hy h => by simp at hy; subst hy; dsimp only [occ] at h; cases h)
        barState := fun r => by
          rw [hfin_hist, hfin_mem]
          by_cases hr : r = r₀
          · subst hr; dsimp only
            rw [hcard_inc, hcell_self, hcell_ne _ (fun h => by have := congrArg Addr.region h; simp [a2aBarFlagAddr, a2aBarCntAddr] at this)]
            by_cases hl : old + 1 = G.numA2ACtas
            · have hv0 : vNew = a2aBarThresh G := by simp [vNew, isLast, hl]
              have hall_as' := forall_of_card_filter_eq (fun pid : Fin G.numA2ACtas => a2aBarThresh G ≤ as' r pid) (by simpa [hl] using hcard_inc)
              refine Or.inr ⟨hl, pid₀, fun pid hne => ?_, by rw [hl],
                ⟨c.history.length, getElem?_append_new _ _, fun pid' => by
                  by_cases hp' : pid' = pid₀
                  · subst hp'; exact ⟨c.history.length, le_refl _, getElem?_append_new _ _⟩
                  · have hge : a2aBarThresh G ≤ as r pid' := by have := hall_as' pid'; dsimp only [as'] at this; simp [hp'] at this; exact this
                    obtain ⟨j, hj⟩ := (inv.a2aMilestones r pid').2.1 hge
                    have hjlt := (List.getElem?_eq_some_iff.mp hj).1
                    exact ⟨j, Nat.le_of_lt hjlt, by rw [getElem?_append_old hjlt]; exact hj⟩⟩,
                Or.inl ⟨by simp [as', hv0], hmf, fun pid => forall_ne_append (hnb pid) (by intro h; dsimp only [occ] at h; simp [Occurrence.issued.injEq, a2aBarSetEm, a2aBarAddEm] at h)⟩⟩
              · have hge : a2aBarThresh G ≤ as r pid := by have := hall_as' pid; dsimp only [as'] at this; simp [hne] at this; exact this
                have hg := hgap pid; simp only [as', hne, and_false, ↓reduceIte]; omega
            · have hv2 : a2aBarThresh G + 2 ≤ vNew := by
                dsimp only [vNew]; simp only [isLast, beq_iff_eq, hl, ↓reduceIte]
                split
                · omega
                · unfold a2aDoneStage a2aHostSumStage; omega
              refine Or.inl ⟨by have hlt : old < G.numA2ACtas := hold ▸ hdone; omega, fun pid => ?_, rfl, hmf,
                fun pid => forall_ne_append (hnb pid) (by intro h; dsimp only [occ] at h; simp [Occurrence.issued.injEq, a2aBarSetEm, a2aBarAddEm] at h)⟩
              · dsimp only [as']; by_cases hp : pid = pid₀
                · subst hp; simp [hv2]
                · simp [hp]; exact hgap pid
          · exact a2aBarState_unchanged inv (as' := as') (ext := [occ])
              (fun pid => by dsimp only [as']; simp [hr]) (fun pid => by dsimp only [as']; simp [hr])
              (hcell_ne _ (fun h => hr (a2aBarCntAddr_inj h)))
              (hcell_ne _ (fun h => by have := congrArg Addr.region h; simp [a2aBarFlagAddr, a2aBarCntAddr] at this))
              (fun y hy _ h => by simp at hy; subst hy; dsimp only [occ] at h; simp [Occurrence.issued.injEq, a2aBarAddEm, a2aBarSetEm] at h)
        k11State := fun dst src => by
          rw [hfin_hist, hfin_mem]
          have hv_zero : pid₀.val = 0 → vNew ≤ a2aBarThresh G + 2 := fun hz => by dsimp only [vNew]; split <;> [omega; simp [hz]]
          exact a2aK11State_unchanged inv (as' := as') (ext := [occ])
            (by
              dsimp only [as']; split
              · rename_i h; obtain ⟨rfl, hp⟩ := h; have h1 := hv_zero (congrArg Fin.val hp.symm); rw [hp]; omega
              · exact Iff.rfl)
            (by
              dsimp only [as']; split
              · rename_i h; obtain ⟨rfl, hp⟩ := h; have h1 := hv_zero (congrArg Fin.val hp.symm); rw [hp]; omega
              · exact Iff.rfl)
            (hcell_ne _ (fun h => by have := congrArg Addr.region h; simp [k11Addr, a2aBarCntAddr] at this))
            (fun y hy => by simp at hy; subst hy; exact hhext _)
            (fun y hy h => by simp at hy; subst hy; dsimp only [occ] at h; simp [Occurrence.issued.injEq, a2aBarAddEm, k11SetTail] at h)
        a2aMilestones := fun r pid => by
          rw [hfin_hist]
          have hm := inv.a2aMilestones r pid
          by_cases heq : r = r₀ ∧ pid = pid₀
          · obtain ⟨rfl, rfl⟩ := heq; simp only [as', and_self, ↓reduceIte]
            exact ⟨fun ch => ⟨fun _ => exists_append_old ((hm.1 ch).1 (by have := ch.isLt; omega)),
                fun _ => exists_append_old ((hm.1 ch).2.1 (by have := ch.isLt; omega)),
                fun _ h => by unfold a2aBarThresh at hv_ge; have := ch.isLt; omega,
                fun hne => uniq_append_ne ((hm.1 ch).2.2.2 hne) (by intro h; dsimp only [occ] at h; cases h)⟩,
              fun _ => ⟨c.history.length, getElem?_append_new _ _⟩,
              fun h => by omega, uniq_append_fresh (hm.2.2.1 hlt_th)⟩
          · have hne_ag : a2aAgent G r pid ≠ a2aAgent G r₀ pid₀ := fun h => by obtain ⟨rfl, rfl⟩ := a2aAgent_inj h; exact heq ⟨rfl, rfl⟩
            simp only [as', heq, ↓reduceIte]
            exact a2aMilestones_append inv (ext := [occ])
              (fun _ _ y hy h => by simp at hy; subst hy; dsimp only [occ] at h; cases h)
              (fun y hy h => by simp at hy; subst hy; exact hne_ag (Occurrence.issued.inj h).1.symm)
        zeroMilestones := fun r => by
          rw [hfin_hist]
          have hbase := a2aZeroMilestones_append inv (r := r) (ext := [occ]) (fun y hy h => by simp at hy; subst hy; dsimp only [occ] at h; cases h)
          dsimp only [as']; split
          · rename_i heq; obtain ⟨rfl, hp⟩ := heq
            have hv0 : vNew ≤ a2aBarThresh G + 2 := by dsimp only [vNew]; split <;> [omega; simp [congrArg Fin.val hp.symm]]
            exact ⟨fun h => by omega, fun _ => hbase.2.1 (by rw [hp]; unfold a2aEndStage a2aHostSumStage; omega), hbase.2.2⟩
          · exact hbase
        histClass := fun i x hix => by
          rw [hfin_hist] at hix ⊢
          rcases getElem?_append_some_iff.mp hix with ⟨hlt, h1⟩ | ⟨rfl, rfl⟩
          · exact (inv.histClass i x h1).append hlt
          · refine Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨r₀, pid₀, rfl, fun ch => ?_⟩))))))
            obtain ⟨iSc, hiSc⟩ := ((inv.a2aMilestones r₀ pid₀).1 ch).2.1 (by have := ch.isLt; omega)
            have hiSc_lt := (List.getElem?_eq_some_iff.mp hiSc).1
            exact ⟨iSc, hiSc_lt, by rw [getElem?_append_old hiSc_lt]; exact hiSc⟩
        gemmVal := fun r seg t slot ch cl h1 => by
          rw [hfin_mem, hcell_ne _ (fun h => by have := congrArg Addr.region h; simp [gemmAddr, a2aBarCntAddr] at this)]
          exact inv.gemmVal r seg t slot ch cl h1
        symmVal := fun r pid ch peer t cl hown hge => by
          rw [hfin_mem, hcell_ne _ (fun h => by have := congrArg Addr.region h; simp [symmBufAddr, a2aBarCntAddr] at this)]
          apply inv.symmVal r pid ch peer t cl hown
          dsimp only [as'] at hge; split at hge
          · rename_i heq; obtain ⟨rfl, rfl⟩ := heq; have := ch.isLt; omega
          · exact hge
        outVal := fun r t ch cl hge => by
          rw [hfin_mem, hcell_ne _ (fun h => by have := congrArg Addr.region h; simp [outAddr, a2aBarCntAddr] at this)]
          apply inv.outVal r t ch cl
          dsimp only [as'] at hge; split at hge
          · omega
          · exact hge
        frame := fun p hna => by
          rw [hfin_mem, hcell_ne _ (fun h => hna (Or.inr (Or.inl ⟨r₀, h⟩)))]; exact inv.frame p hna }⟩
  · -- A2A Fire BarSetFlag (barThresh + 1 → barThresh + 2 if pid₀ = 0, else doneStage)
    obtain ⟨mem', pend', vret, fstep, hfin, hvs⟩ := singleton_fireGroup_inv events
    cases fstep with
    | bump _ _ old _ =>
      let mem' := w.put c.mem (a2aBarFlagAddr G r₀) (.of .nat 1)
      have hcell_ne : ∀ a, a ≠ a2aBarFlagAddr G r₀ → mem'.cell a = c.mem.cell a := fun a hne => w.read_other c.mem _ a _ hne
      have hcell_self : mem'.cell (a2aBarFlagAddr G r₀) = .of .nat 1 := w.read_same _ _ _
      rcases inv.barState r₀ with ⟨_, hgap, _⟩ | ⟨hdone0, pidLast0, hoth0, hmc0, ⟨iLast0, hiL0, hallL0⟩, hfl0⟩
      · have := hgap pid₀; omega
      have hpid_eq : pid₀ = pidLast0 := by by_contra hne; have := hoth0 pid₀ hne; omega
      subst hpid_eq
      rcases hfl0 with ⟨_, _, hnb0⟩ | ⟨hge2, _⟩
      swap; · omega
      let vNew := if pid₀.val == 0 then a2aBarThresh G + 2 else a2aDoneStage G
      let as' := fun r pid => if r = r₀ ∧ pid = pid₀ then vNew else as r pid
      let occ := Occurrence.issued (a2aAgent G r₀ pid₀) (a2aBarSetEm G r₀ pid₀)
      have hfin_hist : final.history = c.history ++ [occ] := by rw [hfin]
      have hfin_mem : final.mem = mem' := by rw [hfin]; rfl
      have hfin_pend : final.pending = [] := by rw [hfin]; exact inv.noPending
      have hv_range : a2aBarThresh G + 2 ≤ vNew ∧ vNew < a2aEndStage G := by
        dsimp only [vNew]; unfold a2aEndStage a2aDoneStage a2aHostSumStage; split <;> omega
      have hhext : ∀ p, p.region ≠ ("a2a_grid_flag" : RegionName) → occ.extendsRelease (.word p) := fun p hreg =>
        extendsRelease_issued_ne _ _ _ (fun k m hacc _ => by
          simp [a2aBarSetEm, Event.accesses, Bump.accesses] at hacc
          have := congrArg Addr.region hacc.2.1; simp [a2aBarFlagAddr] at this; exact (hreg this).elim)
      refine ⟨ps, as', {
        noPending := hfin_pend
        otherNone := fun a' hnone => by
          have hne : a' ≠ a2aAgent G r₀ pid₀ := fun h => by subst h; rw [a2aWho?_a2a] at hnone; cases hnone
          simp [Function.update_of_ne hne, inv.otherNone a' hnone]
        psBound := inv.psBound
        asBound := fun r pid => by dsimp only [as']; split <;> [omega; exact inv.asBound r pid]
        nonZeroNoK11 := fun r pid hnz => by
          dsimp only [as']; split
          · rename_i heq; obtain ⟨rfl, rfl⟩ := heq; exact Or.inr (Or.inl (by simp [vNew, hnz]))
          · exact inv.nonZeroNoK11 r pid hnz
        zeroNoDone := fun r => by
          dsimp only [as']; split
          · rename_i heq; obtain ⟨rfl, hp⟩ := heq
            have hz : pid₀.val = 0 := by rw [← hp]
            unfold a2aDoneStage a2aHostSumStage; simp [vNew, hz]; omega
          · exact inv.zeroNoDone r
        prodPC := fun r ch p => by simp [Function.update_of_ne (prodAgent_ne_a2aAgent r ch p r₀ pid₀), inv.prodPC r ch p]
        a2aPC := fun r pid => by
          by_cases heq : r = r₀ ∧ pid = pid₀
          · obtain ⟨rfl, rfl⟩ := heq
            by_cases hz : pid.val = 0
            · simp only [as', and_self, ↓reduceIte, Function.update_self, vNew, beq_iff_eq, hz, ↓reduceIte]
              exact (a2aCursorAt_barWait G r pid).symm
            · simp only [as', and_self, ↓reduceIte, Function.update_self, vNew, beq_iff_eq, hz, ↓reduceIte]
              exact (a2aCursorAt_done G r pid).symm
          · have hne : a2aAgent G r pid ≠ a2aAgent G r₀ pid₀ := fun h => by obtain ⟨rfl, rfl⟩ := a2aAgent_inj h; exact heq ⟨rfl, rfl⟩
            simp [as', heq, Function.update_of_ne hne, inv.a2aPC r pid]
        prodState := fun r ch => by
          rw [hfin_hist, hfin_mem]
          exact a2aProdState_unchanged inv (ext := [occ]) (fun _ => rfl)
            (hcell_ne _ (fun h => by have := congrArg Addr.region h; simp [cntAddr, a2aBarFlagAddr] at this))
            (hcell_ne _ (fun h => by have := congrArg Addr.region h; simp [flagAddr, a2aBarFlagAddr] at this))
            (fun y hy => by simp at hy; subst hy; exact hhext _ (by simp [cntAddr]))
            (fun y hy _ h => by simp at hy; subst hy; exact prodAgent_ne_a2aAgent r ch _ r₀ pid₀ (Occurrence.issued.inj h).1.symm)
        prodMilestones := fun r ch p => by
          rw [hfin_hist]
          exact a2aProdMilestones_append inv (ext := [occ])
            (fun _ y hy h => by simp at hy; subst hy; dsimp only [occ] at h; cases h)
            (fun y hy h => by simp at hy; subst hy; exact prodAgent_ne_a2aAgent r ch p r₀ pid₀ (Occurrence.issued.inj h).1.symm)
            (fun y hy h => by simp at hy; subst hy; dsimp only [occ] at h; cases h)
        barState := fun r => by
          rw [hfin_hist, hfin_mem]
          by_cases hr : r = r₀
          · subst hr
            have hfilt : (Finset.univ.filter fun pid : Fin G.numA2ACtas => a2aBarThresh G ≤ as' r pid) =
                Finset.univ.filter fun pid : Fin G.numA2ACtas => a2aBarThresh G ≤ as r pid := by
              congr 1; funext pid; dsimp only [as']; by_cases hp : pid = pid₀
              · subst hp; simp [show a2aBarThresh G ≤ vNew by omega, show a2aBarThresh G ≤ as r pid by omega]
              · simp [hp]
            dsimp only; rw [hfilt, hcell_self, hcell_ne _ (fun h => by have := congrArg Addr.region h; simp [a2aBarCntAddr, a2aBarFlagAddr] at this)]
            have hiL_lt := (List.getElem?_eq_some_iff.mp hiL0).1
            refine Or.inr ⟨hdone0, pid₀, fun pid hne => by simp [as', hne]; exact hoth0 pid hne, hmc0,
              ⟨iLast0, by rw [getElem?_append_old hiL_lt]; exact hiL0, fun pid' =>
                let ⟨j, hjle, hj⟩ := hallL0 pid'; ⟨j, hjle, by rw [getElem?_append_old (Nat.lt_of_le_of_lt hjle hiL_lt)]; exact hj⟩⟩,
              Or.inr ⟨by simp [as', hv_range.1], rfl, c.history.length, getElem?_append_new _ _, fun pid k hk => by
                rcases getElem?_append_some_iff.mp hk with ⟨_, h1⟩ | ⟨rfl, _⟩; exact (hnb0 pid k h1).elim; rfl⟩⟩
          · exact a2aBarState_unchanged inv (as' := as') (ext := [occ])
              (fun pid => by dsimp only [as']; simp [hr]) (fun pid => by dsimp only [as']; simp [hr])
              (hcell_ne _ (fun h => by have := congrArg Addr.region h; simp [a2aBarCntAddr, a2aBarFlagAddr] at this))
              (hcell_ne _ (fun h => hr (a2aBarFlagAddr_inj h)))
              (fun y hy _ h => by simp at hy; subst hy; exact hr (a2aAgent_inj (Occurrence.issued.inj h).1).1.symm)
        k11State := fun dst src => by
          rw [hfin_hist, hfin_mem]
          have hv0 : pid₀.val = 0 → vNew = a2aBarThresh G + 2 := fun hz => by simp [vNew, hz]
          exact a2aK11State_unchanged inv (as' := as') (ext := [occ])
            (by
              dsimp only [as']; split
              · rename_i h; obtain ⟨rfl, hp⟩ := h; rw [hv0 (congrArg Fin.val hp.symm), hp]; omega
              · exact Iff.rfl)
            (by
              dsimp only [as']; split
              · rename_i h; obtain ⟨rfl, hp⟩ := h; rw [hv0 (congrArg Fin.val hp.symm), hp]; omega
              · exact Iff.rfl)
            (hcell_ne _ (fun h => by have := congrArg Addr.region h; simp [k11Addr, a2aBarFlagAddr] at this))
            (fun y hy => by simp at hy; subst hy; exact hhext _ (by simp [k11Addr]))
            (fun y hy h => by simp at hy; subst hy; dsimp only [occ] at h; simp [Occurrence.issued.injEq, a2aBarSetEm, k11SetTail] at h)
        a2aMilestones := fun r pid => by
          rw [hfin_hist]
          have hbase := a2aMilestones_append inv (r := r) (pid := pid) (ext := [occ])
            (fun _ _ y hy h => by simp at hy; subst hy; dsimp only [occ] at h; cases h)
            (fun y hy h => by simp at hy; subst hy; dsimp only [occ] at h; simp [Occurrence.issued.injEq, a2aBarSetEm, a2aBarAddEm] at h)
          by_cases heq : r = r₀ ∧ pid = pid₀
          · obtain ⟨rfl, rfl⟩ := heq; simp only [as', and_self, ↓reduceIte]
            exact ⟨fun ch => ⟨fun _ => (hbase.1 ch).1 (by unfold a2aBarThresh at has0; have := ch.isLt; omega),
                fun _ => (hbase.1 ch).2.1 (by unfold a2aBarThresh at has0; have := ch.isLt; omega),
                fun _ h => by unfold a2aBarThresh at hv_range; have := ch.isLt; omega, (hbase.1 ch).2.2.2⟩,
              fun _ => hbase.2.1 (by omega), fun h => by omega, hbase.2.2.2⟩
          · simp only [as', heq, ↓reduceIte]; exact hbase
        zeroMilestones := fun r => by
          rw [hfin_hist]
          have hbase := a2aZeroMilestones_append inv (r := r) (ext := [occ]) (fun y hy h => by simp at hy; subst hy; dsimp only [occ] at h; cases h)
          dsimp only [as']; split
          · rename_i heq; obtain ⟨rfl, hp⟩ := heq
            have hv0 : vNew = a2aBarThresh G + 2 := by simp [vNew, congrArg Fin.val hp.symm]
            rw [hv0]; exact ⟨fun h => by omega, fun _ => hbase.2.1 (by rw [hp]; unfold a2aEndStage a2aHostSumStage; omega), hbase.2.2⟩
          · exact hbase
        histClass := fun i x hix => by
          rw [hfin_hist] at hix ⊢
          rcases getElem?_append_some_iff.mp hix with ⟨hlt, h1⟩ | ⟨rfl, rfl⟩
          · exact (inv.histClass i x h1).append hlt
          · have hiL_lt := (List.getElem?_eq_some_iff.mp hiL0).1
            exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨r₀, pid₀, rfl, iLast0, hiL_lt,
              by rw [getElem?_append_old hiL_lt]; exact hiL0, fun pid' =>
                let ⟨j, hjle, hj⟩ := hallL0 pid'; ⟨j, hjle, by rw [getElem?_append_old (Nat.lt_of_le_of_lt hjle hiL_lt)]; exact hj⟩⟩)))))))
        gemmVal := fun r seg t slot ch cl h1 => by
          rw [hfin_mem, hcell_ne _ (fun h => by have := congrArg Addr.region h; simp [gemmAddr, a2aBarFlagAddr] at this)]
          exact inv.gemmVal r seg t slot ch cl h1
        symmVal := fun r pid ch peer t cl hown hge => by
          rw [hfin_mem, hcell_ne _ (fun h => by have := congrArg Addr.region h; simp [symmBufAddr, a2aBarFlagAddr] at this)]
          apply inv.symmVal r pid ch peer t cl hown
          dsimp only [as'] at hge; split at hge
          · rename_i heq; obtain ⟨rfl, rfl⟩ := heq; unfold a2aBarThresh at has0; have := ch.isLt; omega
          · exact hge
        outVal := fun r t ch cl hge => by
          rw [hfin_mem, hcell_ne _ (fun h => by have := congrArg Addr.region h; simp [outAddr, a2aBarFlagAddr] at this)]
          apply inv.outVal r t ch cl
          dsimp only [as'] at hge; split at hge
          · omega
          · exact hge
        frame := fun p hna => by
          rw [hfin_mem, hcell_ne _ (fun h => hna (Or.inr (Or.inr ⟨r₀, h⟩)))]; exact inv.frame p hna }⟩
  · -- A2A Fire BarWait (barThresh + 3 → barThresh + 4, pid₀ = 0 only!)
    have hpid0 : pid₀ = ⟨0, G.hA2ACtas⟩ := Fin.ext (by
      by_contra hnz; rcases inv.nonZeroNoK11 r₀ pid₀ hnz with h1 | h2 | h3
      · omega
      · unfold a2aDoneStage a2aHostSumStage at h2; omega
      · unfold a2aEndStage a2aHostSumStage at h3; omega)
    subst hpid0
    obtain ⟨mem', pend', vret, fstep, hfin, hvs⟩ := singleton_fireGroup_inv events
    cases fstep with
    | wait _ _ _ _ _ old hread hen =>
      have hold1 : old = 1 := by simp [Cmp.holds] at hen; exact hen
      have hfl1 : c.mem.cell (a2aBarFlagAddr G r₀) = .of .nat 1 := by rw [hold1] at hread; exact memCell_eq_of_readAs_nat hread
      obtain ⟨_, pidLast, iBar, hiBar⟩ := a2a_all_bar_of_barFlag_one inv hfl1
      let as' := fun r pid => if r = r₀ ∧ pid = ⟨0, G.hA2ACtas⟩ then a2aBarThresh G + 4 else as r pid
      let occ := Occurrence.issued (a2aAgent G r₀ ⟨0, G.hA2ACtas⟩) (a2aBarWaitEm G r₀ ⟨0, G.hA2ACtas⟩)
      have hfin_hist : final.history = c.history ++ [occ] := by rw [hfin]
      have hfin_mem : final.mem = c.mem := by rw [hfin]
      have hfin_pend : final.pending = [] := by rw [hfin]; exact inv.noPending
      have hhext : ∀ p, occ.extendsRelease (.word p) := fun p =>
        extendsRelease_issued_ne _ _ _ (fun k m hacc hw => by
          simp only [a2aBarWaitEm, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
          rw [hacc.1] at hw; cases hw)
      refine ⟨ps, as', {
        noPending := hfin_pend
        otherNone := fun a' hnone => by
          have hne : a' ≠ a2aAgent G r₀ ⟨0, G.hA2ACtas⟩ := fun h => by subst h; rw [a2aWho?_a2a] at hnone; cases hnone
          simp [Function.update_of_ne hne, inv.otherNone a' hnone]
        psBound := inv.psBound
        asBound := fun r pid => by dsimp only [as']; split <;> [unfold a2aEndStage a2aHostSumStage; exact inv.asBound r pid]; omega
        nonZeroNoK11 := fun r pid hnz => by
          dsimp only [as']; split
          · rename_i heq; obtain ⟨_, hp⟩ := heq; exact (hnz (by rw [hp])).elim
          · exact inv.nonZeroNoK11 r pid hnz
        zeroNoDone := fun r => by dsimp only [as']; split <;> [unfold a2aDoneStage a2aHostSumStage; exact inv.zeroNoDone r]; omega
        prodPC := fun r ch p => by simp [Function.update_of_ne (prodAgent_ne_a2aAgent r ch p r₀ ⟨0, G.hA2ACtas⟩), inv.prodPC r ch p]
        a2aPC := fun r pid => by
          by_cases heq : r = r₀ ∧ pid = ⟨0, G.hA2ACtas⟩
          · obtain ⟨rfl, rfl⟩ := heq
            simp only [as', and_self, ↓reduceIte, Function.update_self]
            have h0 := a2aCursorAt_k11Set G r ⟨0, G.hA2ACtas⟩ ⟨0, G.numRanks_pos⟩
            simpa using h0.symm
          · have hne : a2aAgent G r pid ≠ a2aAgent G r₀ ⟨0, G.hA2ACtas⟩ := fun h => by obtain ⟨rfl, rfl⟩ := a2aAgent_inj h; exact heq ⟨rfl, rfl⟩
            simp [as', heq, Function.update_of_ne hne, inv.a2aPC r pid]
        prodState := fun r ch => by
          rw [hfin_hist, hfin_mem]
          exact a2aProdState_unchanged inv (ext := [occ]) (fun _ => rfl) rfl rfl
            (fun y hy => by simp at hy; subst hy; exact hhext _)
            (fun y hy _ h => by simp at hy; subst hy; exact prodAgent_ne_a2aAgent r ch _ r₀ ⟨0, G.hA2ACtas⟩ (Occurrence.issued.inj h).1.symm)
        prodMilestones := fun r ch p => by
          rw [hfin_hist]
          exact a2aProdMilestones_append inv (ext := [occ])
            (fun _ y hy h => by simp at hy; subst hy; dsimp only [occ] at h; cases h)
            (fun y hy h => by simp at hy; subst hy; exact prodAgent_ne_a2aAgent r ch p r₀ ⟨0, G.hA2ACtas⟩ (Occurrence.issued.inj h).1.symm)
            (fun y hy h => by simp at hy; subst hy; dsimp only [occ] at h; cases h)
        barState := fun r => by
          rw [hfin_hist, hfin_mem]
          exact a2aBarState_unchanged inv (as' := as') (ext := [occ])
            (fun pid => by
              dsimp only [as']; split
              · rename_i h; obtain ⟨rfl, rfl⟩ := h; omega
              · exact Iff.rfl)
            (fun pid => by
              dsimp only [as']; split
              · rename_i h; obtain ⟨rfl, rfl⟩ := h; omega
              · exact Iff.rfl)
            rfl rfl (fun y hy _ h => by simp at hy; subst hy; dsimp only [occ] at h; simp [Occurrence.issued.injEq, a2aBarWaitEm, a2aBarSetEm] at h)
        k11State := fun dst src => by
          rw [hfin_hist, hfin_mem]
          exact a2aK11State_unchanged inv (as' := as') (ext := [occ])
            (by
              dsimp only [as']; split
              · rename_i h; obtain ⟨rfl, _⟩ := h; omega
              · exact Iff.rfl)
            (by
              dsimp only [as']; split
              · rename_i h; obtain ⟨rfl, _⟩ := h; omega
              · exact Iff.rfl)
            rfl (fun y hy => by simp at hy; subst hy; exact hhext _)
            (fun y hy h => by simp at hy; subst hy; dsimp only [occ] at h; simp [Occurrence.issued.injEq, a2aBarWaitEm, k11SetTail] at h)
        a2aMilestones := fun r pid => by
          rw [hfin_hist]
          have hbase := a2aMilestones_append inv (r := r) (pid := pid) (ext := [occ])
            (fun _ _ y hy h => by simp at hy; subst hy; dsimp only [occ] at h; cases h)
            (fun y hy h => by simp at hy; subst hy; dsimp only [occ] at h; simp [Occurrence.issued.injEq, a2aBarWaitEm, a2aBarAddEm] at h)
          by_cases heq : r = r₀ ∧ pid = ⟨0, G.hA2ACtas⟩
          · obtain ⟨rfl, rfl⟩ := heq; simp only [as', and_self, ↓reduceIte]
            exact ⟨fun ch => ⟨fun _ => (hbase.1 ch).1 (by unfold a2aBarThresh at has0; have := ch.isLt; omega),
                fun _ => (hbase.1 ch).2.1 (by unfold a2aBarThresh at has0; have := ch.isLt; omega),
                fun _ h => by unfold a2aBarThresh at h; have := ch.isLt; omega, (hbase.1 ch).2.2.2⟩,
              fun _ => hbase.2.1 (by omega), fun h => by omega, hbase.2.2.2⟩
          · simp only [as', heq, ↓reduceIte]; exact hbase
        zeroMilestones := fun r => by
          rw [hfin_hist]
          have hbase := a2aZeroMilestones_append inv (r := r) (ext := [occ]) (fun y hy h => by simp at hy; subst hy; dsimp only [occ] at h; cases h)
          by_cases hr : r = r₀
          · subst hr; simp only [as', and_self, ↓reduceIte]
            exact ⟨fun _ => ⟨c.history.length, getElem?_append_new _ _⟩,
              fun _ => hbase.2.1 (by unfold a2aEndStage a2aHostSumStage; omega), hbase.2.2⟩
          · simp only [as', hr, false_and, ↓reduceIte]; exact hbase
        histClass := fun i x hix => by
          rw [hfin_hist] at hix ⊢
          rcases getElem?_append_some_iff.mp hix with ⟨hlt, h1⟩ | ⟨rfl, rfl⟩
          · exact (inv.histClass i x h1).append hlt
          · have hiB_lt := (List.getElem?_eq_some_iff.mp hiBar).1
            exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨r₀, rfl, pidLast, iBar, hiB_lt, by rw [getElem?_append_old hiB_lt]; exact hiBar⟩))))))))
        gemmVal := by rw [hfin_mem]; exact inv.gemmVal
        symmVal := fun r pid ch peer t cl hown hge => by
          rw [hfin_mem]; apply inv.symmVal r pid ch peer t cl hown
          dsimp only [as'] at hge; split at hge
          · rename_i heq; obtain ⟨rfl, rfl⟩ := heq; unfold a2aBarThresh at has0; have := ch.isLt; omega
          · exact hge
        outVal := fun r t ch cl hge => by
          rw [hfin_mem]; apply inv.outVal r t ch cl
          dsimp only [as'] at hge; split at hge
          · unfold a2aEndStage a2aHostSumStage at hge; omega
          · exact hge
        frame := by rw [hfin_mem]; exact inv.frame }⟩
  · -- A2A Fire K11Set q₀ (2-event CAS: wait 0, set 1 on k11Addr q₀ r₀, pid₀ = 0 only!)
    have hpid0 : pid₀ = ⟨0, G.hA2ACtas⟩ := Fin.ext (by
      by_contra hnz; rcases inv.nonZeroNoK11 r₀ pid₀ hnz with h1 | h2 | h3
      · omega
      · unfold a2aDoneStage a2aHostSumStage at h2; have := q₀.isLt; omega
      · unfold a2aEndStage a2aHostSumStage at h3; have := q₀.isLt; omega)
    subst hpid0
    obtain ⟨mem₁, pend₁, v₁, mem₂, pend₂, v₂, f1, f2, hfin, hvs⟩ := cas_fireGroup_inv events
    cases f1 with
    | wait _ _ _ _ _ old₁ _ _ =>
      cases f2 with
      | bump _ _ old₂ _ =>
        let mem' := w.put c.mem (G.k11Addr q₀ r₀) (.of .nat 1)
        have hcell_ne : ∀ a, a ≠ G.k11Addr q₀ r₀ → mem'.cell a = c.mem.cell a := fun a hne => w.read_other c.mem _ a _ hne
        have hcell_self : mem'.cell (G.k11Addr q₀ r₀) = .of .nat 1 := w.read_same _ _ _
        let vNew := a2aBarThresh G + 4 + 2 * q₀.val + 2
        let as' := fun r pid => if r = r₀ ∧ pid = ⟨0, G.hA2ACtas⟩ then vNew else as r pid
        let occ1 := Occurrence.issued (a2aAgent G r₀ ⟨0, G.hA2ACtas⟩) (k11SetHead G r₀ ⟨0, G.hA2ACtas⟩ q₀)
        let occ2 := Occurrence.issued (a2aAgent G r₀ ⟨0, G.hA2ACtas⟩) (k11SetTail G r₀ ⟨0, G.hA2ACtas⟩ q₀)
        have hfin_hist : final.history = c.history ++ [occ1, occ2] := by rw [hfin]
        have hfin_mem : final.mem = mem' := by rw [hfin]; rfl
        have hfin_pend : final.pending = [] := by rw [hfin]; exact inv.noPending
        have hhext1 : ∀ p, occ1.extendsRelease (.word p) := fun p =>
          extendsRelease_issued_ne _ _ _ (fun k m hacc hw => by
            simp only [k11SetHead, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
            rw [hacc.1] at hw; cases hw)
        have hhext2 : ∀ p, p ≠ G.k11Addr q₀ r₀ → occ2.extendsRelease (.word p) := fun p hne =>
          extendsRelease_issued_ne _ _ _ (fun k m hacc _ => by
            simp only [k11SetTail, Event.accesses, Bump.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
            exact (hne hacc.2.1).elim)
        have hnot_clr0 : ¬ a2aBarThresh G + 4 + 2 * G.numRanks + 2 * r₀.val + 2 ≤ as q₀ ⟨0, G.hA2ACtas⟩ := by
          intro hcl; have hst := (inv.k11State q₀ r₀).1 hcl; omega
        have hnoset0 := (inv.k11State q₀ r₀).2.2.2.1 (by omega)
        refine ⟨ps, as', {
          noPending := hfin_pend
          otherNone := fun a' hnone => by
            have hne : a' ≠ a2aAgent G r₀ ⟨0, G.hA2ACtas⟩ := fun h => by subst h; rw [a2aWho?_a2a] at hnone; cases hnone
            simp [Function.update_of_ne hne, inv.otherNone a' hnone]
          psBound := inv.psBound
          asBound := fun r pid => by dsimp only [as', vNew]; split <;> [unfold a2aEndStage a2aHostSumStage; exact inv.asBound r pid]; have := q₀.isLt; omega
          nonZeroNoK11 := fun r pid hnz => by
            dsimp only [as']; split
            · rename_i heq; obtain ⟨_, hp⟩ := heq; exact (hnz (by rw [hp])).elim
            · exact inv.nonZeroNoK11 r pid hnz
          zeroNoDone := fun r => by dsimp only [as', vNew]; split <;> [unfold a2aDoneStage a2aHostSumStage; exact inv.zeroNoDone r]; have := q₀.isLt; omega
          prodPC := fun r ch p => by simp [Function.update_of_ne (prodAgent_ne_a2aAgent r ch p r₀ ⟨0, G.hA2ACtas⟩), inv.prodPC r ch p]
          a2aPC := fun r pid => by
            by_cases heq : r = r₀ ∧ pid = ⟨0, G.hA2ACtas⟩
            · obtain ⟨rfl, rfl⟩ := heq
              simp only [as', and_self, ↓reduceIte, Function.update_self, vNew, a2aNextK11SetPC]
              by_cases hq : q₀.val + 1 < G.numRanks
              · simp only [hq, ↓reduceDIte]
                have heq2 : a2aBarThresh G + 4 + 2 * q₀.val + 2 = a2aBarThresh G + 4 + 2 * (q₀.val + 1) := by omega
                rw [heq2]; exact (a2aCursorAt_k11Set G r ⟨0, G.hA2ACtas⟩ ⟨q₀.val + 1, hq⟩).symm
              · simp only [hq, ↓reduceDIte]
                have heq2 : a2aBarThresh G + 4 + 2 * q₀.val + 2 = a2aBarThresh G + 4 + 2 * G.numRanks + 2 * 0 := by have := q₀.isLt; omega
                rw [heq2]; exact (a2aCursorAt_k11Clr G r ⟨0, G.hA2ACtas⟩ ⟨0, G.numRanks_pos⟩).symm
            · have hne : a2aAgent G r pid ≠ a2aAgent G r₀ ⟨0, G.hA2ACtas⟩ := fun h => by obtain ⟨rfl, rfl⟩ := a2aAgent_inj h; exact heq ⟨rfl, rfl⟩
              simp [as', heq, Function.update_of_ne hne, inv.a2aPC r pid]
          prodState := fun r ch => by
            rw [hfin_hist, hfin_mem]
            exact a2aProdState_unchanged inv (ext := [occ1, occ2]) (fun _ => rfl)
              (hcell_ne _ (fun h => by have := congrArg Addr.region h; simp [cntAddr, k11Addr] at this))
              (hcell_ne _ (fun h => by have := congrArg Addr.region h; simp [flagAddr, k11Addr] at this))
              (fun y hy => by simp at hy; rcases hy with rfl | rfl; exact hhext1 _; exact hhext2 _ (fun h => by have := congrArg Addr.region h; simp [cntAddr, k11Addr] at this))
              (fun y hy _ h => by simp at hy; rcases hy with rfl | rfl <;> exact prodAgent_ne_a2aAgent r ch _ r₀ ⟨0, G.hA2ACtas⟩ (Occurrence.issued.inj h).1.symm)
          prodMilestones := fun r ch p => by
            rw [hfin_hist]
            exact a2aProdMilestones_append inv (ext := [occ1, occ2])
              (fun _ y hy h => by simp at hy; rcases hy with rfl | rfl <;> (dsimp only [occ1, occ2] at h; cases h))
              (fun y hy h => by simp at hy; rcases hy with rfl | rfl <;> exact prodAgent_ne_a2aAgent r ch p r₀ ⟨0, G.hA2ACtas⟩ (Occurrence.issued.inj h).1.symm)
              (fun y hy h => by simp at hy; rcases hy with rfl | rfl <;> (dsimp only [occ1, occ2] at h; cases h))
          barState := fun r => by
            rw [hfin_hist, hfin_mem]
            exact a2aBarState_unchanged inv (as' := as') (ext := [occ1, occ2])
              (fun pid => by
                dsimp only [as', vNew]; split
                · rename_i h; obtain ⟨rfl, rfl⟩ := h; omega
                · exact Iff.rfl)
              (fun pid => by
                dsimp only [as', vNew]; split
                · rename_i h; obtain ⟨rfl, rfl⟩ := h; omega
                · exact Iff.rfl)
              (hcell_ne _ (fun h => by have := congrArg Addr.region h; simp [a2aBarCntAddr, k11Addr] at this))
              (hcell_ne _ (fun h => by have := congrArg Addr.region h; simp [a2aBarFlagAddr, k11Addr] at this))
              (fun y hy _ h => by simp at hy; rcases hy with rfl | rfl <;> (dsimp only [occ1, occ2] at h; simp [Occurrence.issued.injEq, k11SetHead, k11SetTail, a2aBarSetEm] at h))
          k11State := fun dst src => by
            rw [hfin_hist, hfin_mem]
            by_cases hds : dst = q₀ ∧ src = r₀
            · obtain ⟨rfl, rfl⟩ := hds; dsimp only
              have hclr_false : ¬ a2aBarThresh G + 4 + 2 * G.numRanks + 2 * src.val + 2 ≤ as' dst ⟨0, G.hA2ACtas⟩ := by
                dsimp only [as', vNew]; split
                · have := dst.isLt; omega
                · exact hnot_clr0
              have hset_true : a2aBarThresh G + 4 + 2 * dst.val + 2 ≤ as' src ⟨0, G.hA2ACtas⟩ := by simp [as', vNew]
              refine ⟨fun _ => hset_true, by simp [hset_true, hclr_false, hcell_self],
                fun _ => ⟨c.history.length + 1, by simp [occ2], fun k hk => by
                  rcases getElem?_append2_some_iff.mp hk with ⟨_, h1⟩ | ⟨_, h2⟩ | ⟨rfl, _⟩
                  · exact (hnoset0 k h1).elim
                  · dsimp only [occ1] at h2; simp [Occurrence.issued.injEq, k11SetHead, k11SetTail] at h2
                  · rfl,
                fun _ k y hgt hky => by
                  rcases getElem?_append2_some_iff.mp hky with ⟨hlt, _⟩ | ⟨heq, _⟩ | ⟨heq, _⟩ <;> omega⟩,
                fun hns => (hns hset_true).elim, fun hc => (hclr_false hc).elim⟩
            · have hne_k11 : G.k11Addr dst src ≠ G.k11Addr q₀ r₀ := fun h => by
                obtain ⟨rfl, rfl⟩ := G.k11Addr_inj h; exact hds ⟨rfl, rfl⟩
              exact a2aK11State_unchanged inv (as' := as') (ext := [occ1, occ2])
                (by
                  dsimp only [as', vNew]; split
                  · rename_i h; obtain ⟨rfl, _⟩ := h; have hne_d : dst.val ≠ q₀.val := Fin.val_ne_of_ne (fun h' => hds ⟨h', rfl⟩); omega
                  · exact Iff.rfl)
                (by
                  dsimp only [as', vNew]; split
                  · rename_i h; obtain ⟨rfl, _⟩ := h; have := q₀.isLt; omega
                  · exact Iff.rfl)
                (hcell_ne _ hne_k11)
                (fun y hy => by simp at hy; rcases hy with rfl | rfl; exact hhext1 _; exact hhext2 _ hne_k11)
                (fun y hy h => by
                  simp at hy; rcases hy with rfl | rfl
                  · dsimp only [occ1] at h; simp [Occurrence.issued.injEq, k11SetHead, k11SetTail] at h
                  · dsimp only [occ2] at h; obtain ⟨ha, he⟩ := Occurrence.issued.inj h
                    have hev := congrArg Emission.event he
                    simp only [k11SetTail, Event.bump.injEq, Bump.mk.injEq, Counter.word.injEq] at hev
                    exact hne_k11 hev.1.symm)
          a2aMilestones := fun r pid => by
            rw [hfin_hist]
            have hbase := a2aMilestones_append inv (r := r) (pid := pid) (ext := [occ1, occ2])
              (fun _ _ y hy h => by simp at hy; rcases hy with rfl | rfl <;> (dsimp only [occ1, occ2] at h; cases h))
              (fun y hy h => by simp at hy; rcases hy with rfl | rfl <;> (dsimp only [occ1, occ2] at h; simp [Occurrence.issued.injEq, k11SetHead, k11SetTail, a2aBarAddEm] at h))
            by_cases heq : r = r₀ ∧ pid = ⟨0, G.hA2ACtas⟩
            · obtain ⟨rfl, rfl⟩ := heq; simp only [as', and_self, ↓reduceIte, vNew]
              exact ⟨fun ch => ⟨fun _ => (hbase.1 ch).1 (by unfold a2aBarThresh at has0; have := ch.isLt; omega),
                  fun _ => (hbase.1 ch).2.1 (by unfold a2aBarThresh at has0; have := ch.isLt; omega),
                  fun _ h => by unfold a2aBarThresh at h; have := ch.isLt; omega, (hbase.1 ch).2.2.2⟩,
                fun _ => hbase.2.1 (by omega), fun h => by omega, hbase.2.2.2⟩
            · simp only [as', heq, ↓reduceIte]; exact hbase
          zeroMilestones := fun r => by
            rw [hfin_hist]
            have hbase := a2aZeroMilestones_append inv (r := r) (ext := [occ1, occ2])
              (fun y hy h => by simp at hy; rcases hy with rfl | rfl <;> (dsimp only [occ1, occ2] at h; cases h))
            dsimp only [as', vNew]; split
            · rename_i heq; obtain ⟨rfl, _⟩ := heq
              exact ⟨fun _ => hbase.1 (by omega), fun _ => hbase.2.1 (by unfold a2aEndStage a2aHostSumStage; have := q₀.isLt; omega), hbase.2.2⟩
            · exact hbase
          histClass := fun i x hix => by
            rw [hfin_hist] at hix ⊢
            rcases getElem?_append2_some_iff.mp hix with ⟨hlt, h1⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
            · have ha := (inv.histClass i x h1).append (y := occ1) hlt
              have heq2 : c.history ++ [occ1, occ2] = (c.history ++ [occ1]) ++ [occ2] := by simp
              rw [heq2]; exact ha.append (y := occ2) (by simp; omega)
            · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨r₀, q₀, rfl⟩)))))))))
            · obtain ⟨iBW, hiBW⟩ := (inv.zeroMilestones r₀).1 (by omega)
              have hiBW_lt := (List.getElem?_eq_some_iff.mp hiBW).1
              exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl
                ⟨r₀, q₀, rfl, iBW, by omega, by rw [List.getElem?_append_left hiBW_lt]; exact hiBW⟩))))))))))
          gemmVal := fun r seg t slot ch cl h1 => by
            rw [hfin_mem, hcell_ne _ (fun h => by have := congrArg Addr.region h; simp [gemmAddr, k11Addr] at this)]
            exact inv.gemmVal r seg t slot ch cl h1
          symmVal := fun r pid ch peer t cl hown hge => by
            rw [hfin_mem, hcell_ne _ (fun h => by have := congrArg Addr.region h; simp [symmBufAddr, k11Addr] at this)]
            apply inv.symmVal r pid ch peer t cl hown
            dsimp only [as', vNew] at hge; split at hge
            · rename_i heq; obtain ⟨rfl, rfl⟩ := heq; unfold a2aBarThresh at has0; have := ch.isLt; omega
            · exact hge
          outVal := fun r t ch cl hge => by
            rw [hfin_mem, hcell_ne _ (fun h => by have := congrArg Addr.region h; simp [outAddr, k11Addr] at this)]
            apply inv.outVal r t ch cl
            dsimp only [as', vNew] at hge; split at hge
            · unfold a2aEndStage a2aHostSumStage at hge; have := q₀.isLt; omega
            · exact hge
          frame := fun p hna => by
            rw [hfin_mem, hcell_ne _ (fun h => hna (Or.inl (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨q₀, r₀, h⟩))))))))]; exact inv.frame p hna }⟩
  · -- A2A Fire K11Clear q₀ (2-event CAS: wait 1, set 0 on k11Addr r₀ q₀, pid₀ = 0 only!)
    have hpid0 : pid₀ = ⟨0, G.hA2ACtas⟩ := Fin.ext (by
      by_contra hnz; rcases inv.nonZeroNoK11 r₀ pid₀ hnz with h1 | h2 | h3
      · omega
      · unfold a2aDoneStage a2aHostSumStage at h2; have := q₀.isLt; omega
      · unfold a2aEndStage a2aHostSumStage at h3; have := q₀.isLt; omega)
    subst hpid0
    obtain ⟨mem₁, pend₁, v₁, mem₂, pend₂, v₂, f1, f2, hfin, hvs⟩ := cas_fireGroup_inv events
    cases f1 with
    | wait _ _ _ _ _ old₁ hread₁ hen₁ =>
      cases f2 with
      | bump _ _ old₂ _ =>
        have hold1 : old₁ = 1 := by simp [Cmp.holds] at hen₁; exact hen₁
        have hk1 : c.mem.cell (G.k11Addr r₀ q₀) = .of .nat 1 := by rw [hold1] at hread₁; exact memCell_eq_of_readAs_nat hread₁
        obtain ⟨_, hmc0, hsetY0, _, _⟩ := inv.k11State r₀ q₀
        have hset0 : a2aBarThresh G + 4 + 2 * r₀.val + 2 ≤ as q₀ ⟨0, G.hA2ACtas⟩ := by
          by_contra hns; simp [hns] at hmc0; rw [hmc0] at hk1; cases hk1
        obtain ⟨iSet0, hiSet0, huniqSet0, hrelSet0⟩ := hsetY0 hset0
        have hiSet0_lt := (List.getElem?_eq_some_iff.mp hiSet0).1
        let mem' := w.put c.mem (G.k11Addr r₀ q₀) (.of .nat 0)
        have hcell_ne : ∀ a, a ≠ G.k11Addr r₀ q₀ → mem'.cell a = c.mem.cell a := fun a hne => w.read_other c.mem _ a _ hne
        have hcell_self : mem'.cell (G.k11Addr r₀ q₀) = .of .nat 0 := w.read_same _ _ _
        let vNew := a2aBarThresh G + 4 + 2 * G.numRanks + 2 * q₀.val + 2
        let as' := fun r pid => if r = r₀ ∧ pid = ⟨0, G.hA2ACtas⟩ then vNew else as r pid
        let occ1 := Occurrence.issued (a2aAgent G r₀ ⟨0, G.hA2ACtas⟩) (k11ClrHead G r₀ ⟨0, G.hA2ACtas⟩ q₀)
        let occ2 := Occurrence.issued (a2aAgent G r₀ ⟨0, G.hA2ACtas⟩) (k11ClrTail G r₀ ⟨0, G.hA2ACtas⟩ q₀)
        have hfin_hist : final.history = c.history ++ [occ1, occ2] := by rw [hfin]
        have hfin_mem : final.mem = mem' := by rw [hfin]; rfl
        have hfin_pend : final.pending = [] := by rw [hfin]; exact inv.noPending
        have hhext1 : ∀ p, occ1.extendsRelease (.word p) := fun p =>
          extendsRelease_issued_ne _ _ _ (fun k m hacc hw => by
            simp only [k11ClrHead, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
            rw [hacc.1] at hw; cases hw)
        have hhext2 : ∀ p, p ≠ G.k11Addr r₀ q₀ → occ2.extendsRelease (.word p) := fun p hne =>
          extendsRelease_issued_ne _ _ _ (fun k m hacc _ => by
            simp only [k11ClrTail, Event.accesses, Bump.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
            exact (hne hacc.2.1).elim)
        refine ⟨ps, as', {
          noPending := hfin_pend
          otherNone := fun a' hnone => by
            have hne : a' ≠ a2aAgent G r₀ ⟨0, G.hA2ACtas⟩ := fun h => by subst h; rw [a2aWho?_a2a] at hnone; cases hnone
            simp [Function.update_of_ne hne, inv.otherNone a' hnone]
          psBound := inv.psBound
          asBound := fun r pid => by dsimp only [as', vNew]; split <;> [unfold a2aEndStage a2aHostSumStage; exact inv.asBound r pid]; have := q₀.isLt; omega
          nonZeroNoK11 := fun r pid hnz => by
            dsimp only [as']; split
            · rename_i heq; obtain ⟨_, hp⟩ := heq; exact (hnz (by rw [hp])).elim
            · exact inv.nonZeroNoK11 r pid hnz
          zeroNoDone := fun r => by dsimp only [as', vNew]; split <;> [unfold a2aDoneStage a2aHostSumStage; exact inv.zeroNoDone r]; have := q₀.isLt; omega
          prodPC := fun r ch p => by simp [Function.update_of_ne (prodAgent_ne_a2aAgent r ch p r₀ ⟨0, G.hA2ACtas⟩), inv.prodPC r ch p]
          a2aPC := fun r pid => by
            by_cases heq : r = r₀ ∧ pid = ⟨0, G.hA2ACtas⟩
            · obtain ⟨rfl, rfl⟩ := heq
              simp only [as', and_self, ↓reduceIte, Function.update_self, vNew, a2aNextK11ClrPC]
              by_cases hq : q₀.val + 1 < G.numRanks
              · simp only [hq, ↓reduceDIte]
                have heq2 : a2aBarThresh G + 4 + 2 * G.numRanks + 2 * q₀.val + 2 = a2aBarThresh G + 4 + 2 * G.numRanks + 2 * (q₀.val + 1) := by omega
                rw [heq2]; exact (a2aCursorAt_k11Clr G r ⟨0, G.hA2ACtas⟩ ⟨q₀.val + 1, hq⟩).symm
              · simp only [hq, ↓reduceDIte]
                have heq2 : a2aBarThresh G + 4 + 2 * G.numRanks + 2 * q₀.val + 2 = a2aHostSumStage G := by unfold a2aHostSumStage; have := q₀.isLt; omega
                rw [heq2]; exact (a2aCursorAt_hostSum G r ⟨0, G.hA2ACtas⟩).symm
            · have hne : a2aAgent G r pid ≠ a2aAgent G r₀ ⟨0, G.hA2ACtas⟩ := fun h => by obtain ⟨rfl, rfl⟩ := a2aAgent_inj h; exact heq ⟨rfl, rfl⟩
              simp [as', heq, Function.update_of_ne hne, inv.a2aPC r pid]
          prodState := fun r ch => by
            rw [hfin_hist, hfin_mem]
            exact a2aProdState_unchanged inv (ext := [occ1, occ2]) (fun _ => rfl)
              (hcell_ne _ (fun h => by have := congrArg Addr.region h; simp [cntAddr, k11Addr] at this))
              (hcell_ne _ (fun h => by have := congrArg Addr.region h; simp [flagAddr, k11Addr] at this))
              (fun y hy => by simp at hy; rcases hy with rfl | rfl; exact hhext1 _; exact hhext2 _ (fun h => by have := congrArg Addr.region h; simp [cntAddr, k11Addr] at this))
              (fun y hy _ h => by simp at hy; rcases hy with rfl | rfl <;> exact prodAgent_ne_a2aAgent r ch _ r₀ ⟨0, G.hA2ACtas⟩ (Occurrence.issued.inj h).1.symm)
          prodMilestones := fun r ch p => by
            rw [hfin_hist]
            exact a2aProdMilestones_append inv (ext := [occ1, occ2])
              (fun _ y hy h => by simp at hy; rcases hy with rfl | rfl <;> (dsimp only [occ1, occ2] at h; cases h))
              (fun y hy h => by simp at hy; rcases hy with rfl | rfl <;> exact prodAgent_ne_a2aAgent r ch p r₀ ⟨0, G.hA2ACtas⟩ (Occurrence.issued.inj h).1.symm)
              (fun y hy h => by simp at hy; rcases hy with rfl | rfl <;> (dsimp only [occ1, occ2] at h; cases h))
          barState := fun r => by
            rw [hfin_hist, hfin_mem]
            exact a2aBarState_unchanged inv (as' := as') (ext := [occ1, occ2])
              (fun pid => by
                dsimp only [as', vNew]; split
                · rename_i h; obtain ⟨rfl, rfl⟩ := h; omega
                · exact Iff.rfl)
              (fun pid => by
                dsimp only [as', vNew]; split
                · rename_i h; obtain ⟨rfl, rfl⟩ := h; omega
                · exact Iff.rfl)
              (hcell_ne _ (fun h => by have := congrArg Addr.region h; simp [a2aBarCntAddr, k11Addr] at this))
              (hcell_ne _ (fun h => by have := congrArg Addr.region h; simp [a2aBarFlagAddr, k11Addr] at this))
              (fun y hy _ h => by simp at hy; rcases hy with rfl | rfl <;> (dsimp only [occ1, occ2] at h; simp [Occurrence.issued.injEq, k11ClrHead, k11ClrTail, a2aBarSetEm] at h))
          k11State := fun dst src => by
            rw [hfin_hist, hfin_mem]
            by_cases hds : dst = r₀ ∧ src = q₀
            · obtain ⟨rfl, rfl⟩ := hds; dsimp only
              have hclr_true : a2aBarThresh G + 4 + 2 * G.numRanks + 2 * src.val + 2 ≤ as' dst ⟨0, G.hA2ACtas⟩ := by simp [as', vNew]
              have hset_true : a2aBarThresh G + 4 + 2 * dst.val + 2 ≤ as' src ⟨0, G.hA2ACtas⟩ := by
                dsimp only [as', vNew]; split
                · have := dst.isLt; omega
                · exact hset0
              refine ⟨fun _ => hset_true, by simp [hclr_true, hcell_self],
                fun _ => ⟨iSet0, by rw [List.getElem?_append_left hiSet0_lt]; exact hiSet0, fun k hk => by
                  rcases getElem?_append2_some_iff.mp hk with ⟨_, h1⟩ | ⟨_, h2⟩ | ⟨_, h3⟩
                  · exact huniqSet0 k h1
                  · dsimp only [occ1] at h2; simp [Occurrence.issued.injEq, k11ClrHead, k11SetTail] at h2
                  · dsimp only [occ2] at h3; simp [Occurrence.issued.injEq, k11ClrTail, k11SetTail] at h3,
                fun hnc => (hnc hclr_true).elim⟩,
                fun hns => (hns hset_true).elim,
                fun _ => ⟨c.history.length, by simp [occ1]⟩⟩
            · have hne_k11 : G.k11Addr dst src ≠ G.k11Addr r₀ q₀ := fun h => by
                obtain ⟨rfl, rfl⟩ := G.k11Addr_inj h; exact hds ⟨rfl, rfl⟩
              exact a2aK11State_unchanged inv (as' := as') (ext := [occ1, occ2])
                (by
                  dsimp only [as', vNew]; split
                  · rename_i h; obtain ⟨rfl, _⟩ := h; have := dst.isLt; omega
                  · exact Iff.rfl)
                (by
                  dsimp only [as', vNew]; split
                  · rename_i h; obtain ⟨rfl, _⟩ := h; have hne_s : src.val ≠ q₀.val := Fin.val_ne_of_ne (fun h' => hds ⟨rfl, h'⟩); omega
                  · exact Iff.rfl)
                (hcell_ne _ hne_k11)
                (fun y hy => by simp at hy; rcases hy with rfl | rfl; exact hhext1 _; exact hhext2 _ hne_k11)
                (fun y hy h => by simp at hy; rcases hy with rfl | rfl <;> (dsimp only [occ1, occ2] at h; simp [Occurrence.issued.injEq, k11ClrHead, k11ClrTail, k11SetTail] at h))
          a2aMilestones := fun r pid => by
            rw [hfin_hist]
            have hbase := a2aMilestones_append inv (r := r) (pid := pid) (ext := [occ1, occ2])
              (fun _ _ y hy h => by simp at hy; rcases hy with rfl | rfl <;> (dsimp only [occ1, occ2] at h; cases h))
              (fun y hy h => by simp at hy; rcases hy with rfl | rfl <;> (dsimp only [occ1, occ2] at h; simp [Occurrence.issued.injEq, k11ClrHead, k11ClrTail, a2aBarAddEm] at h))
            by_cases heq : r = r₀ ∧ pid = ⟨0, G.hA2ACtas⟩
            · obtain ⟨rfl, rfl⟩ := heq; simp only [as', and_self, ↓reduceIte, vNew]
              exact ⟨fun ch => ⟨fun _ => (hbase.1 ch).1 (by unfold a2aBarThresh at has0; have := ch.isLt; omega),
                  fun _ => (hbase.1 ch).2.1 (by unfold a2aBarThresh at has0; have := ch.isLt; omega),
                  fun _ h => by unfold a2aBarThresh at h; have := ch.isLt; omega, (hbase.1 ch).2.2.2⟩,
                fun _ => hbase.2.1 (by omega), fun h => by omega, hbase.2.2.2⟩
            · simp only [as', heq, ↓reduceIte]; exact hbase
          zeroMilestones := fun r => by
            rw [hfin_hist]
            have hbase := a2aZeroMilestones_append inv (r := r) (ext := [occ1, occ2])
              (fun y hy h => by simp at hy; rcases hy with rfl | rfl <;> (dsimp only [occ1, occ2] at h; cases h))
            dsimp only [as', vNew]; split
            · rename_i heq; obtain ⟨rfl, _⟩ := heq
              exact ⟨fun _ => hbase.1 (by omega), fun _ => hbase.2.1 (by unfold a2aEndStage a2aHostSumStage; have := q₀.isLt; omega), hbase.2.2⟩
            · exact hbase
          histClass := fun i x hix => by
            rw [hfin_hist] at hix ⊢
            rcases getElem?_append2_some_iff.mp hix with ⟨hlt, h1⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
            · have ha := (inv.histClass i x h1).append (y := occ1) hlt
              have heq2 : c.history ++ [occ1, occ2] = (c.history ++ [occ1]) ++ [occ2] := by simp
              rw [heq2]; exact ha.append (y := occ2) (by simp; omega)
            · refine Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl
                ⟨r₀, q₀, rfl, iSet0, hiSet0_lt, by rw [List.getElem?_append_left hiSet0_lt]; exact hiSet0, fun k y hgt hlt hky => ?_⟩)))))))))))
              rw [List.getElem?_append_left hlt] at hky
              exact hrelSet0 (by omega) k y hgt hky
            · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨r₀, q₀, rfl⟩))))))))))))
          gemmVal := fun r seg t slot ch cl h1 => by
            rw [hfin_mem, hcell_ne _ (fun h => by have := congrArg Addr.region h; simp [gemmAddr, k11Addr] at this)]
            exact inv.gemmVal r seg t slot ch cl h1
          symmVal := fun r pid ch peer t cl hown hge => by
            rw [hfin_mem, hcell_ne _ (fun h => by have := congrArg Addr.region h; simp [symmBufAddr, k11Addr] at this)]
            apply inv.symmVal r pid ch peer t cl hown
            dsimp only [as', vNew] at hge; split at hge
            · rename_i heq; obtain ⟨rfl, rfl⟩ := heq; unfold a2aBarThresh at has0; have := ch.isLt; omega
            · exact hge
          outVal := fun r t ch cl hge => by
            rw [hfin_mem, hcell_ne _ (fun h => by have := congrArg Addr.region h; simp [outAddr, k11Addr] at this)]
            apply inv.outVal r t ch cl
            dsimp only [as', vNew] at hge; split at hge
            · unfold a2aEndStage a2aHostSumStage at hge; have := q₀.isLt; omega
            · exact hge
          frame := fun p hna => by
            rw [hfin_mem, hcell_ne _ (fun h => hna (Or.inl (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨r₀, q₀, h⟩))))))))]; exact inv.frame p hna }⟩

/-- One-step preservation of `A2AInv` under any `Dist.step` of `a2aLaunch`. -/
theorem a2aInv_step {G : D4Geom} {persist : Bool} {reach : ShmemReach} {w : CellWrites}
    {vals : Fin G.numRanks → Fin G.numRanks → Fin G.tokensPerRank →
      Fin G.topk → Fin G.nChunks → Fin G.nPerChunk → ℝ}
    {s₀ : DistState} {c c' : Config (A2APC G)} {choice : Choice}
    (hinv : A2AInv G persist vals s₀ c)
    (stp : step (a2aLaunch G persist reach w vals) c choice c') :
    A2AInv G persist vals s₀ c' := by
  obtain ⟨ps, as, inv⟩ := hinv
  cases stp with
  | @deliver pre post o _ _ hout _ _ _ _ _ _ =>
    have : o ∈ pre ++ o :: post := by simp
    rw [← hout, inv.noPending] at this; cases this
  | @segment a pc seg mem' atPC hseg_eq _ _ hrun =>
    cases hw : a2aWho? G a with
    | none => rw [inv.otherNone a hw] at atPC; cases atPC
    | some who =>
      have ha := eq_of_a2aWho? hw; subst ha
      cases who with
      | prod r₀ ch₀ p₀ =>
        dsimp only [A2AWho.agent] at *
        exact a2aInv_step_prod_segment inv atPC hseg_eq hrun
      | a2a r₀ pid₀ =>
        dsimp only [A2AWho.agent] at *
        exact a2aInv_step_a2a_segment inv atPC hseg_eq hrun
  | @fire a e es cont final vals' atPC _ events =>
    cases hw : a2aWho? G a with
    | none => rw [inv.otherNone a hw] at atPC; cases atPC
    | some who =>
      have ha := eq_of_a2aWho? hw; subst ha
      cases who with
      | prod r₀ ch₀ p₀ =>
        dsimp only [A2AWho.agent] at *
        exact a2aInv_step_prod_fire inv atPC events
      | a2a r₀ pid₀ =>
        dsimp only [A2AWho.agent] at *
        exact a2aInv_step_a2a_fire inv atPC events

/-- `A2AInv` holds on every reachable configuration of `a2aLaunch` starting from `ClearedA2AFlags`. -/
theorem a2aInv_run {G : D4Geom} {persist : Bool} {reach : ShmemReach} {w : CellWrites}
    {vals : Fin G.numRanks → Fin G.numRanks → Fin G.tokensPerRank →
      Fin G.topk → Fin G.nChunks → Fin G.nPerChunk → ℝ}
    {s₀ : DistState} {sched : Schedule} {final : Config (A2APC G)}
    (hclr : ClearedA2AFlags G s₀)
    (hrun : Run (a2aLaunch G persist reach w vals) ((a2aLaunch G persist reach w vals).initial s₀) sched final) :
    A2AInv G persist vals s₀ final := by
  have go : ∀ {c₁ c₂ sc}, A2AInv G persist vals s₀ c₁ →
      Run (a2aLaunch G persist reach w vals) c₁ sc c₂ → A2AInv G persist vals s₀ c₂ := by
    intro c₁ c₂ sc h r
    induction r with
    | nil => exact h
    | cons stp _ ih => exact ih (a2aInv_step h stp)
  exact go (a2aInv_init G persist reach w vals s₀ hclr) hrun

end

end VeriTile.Bench.MoeReduceRS.OtherGeomA2A
