-- Source: ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a python/triton_dist/kernels/nvidia/all_to_all_vdev_2d_offset_inter_node.py:69-311
-- Licence: MIT
-- Changes: histories related up to segment footprints on exempt cells, and the history facts `HB` reads, for the has_input_off = true route of the D3 R rows (#1534)
import VeriTile.Dist.HB

/-! # D3 R rows: histories that differ only in segment footprints on exempt cells (`#1534`, S3 (b))

The `has_input_off = true` lowering does not write the caller's `in_offsets` words, while the
model's `buildMetaSeg` declares them written. `HistEqOff E h₁ h₂` relates a lowered history `h₁`
to a model history `h₂` that are equal except at segments, whose footprints agree off the exempt
cells `E` and on `E` are contained in the model's. Then every `HB` edge of the model history is
an edge of the lowered history (`HistEqOff.hb_rev`), and a race of the lowered history is a race
of the model history (`HistEqOff.dataRace`). `RepairedLoweredSim` §5 uses this for the
`has_input_off = true` route. -/

namespace VeriTile.Bench.MoeAllToAllInterNode.RepairedLoweredSim
open VeriTile.Dist VeriTile.Triton

/-- A lowered occurrence `x` and a model occurrence `y` agree: they are equal, or segments of one
owner whose footprints agree off `E` and whose footprints on `E` are contained in the model's. -/
def OccEqOff (E : Addr → Prop) (x y : Occurrence) : Prop :=
  x = y ∨ ∃ a r w r' w', x = .segment a r w ∧ y = .segment a r' w' ∧
    (∀ q, ¬ E q → (q ∈ r ↔ q ∈ r')) ∧ (∀ q, ¬ E q → (q ∈ w ↔ q ∈ w')) ∧
    (∀ q, E q → q ∈ r → q ∈ r') ∧ (∀ q, E q → q ∈ w → q ∈ w')

/-- A lowered history and a model history, positionwise `OccEqOff`. -/
def HistEqOff (E : Addr → Prop) (h₁ h₂ : History) : Prop := List.Forall₂ (OccEqOff E) h₁ h₂

variable {E : Addr → Prop}

theorem OccEqOff.event?_eq {x y : Occurrence} (h : OccEqOff E x y) : x.event? = y.event? := by
  rcases h with rfl | ⟨a, r, w, r', w', rfl, rfl, _⟩ <;> rfl

theorem OccEqOff.program?_eq {x y : Occurrence} (h : OccEqOff E x y) : x.program? = y.program? := by
  rcases h with rfl | ⟨a, r, w, r', w', rfl, rfl, _⟩ <;> rfl

theorem OccEqOff.owner_eq {x y : Occurrence} (h : OccEqOff E x y) : x.owner = y.owner := by
  rcases h with rfl | ⟨a, r, w, r', w', rfl, rfl, _⟩ <;> rfl

theorem OccEqOff.access_imp {x y : Occurrence} (h : OccEqOff E x y) {q : Addr} {k : AccessKind}
    {m : Mode} (hx : x.access q k m) : y.access q k m := by
  rcases h with rfl | ⟨a, r, w, r', w', rfl, rfl, hr, hw, hr', hw'⟩
  · exact hx
  · by_cases hq : E q
    · cases k <;> cases m <;> simp_all [Occurrence.access]
    · cases k <;> cases m <;> simp_all [Occurrence.access]

theorem OccEqOff.eq_of_not_segment_rev {x y : Occurrence} (h : OccEqOff E x y)
    (hy : ∀ a r w, y ≠ .segment a r w) : x = y := by
  rcases h with rfl | ⟨a, r, w, r', w', rfl, rfl, _⟩
  · rfl
  · exact absurd rfl (hy a r' w')

theorem OccEqOff.onlyAddsTo_rev {x y : Occurrence} (h : OccEqOff E x y) {c : Counter}
    (hy : y.onlyAddsTo c) : x.onlyAddsTo c := by
  rcases h with rfl | ⟨a, r, w, r', w', rfl, rfl, _, hw, _, hw'⟩
  · exact hy
  · intro q hcq hqw
    by_cases hq : E q
    · exact hy q hcq (hw' q hq hqw)
    · exact hy q hcq ((hw q hq).mp hqw)

theorem OccEqOff.extendsRelease_rev {x y : Occurrence} (h : OccEqOff E x y) {c : Counter}
    (hy : y.extendsRelease c) : x.extendsRelease c := by
  cases c with
  | word q => intro k m hacc hwr; exact hy k m (h.access_imp hacc) hwr
  | phase _ _ => intro e he; rw [h.event?_eq] at he; exact hy e he
  | rendezvous _ => intro e he; rw [h.event?_eq] at he; exact hy e he
  | delivered _ => intro e he; rw [h.event?_eq] at he; exact hy e he

theorem HistEqOff.refl (E : Addr → Prop) (h : History) : HistEqOff E h h := by
  unfold HistEqOff
  induction h with
  | nil => exact .nil
  | cons x _ ih => exact .cons (Or.inl rfl) ih

theorem HistEqOff.append {h₁ h₂ g₁ g₂ : History} (hh : HistEqOff E h₁ h₂)
    (hg : HistEqOff E g₁ g₂) : HistEqOff E (h₁ ++ g₁) (h₂ ++ g₂) :=
  List.rel_append hh hg

theorem HistEqOff.snoc {h₁ h₂ : History} (hh : HistEqOff E h₁ h₂) (x : Occurrence) :
    HistEqOff E (h₁ ++ [x]) (h₂ ++ [x]) :=
  hh.append (HistEqOff.refl E [x])

theorem HistEqOff.at {h₁ h₂ : History} (hh : HistEqOff E h₁ h₂) (i : Nat) :
    (h₁[i]? = none ∧ h₂[i]? = none) ∨
      ∃ x y, h₁[i]? = some x ∧ h₂[i]? = some y ∧ OccEqOff E x y := by
  unfold HistEqOff at hh
  induction hh generalizing i with
  | nil => exact Or.inl ⟨rfl, rfl⟩
  | @cons x y _ _ hxy _ ih =>
    cases i with
    | zero => exact Or.inr ⟨x, y, rfl, rfl, hxy⟩
    | succ i => simpa using ih i

theorem HistEqOff.at_some {h₁ h₂ : History} (hh : HistEqOff E h₁ h₂) {i : Nat} {x : Occurrence}
    (hx : h₁[i]? = some x) : ∃ y, h₂[i]? = some y ∧ OccEqOff E x y := by
  rcases hh.at i with ⟨h1, _⟩ | ⟨x', y, h1, h2, hxy⟩
  · rw [h1] at hx; cases hx
  · rw [h1] at hx; cases hx; exact ⟨y, h2, hxy⟩

theorem HistEqOff.at_some_rev {h₁ h₂ : History} (hh : HistEqOff E h₁ h₂) {i : Nat} {y : Occurrence}
    (hy : h₂[i]? = some y) : ∃ x, h₁[i]? = some x ∧ OccEqOff E x y := by
  rcases hh.at i with ⟨_, h2⟩ | ⟨x, y', h1, h2, hxy⟩
  · rw [h2] at hy; cases hy
  · rw [h2] at hy; cases hy; exact ⟨x, h1, hxy⟩

theorem HistEqOff.event_at {h₁ h₂ : History} (hh : HistEqOff E h₁ h₂) (i : Nat) :
    (h₁[i]? >>= Occurrence.event?) = (h₂[i]? >>= Occurrence.event?) := by
  rcases hh.at i with ⟨h1, h2⟩ | ⟨x, y, h1, h2, hxy⟩
  · rw [h1, h2]
  · rw [h1, h2]; exact hxy.event?_eq

theorem HistEqOff.program_at {h₁ h₂ : History} (hh : HistEqOff E h₁ h₂) (i : Nat) :
    (h₁[i]? >>= Occurrence.program?) = (h₂[i]? >>= Occurrence.program?) := by
  rcases hh.at i with ⟨h1, h2⟩ | ⟨x, y, h1, h2, hxy⟩
  · rw [h1, h2]
  · rw [h1, h2]; exact hxy.program?_eq

theorem HistEqOff.delivered_at_rev {h₁ h₂ : History} (hh : HistEqOff E h₁ h₂)
    {i : Nat} {a : Agent} {t : Transfer} {s : Nat} (h2 : h₂[i]? = some (.delivered a t s)) :
    h₁[i]? = some (.delivered a t s) := by
  obtain ⟨x, h1, hxy⟩ := hh.at_some_rev h2
  rw [h1, hxy.eq_of_not_segment_rev (fun _ _ _ h => by cases h)]

theorem HistEqOff.length_eq {h₁ h₂ : History} (hh : HistEqOff E h₁ h₂) :
    h₁.length = h₂.length := List.Forall₂.length_eq hh

theorem HistEqOff.take {h₁ h₂ : History} (hh : HistEqOff E h₁ h₂) (n : Nat) :
    HistEqOff E (h₁.take n) (h₂.take n) := by
  unfold HistEqOff at *
  induction hh generalizing n with
  | nil => simp
  | cons hxy _ ih =>
    cases n with
    | zero => simp
    | succ n => simpa using List.Forall₂.cons hxy (ih n)

theorem HistEqOff.mem {h₁ h₂ : History} (hh : HistEqOff E h₁ h₂) {x : Occurrence} (hx : x ∈ h₁) :
    ∃ y ∈ h₂, OccEqOff E x y := by
  unfold HistEqOff at hh
  revert hx
  induction hh with
  | nil => intro hx; cases hx
  | @cons a b _ _ hab _ ih =>
    intro hx
    rcases List.mem_cons.mp hx with rfl | hx
    · exact ⟨b, List.mem_cons.mpr (Or.inl rfl), hab⟩
    · obtain ⟨y, hy, h⟩ := ih hx; exact ⟨y, List.mem_cons_of_mem _ hy, h⟩

theorem HistEqOff.mem_rev {h₁ h₂ : History} (hh : HistEqOff E h₁ h₂) {y : Occurrence} (hy : y ∈ h₂) :
    ∃ x ∈ h₁, OccEqOff E x y := by
  unfold HistEqOff at hh
  revert hy
  induction hh with
  | nil => intro hy; cases hy
  | @cons a b _ _ hab _ ih =>
    intro hy
    rcases List.mem_cons.mp hy with rfl | hy
    · exact ⟨a, List.mem_cons.mpr (Or.inl rfl), hab⟩
    · obtain ⟨x, hx, h⟩ := ih hy; exact ⟨x, List.mem_cons_of_mem _ hx, h⟩

theorem HistEqOff.filterMap_event {h₁ h₂ : History} (hh : HistEqOff E h₁ h₂) :
    h₁.filterMap Occurrence.event? = h₂.filterMap Occurrence.event? := by
  unfold HistEqOff at hh
  induction hh with
  | nil => rfl
  | cons hxy _ ih => simp only [List.filterMap_cons, hxy.event?_eq, ih]

theorem HistEqOff.trace_eq {m₁ m₂ : Machine} (hh : HistEqOff E m₁.history m₂.history) :
    m₁.trace = m₂.trace := by
  simp only [Machine.trace]; exact hh.filterMap_event

theorem HistEqOff.onlyAdds_window_rev {h₁ h₂ : History} (hh : HistEqOff E h₁ h₂) {c : Counter}
    {i j : Nat} (hw : ∀ k x, i < k → k < j → h₂[k]? = some x → x.onlyAddsTo c) :
    ∀ k x, i < k → k < j → h₁[k]? = some x → x.onlyAddsTo c := by
  intro k x hik hkj hx
  obtain ⟨y, hy, hxy⟩ := hh.at_some hx
  exact hxy.onlyAddsTo_rev (hw k y hik hkj hy)

theorem HistEqOff.readsFrom_rev {h₁ h₂ : History} (hh : HistEqOff E h₁ h₂) {c : Counter} {i j : Nat}
    (hr : ReadsFrom h₂ i j c) : ReadsFrom h₁ i j c := by
  obtain ⟨hij, hext, hnb⟩ := hr
  refine ⟨hij, fun k x hik hkj hx => ?_, hnb⟩
  obtain ⟨y, hy, hxy⟩ := hh.at_some hx
  exact hxy.extendsRelease_rev (hext k y hik hkj hy)

theorem HistEqOff.roundEdge_rev {P : Type} {l : Launch P} {p : Addr} {h₁ h₂ : History}
    (hh : HistEqOff E h₁ h₂) {i j : Nat} (he : RoundEdge l h₂ p i j) : RoundEdge l h₁ p i j := by
  obtain ⟨c, a, b, m, m', members, k, h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, h11, h12, h13⟩ := he
  have hf : ∀ n, (h₁.take n).filterMap Occurrence.event? = (h₂.take n).filterMap Occurrence.event? :=
    fun n => (hh.take n).filterMap_event
  refine ⟨c, a, b, m, m', members, k, h1, h2, h3, h4, h5, h6, h7, h8, (hh.event_at i).trans h9,
    (hh.event_at j).trans h10, ?_, ?_, h13⟩
  · intro x hx ae hae bump hb hc
    obtain ⟨y, hy, hxy⟩ := (hh.take j).mem hx
    exact h11 y hy ae (by rw [← hxy.event?_eq]; exact hae) bump hb hc
  · simpa only [hf] using h12

theorem HistEqOff.countingEdge_rev {P : Type} {l : Launch P} {p : Addr} {h₁ h₂ : History}
    (hh : HistEqOff E h₁ h₂) {i j : Nat} (he : CountingEdge l h₂ p i j) : CountingEdge l h₁ p i j := by
  obtain ⟨a, ev, b, c, amt, m, cmp, n, m', hij, h1, h2, h3, h4, h5, h6, h7⟩ := he
  exact ⟨a, ev, b, c, amt, m, cmp, n, m', hij, (hh.event_at i).trans h1, h2,
    (hh.event_at j).trans h3, h4, h5, hh.onlyAdds_window_rev h6, h7⟩

/-- Every direct `HB` edge of the model history is one of the lowered history. -/
theorem HistEqOff.directHB_rev {P : Type} {l : Launch P} {p : Addr} {h₁ h₂ : History}
    (hh : HistEqOff E h₁ h₂) {i j : Nat} (he : DirectHB l h₂ p i j) : DirectHB l h₁ p i j := by
  obtain ⟨y, y', hy, hy', hij, hd⟩ := he
  obtain ⟨x, hx, hxy⟩ := hh.at_some_rev hy
  obtain ⟨x', hx', hxy'⟩ := hh.at_some_rev hy'
  refine ⟨x, x', hx, hx', hij, ?_⟩
  rcases hd with ⟨a, h1, h2⟩ | hr | ⟨a, t, h1, h2⟩ | ⟨a, b, c, m, h1, h2, h3, h4, h5⟩ | hc | hb | hq
  · exact Or.inl ⟨a, hxy.program?_eq.trans h1, hxy'.program?_eq.trans h2⟩
  · exact Or.inr (Or.inl (hh.roundEdge_rev hr))
  · refine Or.inr (Or.inr (Or.inl ⟨a, t, hxy.event?_eq.trans h1, ?_⟩))
    subst h2; exact hxy'.eq_of_not_segment_rev (fun _ _ _ h => by cases h)
  · exact Or.inr (Or.inr (Or.inr (Or.inl ⟨a, b, c, m, hxy.event?_eq.trans h1,
      hxy'.event?_eq.trans h2, h3, hh.readsFrom_rev h4, h5⟩)))
  · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inl (hh.countingEdge_rev hc)))))
  · obtain ⟨a, t, s, r, n, o, h1, h2, h3, h4⟩ := hb
    exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl
      ⟨a, t, s, r, n, o, hh.delivered_at_rev h1, h2, (hh.event_at r).trans h3, hh.roundEdge_rev h4⟩)))))
  · obtain ⟨a, t, s, q, r, b, o, e, h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, h11⟩ := hq
    refine Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr
      ⟨a, t, s, q, r, b, o, e, hh.delivered_at_rev h1, h2, h3, hh.countingEdge_rev h4, h5,
        (hh.program_at q).trans h6, (hh.program_at r).trans h7, h8, (hh.event_at j).trans h9, h10, ?_⟩)))))
    rcases h11 with hc | ⟨rel, c, m, hr1, hr2, hr3, hr4⟩
    · exact Or.inl (hh.countingEdge_rev hc)
    · exact Or.inr ⟨rel, c, m, (hh.event_at r).trans hr1, hr2, hh.readsFrom_rev hr3, hr4⟩

theorem HistEqOff.hb_rev {P : Type} {l : Launch P} {p : Addr} {h₁ h₂ : History}
    (hh : HistEqOff E h₁ h₂) {i j : Nat} (he : HB l h₂ p i j) : HB l h₁ p i j := by
  induction he with
  | single e => exact .single (hh.directHB_rev e)
  | tail _ e ih => exact .tail ih (hh.directHB_rev e)

/-- A race of the lowered history is a race of the model history. -/
theorem HistEqOff.dataRace {P : Type} {l : Launch P} {h₁ h₂ : History} (hh : HistEqOff E h₁ h₂)
    (hr : DataRace l h₁) : DataRace l h₂ := by
  obtain ⟨i, j, x, y, p, k, k', m, m', hij, hx, hy, hax, hay, hw, hat, hnhb⟩ := hr
  obtain ⟨x', hx', hxx⟩ := hh.at_some hx
  obtain ⟨y', hy', hyy⟩ := hh.at_some hy
  refine ⟨i, j, x', y', p, k, k', m, m', hij, hx', hy', hxx.access_imp hax, hyy.access_imp hay, hw,
    ?_, fun hb => hnhb (hh.hb_rev hb)⟩
  rw [← hxx.owner_eq, ← hyy.owner_eq]; exact hat

end VeriTile.Bench.MoeAllToAllInterNode.RepairedLoweredSim
