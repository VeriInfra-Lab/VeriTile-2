-- Source: ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a python/triton_dist/kernels/nvidia/all_to_all_vdev_2d_offset_inter_node.py:69-311
-- Licence: MIT
-- Changes: histories related up to segment footprints on exempt cells, and the history facts `HB` reads, for the has_input_off = true route of the D3 R rows (#1534)
import bench.dist.moe.all_to_all_vdev_2d_offset_inter_node.Proofs.RepairedLoweredSim

/-! # D3 R rows: histories that differ only in segment footprints on exempt cells (`#1534`, S3 (b))

The `has_input_off = true` lowering does not write the caller's `in_offsets` words, while the
model's `buildMetaSeg` declares them written. `HistEqOff E h₁ h₂` relates two histories that are
equal except that a segment's footprints may differ on the exempt cells `E`. This file proves the
per-position facts that `HB` and `DataRace` read from a history (events, program agents,
deliveries, `onlyAddsTo`, `extendsRelease`) agree under `HistEqOff`, for counters whose word avoids
`E`. It is the first step of the open footprint item of `RepairedLoweredSim` §5. -/

namespace VeriTile.Bench.MoeAllToAllInterNode.RepairedLoweredSim
open VeriTile.Dist VeriTile.Triton

/-- Two occurrences agree off `E`: equal, or segments of one owner whose footprints agree off `E`. -/
def OccEqOff (E : Addr → Prop) (x y : Occurrence) : Prop :=
  x = y ∨ ∃ a r w r' w', x = .segment a r w ∧ y = .segment a r' w' ∧
    (∀ q, ¬ E q → (q ∈ r ↔ q ∈ r')) ∧ (∀ q, ¬ E q → (q ∈ w ↔ q ∈ w'))

/-- Histories equal up to segment footprints on `E`. -/
def HistEqOff (E : Addr → Prop) (h₁ h₂ : History) : Prop := List.Forall₂ (OccEqOff E) h₁ h₂

theorem OccEqOff.symm {E : Addr → Prop} {x y : Occurrence} (h : OccEqOff E x y) : OccEqOff E y x := by
  rcases h with rfl | ⟨a, r, w, r', w', rfl, rfl, hr, hw⟩
  · exact Or.inl rfl
  · exact Or.inr ⟨a, r', w', r, w, rfl, rfl, fun q hq => (hr q hq).symm, fun q hq => (hw q hq).symm⟩

theorem OccEqOff.event?_eq {E : Addr → Prop} {x y : Occurrence} (h : OccEqOff E x y) :
    x.event? = y.event? := by
  rcases h with rfl | ⟨a, r, w, r', w', rfl, rfl, _, _⟩ <;> rfl

theorem OccEqOff.program?_eq {E : Addr → Prop} {x y : Occurrence} (h : OccEqOff E x y) :
    x.program? = y.program? := by
  rcases h with rfl | ⟨a, r, w, r', w', rfl, rfl, _, _⟩ <;> rfl

theorem OccEqOff.access_iff {E : Addr → Prop} {x y : Occurrence} (h : OccEqOff E x y) {q : Addr}
    (hq : ¬ E q) (k : AccessKind) (m : Mode) : x.access q k m ↔ y.access q k m := by
  rcases h with rfl | ⟨a, r, w, r', w', rfl, rfl, hr, hw⟩
  · exact Iff.rfl
  · cases k <;> cases m <;> simp [Occurrence.access, hr q hq, hw q hq]

theorem OccEqOff.eq_of_not_segment {E : Addr → Prop} {x y : Occurrence} (h : OccEqOff E x y)
    (hx : ∀ a r w, x ≠ .segment a r w) : y = x := by
  rcases h with rfl | ⟨a, r, w, r', w', rfl, rfl, _, _⟩
  · rfl
  · exact absurd rfl (hx a r w)

theorem OccEqOff.onlyAddsTo {E : Addr → Prop} {x y : Occurrence} (h : OccEqOff E x y) {c : Counter}
    (hc : ∀ q, c = .word q → ¬ E q) (hx : x.onlyAddsTo c) : y.onlyAddsTo c := by
  rcases h with rfl | ⟨a, r, w, r', w', rfl, rfl, _, hw⟩
  · exact hx
  · intro q hcq hqw
    exact hx q hcq ((hw q (hc q hcq)).mpr hqw)

theorem OccEqOff.extendsRelease {E : Addr → Prop} {x y : Occurrence} (h : OccEqOff E x y)
    {c : Counter} (hc : ∀ q, c = .word q → ¬ E q) (hx : x.extendsRelease c) : y.extendsRelease c := by
  cases c with
  | word q =>
    intro k m hacc hwr
    exact hx k m ((h.access_iff (hc q rfl) k m).mpr hacc) hwr
  | phase _ _ => intro e he; rw [← h.event?_eq] at he; exact hx e he
  | rendezvous _ => intro e he; rw [← h.event?_eq] at he; exact hx e he
  | delivered _ => intro e he; rw [← h.event?_eq] at he; exact hx e he

theorem HistEqOff.symm {E : Addr → Prop} {h₁ h₂ : History} (hh : HistEqOff E h₁ h₂) :
    HistEqOff E h₂ h₁ := by
  unfold HistEqOff at *
  induction hh with
  | nil => exact .nil
  | cons hxy _ ih => exact .cons hxy.symm ih

theorem HistEqOff.at {E : Addr → Prop} {h₁ h₂ : History} (hh : HistEqOff E h₁ h₂) (i : Nat) :
    (h₁[i]? = none ∧ h₂[i]? = none) ∨
      ∃ x y, h₁[i]? = some x ∧ h₂[i]? = some y ∧ OccEqOff E x y := by
  unfold HistEqOff at hh
  induction hh generalizing i with
  | nil => exact Or.inl ⟨rfl, rfl⟩
  | @cons x y _ _ hxy _ ih =>
    cases i with
    | zero => exact Or.inr ⟨x, y, rfl, rfl, hxy⟩
    | succ i => simpa using ih i

theorem HistEqOff.event_at {E : Addr → Prop} {h₁ h₂ : History} (hh : HistEqOff E h₁ h₂) (i : Nat) :
    (h₁[i]? >>= Occurrence.event?) = (h₂[i]? >>= Occurrence.event?) := by
  rcases hh.at i with ⟨h1, h2⟩ | ⟨x, y, h1, h2, hxy⟩
  · rw [h1, h2]
  · rw [h1, h2]; exact hxy.event?_eq

theorem HistEqOff.program_at {E : Addr → Prop} {h₁ h₂ : History} (hh : HistEqOff E h₁ h₂) (i : Nat) :
    (h₁[i]? >>= Occurrence.program?) = (h₂[i]? >>= Occurrence.program?) := by
  rcases hh.at i with ⟨h1, h2⟩ | ⟨x, y, h1, h2, hxy⟩
  · rw [h1, h2]
  · rw [h1, h2]; exact hxy.program?_eq

theorem HistEqOff.delivered_at {E : Addr → Prop} {h₁ h₂ : History} (hh : HistEqOff E h₁ h₂)
    {i : Nat} {a : Agent} {t : Transfer} {s : Nat} (h1 : h₁[i]? = some (.delivered a t s)) :
    h₂[i]? = some (.delivered a t s) := by
  rcases hh.at i with ⟨h1', _⟩ | ⟨x, y, h1', h2, hxy⟩
  · rw [h1] at h1'; cases h1'
  · rw [h1] at h1'; cases h1'
    rw [h2, hxy.eq_of_not_segment (fun _ _ _ h => by cases h)]

theorem HistEqOff.length_eq {E : Addr → Prop} {h₁ h₂ : History} (hh : HistEqOff E h₁ h₂) :
    h₁.length = h₂.length := List.Forall₂.length_eq hh

theorem HistEqOff.take {E : Addr → Prop} {h₁ h₂ : History} (hh : HistEqOff E h₁ h₂) (n : Nat) :
    HistEqOff E (h₁.take n) (h₂.take n) := by
  unfold HistEqOff at *
  induction hh generalizing n with
  | nil => simp
  | cons hxy _ ih =>
    cases n with
    | zero => simp
    | succ n => simpa using List.Forall₂.cons hxy (ih n)

theorem HistEqOff.filterMap_event {E : Addr → Prop} {h₁ h₂ : History} (hh : HistEqOff E h₁ h₂) :
    h₁.filterMap Occurrence.event? = h₂.filterMap Occurrence.event? := by
  unfold HistEqOff at hh
  induction hh with
  | nil => rfl
  | cons hxy _ ih => simp only [List.filterMap_cons, hxy.event?_eq, ih]

theorem HistEqOff.append {E : Addr → Prop} {h₁ h₂ g₁ g₂ : History} (hh : HistEqOff E h₁ h₂)
    (hg : HistEqOff E g₁ g₂) : HistEqOff E (h₁ ++ g₁) (h₂ ++ g₂) :=
  List.rel_append hh hg

theorem HistEqOff.refl (E : Addr → Prop) (h : History) : HistEqOff E h h := by
  unfold HistEqOff
  induction h with
  | nil => exact .nil
  | cons x _ ih => exact .cons (Or.inl rfl) ih

/-- The trace (events only) is the same. -/
theorem HistEqOff.trace_eq {E : Addr → Prop} {m₁ m₂ : Machine} (hh : HistEqOff E m₁.history m₂.history) :
    m₁.trace = m₂.trace := by
  simp only [Machine.trace]; exact hh.filterMap_event

/-- `onlyAddsTo` on a window, for a counter whose word avoids `E`. -/
theorem HistEqOff.onlyAdds_window {E : Addr → Prop} {h₁ h₂ : History} (hh : HistEqOff E h₁ h₂)
    {c : Counter} (hc : ∀ q, c = .word q → ¬ E q) {i j : Nat}
    (hw : ∀ k x, i < k → k < j → h₁[k]? = some x → x.onlyAddsTo c) :
    ∀ k x, i < k → k < j → h₂[k]? = some x → x.onlyAddsTo c := by
  intro k y hik hkj hy
  rcases hh.at k with ⟨_, h2⟩ | ⟨x, y', h1, h2, hxy⟩
  · rw [h2] at hy; cases hy
  · rw [h2] at hy; cases hy
    exact hxy.onlyAddsTo hc (hw k x hik hkj h1)

/-- `ReadsFrom` for a counter whose word avoids `E`. -/
theorem HistEqOff.readsFrom {E : Addr → Prop} {h₁ h₂ : History} (hh : HistEqOff E h₁ h₂)
    {c : Counter} (hc : ∀ q, c = .word q → ¬ E q) {i j : Nat} (hr : ReadsFrom h₁ i j c) :
    ReadsFrom h₂ i j c := by
  obtain ⟨hij, hext, hnb⟩ := hr
  refine ⟨hij, fun k y hik hkj hy => ?_, hnb⟩
  rcases hh.at k with ⟨_, h2⟩ | ⟨x, y', h1, h2, hxy⟩
  · rw [h2] at hy; cases hy
  · rw [h2] at hy; cases hy
    exact hxy.extendsRelease hc (hext k x hik hkj h1)

end VeriTile.Bench.MoeAllToAllInterNode.RepairedLoweredSim
