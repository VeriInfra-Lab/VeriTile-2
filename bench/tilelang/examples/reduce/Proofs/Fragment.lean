import bench.tilelang.examples.reduce.Proofs.Fold

/-! The A5.5 bridge used by K-L.3. The CTA and both fragment names are parameters,
so a subsequent reduction (e.g. a softmax denominator) can reuse the bridge. -/
namespace VeriTile.Bench.TileLang.Examples.Reduce
open VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Ops

def rowFragment (cta : Cta) (src : String) (B : Nat) : Expr.Region :=
  { base := ⟨.fragment cta, ⟨src⟩, 0⟩, axes := [⟨1, B⟩, ⟨B, 1⟩], dtype := .fp32 }

def accumulator (cta : Cta) (dst : String) : Expr.Region :=
  { base := ⟨.fragment cta, ⟨dst⟩, 0⟩, axes := [⟨1, 1⟩], dtype := .fp32 }

/-- The order fed to A5.5 is precisely j = 0, ..., B-1. -/
theorem inputs_eq_values {B : Nat} (xs : Fin B → ℝ) (cta : Cta) (src dst : String)
    (s : DistState)
    (hx : ∀ j : Fin B, s.cell ((rowFragment cta src B).pointAddr [0, j.val]) =
      floatCell .fp32 (some (xs j))) :
    reduceInputs (rowFragment cta src B) (accumulator cta dst) 1 s.cell [0] = values xs := by
  change (List.range B).map (fun j =>
    readFloat .fp32 (s.cell ((rowFragment cta src B).pointAddr [0, j]))) = _
  unfold values
  apply List.ext_getElem
  · simp
  intro i hi _
  simp only [List.length_map, List.length_range] at hi
  rw [List.getElem_map, List.getElem_range, List.getElem_map, List.getElem_ofFn,
      hx ⟨i, hi⟩]
  rfl

/-- Successful execution, scalar result and a frame for every non-accumulator cell. -/
theorem fragment_run {B : Nat} (h : 0 < B) (xs : Fin B → ℝ) (cta : Cta) (src dst : String)
    (kind : ReduceKind) (s : DistState)
    (hx : ∀ j : Fin B, s.cell ((rowFragment cta src B).pointAddr [0, j.val]) =
      floatCell .fp32 (some (xs j))) :
    ∃ t, (reduceContract kind (.cta cta) (rowFragment cta src B)
      (accumulator cta dst) 1 true).run s = some t ∧
      t.cell ((accumulator cta dst).pointAddr [0]) = floatCell .fp32 (kind.fold (values xs)) ∧
      ∀ p, p ≠ (accumulator cta dst).pointAddr [0] → t.cell p = s.cell p := by
  have hok : ReduceOk (.cta cta) (rowFragment cta src B) (accumulator cta dst) 1 := by
    refine ⟨show 1 < 2 by decide, .inl rfl, h, rfl, rfl, rfl, rfl, ?_, ?_, ?_⟩
    · rw [ViewName.visible_iff_accessible]
      simp [Accessible, Agent.within, Agent.cta?, rowFragment]
    · rw [ViewName.visible_iff_accessible]
      simp [Accessible, Agent.within, Agent.cta?, accumulator]
    · exact List.nodup_singleton _
  have hr := (reduceContract kind (.cta cta) (rowFragment cta src B)
    (accumulator cta dst) 1 true).run_eq_some_of_pre (σ := s) hok
  refine ⟨_, hr, ?_, ?_⟩
  · rw [reduceContract_read kind _ hr (o := [0]) (by exact List.mem_cons_self),
        reduceValue, inputs_eq_values xs cta src dst s hx]
    rfl
  · intro p hp
    apply (reduceContract_sound _ _ _ _ _ _).frame hr
    rintro ⟨o, ho, rfl⟩
    change o ∈ [[0]] at ho
    rw [List.mem_singleton] at ho
    exact hp (by rw [ho])

end VeriTile.Bench.TileLang.Examples.Reduce
