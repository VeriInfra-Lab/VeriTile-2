import bench.tilelang.examples.elementwise.Correct

/-! A1 (vector_addition). Specialize each 1024-wide source window to its
active prefix. The final launch uses precisely the residual width. -/
namespace VeriTile.Bench.TileLang.Examples.Families
open VeriTile.Dist VeriTile.TileLang Elementwise

def width (n pid : Nat) : Nat := min 1024 (n - pid * 1024)

theorem active_iff (n pid j : Nat) :
    j < width n pid ↔ j < 1024 ∧ pid * 1024 + j < n := by
  unfold width
  omega

/-- The host can skip every empty window, including the entire empty input. -/
theorem window_cover {n i : Nat} (hi : i < n) :
    i % 1024 < width n (i / 1024) ∧ i / 1024 * 1024 + i % 1024 = i := by
  rw [active_iff]
  omega

/-- Every legal thread assignment and iteration order gives the masked source
formula. The two input views require no disjointness hypothesis on their
values. The output frame ranges over every global region on the executing rank. -/
theorem masked_add (n pid : Nat) (cta : Cta) (hr : cta.rank = 0)
    (assign : List Nat → Agent) (ha : ∀ is, (assign is).cta? = some cta)
    (order : List (List Nat))
    (ho : order.Perm ((List.range (width n pid)).map fun j => [j]))
    (xs ys : Nat → ℝ) (s : DistState)
    (hx : ∀ i, i < n → s.cell (addr `X i) = .of .fp32 (some (xs i)))
    (hy : ∀ i, i < n → s.cell (addr `Y i) = .of .fp32 (some (ys i))) :
    ∃ t, runTiledVectorAddCta .triv Bool.false cta (pid * 1024) (width n pid) assign order s = some t ∧
      (∀ j, j < 1024 → pid * 1024 + j < n →
        t.cell (addr `Out (pid * 1024 + j)) =
          .of .fp32 (some (xs (pid * 1024 + j) + ys (pid * 1024 + j)))) ∧
      (∀ (r : Lean.Name) (i : Nat),
        (∀ j, j < 1024 → pid * 1024 + j < n → addr r i ≠ addr `Out (pid * 1024 + j)) →
        t.cell (addr r i) = s.cell (addr r i)) := by
  obtain ⟨t, run, out, frame⟩ := vector_add_tiled_tile_correct Bool.false cta hr (pid * 1024)
    (width n pid) assign ha order ho (fun j => xs (pid * 1024 + j.val))
    (fun j => ys (pid * 1024 + j.val)) s
    (fun j => hx _ ((active_iff ..).mp j.isLt).2)
    (fun j => hy _ ((active_iff ..).mp j.isLt).2)
  refine ⟨t, run, fun j hj hm => out ⟨j, (active_iff ..).mpr ⟨hj, hm⟩⟩, ?_⟩
  intro r i h
  apply frame
  intro j
  exact h j.val ((active_iff ..).mp j.isLt).1 ((active_iff ..).mp j.isLt).2

example : width 1025 1 = 1 ∧ width 1024 1 = 0 ∧ width 0 0 = 0 := by decide
#axiomsClean masked_add
end VeriTile.Bench.TileLang.Examples.Families
