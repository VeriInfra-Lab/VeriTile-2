import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.AlignedSecondPass

/-! #1530. Schedule the 1024 second-barrier waits in thread order.
The common counter remains at 2048. Each thread resumes at the
shuffle step selected by its own path through phase two. -/

namespace VeriTile.Bench.AllToAllVdev2DOffset.AlignedBatch
open VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open AlignedLaunch (lane)
open AlignedFire (Clean)

def Waited2 (s : Config Cursor) (t : Nat) : Prop :=
  Occurrence.issued (lane t) (secondPending.head.emission (lane t)) ∈ s.history

private structure Passing2 (A : Nat) (s f : Config Cursor) (k : Nat) : Prop where
  cells : f.mem.cell = s.mem.cell
  regs : ∀ t, (f.mem.view (lane t)).regs = (s.mem.view (lane t)).regs
  before : ∀ t < k, Waited2 f t ∧ f.pc (lane t) = some (.ready (released2 A t))
  after : ∀ t < 1024, k ≤ t → f.pc (lane t) = some (.ready (barrier2 A t))

/-- A run from the full arrival count with every lane at its second
barrier. The history contains each fired acquire and all registers
and memory cells are preserved through this crossing. -/
theorem cross2 {A : Nat} {x : Input}
    [reading : AlignedOracle.Reading Bool.false A x] {cells : CellWrites} {s : Config Cursor}
    (clean : Clean (kernel A x cells) s 2048)
    (ready : ∀ t < 1024, s.pc (lane t) = some (.ready (barrier2 A t))) :
    ∃ cs f, Run (kernel A x cells) s cs f ∧ Clean (kernel A x cells) f 2048 ∧
      f.mem.cell = s.mem.cell ∧
      (∀ t, (f.mem.view (lane t)).regs = (s.mem.view (lane t)).regs) ∧
      ∀ t < 1024, Waited2 f t ∧ f.pc (lane t) = some (.ready (released2 A t)) := by
  suffices advance : ∀ k ≤ 1024, ∃ cs f, Run (kernel A x cells) s cs f ∧
      Clean (kernel A x cells) f 2048 ∧ Passing2 A s f k by
    obtain ⟨cs, f, run, cf, h⟩ := advance 1024 le_rfl
    exact ⟨cs, f, run, cf, h.cells, h.regs, h.before⟩
  intro k hk
  induction k with
  | zero =>
    exact ⟨[], s, .nil _, clean, rfl, fun _ => rfl,
      fun _ lt => (Nat.not_lt_zero _ lt).elim, fun t ht _ => ready t ht⟩
  | succ k ih =>
    obtain ⟨_,m,run,cm,h⟩ := ih (by omega)
    obtain ⟨f,rs,ws,step,hist,cf,mem,regf,others,pc⟩ :=
      pass2 hk (h.after k hk le_rfl) cm
    refine ⟨_,f,append run step,cf,mem.trans h.cells,?_,?_,?_⟩
    · intro t
      by_cases e : t = k
      · subst t
        exact regf.trans (h.regs _)
      exact (others t e).2.trans (h.regs _)
    · intro t lt
      by_cases e : t = k
      · subst t
        exact ⟨by simp [Waited2,hist],pc⟩
      obtain ⟨prev,park⟩ := h.before t (by omega)
      exact ⟨by unfold Waited2 at *; rw [hist]; exact List.mem_append_left _ prev,
        (others t e).1.trans park⟩
    · intro t ht ge
      exact (others t (by omega)).1.trans (h.after t ht (by omega))

#axiomsClean cross2
/--
info: Trust assumptions used by cross2:
  none
-/
#guard_msgs in
#print_trust_assumptions cross2

end VeriTile.Bench.AllToAllVdev2DOffset.AlignedBatch
