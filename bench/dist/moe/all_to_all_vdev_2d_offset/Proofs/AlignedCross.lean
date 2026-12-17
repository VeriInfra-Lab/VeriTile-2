import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.AlignedPass

/-! #1530. Cross the CTA barrier in lane order. The history records a
fired acquire for every thread, and the prefix registers survive. -/

namespace VeriTile.Bench.AllToAllVdev2DOffset.AlignedBatch
open VeriTile VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Triton hiding cdiv
open VeriTile.Dist.Frontend.TritonExt.WarpPremise
open ScanI32 ScanExec AlignedEntry AlignedLoad AlignedRow AlignedFirstRun
open AlignedLaunch (cta lane start)
open AlignedExec (reg)
open AlignedArrival (arrival pending nextPC)

set_option maxRecDepth 16000
set_option maxHeartbeats 1400000

open AlignedFire (Clean)

def Waited (s : Config Cursor) (t : Nat) : Prop :=
  Occurrence.issued (lane t) ((pending cta).head.emission (lane t)) ∈ s.history

structure Passing (A : Nat) (s f : Config Cursor) (k : Nat) : Prop where
  cells : f.mem.cell = s.mem.cell
  regs : ∀ t, (f.mem.view (lane t)).regs = (s.mem.view (lane t)).regs
  before : ∀ t < k, Waited f t ∧ f.pc (lane t) = some (.ready (released A))
  after : ∀ t < 1024, k ≤ t → f.pc (lane t) = some (.ready (barrier A))

theorem split_tid (t : Nat) (ht : t < 1024) : ∃ w i, t = tid w i :=
  ⟨⟨t / 32, by omega⟩, ⟨t % 32, by omega⟩, by simp only [tid]; omega⟩

theorem cross {A width : Nat} {x : Input}
    [reading : AlignedOracle.Reading Bool.false A x] {cells : CellWrites} {s : Config Cursor}
    (clean : Clean (kernel A x cells) s 1024) (inv : Inv A width x 1024 s)
    (k : Nat) (hk : k ≤ 1024) :
    ∃ cs f, Run (kernel A x cells) s cs f ∧ Clean (kernel A x cells) f 1024 ∧ Passing A s f k := by
  induction k with
  | zero =>
    refine ⟨[],s,.nil _,clean,rfl,fun _ => rfl,fun t lt => (Nat.not_lt_zero _ lt).elim,?_⟩
    intro t ht _
    obtain ⟨w,i,rfl⟩ := split_tid t ht
    exact (inv.passed w i ht).1
  | succ k ih =>
    obtain ⟨_,m,run,cm,h⟩ := ih (by omega)
    obtain ⟨f,rs,ws,step,hist,cf,mem,regf,others,pc⟩ :=
      pass hk (h.after k hk le_rfl) cm
    refine ⟨_,f,append run step,cf,mem.trans h.cells,?_,?_,?_⟩
    · intro t
      by_cases e : t = k
      · subst t
        exact regf.trans (h.regs _)
      exact (others t e).2.trans (h.regs _)
    · intro t lt
      by_cases e : t = k
      · subst t
        exact ⟨by simp [Waited,hist],pc⟩
      obtain ⟨prev,ready⟩ := h.before t (by omega)
      exact ⟨by unfold Waited at *; rw [hist]; exact List.mem_append_left _ prev,
        (others t e).1.trans ready⟩
    · intro t ht ge
      exact (others t (by omega)).1.trans (h.after t ht (by omega))

#axiomsClean split_tid
/--
info: Trust assumptions used by split_tid:
  none
-/
#guard_msgs in
#print_trust_assumptions split_tid

#axiomsClean cross
/--
info: Trust assumptions used by cross:
  none
-/
#guard_msgs in
#print_trust_assumptions cross

end VeriTile.Bench.AllToAllVdev2DOffset.AlignedBatch
