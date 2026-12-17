import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.AlignedVisit
import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.AlignedCross

/-! #1530. One common signed-machine prefix through the first CTA barrier
of the compiled aligned V1 scan. No claim about later phases or arbitrary
interleavings. The oracle is fixed here only for the first up-shuffles. -/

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

structure Entry (width : Nat) (x : Input) (m : DistState) : Prop where
  ranks : m.numRanks = 2
  inputs : Inputs width x m
  regs : ∀ t < 1024, (m.view (lane t)).regs = (initial width).regs

/-- At either barrier cut, only rank zero's 32 partials may have changed. -/
def SlotFrame (m n : DistState) : Prop :=
  ∀ q, (∀ i : Fin 32, q ≠ slotAddr i) → n.cell q = m.cell q

theorem sweep_framed {A : Nat} (ha : 1 < A) {width : Nat} {x : Input}
    [reading : AlignedOracle.Reading Bool.false A x] {cells : CellWrites} {m : DistState}
    (h : Domain width x) (init : Entry width x m) (k : Nat) (hk : k ≤ 1024) :
    let l := kernel A x cells
    ∃ cs, ∃ f : Config Cursor, SlotFrame m f.mem ∧
      Run l (l.initial m) cs f ∧ Clean l f k ∧ Inv A width x k f := by
  intro l
  induction k with
  | zero =>
    refine ⟨[],l.initial m,fun _ _ => rfl,.nil _,⟨rfl,?_,rfl⟩,init.inputs,?_,?_,?_⟩
    · rintro _ ⟨tr,pend,_⟩
      exact Nat.lt_irrefl 0 pend
    · intro t ht _
      exact ⟨by simp [l,kernel,Launch.initial,AlignedLaunch.launch,lane,ht],init.regs t ht⟩
    · intro w i lt
      omega
    · intro w le
      have := h.range
      omega
  | succ k ih =>
    obtain ⟨_,s,before,run,clean,prev⟩ := ih (by omega)
    obtain ⟨w,i,rfl⟩ := split_tid k hk
    obtain ⟨_,f,away,more,cf,inv⟩ := visit_framed ha h w i clean prev
    exact ⟨_,f,fun q ne => (away q (ne w)).trans (before q ne),append run more,cf,inv⟩

theorem sweep {A : Nat} (ha : 1 < A) {width : Nat} {x : Input}
    [reading : AlignedOracle.Reading Bool.false A x] {cells : CellWrites} {m : DistState}
    (h : Domain width x) (init : Entry width x m) (k : Nat) (hk : k ≤ 1024) :
    let l := kernel A x cells
    ∃ cs f, Run l (l.initial m) cs f ∧ Clean l f k ∧ Inv A width x k f := by
  obtain ⟨cs,f,_,rest⟩ := sweep_framed ha (cells := cells) h init k hk
  exact ⟨cs,f,rest⟩

/-- The penultimate configuration already has 1023 lanes at the barrier.
The phase wait is disabled there even for lane zero. -/
theorem before_last {A : Nat} (ha : 1 < A) {width : Nat} {x : Input}
    [reading : AlignedOracle.Reading Bool.false A x] {m : DistState}
    (cells : CellWrites) (h : Domain width x) (init : Entry width x m) :
    let l := kernel A x cells
    ∃ cs s, Run l (l.initial m) cs s ∧ Clean l s 1023 ∧
      s.pc (lane 0) = some (.ready (barrier A)) ∧ Fresh A width s 1023 ∧
      ∀ m' pend v, ¬ Fire l s.toMachine ((pending cta).head.emission (lane 0)) m' pend v := by
  obtain ⟨cs,s,run,cl,inv⟩ := sweep ha (cells := cells) h init 1023 (by decide)
  exact ⟨cs,s,run,cl,(inv.passed 0 0 (by decide)).1,inv.future 1023 (by decide) le_rfl,
    fun _ _ _ => early_wait cl (by decide)⟩

/-- All waits fire in the same execution. The 32 row totals and all
1024 padded exclusive sums are visible at the phase-two entry. -/
theorem first_barrier {A : Nat} (ha : 1 < A) {width : Nat} {x : Input}
    [reading : AlignedOracle.Reading Bool.false A x] {m : DistState}
    (cells : CellWrites) (h : Domain width x) (init : Entry width x m) :
    let l := kernel A x cells
    ∃ cs f, Run l (l.initial m) cs f ∧ Clean l f 1024 ∧ Inputs width x f.mem ∧
      (∀ t < 1024, Waited f t ∧ f.pc (lane t) = some (.ready (released A))) ∧
      (∀ w, f.mem.cell (slotAddr w) = .of .int (total (x w) width)) ∧
      (∀ w i, (f.mem.view (lane (tid w i))).regs .int [] dest =
        some (Tile.scalar (total (x w) i.val))) := by
  obtain ⟨_,s,run,cl,inv⟩ := sweep ha (cells := cells) h init 1024 le_rfl
  obtain ⟨_,f,right,cf,passed⟩ := cross cl inv 1024 le_rfl
  refine ⟨_,f,append run right,cf,?_,passed.before,?_,?_⟩
  · intro w i hi
    rw [passed.cells]
    exact inv.inputs w i hi
  · intro w
    rw [passed.cells]
    have := h.range
    exact inv.stored w (by omega)
  · intro w i
    rw [passed.regs]
    exact (inv.passed w i (by unfold tid; omega)).2.1

#axiomsClean sweep_framed
/--
info: Trust assumptions used by sweep_framed:
  none
-/
#guard_msgs in
#print_trust_assumptions sweep_framed

#axiomsClean sweep
/--
info: Trust assumptions used by sweep:
  none
-/
#guard_msgs in
#print_trust_assumptions sweep

#axiomsClean before_last
/--
info: Trust assumptions used by before_last:
  none
-/
#guard_msgs in
#print_trust_assumptions before_last

#axiomsClean first_barrier
/--
info: Trust assumptions used by first_barrier:
  none
-/
#guard_msgs in
#print_trust_assumptions first_barrier

end VeriTile.Bench.AllToAllVdev2DOffset.AlignedBatch
