import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.AlignedGather

/-! #1530. From the one-batch entry through both CTA waits. Each wait
belongs to an actual prefix. The final offset stores follow this cut. -/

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
open OffsetLayout

theorem second_barrier_framed {A : Nat} {m : DistState} {x : Input}
    [reading : AlignedOracle.Reading Bool.false A x] {width : Nat} {counts : Nat → Nat}
    (ha : 1 < A) (cells : CellWrites) (h : Domain width x) (mc : Represents width counts x)
    (head : AlignedBounds.Headroom A width counts) (init : Entry width x m) :
    let l := kernel A x cells
    ∃ cs, ∃ s : Config Cursor, ∃ ds, ∃ f : Config Cursor,
      (SlotFrame m s.mem ∧ SlotFrame m f.mem) ∧
      Run l (l.initial m) cs s ∧ (∀ t < 1024, Waited s t) ∧
      (∃ es u, Run l s es u ∧ Clean l u 2047 ∧
        u.pc (lane 0) = some (.ready (barrier2 A 0)) ∧
        ∀ m' pend v, ¬ Fire l u.toMachine
          (secondPending.head.emission (lane 0)) m' pend v) ∧
      Run l s ds f ∧ Clean l f 2048 ∧ Inputs width x f.mem ∧
      (∀ i : Fin 32, f.mem.cell (slotAddr i) =
        .of .int (Route.rowStart A width counts (i.val + 1) : Int)) ∧
      (∀ w i, OutputRegs width w i (total (x w) i.val) (f.mem.view (lane (tid w i)))) ∧
      ∀ t < 1024, Waited2 f t ∧ f.pc (lane t) = some (.ready (released2 A t)) := by
  obtain ⟨a,s,b,r,⟨first,before⟩,left,wait,_,middle,cl,input,slots,rest,targets⟩ :=
    through_rows_framed ha cells h mc head init
  have ready : ∀ w i, NextRound A r w i := by
    intro w i
    unfold NextRound
    split
    · next eq =>
      have z : w = 0 := Fin.ext eq
      subst w
      simpa [tid] using (slots i).2
    · next ne => exact rest w i ne
  obtain ⟨ds,f,right,cf,mem,regs,allWait⟩ := next_barrier cl ready
  obtain ⟨es,u,partialRun,cu,pc,disabled⟩ := short_one cl ready
  refine ⟨a,s,_,f,⟨first,?_⟩,left,wait,⟨_,u,append middle partialRun,cu,pc,disabled⟩,
    append middle right,cf,?_,?_,?_,allWait⟩
  · intro q ne
    rw [mem]
    exact before q ne
  · intro w i hi
    rw [mem]
    exact input w i hi
  · intro i
    rw [mem]
    exact (slots i).1
  · intro w i
    exact (targets w i).of_carried (regs _)

theorem second_barrier {A : Nat} {m : DistState} {x : Input}
    [reading : AlignedOracle.Reading Bool.false A x] {width : Nat} {counts : Nat → Nat}
    (ha : 1 < A) (cells : CellWrites) (h : Domain width x) (mc : Represents width counts x)
    (head : AlignedBounds.Headroom A width counts) (init : Entry width x m) :
    let l := kernel A x cells
    ∃ cs s ds f, Run l (l.initial m) cs s ∧ (∀ t < 1024, Waited s t) ∧
      (∃ es u, Run l s es u ∧ Clean l u 2047 ∧
        u.pc (lane 0) = some (.ready (barrier2 A 0)) ∧
        ∀ m' pend v, ¬ Fire l u.toMachine
          (secondPending.head.emission (lane 0)) m' pend v) ∧
      Run l s ds f ∧ Clean l f 2048 ∧ Inputs width x f.mem ∧
      (∀ i : Fin 32, f.mem.cell (slotAddr i) =
        .of .int (Route.rowStart A width counts (i.val + 1) : Int)) ∧
      (∀ w i, OutputRegs width w i (total (x w) i.val) (f.mem.view (lane (tid w i)))) ∧
      ∀ t < 1024, Waited2 f t ∧ f.pc (lane t) = some (.ready (released2 A t)) := by
  obtain ⟨cs,s,ds,f,_,rest⟩ := second_barrier_framed ha cells h mc head init
  exact ⟨cs,s,ds,f,rest⟩

#axiomsClean second_barrier_framed
/--
info: Trust assumptions used by second_barrier_framed:
  none
-/
#guard_msgs in
#print_trust_assumptions second_barrier_framed

#axiomsClean second_barrier
/--
info: Trust assumptions used by second_barrier:
  none
-/
#guard_msgs in
#print_trust_assumptions second_barrier

end VeriTile.Bench.AllToAllVdev2DOffset.AlignedBatch
