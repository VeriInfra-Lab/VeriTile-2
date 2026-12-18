import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.AlignedMarch
import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.AlignedSweep

/-! #1530. The row scan retains the registers the next two phases will
need. This prefix runs from the compiled entry through all 32 aligned
row-end stores without installing a new register file at the barrier. -/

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

open OffsetLayout
open AlignedFire (Clean)

variable {width : Nat} {x : Input} {counts : Nat → Nat}

theorem to_second {s : BlockState} {w i : Fin 32}
    (h : RowRegs Bool.false width (tid w i) s) : SecondInput w i s := by
  have a : tid w i % 32 = i.val := by unfold tid; omega
  have b : tid w i / 32 = w.val := by unfold tid; omega
  exact ⟨by rw [h.lane,a],by rw [h.warp,b],h.batch,h.total,h.tiles⟩

/-- A single history supplies the wait and control fields for every
thread. In particular no assumption is made about the five bindings at
the second phase entry. -/
theorem released_controls_framed {A : Nat}
    [reading : AlignedOracle.Reading Bool.false A x] {m : DistState} (ha : 1 < A) (cells : CellWrites) (h : Domain width x)
    (init : Entry width x m) :
    let l := kernel A x cells
    ∃ cs, ∃ f : Config Cursor, SlotFrame m f.mem ∧
      Run l (l.initial m) cs f ∧ Clean l f 1024 ∧ Inputs width x f.mem ∧
      (∀ t < 1024, Waited f t ∧ f.pc (lane t) = some (.ready (released A))) ∧
      (∀ w, f.mem.cell (slotAddr w) = .of .int (total (x w) width)) ∧
      ∀ w i, SecondInput w i (f.mem.view (lane (tid w i))) ∧
        RowRegs Bool.false width (tid w i) (f.mem.view (lane (tid w i))) ∧
        (f.mem.view (lane (tid w i))).regs .int [] dest =
          some (Tile.scalar (total (x w) i.val)) := by
  obtain ⟨_,s,before,run,cl,inv⟩ := sweep_framed (cells := cells) ha h init 1024 le_rfl
  obtain ⟨_,f,right,cf,passed⟩ := cross cl inv 1024 le_rfl
  refine ⟨_,f,?_,append run right,cf,?_,passed.before,?_,?_⟩
  · intro q ne
    rw [passed.cells]
    exact before q ne
  · intro w i hi
    rw [passed.cells]
    exact inv.inputs w i hi
  · intro w
    rw [passed.cells]
    have := h.range
    exact inv.stored w (by omega)
  · intro w i
    obtain ⟨_,target,b,frames,live⟩ := inv.passed w i (by unfold tid; omega)
    have out : RowRegs Bool.false width (tid w i) (f.mem.view (lane (tid w i))) := by
      cases live
      constructor <;> rw [passed.regs,frames] <;> assumption
    exact ⟨to_second out,out,by rw [passed.regs]; exact target⟩

theorem released_controls {A : Nat}
    [reading : AlignedOracle.Reading Bool.false A x] {m : DistState} (ha : 1 < A) (cells : CellWrites) (h : Domain width x)
    (init : Entry width x m) :
    let l := kernel A x cells
    ∃ cs f, Run l (l.initial m) cs f ∧ Clean l f 1024 ∧ Inputs width x f.mem ∧
      (∀ t < 1024, Waited f t ∧ f.pc (lane t) = some (.ready (released A))) ∧
      (∀ w, f.mem.cell (slotAddr w) = .of .int (total (x w) width)) ∧
      ∀ w i, SecondInput w i (f.mem.view (lane (tid w i))) ∧
        RowRegs Bool.false width (tid w i) (f.mem.view (lane (tid w i))) ∧
        (f.mem.view (lane (tid w i))).regs .int [] dest =
          some (Tile.scalar (total (x w) i.val)) := by
  obtain ⟨cs,f,_,rest⟩ := released_controls_framed ha cells h init
  exact ⟨cs,f,rest⟩

/-- Consecutive runs with the same middle configuration. Every final
partial slot and each lane's local exclusive prefix coexist. -/
theorem through_rows_framed {A : Nat}
    [reading : AlignedOracle.Reading Bool.false A x] {m : DistState} (ha : 1 < A) (cells : CellWrites) (h : Domain width x)
    (mc : Represents width counts x) (head : AlignedBounds.Headroom A width counts)
    (init : Entry width x m) :
    let l := kernel A x cells
    ∃ cs, ∃ s : Config Cursor, ∃ ds, ∃ f : Config Cursor,
      (SlotFrame m s.mem ∧ SlotFrame m f.mem) ∧
      Run l (l.initial m) cs s ∧
      (∀ t < 1024, Waited s t) ∧
      (∀ w, s.mem.cell (slotAddr w) = .of .int (total (x w) width)) ∧
      Run l s ds f ∧ Clean l f 1024 ∧ Inputs width x f.mem ∧
      (∀ i : Fin 32, f.mem.cell (slotAddr i) =
        .of .int (Route.rowStart A width counts (i.val + 1) : Int) ∧
        f.pc (lane i.val) = some (.ready (afterSecondStore A))) ∧
      (∀ w i : Fin 32, w.val ≠ 0 → SecondInput w i (f.mem.view (lane (tid w i))) ∧
        f.pc (lane (tid w i)) = some (.ready (released A))) ∧
      ∀ w i, OutputRegs width w i (total (x w) i.val) (f.mem.view (lane (tid w i))) := by
  obtain ⟨cs,s,before,run,clean,input,wait,slots,live⟩ := released_controls_framed ha cells h init
  have ready : ∀ i, PhaseReady A s i := by
    intro i
    refine ⟨(wait i.val (by omega)).2,?_⟩
    simpa [tid] using (live 0 i).1
  obtain ⟨ds,f,right,cf,done,frame,still,target⟩ := scan_warp ha h mc head clean ready slots 32 le_rfl
  refine ⟨cs,s,ds,f,⟨before,?_⟩,run,fun t ht => (wait t ht).1,slots,right,cf,?_,
    fun i => done i i.isLt,?_,?_⟩
  · intro q ne
    exact (frame q (fun i _ => ne i)).trans (before q ne)
  · intro w i hi
    rw [frame _ (by intros; simp [source,slotAddr])]
    exact input w i hi
  · intro w i ne
    obtain ⟨pc,regs⟩ := still (tid w i) (by unfold tid; omega)
    refine ⟨?_,pc.trans (wait _ (by unfold tid; omega)).2⟩
    have hwi := (live w i).1
    cases hwi
    constructor <;> rw [regs] <;> assumption
  · intro w i
    have r := (live w i).2.1
    have task : tid w i / 32 = w.val := by unfold tid; omega
    exact OutputRegs.of_carried (s := s.mem.view (lane (tid w i)))
      ⟨(live w i).1.lane,r.len,by rw [r.task,task],by rw [r.start,task],(live w i).2.2⟩
      (target _)

theorem through_rows {A : Nat}
    [reading : AlignedOracle.Reading Bool.false A x] {m : DistState} (ha : 1 < A) (cells : CellWrites) (h : Domain width x)
    (mc : Represents width counts x) (head : AlignedBounds.Headroom A width counts)
    (init : Entry width x m) :
    let l := kernel A x cells
    ∃ cs s ds f, Run l (l.initial m) cs s ∧
      (∀ t < 1024, Waited s t) ∧
      (∀ w, s.mem.cell (slotAddr w) = .of .int (total (x w) width)) ∧
      Run l s ds f ∧ Clean l f 1024 ∧ Inputs width x f.mem ∧
      (∀ i : Fin 32, f.mem.cell (slotAddr i) =
        .of .int (Route.rowStart A width counts (i.val + 1) : Int) ∧
        f.pc (lane i.val) = some (.ready (afterSecondStore A))) ∧
      (∀ w i : Fin 32, w.val ≠ 0 → SecondInput w i (f.mem.view (lane (tid w i))) ∧
        f.pc (lane (tid w i)) = some (.ready (released A))) ∧
      ∀ w i, OutputRegs width w i (total (x w) i.val) (f.mem.view (lane (tid w i))) := by
  obtain ⟨cs,s,ds,f,_,rest⟩ := through_rows_framed ha cells h mc head init
  exact ⟨cs,s,ds,f,rest⟩

#axiomsClean to_second
/--
info: Trust assumptions used by to_second:
  none
-/
#guard_msgs in
#print_trust_assumptions to_second

#axiomsClean released_controls_framed
/--
info: Trust assumptions used by released_controls_framed:
  none
-/
#guard_msgs in
#print_trust_assumptions released_controls_framed

#axiomsClean released_controls
/--
info: Trust assumptions used by released_controls:
  none
-/
#guard_msgs in
#print_trust_assumptions released_controls

#axiomsClean through_rows_framed
/--
info: Trust assumptions used by through_rows_framed:
  none
-/
#guard_msgs in
#print_trust_assumptions through_rows_framed

#axiomsClean through_rows
/--
info: Trust assumptions used by through_rows:
  none
-/
#guard_msgs in
#print_trust_assumptions through_rows

end VeriTile.Bench.AllToAllVdev2DOffset.AlignedBatch
