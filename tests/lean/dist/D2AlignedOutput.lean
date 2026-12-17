import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.AlignedComplete
import tests.lean.dist.D2AlignedPhase

/-! #1530. The 17-column table forces a padding gap at each row
boundary. Only the receiver's scan is launched, at rank zero on two
ranks. Its input counts represent a 32 by 17 layout table. -/

namespace VeriTile.Tests.D2AlignedOutput
open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Bench.AllToAllVdev2DOffset
open AlignedBatch OffsetLayout
open VeriTile.Tests.FetchAddObservation (putCellWrites)
open VeriTile.Tests.D2AlignedPhase (x ones fixture example_domain)

set_option maxRecDepth 16000
set_option maxHeartbeats 2000000

theorem readback :
    let l := kernel 2 x putCellWrites
    ∃ cs s ds u es f, Run l (l.initial fixture) cs s ∧ (∀ t < 1024, Waited s t) ∧
      Run l s ds u ∧ (∀ t < 1024, Waited2 u t) ∧ Run l u es f ∧ Complete f ∧
      f.mem.cell (outputAddr 17 0 16) = .of .int 16 ∧
      f.mem.cell (outputAddr 17 1 0) = .of .int 18 ∧
      f.mem.cell (outputAddr 17 1 0) ≠ .of .int 17 ∧
      f.mem.cell (outputAddr 17 31 16) = .of .int 574 ∧
      f.mem.cell (slotAddr 31) = .of .int 576 ∧
      f.mem.cell (source 17 31 16) = .of .int 1 := by
  obtain ⟨h,mc,head,init⟩ := example_domain
  obtain ⟨cs,s,ds,u,es,f,a,wait,b,wait',c,done,_,inputs,slots,result⟩ :=
    complete_scan (by decide : 1 < 2) putCellWrites h mc head init
  have second : f.mem.cell (outputAddr 17 1 0) = .of .int 18 := result 1 0 (by decide)
  refine ⟨cs,s,ds,u,es,f,a,wait,b,wait',c,done,result 0 16 (by decide),second,?_,
    result 31 16 (by decide),slots 31,inputs 31 16 (by decide)⟩
  intro wrong
  have diff : (18 : Int) ≠ 17 := by decide
  exact diff (Option.some.inj (congrArg (fun v : MemCell => v.readAs .int) (second.symm.trans wrong)))

/-- The layout here indexes the post-exchange table. No 17-rank
exchange is executed by this local scan. -/
theorem layout :
    let p : Route := ⟨17,32,Bool.true⟩
    let l := kernel 2 x putCellWrites
    ∃ cs f, Run l (l.initial fixture) cs f ∧ Complete f ∧
      ∀ k < 544, f.mem.cell ⟨.global 0,"loc",k⟩ =
        .of .int (p.localOffSpec 2 (fun _ _ => 1) 0 k : Int) := by
  obtain ⟨h,mc,head,init⟩ := example_domain
  exact complete_offsets (by decide : 1 < 2) ⟨17,32,Bool.true⟩ (fun _ _ => 1) 0 putCellWrites h rfl mc head init

/-- With five-element alignment, the first gap is three and the last
partial slot includes all 32 gaps. The last cell contains offset 636. -/
theorem readback_five :
    let l := kernel 5 x putCellWrites
    ∃ cs s ds u es f, Run l (l.initial fixture) cs s ∧ (∀ t < 1024, Waited s t) ∧
      Run l s ds u ∧ (∀ t < 1024, Waited2 u t) ∧ Run l u es f ∧ Complete f ∧
      f.mem.cell (outputAddr 17 1 0) = .of .int 20 ∧
      f.mem.cell (outputAddr 17 1 0) ≠ .of .int 18 ∧
      f.mem.cell (outputAddr 17 31 16) = .of .int 636 ∧
      f.mem.cell (slotAddr 31) = .of .int 640 := by
  obtain ⟨h,mc,_,init⟩ := example_domain
  have head : AlignedBounds.Headroom 5 17 ones := by unfold AlignedBounds.Headroom; decide
  obtain ⟨cs,s,ds,u,es,f,a,wait,b,wait',c,done,_,_,slots,result⟩ :=
    complete_scan (by decide : 1 < 5) putCellWrites h mc head init
  have second : f.mem.cell (outputAddr 17 1 0) = .of .int 20 := result 1 0 (by decide)
  refine ⟨cs,s,ds,u,es,f,a,wait,b,wait',c,done,second,?_,result 31 16 (by decide),slots 31⟩
  intro wrong
  have diff : (20 : Int) ≠ 18 := by decide
  exact diff (Option.some.inj (congrArg (fun v : MemCell => v.readAs .int) (second.symm.trans wrong)))

/-- All active cells of the same fixture agree with the five-aligned layout. -/
theorem layout_five :
    let p : Route := ⟨17,32,Bool.true⟩
    let l := kernel 5 x putCellWrites
    ∃ cs f, Run l (l.initial fixture) cs f ∧ Complete f ∧
      ∀ k < 544, f.mem.cell ⟨.global 0,"loc",k⟩ =
        .of .int (p.localOffSpec 5 (fun _ _ => 1) 0 k : Int) := by
  obtain ⟨h,mc,_,init⟩ := example_domain
  have head : AlignedBounds.Headroom 5 17 ones := by unfold AlignedBounds.Headroom; decide
  exact complete_offsets (by decide : 1 < 5) ⟨17,32,Bool.true⟩ (fun _ _ => 1) 0
    putCellWrites h rfl mc head init

#axiomsClean readback
/--
info: Trust assumptions used by readback:
  none
-/
#guard_msgs in
#print_trust_assumptions readback

#axiomsClean layout
/--
info: Trust assumptions used by layout:
  none
-/
#guard_msgs in
#print_trust_assumptions layout

#axiomsClean readback_five
/--
info: Trust assumptions used by readback_five:
  none
-/
#guard_msgs in
#print_trust_assumptions readback_five

#axiomsClean layout_five
/--
info: Trust assumptions used by layout_five:
  none
-/
#guard_msgs in
#print_trust_assumptions layout_five

end VeriTile.Tests.D2AlignedOutput
