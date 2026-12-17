import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.AlignedBoth
import tests.lean.dist.FetchAddObservation

/-! #1530. Seventeen ones per row force a one-cell shift each time.
The same run passes the first barrier in all 1024 lanes, then commits
the 32 aligned row ends without any intervention at the barrier. -/

namespace VeriTile.Tests.D2AlignedPhase
open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Bench.AllToAllVdev2DOffset
open AlignedBatch AlignedRow
open AlignedLaunch (cta lane)
open AlignedFirstRun (initial)
open VeriTile.Tests.FetchAddObservation (putCellWrites)

set_option maxHeartbeats 2000000
set_option maxRecDepth 16000

def x : Input := fun _ i => if i.val < 17 then 1 else 0
def ones (_ : Nat) := 1

def fixture : DistState where
  numRanks := 2
  cell p := if p.region = "out" then .of .int 1 else .of .int 0
  context _ := ⟨(initial 17).regs, (initial 17).undef, (initial 17).numPids⟩

theorem example_domain : Domain 17 x ∧ Represents 17 ones x ∧
    AlignedBounds.Headroom 2 17 ones ∧ Entry 17 x fixture := by
  refine ⟨⟨by decide,?_,?_,?_⟩,?_,?_,rfl,?_,fun _ _ => rfl⟩
  · intro w i
    unfold x
    split <;> decide
  · intro w
    unfold ScanI32.warpTotalInt
    have h : (∑ _j ∈ Finset.range 32, (1 : Int)) = 32 := by simp
    apply lt_of_le_of_lt _ (show (32 : Int) < 2^31 by decide)
    rw [← h]
    apply Finset.sum_le_sum
    intro j _
    unfold x
    split_ifs <;> decide
  · intro w i hi
    exact if_neg (by omega)
  · intro w i hi
    simp [x,hi,ones]
  · unfold AlignedBounds.Headroom
    decide
  · intro w i hi
    unfold x
    rw [if_pos hi]
    rfl

/-- The second lane reads 17 and contributes an aligned end of 36.
All 32 updates are in one execution. The last store includes all 32 gaps. -/
theorem shifted :
    let l := kernel 2 x putCellWrites
    ∃ cs s ds f, Run l (l.initial fixture) cs s ∧
      (∀ t < 1024, Waited s t) ∧ s.mem.cell (slotAddr 1) = .of .int 17 ∧
      Run l s ds f ∧ f.mem.cell (slotAddr 0) = .of .int 18 ∧
      f.mem.cell (slotAddr 1) = .of .int 36 ∧ f.mem.cell (slotAddr 31) = .of .int 576 ∧
      f.mem.cell (slotAddr 31) ≠ .of .int 544 ∧
      f.pc (lane 31) = some (.ready (afterSecondStore 2)) ∧
      f.pc (lane 32) = some (.ready (released 2)) ∧
      f.mem.cell (source 17 0 0) = .of .int 1 := by
  obtain ⟨h,mc,head,init⟩ := example_domain
  obtain ⟨cs,s,ds,f,left,wait,slots,right,_,inputs,done,still,_⟩ :=
    through_rows (A := 2) (by decide) putCellWrites h mc head init
  have value (i : Fin 32) : f.mem.cell (slotAddr i) =
      .of .int (OffsetLayout.Route.rowStart 2 17 ones (i.val + 1) : Int) := (done i).1
  have endValue : f.mem.cell (slotAddr 31) = .of .int 576 := value 31
  have diff : (576 : Int) ≠ 544 := by decide
  have gap : f.mem.cell (slotAddr 31) ≠ .of .int 544 := by
    intro eq
    have e := congrArg (fun v : MemCell => v.readAs .int) (endValue.symm.trans eq)
    exact diff (Option.some.inj e)
  have first : s.mem.cell (slotAddr 1) = .of .int 17 := by
    have hs : total (x 1) 17 = 17 := by
      rw [(row_sums h mc 1).2]
      rfl
    rw [slots,hs]
  exact ⟨cs,s,ds,f,left,wait,first,right,value 0,value 1,endValue,gap,(done 31).2,
    (still 1 0 (by decide)).2,inputs 0 0 (by decide)⟩

/-- Same counter, new threshold. Warp zero has consumed 43 steps and
the other warps only six. Both continuations preserve the partials. -/
theorem both_rounds :
    let l := kernel 2 x putCellWrites
    (∃ cs u, Run l (l.initial fixture) cs u ∧
      Counter.value l.initialCount u.trace (.phase cta 0) = 2047 ∧
      u.pc (lane 0) = some (.ready (barrier2 2 0)) ∧
      ¬ Fire l u.toMachine (secondPending.head.emission (lane 0)) u.mem u.pending none) ∧
    ∃ cs f, Run l (l.initial fixture) cs f ∧
      Counter.value l.initialCount f.trace (.phase cta 0) = 2048 ∧
      (∀ t < 1024, Waited2 f t) ∧
      f.pc (lane 31) = some (.ready (released2 2 31)) ∧
      f.pc (lane 32) = some (.ready (released2 2 32)) ∧
      (released2 2 31).warpStep = 43 ∧ (released2 2 32).warpStep = 6 ∧
      f.mem.cell (slotAddr 31) = .of .int 576 ∧
      (f.mem.view (lane 16)).regs .int [] dest = some (Tile.scalar (16 : Int)) := by
  obtain ⟨h,mc,head,init⟩ := example_domain
  obtain ⟨cs,s,ds,f,left,_,⟨es,u,short,cu,pc,off⟩,right,cf,_,slots,targets,waited⟩ :=
    second_barrier (A := 2) (by decide) putCellWrites h mc head init
  have sum : total (x 0) 16 = 16 := by
    unfold total
    have e : (∑ _j ∈ Finset.range 16, (1 : Int)) = 16 := by simp
    rw [← e]
    refine Finset.sum_congr rfl ?_
    intro j hj
    simp only [Finset.mem_range] at hj
    rw [dif_pos (show j < 32 by omega)]
    exact if_pos (show j < 17 by omega)
  have target := (targets 0 16).target
  change (f.mem.view (lane 16)).regs .int [] dest = some (Tile.scalar (total (x 0) 16)) at target
  rw [sum] at target
  exact ⟨⟨_,u,append left short,cu.2.2,pc,off _ _ _⟩,
    _,f,append left right,cf.2.2,fun t ht => (waited t ht).1,
    (waited 31 (by decide)).2,(waited 32 (by decide)).2,rfl,rfl,slots 31,target⟩

#axiomsClean both_rounds
/--
info: Trust assumptions used by both_rounds:
  none
-/
#guard_msgs in
#print_trust_assumptions both_rounds

#axiomsClean example_domain
/--
info: Trust assumptions used by example_domain:
  none
-/
#guard_msgs in
#print_trust_assumptions example_domain

#axiomsClean shifted
/--
info: Trust assumptions used by shifted:
  none
-/
#guard_msgs in
#print_trust_assumptions shifted

end VeriTile.Tests.D2AlignedPhase
