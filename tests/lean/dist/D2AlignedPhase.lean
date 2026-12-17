import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.AlignedMarch
import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.AlignedSweep
import tests.lean.dist.FetchAddObservation

/-! #1530. Seventeen ones per row force a one-cell shift each time.
The first barrier is reached by all 1024 lanes. For the second run we
install five control registers for warp zero at that cut. This fixture
does not yet show the preceding code retained those five bindings. -/

namespace VeriTile.Tests.D2AlignedPhase
open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Bench.AllToAllVdev2DOffset
open AlignedBatch AlignedRow
open AlignedLaunch (cta lane)
open AlignedExec (reg)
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

def bind (regs : RegFile) (t : Nat) : RegFile :=
  let b : BlockState := { (default : BlockState) with regs := regs }
  let b := b.setReg (reg Bool.false "i") .int [] (Tile.scalar 0)
  let b := b.setReg (reg Bool.false "total_tiles") .int [] (Tile.scalar 32)
  let b := b.setReg (reg Bool.false "num_tiles_per_row") .int [] (Tile.scalar 1)
  let b := b.setReg (reg Bool.false "warp_id") .nat [] (Tile.scalar 0)
  (b.setReg (reg Bool.false "lane_id") .nat [] (Tile.scalar t)).regs

def atCut (s : Config Cursor) : Config Cursor :=
  { s with mem := { s.mem with context := fun a =>
      let c := s.mem.context a
      match a with
      | .thread _ 0 t => if t < 32 then { c with regs := bind c.regs t } else c
      | _ => c } }

theorem bindings (s : Config Cursor) (i : Fin 32) :
    SecondInput 0 i ((atCut s).mem.view (lane i.val)) := by
  have regs : ((atCut s).mem.view (lane i.val)).regs =
      bind (s.mem.context (lane i.val)).regs i.val := by
    change ((atCut s).mem.context (lane i.val)).regs = _
    simp only [atCut,lane,i.isLt,↓reduceIte]
  constructor <;> rw [regs] <;> simp [bind,BlockState.setReg,reg,ScanExtract.scanLayout]

/-- The second lane reads 17 and contributes an aligned end of 36.
All 32 updates are in one execution. The last store includes all 32 gaps. -/
theorem shifted :
    let l := kernel x putCellWrites
    ∃ cs s ds f, Run l (l.initial fixture) cs s ∧
      (∀ t < 1024, Waited s t) ∧ s.mem.cell (slotAddr 1) = .of .int 17 ∧
      Run l (atCut s) ds f ∧ f.mem.cell (slotAddr 0) = .of .int 18 ∧
      f.mem.cell (slotAddr 1) = .of .int 36 ∧ f.mem.cell (slotAddr 31) = .of .int 576 ∧
      f.mem.cell (slotAddr 31) ≠ .of .int 544 ∧
      f.pc (lane 31) = some (.ready afterSecondStore) ∧
      f.pc (lane 32) = some (.ready released) ∧
      f.mem.cell (source 17 0 0) = .of .int 1 := by
  obtain ⟨h,mc,head,init⟩ := example_domain
  obtain ⟨cs,s,left,clean,inputs,wait,slots,_⟩ := first_barrier putCellWrites h init
  have ready : ∀ i, PhaseReady (atCut s) i :=
    fun i => ⟨(wait i.val (by omega)).2,bindings s i⟩
  obtain ⟨ds,f,right,_,done,frame,still,_⟩ :=
    scan_warp (s := atCut s) (cells := putCellWrites) h mc head clean ready slots 32 le_rfl
  have value (i : Fin 32) : f.mem.cell (slotAddr i) =
      .of .int (OffsetLayout.Route.rowStart 2 17 ones (i.val + 1) : Int) := (done i i.isLt).1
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
  refine ⟨cs,s,ds,f,left,fun t ht => (wait t ht).1,first,right,value 0,value 1,endValue,
    gap,(done 31 (by decide)).2,(still 32 le_rfl).1.trans (wait 32 (by decide)).2,?_⟩
  rw [frame _ (by intros; simp [source,slotAddr])]
  exact inputs 0 0 (by decide)

#axiomsClean example_domain
/--
info: Trust assumptions used by example_domain:
  none
-/
#guard_msgs in
#print_trust_assumptions example_domain

#axiomsClean bindings
/--
info: Trust assumptions used by bindings:
  none
-/
#guard_msgs in
#print_trust_assumptions bindings

#axiomsClean shifted
/--
info: Trust assumptions used by shifted:
  none
-/
#guard_msgs in
#print_trust_assumptions shifted

end VeriTile.Tests.D2AlignedPhase
