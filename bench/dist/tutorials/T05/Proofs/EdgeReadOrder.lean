import bench.dist.tutorials.T05.Proofs.AlignedFootprint
import bench.dist.tutorials.T05.Proofs.Lanes
import tests.lean.dist.Tutorial05

/-! Recover the copy writer for actual source descriptor reads and check its order
in the existing pilot history. The tile segments retain the pilot footprints. -/
namespace VeriTile.Bench.T05.Aligned
open VeriTile.Tests.E2ReadsFromDetermined (progIndex filterA_index segOf fullLog)
open VeriTile.Triton VeriTile.Dist VeriTile.Tests.T05Pilot VeriTile.Tests.T05Pilot.Whole
open private source_reads_descriptor read_mask rowStart colStart word inputDesc descriptor
  from bench.dist.tutorials.T05.Proofs.AlignedFootprint

/-- Every actual descriptor read has a physical copy writer, including when
an enabled padded lane crosses a logical sender boundary. The writer is
recovered from the absolute row of the physical address. -/
theorem source_read_has_copy {n rows cols : Nat} (r : Fin n) (pid : Fin (tiles rows cols))
    (s : BlockState) (id : s.pids 0 = pid.val) (grid : s.numPids 0 = tiles rows cols)
    (p : Addr) (access : p ∈ sourceReads r rows cols pid s) :
    ∃ (writer : Fin n) (u : Coordinate rows cols), p = scatterSlot r writer u.1 u.2 := by
  rw [source_reads_descriptor r pid s id grid] at access
  obtain ⟨src,_,i,j,mask,rfl⟩ := access
  obtain ⟨rowBound,colBound⟩ := (read_mask src pid i j).mp mask
  let absolute := rowStart cols pid + src.val * rows + i.val
  have pos : 0 < rows := by
    by_contra! h; have hz : rows = 0 := by omega
    simp [hz] at rowBound
  have inBounds : absolute < n * rows := by simpa [absolute,Nat.mul_comm n rows] using rowBound
  let writer : Fin n := ⟨absolute / rows,(Nat.div_lt_iff_lt_mul pos).mpr inBounds⟩
  let u : Coordinate rows cols := (⟨absolute % rows,Nat.mod_lt _ pos⟩,⟨_,colBound⟩)
  refine ⟨writer,u,?_⟩
  have split : absolute / rows * rows + absolute % rows = absolute := by
    rw [Nat.mul_comm (absolute/rows) rows,Nat.div_add_mod]
  simp [word,inputDesc,descriptor,scatterSlot,u,writer,split,absolute]

/-- At a reachable ready tile in the signed pilot, even a padded lane's actual
physical source address has already been written by its own sender. This
is a fact about the pilot configuration and the source read set separately. -/
theorem source_read_at_ready {n lanes rows cols : Nat} {w : CellWrites}
    {x : RankTensor n (Fin (n*rows) × Fin cols)} {initial : DistState} {sched : Schedule}
    {f : Config Nat} (init : Initial x initial) (fits : n ≤ lanes)
    (run : Run (launch Bool.true n lanes rows cols w)
      ((launch Bool.true n lanes rows cols w).initial initial) sched f)
    (r : Fin n) (b : Fin (tiles rows cols)) (ready : f.pc (Stream.tile r b) = some (.ready 1))
    (s : BlockState) (id : s.pids 0 = b.val) (grid : s.numPids 0 = tiles rows cols)
    (p : Addr) (access : p ∈ sourceReads r rows cols b s) :
    ∃ (writer : Fin n) (u : Coordinate rows cols),
      p = scatterSlot r writer u.1 u.2 ∧ p ∈ copyWrites rows cols writer ∧ CopyDone f writer ∧
      (f.mem.cell p).readAs .real = some ((x writer (finProdFinEquiv (r,u.1),u.2)) : WithBot ℝ) := by
  obtain ⟨writer,u,rfl⟩ := source_read_has_copy r b s id grid p access
  have copied := copyBeforeTile init fits run r b ready writer
  have data := values_of_classified_run init.inputs
    (fun prior st => classifyValueStep (reachableShape prior) st (copyBeforeTile init fits prior)) run
  exact ⟨writer,u,rfl,⟨r,u,rfl⟩,copied,data.scatter writer copied r u⟩

/-- The signed pilot has an address-indexed ordering chain from the physical
copy writer to the consuming tile event, including at source addresses missing
from the pilot tile's recorded read set. -/
theorem source_read_order {n lanes rows cols : Nat} {w : CellWrites}
    {x : RankTensor n (Fin (n*rows) × Fin cols)} {initial : DistState} {sched : Schedule}
    {f : Config Nat} (init : Initial x initial) (fits : n ≤ lanes)
    (run : Run (launch Bool.true n lanes rows cols w)
      ((launch Bool.true n lanes rows cols w).initial initial) sched f)
    (r : Fin n) (b : Fin (tiles rows cols)) (s : BlockState) (id : s.pids 0 = b.val)
    (grid : s.numPids 0 = tiles rows cols) (p : Addr) (access : p ∈ sourceReads r rows cols b s) :
    ∃ writer : Fin n, p ∈ copyWrites rows cols writer ∧
      ∀ (i j : Nat) (rd wr rd' wr' : Set Addr),
        f.history[i]? = some (.segment (Stream.host writer) rd wr) →
        f.history[j]? = some (.segment (Stream.tile r b) rd' wr') →
        progIndex f.history i (Stream.host writer) = 0 →
        progIndex f.history j (Stream.tile r b) = 2 →
        HB (launch Bool.true n lanes rows cols w) f.history p i j := by
  obtain ⟨writer,u,rfl⟩ := source_read_has_copy r b s id grid p access
  refine ⟨writer,⟨r,u,rfl⟩,?_⟩
  intro i j rd wr rd' wr' host tile hi hj
  exact scatterHB init fits run writer r b i j rd wr rd' wr' _ host tile hi hj

#axiomsClean source_read_at_ready
#axiomsClean source_read_order
#axiomsClean source_read_has_copy


/-- Recover a real segment and its local cursor position from a completed
role's projected log. Erasure is used only to find its index. -/
private theorem completed_segment {n lanes rows cols : Nat} {w : CellWrites} {initial : DistState}
    {cs f} (run : Run (launch Bool.true n lanes rows cols w)
      ((launch Bool.true n lanes rows cols w).initial initial) cs f) (done : Complete f)
    (role : Role n lanes rows cols) (k : Nat)
    (entry : (fullLog role.owner (role.groups Bool.true))[k]? = some (segOf role.owner)) :
    ∃ i rd wr, f.history[i]? = some (.segment role.owner rd wr) ∧ progIndex f.history i role.owner = k := by
  have log := BF16.completedRoleLog run done role
  obtain ⟨i,atI,pos⟩ := filterA_index role.owner _ k _ (log.symm ▸ entry)
  rw [List.getElem?_map] at atI
  obtain ⟨x,atX,ex⟩ := Option.map_eq_some_iff.mp atI
  rw [progIndex_erase] at pos
  cases x <;> cases ex
  exact ⟨i,_,_,atX,pos⟩

namespace EdgeOrder
open VeriTile.Tests.FetchAddObservation (putCellWrites)
noncomputable section

private def inputs : RankTensor 2 (Fin (2*257) × Fin 64) := fun src _ => (src.val+1 : Nat)
/-- Input words hold one on PE0 and two on PE1; the scatter buffer starts at zero. -/
def initial : DistState where
  numRanks := 2
  cell p := if p.region = "input" then match p.space with
    | .global src => finiteCell (src+1 : Nat)
    | _ => .of .nat 0
    else if p.region = "scatter" then finiteCell 0 else .of .nat 0
  context := (DistState.single default).context

private theorem starts : Initial inputs initial := by
  refine ⟨?_,?_,?_⟩
  · intro src peer u; simp [inputSlot,inputs,initial,finiteCell]
  · intro r t; rfl
  · intro r stage; rfl

abbrev pilot := launch Bool.true 2 128 257 64 putCellWrites
private def block : BlockState := { (default : VeriTile.Triton.BlockState) with pids := fun _ => 1, numPids := fun _ => 2 }
private abbrev writer := (1 : Fin 2)
private abbrev rank := (0 : Fin 2)
private abbrev tile : Fin (tiles 257 64) := ⟨1,by decide⟩
private abbrev host := Stream.host writer
private abbrev cta := Stream.tile rank tile
private abbrev wait := take cta (Stream.streamCounter rank Bool.true) .gpu 128

open private ownerInj from tests.lean.dist.Tutorial05DRF in
/-- In one complete two-rank, 128-lane pilot schedule the physical copy to
word 16448 precedes PE0's last tile in HB for that word. The real recorded
tile segment omits the extra source read. Its threshold-128 stream wait
fires in this same history. Both source and destination coordinates are
fixed, and the copied real word changes from zero to two. -/
theorem completed_edge_order :
    BF16.edgeWord = (⟨.global 0,"scatter",16448⟩ : Addr) ∧
    BF16.edgeWord ∈ sourceReads rank 257 64 tile block ∧
    BF16.edgeWord ∉ @readsOf 2 257 64 rank tile ∧
    (initial.cell BF16.edgeWord).readAs .real = some (0 : WithBot ℝ) ∧
    ∃ cs f, Run pilot (pilot.initial initial) cs f ∧ Complete f ∧
      (f.mem.cell BF16.edgeWord).readAs .real = some (2 : WithBot ℝ) ∧
      ∃ i j k rd wr rd' wr',
        f.history[i]? = some (.segment host rd wr) ∧ progIndex f.history i host = 0 ∧ BF16.edgeWord ∈ wr ∧
        f.history[k]? = some (.issued cta wait) ∧ progIndex f.history k cta = 1 ∧ k < j ∧
        (∀ lane : Fin 128, ∃ m < k, f.history[m]? = some (arrival rank lane Bool.true)) ∧
        f.history[j]? = some (.segment cta rd' wr') ∧ progIndex f.history j cta = 2 ∧ BF16.edgeWord ∉ rd' ∧
        HB pilot f.history BF16.edgeWord i j := by
  have fits : 2 ≤ 128 := by decide
  obtain ⟨cs,f,run,done⟩ := ScheduleProof.completeRun fits putCellWrites starts
  have data := values_of_classified_run starts.inputs
    (fun prior st => classifyValueStep (reachableShape prior) st (copyBeforeTile starts fits prior)) run
  have copied : CopyDone f writer := by unfold CopyDone; rw [done.1]; simp
  have stored := data.scatter writer copied rank ((0,0) : Coordinate 257 64)
  have value : (f.mem.cell BF16.edgeWord).readAs .real = some (2 : WithBot ℝ) := stored
  obtain ⟨i,rd,wr,atHost,posHost⟩ := completed_segment run done (.copy writer) 0 rfl
  obtain ⟨j,rd',wr',atTile,posTile⟩ := completed_segment run done (.tile rank tile) 2 rfl
  obtain ⟨k,lt,atWait,posWait⟩ := earlierIssue (reachableShape run) (.tile rank tile) atTile rfl
    (k := 1) (e := wait) rfl (by rw [posTile]; decide)
  have allArrived (lane : Fin 128) : ∃ m < k, f.history[m]? = some (arrival rank lane Bool.true) := by
    apply everyLaneBefore run (r := rank) (post := Bool.true) _ atWait (by rfl) lane
    intro p hp
    cases hp
    rfl
  have actualWrite : BF16.edgeWord ∈ wr := by
    obtain ⟨role,pc,mem,eq,_,wrs,pos⟩ := segmentFacts run atHost
    obtain rfl := ownerInj (s := (Role.copy writer : Role 2 128 257 64)) eq
    rw [wrs]
    cases pc with
    | zero => exact ⟨rank,((0,0) : Coordinate 257 64),rfl⟩
    | succ v =>
      have size : (VeriTile.Tests.E2ReadsFromDetermined.logUpTo host
          ((Role.copy writer : Role 2 128 257 64).groups Bool.true) (v+1)).length = 2 := by
        simp [Role.groups,VeriTile.Tests.E2ReadsFromDetermined.logUpTo,VeriTile.Tests.E2ReadsFromDetermined.groupLog]
      have contradiction : (0 : Nat) = 2 := posHost.symm.trans (pos.trans size)
      cases contradiction
  have omitted : BF16.edgeWord ∉ rd' := by
    obtain ⟨role,pc,mem,eq,rds,_,_⟩ := segmentFacts run atTile
    obtain rfl := ownerInj (s := (Role.tile rank tile : Role 2 128 257 64)) eq
    rw [rds]
    cases pc with
    | zero => exact Set.notMem_empty _
    | succ v =>
      cases v with
      | zero => exact BF16.outsidePilotReads
      | succ => exact Set.notMem_empty _
  have extra := partial_rows_extra block rfl rfl
  exact ⟨rfl,extra.1,extra.2,rfl,cs,f,run,done,value,i,j,k,rd,wr,rd',wr',
    atHost,posHost,actualWrite,atWait,posWait,lt,allArrived,atTile,posTile,omitted,
    scatterHB starts fits run writer rank tile i j rd wr rd' wr' _ atHost atTile posHost posTile⟩

#axiomsClean completed_edge_order
#print_trust_assumptions completed_edge_order
end
end EdgeOrder
end VeriTile.Bench.T05.Aligned
