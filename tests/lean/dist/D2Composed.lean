import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.ComposedCorrect
import tests.lean.dist.D2PerThread

/-! Public D2 composition client. Tests the input before the scan, the
actual get and wait emissions, and memory after completion. -/
namespace VeriTile.Tests.D2Composed
open VeriTile.Dist VeriTile.Triton
open VeriTile.Bench.AllToAllVdev2DOffset
open LaunchModel FixedPart Collapsed PerThreadModel PerThreadBehaves PerThreadHeadline
open PlanLaunch Composed
open VeriTile.Tests.D2PerThread
noncomputable section

/-- Perturb one cell at a time, keeping the task, rank and peer fixed.
Test the actual next event even on states that the segment would reject. -/
def altered (n src dst : Nat) : DistState :=
  { σ₀ with cell := fun q =>
    MemCell.of .nat (if q.region = "out_splits" then n else
              if q.region = "source_offset" then src else dst) }

def addresses (n src dst : Nat) : List Addr × List Addr :=
  let t := fromCells 0 1 1 2 (altered n src dst)
  (t.src, t.dst)

theorem table_reads :
    addresses 2 9 11 = ([sendCell 0 9, sendCell 0 10], [recvCell 1 11, recvCell 1 12]) ∧
    addresses 1 9 11 = ([sendCell 0 9], [recvCell 1 11]) ∧
    addresses 1 8 11 = ([sendCell 0 8], [recvCell 1 11]) ∧
    addresses 1 9 15 = ([sendCell 0 9], [recvCell 1 15]) := by
  exact ⟨rfl,rfl,rfl,rfl⟩

theorem task_two : 2 ∈ P2.tasks 1 1 := by decide

theorem issue_two (port : ScanPort P2) (w : CellWrites) (s : DistState) :
    ((wide (launch port 32 (by decide) .global w)).program (cta 1 1)).next 2 s =
      .emitGroup (emitE (cta 1 1) (.initiate (fromCells 0 1 1 2 s))) [] (fun _ => 3) := by
  exact at_get port (r := 1) (pid := 1) (pc := 2) (k := 2) ⟨0,by decide,by decide⟩ s

#axiomsClean table_reads
#axiomsClean issue_two

def input := initX P2 {σ₀ with numRanks := 2}

theorem input_pre : D2Pre P2 input := initX_pre P2 _

/-- Rank 1 task 2 reads seven rows starting at row 9 of rank 0.
The destination begins at row 11 after scanning lengths 5 and 6.
The source offset is overwritten with the local offset after the get. -/
def Observed (f : Config Nat) : Prop :=
  input.cell (recvCell 1 11) = MemCell.of .nat 0 ∧
  f.mem.cell (recvCell 1 11) = MemCell.of .nat 16 ∧
  ReadsNat f.mem (srcOffCell 1 2) 11 ∧
  progEmits f.history (thr 1 0) = thrEmList 32 1 0 ∧
  (∃ s, ReadsNat s (outSplitsCell 1 2) 7 ∧ ReadsNat s (srcOffCell 1 2) 9 ∧
    ReadsNat s (localOffCell 1 2) 11 ∧
    emitE (cta 1 1) (.initiate (fromCells 0 1 1 2 s)) ∈ progEmits f.history (cta 1 1)) ∧
  emitE (cta 1 1) (.wait (gridBar 1) .ge 2 (.atomic .gpu .acquire)) ∈
    progEmits f.history (cta 1 1) ∧
  (quietStep P2 1 1).head ∈ progEmits f.history (cta 1 1) ∧
  emitE (cta 1 1) (.wait (gridBar 1) .ge 4 (.atomic .gpu .acquire)) ∈
    progEmits f.history (cta 1 1)

theorem observed (port : ScanPort P2) (w : CellWrites) {sc f}
    (run : Run (wide (launch port 32 (by decide) .global w))
      ((wide (launch port 32 (by decide) .global w)).initial input) sc f) (done : Complete f) :
    Observed f := by
  obtain ⟨hdel,-,htab,-⟩ :=
    (wide_correct port 32 (by decide) .global w input input_pre).1.2 sc f run done
  have row : f.mem.cell (recvCell 1 (P2.localOff 1 2 + 0)) =
      input.cell (sendCell (P2.route.taskPeer 2) (P2.route.srcOff P2.inOff 1 2 + 0)) :=
    hdel 1 2 (by decide) 0 (by decide)
  rw [show P2.localOff 1 2 = 11 by decide, show P2.route.taskPeer 2 = 0 by decide,
    show P2.route.srcOff P2.inOff 1 2 = 9 by decide] at row
  obtain ⟨_,_,mid,_,_,_,_,_,_,_,_,⟨len,src,dst⟩,issued,first,quiet,last⟩ :=
    wide_get_fired port input_pre run done task_two
  exact ⟨by simp [input,initX,recvCell], by simpa [input,initX,sendCell] using row,
    (htab 1 2 (by decide)).2.1, wide_thread_trace port input_pre run done 1 0,
    ⟨mid.mem,len,src,dst,issued⟩,first,quiet,last⟩

#axiomsClean observed

open ScanWitnesses

def shape : Shape := ⟨.fp16,1,by decide,by decide,1,by decide⟩

/-- Check both register orders with unequal dimensions. Equality of the
product alone would not detect an extra swap at the call site. -/
theorem dimensions :
    let row := config shape {P2 with E := 3} 0
    let col := config shape {P2 with E := 3, rankInRow := Bool.false} 1
    (row.M,row.N) = (2,3) ∧ (col.M,col.N) = (3,2) := by
  exact ⟨rfl,rfl⟩

theorem fits : Fits P2 := by
  intro r
  fin_cases r <;> decide

theorem rounds (r : Fin 2) :
    shape.threads = 32 ∧ (config shape P2 r).numIters = 1 := by
  refine ⟨rfl,?_⟩
  rw [ScanExec.ScanConfig.numIters, Composed.count]
  change ScanBridge.iters 4 1 = 1
  decide

def model := composedLaunch shape P2 .global scanCellWrites fits

/-- A two-rank, two-CTA-per-rank run with a 32-lane scan at each rank,
the actual waits, a remote transfer and a nonzero memory change. -/
theorem remote_run :
    ∃ sc f, Run model (model.initial input) sc f ∧ Complete f ∧
      ¬ DataRace model f.history ∧
      (∀ r, ScanAt shape P2 .global scanCellWrites fits input sc f r) ∧ Observed f := by
  obtain ⟨sc,f,run,done,drf⟩ :=
    (composed_correct shape P2 .global scanCellWrites fits input input_pre).2.1
  exact ⟨sc,f,run,done,drf,scan_fired shape P2 .global scanCellWrites fits input_pre run done,
    observed (portOf shape P2 .global scanCellWrites fits) scanCellWrites run done⟩

/-- With each length equal to 2^29 the segment must refuse to
select a result. The flat scan requires a strict signed bound. -/
theorem reject_overflow :
    scanRun shape P2 .global scanCellWrites 1 (altered (2^29) 0 0) = none := by
  have bad : ¬ InRange P2 1 (altered (2^29) 0 0) := by
    unfold InRange
    change ¬ (2^29 + 2^29 + 2^29 + 2^29 : Nat) < 2^31
    decide
  rw [scanRun_eq, if_neg bad]

#axiomsClean dimensions
#axiomsClean rounds
#axiomsClean remote_run
#axiomsClean reject_overflow
#print_trust_assumptions remote_run
/--
info: Trust assumptions used by VeriTile.Bench.AllToAllVdev2DOffset.Composed.composed_correct:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.AllToAllVdev2DOffset.Composed.composed_correct
/--
info: Trust assumptions used by VeriTile.Bench.AllToAllVdev2DOffset.Composed.footprint_covers:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.AllToAllVdev2DOffset.Composed.footprint_covers
/--
info: Trust assumptions used by VeriTile.Bench.AllToAllVdev2DOffset.Composed.scan_fired:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.AllToAllVdev2DOffset.Composed.scan_fired
#print_trust_assumptions wide_get_fired

end
end VeriTile.Tests.D2Composed
