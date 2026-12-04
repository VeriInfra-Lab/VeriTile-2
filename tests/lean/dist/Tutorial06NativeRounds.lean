import bench.dist.tutorials.T06.Proofs.NativeRounds

/-! The two-node host loop calls the same native barrier twice. Observe the
physical flag PE3 uses for PE2's publications, and an unrelated allocation. -/
namespace VeriTile.Tests.T06NativeRounds
open VeriTile.Dist VeriTile.Bench.T06.NativeRounds
open VeriTile.Tests.FetchAddObservation (putCellWrites)
open VeriTile.Tests.E2ReadsFromDetermined (segOf)

private def neighbor : Addr := ⟨.global 3,"payload",0⟩
private def raw : DistState :=
  { (DistState.single default) with
    numRanks := 4
    cell := fun p => if p = neighbor then .of .int 29 else .of .int 0 }
private def init := raw.putCell flag (.of .nat 0)

example : Frontend.SignalRegion.Reading.int32.install "flag" raw flag = .ok init := by rfl

/-- The same nonempty completed execution gives both synchronization edges.
The source read in the second round cannot come from the first round's
release. The physical signed payload neighbour survives. -/
theorem two_host_iterations :
    ∃ cs f, Run (launch 2 putCellWrites) ((launch 2 putCellWrites).initial init) cs f ∧
      Complete f ∧ (f.mem.cell flag).readAs .nat = some 0 ∧
      (f.mem.cell neighbor).readAs .int = some 29 ∧
      (f.history.filterMap writtenBit).count Bool.true = 2 ∧
      (f.history.filterMap writtenBit).count Bool.false = 2 ∧
      DirectHB (launch 2 putCellWrites) f.history neighbor 2 4 ∧
      DirectHB (launch 2 putCellWrites) f.history neighbor 8 10 ∧
      ¬ ReadsFrom f.history 2 10 (.word flag) := by
  obtain ⟨cs,f,rr,done_,history,zero,frame⟩ := complete_rounds 2 putCellWrites init rfl
  obtain ⟨posts,resets,_⟩ := every_completion (by rfl) rr done_
  have one := current_release (launch 2 putCellWrites) neighbor [] (cycleLog ++ [segOf sender,segOf receiver])
  have two := current_release (launch 2 putCellWrites) neighbor cycleLog [segOf sender,segOf receiver]
  have cross := previous_release_excluded [] [segOf sender,segOf receiver]
  refine ⟨cs,f,rr,done_,zero,?_,posts,resets,?_,?_,?_⟩
  · rw [frame neighbor (by decide)]; rfl
  all_goals rw [history]
  · simpa [List.replicate_succ,List.append_assoc] using one.2
  · simpa [List.replicate_succ,List.append_assoc] using two.2
  · simpa [List.replicate_succ,List.append_assoc] using cross

example {s cs} (rr : Run (launch 2 putCellWrites) ((launch 2 putCellWrites).initial init) cs s) :
    AlternatingState s := every_prefix rfl rr
#axiomsClean two_host_iterations
#print_trust_assumptions two_host_iterations
end VeriTile.Tests.T06NativeRounds
