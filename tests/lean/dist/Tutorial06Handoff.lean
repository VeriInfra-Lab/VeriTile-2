import bench.dist.tutorials.T06.CompletionIdentity
import bench.dist.tutorials.T06.K11Offset

namespace VeriTile.Tests.T06Handoff
open VeriTile.Triton VeriTile.Dist
open VeriTile.Bench.T06.TransferHandoff

private def sevens : DistState :=
  { (DistState.single default) with
    numRanks := 4
    cell := fun p => if p = src ∨ p = own then .of .real 14 else .of .real 0 }

/-- Four ranks contribute seven at the selected row. Both per-node partials
are fourteen. Delivery and final reduction put twenty-eight in rank 3's
physical output. -/
theorem fourSevens :
    let w := FetchAddObservation.putCellWrites
    let s := sevens
    ∃ f, Run (launch Bool.true w) ((launch Bool.true w).initial s)
      [.agent writer,.agent writer,.delivery 1,.agent reader,.agent reader,.agent reader,.agent writer] f ∧
      Complete f ∧ f.mem.cell out = .of .real 28 ∧ HB (launch Bool.true w) f.history remote 2 5 := by
  dsimp only
  obtain ⟨f,run,done,value,edge⟩ := coveredS7 FetchAddObservation.putCellWrites sevens
    (fun _ _ => (7 : ℝ)) (by norm_num [sevens]) (by norm_num [sevens])
  exact ⟨f,run,done,by rw [value]; change MemCell.of .real ((7+7)+(7+7) : ℝ) = _; norm_num,edge⟩

#axiomsClean fourSevens
#print_trust_assumptions fourSevens
#print_trust_assumptions VeriTile.Bench.T06.K11Offset.deleted_acquire_changes_flag

end VeriTile.Tests.T06Handoff
