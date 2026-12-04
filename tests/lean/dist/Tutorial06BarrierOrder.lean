import bench.dist.tutorials.T06.Proofs.BarrierOrder
import tests.lean.dist.FetchAddObservation

namespace VeriTile.Tests.T06BarrierOrder
open VeriTile.Triton VeriTile.Interp VeriTile.Dist VeriTile.Bench.T06 VeriTile.Bench.T06.WorldBarrier
open private outcome checked replay sweep from bench.dist.tutorials.T06.Proofs.BarrierSweep

/-- Stop just after PE0 returns from GE4. Other proxies are still live.
PE2's remote partial is seven, while PE0's old destination held zero.
The all-prefix result supplies a delivery and a paired acquire before GE4. -/
theorem first_return :
    let w := FetchAddObservation.putCellWrites
    let mem := afterLocal fourWords
    let l := launch Bool.true w
    ∃ cs f, Run l (l.initial mem) cs f ∧ ¬ Complete f ∧
      f.history[53]? = some (.issued (proxy 0) ⟨proxy 0,waitAll,.noValue⟩) ∧
      ∃ j t, j < t ∧ t < 53 ∧ HB l f.history (dstOf 2) j t ∧
        (readBF16 (mem.cell (dstOf 2))).bind FP.Value.toRat? = some 0 ∧
        (readBF16 (f.mem.cell (dstOf 2))).bind FP.Value.toRat? = some 7 := by
  let w := FetchAddObservation.putCellWrites
  let mem := afterLocal fourWords
  let st := (launch Bool.true w).initial mem
  let f := outcome w st (sweep.take 25)
  have valid : checked w st (sweep.take 25) = Bool.true := by rfl'
  obtain ⟨⟨cs,run⟩,_⟩ := replay w mem st (sweep.take 25) ⟨[],.nil _⟩ rfl valid
  have seen : f.history[53]? = some (.issued (proxy 0) ⟨proxy 0,waitAll,.noValue⟩) := by rfl'
  obtain ⟨j,_,_,t,lt,lt53,_,_,cell,edge⟩ := ge4_deliveries run 0 seen 2
  refine ⟨cs,f,run,?_,seen,j,t,lt,lt53,edge rfl,?_,?_⟩
  · intro done_
    have live : f.pc (proxy 1) ≠ none := by decide +kernel
    exact live (done_.1 _)
  · decide +kernel
  · change f.mem.cell (dstOf 2) = mem.cell (srcOf 2) at cell
    rw [cell]; decide +kernel

#axiomsClean first_return
#print_trust_assumptions first_return
end VeriTile.Tests.T06BarrierOrder
