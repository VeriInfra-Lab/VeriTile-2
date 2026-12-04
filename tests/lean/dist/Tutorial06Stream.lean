import bench.dist.tutorials.T06.Proofs.ReturnToReader
import tests.lean.dist.FetchAddObservation

namespace VeriTile.Tests.T06Stream
open VeriTile.Dist VeriTile.Triton VeriTile.Bench.T06
open ReturnToReader VeriTile.Tests.FetchAddObservation

private def fixture (remote : Rat) : DistState :=
  ((afterLocal fourWords).putCell pe1Source (bf16Payload (FP.round .bf16 .ieeeValue remote))).putCell
    marker (.of .nat 0)

private def run (tma : Bool) (remote : Rat) := do
  let cert ← firstReader tma putCellWrites (fixture remote)
    (by simp [fixture,DistState.cell_putCell])
  cert.val.toRat?

#guard run Bool.true 3 == some 10
#guard run Bool.false 3 == some 10
#guard run Bool.true 5 == some 12
#guard run Bool.false 5 == some 12

example (tma : Bool) (mem : DistState) (zero : (mem.cell marker).readAs .nat = some 0)
    {cert} (_accepted : firstReader tma putCellWrites mem zero = some cert) :
    ∃ cs s f, Run (launch tma putCellWrites) ((launch tma putCellWrites).initial mem) cs s ∧
      (¬ ∃ u, step (launch tma putCellWrites) s (.agent reader) u) ∧
      Run (launch tma putCellWrites) ((launch tma putCellWrites).initial mem)
        (cs ++ [.agent barrierProxy,.agent reader,.agent reader]) f ∧
      f.pc (WorldBarrier.proxy 0) = some (.ready 5) ∧
      readBF16 (f.mem.cell FinalSchedule.output) = some cert.val ∧
      ∃ j a n, f.history[j]? = some (.delivered a (WorldBarrier.transfer 1) n) ∧
        HB (launch tma putCellWrites) f.history pe3Remote j (s.history.length+2) := by
  obtain ⟨cs,s,f,start,blocked,run,live,_,cell,ordered⟩ := cert.property
  exact ⟨cs,s,f,start,blocked,run,live,cell,ordered⟩

#axiomsClean firstReader
#print_trust_assumptions marker_plan
end VeriTile.Tests.T06Stream
