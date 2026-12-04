import bench.dist.tutorials.T06.Proofs.StreamCompletion
import tests.lean.dist.FetchAddObservation

namespace VeriTile.Tests.T06StreamComplete
open VeriTile.Dist VeriTile.Triton VeriTile.Bench.T06 VeriTile.Bench.T05.BF16
open ReturnToReader VeriTile.Tests.FetchAddObservation

private def fixture (remote : Rat) (signal : Nat) : DistState :=
  ((afterLocal fourWords).putCell pe1Source (bf16Payload (FP.round .bf16 .ieeeValue remote))).putCell
    marker (.of .nat signal)

private def observed (tma : Bool) (s : DistState) := do
  let certificate ← checkEvery tma putCellWrites s
  certificate.val.toRat?

#guard observed Bool.true (fixture 3 0) == some 10
#guard observed Bool.false (fixture 3 0) == some 10
#guard observed Bool.true (fixture 5 0) == some 12
#guard observed Bool.false (fixture 5 0) == some 12
#guard (observed Bool.true (fixture 3 1)).isNone
#guard (observed Bool.false ((fixture 3 0).putCell pe1Source (.of .nat 65536))).isNone

/-- The existential and universal halves use the same selected source
program, initial memory, output address, and physical transfer. -/
theorem matching_run (tma : Bool) {v : Word}
    (value : FinalSchedule.sourceAfterDelivery tma (fixture 3 0) = some v) :
    let l := launch tma putCellWrites
    ∃ cs f, Run l (l.initial (fixture 3 0)) cs f ∧ Complete f ∧
      readBF16 (f.mem.cell FinalSchedule.output) = some v ∧
      ∃ (j rd : Nat) (a : Agent) (n : Nat), f.history[j]? = some (.delivered a (WorldBarrier.transfer 1) n) ∧
        f.history[rd]? = some (.segment reader FinalSchedule.reads FinalSchedule.writes) ∧ HB l f.history pe3Remote j rd := by
  have zero : ((fixture 3 0).cell marker).readAs .nat = some 0 := by simp [fixture,DistState.cell_putCell]
  obtain ⟨cs,f,ran,done_,_⟩ := complete_reader (w := putCellWrites) zero value
  obtain ⟨word,_,_,_,rd,j,a,n,_,_,_,_,_,_,atRead,atPut,order⟩ := all_complete_reads zero value ran done_
  exact ⟨cs,f,ran,done_,word,j,rd,a,n,atPut,atRead,order⟩

#axiomsClean matching_run
#axiomsClean all_completions_publish
#axiomsClean all_complete_reads
end VeriTile.Tests.T06StreamComplete
