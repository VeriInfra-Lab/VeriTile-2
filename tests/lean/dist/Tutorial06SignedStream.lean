import bench.dist.tutorials.T06.Proofs.SignedStream
import tests.lean.dist.Tutorial06SignedOutputs

namespace VeriTile.Tests.T06SignedStream
open VeriTile.Triton VeriTile.Dist VeriTile.Bench.T05.BF16 VeriTile.Bench.T06
open ReturnToReader SignedOutputs
open VeriTile.Tests.FetchAddObservation (putCellWrites)
open private inputs value init finite inner outer from tests.lean.dist.Tutorial06SignedOutputs

private def initial := init.putCell marker (.of .nat 0)

/-- Instantiate the signed coordinate and the cell-specific ordering in
the same complete distributed execution, starting with the raw matrix. -/
theorem signed_client (tma : Bool) :
    let l := launch tma putCellWrites
    let placed := LocalReduction.handoff initial (localTable inputs)
    ∃ choices f, Run l (l.initial placed) choices f ∧ Complete f ∧
      observation f 3 = some (reference value 3) ∧
      ∃ (j rd : Nat) (a : Agent) (n : Nat), f.history[j]? = some (.delivered a (WorldBarrier.transfer 1) n) ∧
        f.history[rd]? = some (.segment reader FinalSchedule.reads FinalSchedule.writes) ∧ HB l f.history pe3Remote j rd := by
  obtain ⟨_,⟨cs,f,run,done_⟩,all⟩ := stream_signed tma inputs value finite inner outer initial putCellWrites
    (by simp [initial,DistState.cell_putCell])
  exact ⟨cs,f,run,done_,all cs f run done_⟩

private def measure (tma : Bool) (words : LocalReduction.Inputs) := do
  let table ← LocalReduction.runLocal tma words initial
  let certificate ← checkEvery tma putCellWrites (LocalReduction.handoff initial table)
  certificate.val.toRat?

private def changePE0 (src dst : Fin 4) :=
  if src = 0 ∧ dst = 3 then FP.round .bf16 .ieeeValue 8 else inputs src dst

#guard measure Bool.true inputs == some 40
#guard measure Bool.false inputs == some 40
#guard measure Bool.true changePE0 == some 44
#guard measure Bool.false changePE0 == some 44
#axiomsClean signed_client
end VeriTile.Tests.T06SignedStream
