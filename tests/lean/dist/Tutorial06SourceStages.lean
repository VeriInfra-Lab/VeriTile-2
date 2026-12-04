import bench.dist.tutorials.T06.Proofs.SourceStages
import tests.lean.dist.Tutorial06SignedOutputs

namespace VeriTile.Tests.T06SourceStages
open VeriTile.Triton VeriTile.Dist VeriTile.Bench.T05.BF16 VeriTile.Bench.T06
open VeriTile.Tests.FetchAddObservation (putCellWrites)
open private inputs value init finite inner outer from tests.lean.dist.Tutorial06SignedOutputs

private def initial := SourceStages.setup inputs init

private theorem expectedWord (r : Fin 4) :
    (SignedOutputs.result inputs r).toRat? = some (((r.val+1)*10 : Nat) : Rat) := by
  fin_cases r <;> decide +kernel

/-- Execute the repaired one-word source order, including four actual K11
calls, four K12 deliveries, the late local copies, four GE4 returns, and
four PID-0 writes. The same execution has both raw and signed results. -/
theorem four_outputs (tma : Bool) :
    ∃ a b c s f, SourceStages.Execution tma inputs putCellWrites initial a b c s ∧
      Run (FinalFour.launch tma putCellWrites) (FinalFour.restart s)
        (FinalFour.allRanks.map (fun r => .agent (FinalFour.actor r))) f ∧
      Complete f ∧ ∀ r : Fin 4, SignedOutputs.observation f r = some (SignedOutputs.reference value r) ∧
        (readBF16 (f.mem.cell (FinalFour.output r))).bind FP.Value.toRat? = some (((r.val+1)*10 : Nat) : Rat) := by
  obtain ⟨a,b,c,s,phase,orders⟩ := SourceStages.source_stages tma inputs putCellWrites initial
    (SourceStages.setup_inputs inputs init) (SourceStages.setup_flags inputs init)
  obtain ⟨f,run,done_,_,words,_,signedO⟩ := orders FinalFour.allRanks (.refl _)
  refine ⟨a,b,c,s,f,phase,run,done_,fun r => ⟨signedO value finite inner outer r,?_⟩⟩
  rw [words r]; exact expectedWord r

/-- PE3 writes the raw input matrix's last coordinate before PE0 can return
from its GE4 wait. The continuation writes all four raw results on this launch. -/
theorem early_pe3 (tma : Bool) :
    ∃ a b c s, SourceStages.Execution tma inputs putCellWrites initial a b c s ∧
      FourStream.RunWitness tma putCellWrites (SerialK12.late putCellWrites inputs (SerialK12.early inputs b.mem))
        (SignedOutputs.result inputs) := by
  obtain ⟨a,b,c,s,_,phase,_,_,_⟩ := four_outputs tma
  exact ⟨a,b,c,s,phase,SourceStages.stream_from_source phase (SourceStages.setup_markers inputs init)⟩

example (tma : Bool) :
    ∃ a b c s, SourceStages.Execution tma inputs putCellWrites initial a b c s ∧
      let l := FourStream.launch tma putCellWrites
      let m := SerialK12.late putCellWrites inputs (SerialK12.early inputs b.mem)
      ∃ cs ds mid f, Run l (l.initial m) cs mid ∧ mid.pc (WorldBarrier.proxy 0) = some (.ready 5) ∧
        SignedOutputs.observation mid 3 = some (SignedOutputs.reference value 3) ∧ Run l mid ds f ∧
        Run l (l.initial m) (cs ++ ds) f ∧ Complete f ∧
        ∀ r, SignedOutputs.observation f r = some (SignedOutputs.reference value r) := by
  obtain ⟨a,b,c,s,phase,_⟩ := early_pe3 tma
  exact ⟨a,b,c,s,phase,SourceStages.early_signed phase (SourceStages.setup_markers inputs init) finite inner outer⟩

#axiomsClean early_pe3

-- Rank zero's second scatter reads physical input[0,0], changes only its own
-- slot 0, and preserves its former remote-round slot 2.
private def copies (x : LocalReduction.Inputs) :=
  SerialCopy.scatterAll 1 (SerialCopy.scatterAll 0 (SourceStages.setup x init))
private def cell (x : LocalReduction.Inputs) (r off : Nat) :=
  (readBF16 ((copies x).cell ⟨.global r,"scatter",off⟩)).bind FP.Value.toRat?
private def changed (s d : Fin 4) := if s=0 ∧ d=0 then FP.round .bf16 .ieeeValue 9 else inputs s d
#guard cell inputs 0 0 == some 1 && cell changed 0 0 == some 9
#guard cell inputs 0 2 == some 3 && cell changed 0 2 == some 3
#guard cell inputs 1 0 == some 2 && cell changed 1 0 == some 2

#axiomsClean four_outputs
#print_trust_assumptions four_outputs
end VeriTile.Tests.T06SourceStages
