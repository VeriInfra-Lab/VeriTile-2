import bench.dist.tutorials.T06.Proofs.StreamJudgment
import tests.lean.dist.Tutorial06SignedOutputs

namespace VeriTile.Tests.T06StreamJudgment
open VeriTile.Dist VeriTile.Triton VeriTile.Bench.T06 VeriTile.Bench.T05.BF16
open ReturnToReader VeriTile.Tests.FetchAddObservation

/-- Replay the certified launch on its computed final word. Reading its
physical output in a complete execution also witnesses the transfer and
the stream acquire on that execution's own history. -/
theorem certified_read {tma : Bool} {s : DistState} {v : Word}
    (fresh : (s.cell marker).readAs .nat = some 0)
    (source : FinalSchedule.sourceAfterDelivery tma s = some v) :
    let l := launch tma putCellWrites
    ∃ cs f, Run l (l.initial s) cs f ∧ Complete f ∧ ¬DataRace l f.history ∧
      readBF16 (f.mem.cell FinalSchedule.output) = some v ∧
      ∃ (ac rd : Nat), ac < rd ∧ f.history[ac]? = some (.issued reader acquire) ∧
        f.history[rd]? = some (.segment reader FinalSchedule.reads FinalSchedule.writes) := by
  obtain ⟨judgment,cs,f,run,done_,raceFree⟩ := stream_implements (w := putCellWrites) fresh source
  obtain ⟨_,_,_,ac,rd,_,_,_,_,_,lt,_,_,wait,tile,_⟩ := all_complete_reads fresh source run done_
  exact ⟨cs,f,run,done_,raceFree,judgment.2 cs f run done_,ac,rd,lt,wait,tile⟩

private def observe (tma : Bool) (remote : Rat) (mark : Nat) : Option Rat := do
  let s := ((afterLocal fourWords).putCell pe1Source (bf16Payload (FP.round .bf16 .ieeeValue remote))).putCell
    marker (.of .nat mark)
  if fresh : (s.cell marker).readAs .nat = some 0 then
    match source : FinalSchedule.sourceAfterDelivery tma s with
    | none => none
    | some v =>
      let checked := (⟨v,certified_read fresh source⟩ : { word : Word //
        ∃ cs f, Run (launch tma putCellWrites) ((launch tma putCellWrites).initial s) cs f ∧ Complete f ∧
          ¬DataRace (launch tma putCellWrites) f.history ∧ readBF16 (f.mem.cell FinalSchedule.output) = some word ∧
          ∃ (ac rd : Nat), ac < rd ∧ f.history[ac]? = some (.issued reader acquire) ∧
            f.history[rd]? = some (.segment reader FinalSchedule.reads FinalSchedule.writes) })
      checked.val.toRat?
  else none

#guard (observe Bool.true 3 0) == some 10
#guard (observe Bool.false 3 0) == some 10
#guard (observe Bool.true 5 0) == some 12
#guard (observe Bool.false 5 0) == some 12
#guard (observe Bool.true 3 1).isNone

#axiomsClean certified_read
#print_trust_assumptions certified_read
end VeriTile.Tests.T06StreamJudgment

namespace VeriTile.Tests.T06StreamJudgment
open VeriTile.Dist VeriTile.Triton VeriTile.Bench.T06 VeriTile.Bench.T05.BF16
open ReturnToReader SignedOutputs VeriTile.Tests.FetchAddObservation
open private inputs value init finite inner outer from tests.lean.dist.Tutorial06SignedOutputs

/-- The public signed theorem on the nonuniform four-rank tensor. Its
race-free PE3 completion reads the concrete S7 coordinate 40. -/
theorem four_rank_coordinate (tma : Bool) :
    let l := launch tma putCellWrites
    let placed := LocalReduction.handoff (init.putCell marker (.of .nat 0)) (localTable inputs)
    ∃ cs f, Run l (l.initial placed) cs f ∧ Complete f ∧ ¬ DataRace l f.history ∧ observation f 3 = some (reference value 3) ∧ observation f 3 = some 40 := by
  obtain ⟨_,all,cs,f,run,done_,free⟩ := stream_s7_implements tma inputs value finite inner outer
    (init.putCell marker (.of .nat 0)) putCellWrites (by simp [DistState.cell_putCell])
  have fresh := (congrArg (fun c => c.readAs .nat) (handoff_marker inputs (init.putCell marker (.of .nat 0)))).trans
    (by simp [DistState.cell_putCell] : ((init.putCell marker (.of .nat 0)).cell marker).readAs .nat = some 0)
  have raw := (all_complete_reads fresh (source_word tma inputs _) run done_).1
  have word : (result inputs 3).toRat? = some 40 := by decide +kernel
  change readBF16 (f.mem.cell (FinalFour.output 3)) = some (result inputs 3) at raw
  refine ⟨cs,f,run,done_,free,all.2 cs f run done_,?_⟩
  simp [observation,raw,word]


#axiomsClean four_rank_coordinate
#print_trust_assumptions four_rank_coordinate
end VeriTile.Tests.T06StreamJudgment
