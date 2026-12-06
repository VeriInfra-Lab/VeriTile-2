import bench.dist.tutorials.T01.Proofs.SecondRetire
import bench.dist.tutorials.T01.Proofs.TwoSlot

namespace VeriTile.Tests.T01SecondRetire
open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Bench.T01.Fixed
open Execution HostSignals ConsumerOutput SecondTurn SecondPublish SecondCopy SecondRetire TwoSlot

/-- Two complete geometry-placed pairs from the hand scripts, including the
second consumer SET. There are four real source SETs. -/
private def scripts : Option VeriTile.Dist.Trace := do
  let p0 ← roleWords Bool.true item0
  let c0 ← roleWords Bool.false item0
  let p4 ← roleWords Bool.true item4
  let c4 ← roleWords Bool.false item4
  return p0 ++ c0 ++ p4 ++ c4

/-- The final physical flag now meets the next producer's required EQ2 for
item 36. This checks its source-derived address and threshold; the run ends
at the retiring SET. -/
theorem returned_to_producer :
    ∃ (copied final : Config Cursor),
      Run (hostLaunch .eq physicalWriter) ((hostLaunch .eq physicalWriter).initial hostState)
        (acquireSchedule ++ [.agent consumer0]) copied ∧
      Run (hostLaunch .eq physicalWriter) copied (List.replicate 9 (.agent consumer0)) final ∧
      Run (hostLaunch .eq physicalWriter) ((hostLaunch .eq physicalWriter).initial hostState)
        (acquireSchedule ++ List.replicate 10 (.agent consumer0)) final ∧
      (copied.mem.cell peerWord).readAs .nat = some 1 ∧
      final.trace.getLast? = some (publication consumer0 4 2) ∧
      some (AppendixProjection.words final.trace) = scripts ∧
      (AppendixProjection.words final.trace).length = 8 ∧
      (final.mem.cell (Generations.signal 1 (Generations.position 72))).readAs .nat =
        some (Generations.threshold 72) ∧
      Output.fp32At? final.mem ⟨.global 1,"output",639⟩ =
        some (typedFixture.cell ⟨.global 0,"input",639⟩) := by
  obtain ⟨c,f,_,copied,more,run,tr,tail_,word,flag,_,out⟩ := slot_four_retirement
  refine ⟨c,f,copied,more,run,word,?_,?_,?_,?_,out ⟨127,by decide⟩⟩
  · rw [tail_,tr]; rfl'
  · rw [tail_,tr]; rfl'
  · rw [tail_,tr]; rfl'
  · change (f.mem.cell peerWord).readAs .nat = some 2
    rw [flag]; rfl

example : acquireSchedule.length + 10 = 48 := by decide

#axiomsClean returned_to_producer
#print_trust_assumptions returned_to_producer
end VeriTile.Tests.T01SecondRetire
