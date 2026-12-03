import tests.lean.dist.Tutorial01AppendixScope
import bench.dist.tutorials.T01.Proofs.ConsumerHandoff
import tests.lean.dist.StepCommAbstractWriter
import tests.lean.dist.Tutorial01

namespace VeriTile.Bench.T01.Fixed.WriterRankBoundary
open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist Execution
open private prepareIn from VeriTile.Staging.Dist.TritonDistProgram

/-- A wrong distributed rank count prevents an actual host source program
from preparing its segment, at any cursor. -/
theorem wrong_count_rejects (r : DL.WaitReading) (w : CellWrites) (a : Agent)
    (pc : VeriTile.Dist.Frontend.TritonDist.Cursor) (s : DistState) (wrong : s.numRanks ≠ 2) :
    (((hostLaunch r w).program a).segment pc).run s = none := by
  let args := { (launchArgs r 2 a.rankOf 0) with agent := a }
  have bad : prepareIn args pc s = none := by
    by_cases cta : args.agent.cta?.isSome
    · simp [prepareIn,cta,args,launchArgs,wrong] at *
    · simp [prepareIn,cta]
  change ((agentProgram args).segment pc).run s = _
  simp [agentProgram,bad]

set_option maxRecDepth 100000
set_option maxHeartbeats 3000000

/-- Apply #830's already lawful writer at T01's real first source-payload
snapshot and its release SET. The physical word is one, but preparing the
consumer's entry fails because the writer set the global rank count to one. -/
theorem prior_writer_rejects_t01_consumer :
    let l := hostLaunch .eq CommuteCounter.writer
    let m : Machine := ⟨FirstHandoff.peerMemory,[],[]⟩
    let f := CommuteCounter.writer.put m.mem peerSignal (.of .nat 1)
    Fire l m FirstHandoff.producerRelease f [] none ∧
      f.cell peerSignal = .of .nat 1 ∧ f.numRanks = 1 ∧
      ((l.program consumer0).segment (body 2 1).start).run f = none := by
  dsimp only
  have unmarked : ((FirstHandoff.peerMemory.context CommuteCounter.a).regs .nat [] "marked").isSome = Bool.false := by rfl'
  have one : (CommuteCounter.writer.put FirstHandoff.peerMemory peerSignal (.of .nat 1)).numRanks = 1 := by
    simp [CommuteCounter.writer,CommuteCounter.taggedPut,CommuteCounter.stamp,unmarked]
  refine ⟨(FirstHandoff.word_fires CommuteCounter.writer [] 0).2.2.1,CommuteCounter.writer.read_same _ _ _,one,?_⟩
  apply wrong_count_rejects
  rw [one]
  decide

/-- The existing T01 physical writer preserves the two-rank geometry across
the same source release, in addition to writing the consumer's word. -/
theorem physical_writer_retains_geometry :
    let w := VeriTile.Tests.Tutorial01.putCellWrites
    let f := w.put FirstHandoff.peerMemory peerSignal (.of .nat 1)
    f.numRanks = 2 ∧ f.cell peerSignal = .of .nat 1 := by
  exact ⟨by rfl',VeriTile.Tests.Tutorial01.putCellWrites.read_same _ _ _⟩

/-- The same physical writer steps the initialized two-rank source launch
through the producer's publication and the consumer's successful acquire. -/
theorem host_writer_acquires : ConsumerHandoff.FirstAcquire VeriTile.Tests.Tutorial01.putCellWrites :=
  ConsumerHandoff.physical_acquire _ rfl

#axiomsClean host_writer_acquires
#axiomsClean physical_writer_retains_geometry
#axiomsClean prior_writer_rejects_t01_consumer
end VeriTile.Bench.T01.Fixed.WriterRankBoundary

namespace VeriTile.Bench.T01.Fixed.AppendixHandoffClient
open VeriTile.Dist VeriTile.Triton Execution HandoffExecution ConsumerHandoff AppendixScope
open VeriTile.Tests
private def stopsBeforeConsumerCopy : VeriTile.Dist.Trace :=
  (appendixSync .eq Tutorial01.producer).take 6 ++ (appendixSync .eq Tutorial01.consumer).take 1

/-- The seven first source synchronization occurrences are exactly the same
actors, physical counters, modes, thresholds and order as the first hand
round up through the peer consumer's acquire. Source payload accesses are
S4 segments and do not appear as separate events in this trace. -/
theorem at_first_consumer_word :
    ∃ f, Run (hostLaunch .eq VeriTile.Tests.Tutorial01.putCellWrites) ((hostLaunch .eq VeriTile.Tests.Tutorial01.putCellWrites).initial hostState)
        (List.replicate 12 (.agent producer0) ++ [.agent consumer0,.agent consumer0]) f ∧
      f.trace = stopsBeforeConsumerCopy := by
  obtain ⟨_,f,_,_,_,_,_,_,_,ran,_,hist,_,_⟩ := physical_acquire VeriTile.Tests.Tutorial01.putCellWrites rfl
  refine ⟨f,ran,?_⟩
  change f.history.filterMap Occurrence.event? = _
  rw [hist]; rfl'
#axiomsClean at_first_consumer_word
end VeriTile.Bench.T01.Fixed.AppendixHandoffClient
