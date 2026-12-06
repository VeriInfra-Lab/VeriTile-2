import bench.dist.tutorials.T01.Proofs.SecondCopy

namespace VeriTile.Tests.T01SecondCopy
open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Bench.T01.Fixed
open Execution HostSignals ConsumerOutput SecondTurn SecondPublish SecondCopy

/-- Read the last lane of item four from the reached signed source execution.
The first word immediately beyond the tile is unchanged by that choice. -/
theorem copy_boundary :
    ∃ (before result : Config Cursor), install hostWords rawHost = .ok typedFixture ∧
      Run (hostLaunch .eq physicalWriter) ((hostLaunch .eq physicalWriter).initial hostState) acquireSchedule before ∧
      step (hostLaunch .eq physicalWriter) before (.agent consumer0) result ∧
      Run (hostLaunch .eq physicalWriter) ((hostLaunch .eq physicalWriter).initial hostState)
        (acquireSchedule ++ [.agent consumer0]) result ∧
      before.trace.getLast? = some (consumer0,firstWait .eq 1 4 1) ∧
      result.history = before.history ++ [.segment consumer0 (tile "queue") (tile "output")] ∧
      result.mem.cell ⟨.global 1,"output",639⟩ = before.mem.cell ⟨.global 1,"queue",639⟩ ∧
      Output.fp32At? result.mem ⟨.global 1,"output",639⟩ = some (typedFixture.cell ⟨.global 0,"input",639⟩) ∧
      result.mem.cell ⟨.global 1,"output",640⟩ = before.mem.cell ⟨.global 1,"output",640⟩ := by
  obtain ⟨s,f,ins,initial,tr,step_,run,history,_,values,frame⟩ := slot_four_output
  have last := values ⟨127,by decide⟩
  refine ⟨s,f,ins,initial,step_,run,?_,history,last.1,last.2,frame _ ?_⟩
  · rw [tr,List.getLast?_append]; rfl
  · rintro ⟨j,e⟩
    have index := congrArg Addr.offset e
    change 640 = 512+j.val at index
    omega

example : acquireSchedule.length + 1 = 39 := by decide

#axiomsClean copy_boundary
#print_trust_assumptions copy_boundary
end VeriTile.Tests.T01SecondCopy
