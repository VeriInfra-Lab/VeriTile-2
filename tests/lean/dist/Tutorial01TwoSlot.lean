import bench.dist.tutorials.T01.Proofs.TwoSlot

namespace VeriTile.Tests.T01TwoSlot
open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Bench.T01.Fixed
open Execution ConsumerOutput HostSignals Retirement SecondTurn SecondPublish TwoSlot
open ScopeCheckTutorial01
set_option maxRecDepth 75000

/-- Query the full reached trace at the last physical queue lane of item four. -/
theorem last_lane : ∃ (typed : DistState) (f : Config Cursor),
    install hostWords rawHost = .ok typed ∧
    Run (hostLaunch .eq physicalWriter) ((hostLaunch .eq physicalWriter).initial (Output.algorithmState typed))
      (SecondTurn.schedule ++ List.replicate 10 (.agent producer4) ++ [.agent consumer0]) f ∧
    some (AppendixProjection.words f.trace) = handPrefix ∧
    ((extract ⟨.global 1,"queue",639⟩ [] f.trace).map (fun ps => ps.map (·.writer.1))) =
      some [producer0,producer4] ∧
    SyncEdge .global ⟨.global 1,"queue",639⟩ (publication producer4 4 1) (acquired consumer0 4) := by
  obtain ⟨t,f,ins,run,tr,words,_⟩ := words_of_run
  obtain ⟨pairs,_,edge⟩ := two_handoffs ⟨127,by decide⟩
  refine ⟨t,f,ins,run,words,?_,edge⟩
  rw [tr,pairs]; rfl

/-- Item 32 reuses slot zero under generation one; the producer and consumer
start from distinct thresholds and publish three and four respectively. -/
example : roleWords Bool.true ⟨32,by decide⟩ = some [(producer0,firstWait .eq 1 0 2),
    publication producer0 0 3] ∧ roleWords Bool.false ⟨32,by decide⟩ =
    some [(consumer0,firstWait .eq 1 0 3),publication consumer0 0 4] := by
  constructor <;> apply role_words

/-- Removing just the second producer's SET preserves the first producer's SET.
The last EQ1 cannot read that earlier value from a different slot. -/
example : extract ⟨.global 1,"queue",639⟩ []
    (history.filter (fun x => x != publication producer4 4 1)) = none := by rfl'

/-- Replacing the system acquire by a GPU acquire rejects its actual cross-PE edge. -/
example : scopeConsistent .global [⟨⟨.global 1,"queue",639⟩,publication producer4 4 1,
    (consumer0,.wait (.word ⟨.global 1,"signal",4⟩) .eq 1 (.atomic .gpu .acquire))⟩] = Bool.false := by decide

#axiomsClean last_lane
#print_trust_assumptions last_lane
end VeriTile.Tests.T01TwoSlot
