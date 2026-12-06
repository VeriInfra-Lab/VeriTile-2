import bench.dist.tutorials.T01.Proofs.FirstWaitRun

namespace VeriTile.Tests.T01FirstWaitRun
open VeriTile.Triton VeriTile.Dist VeriTile.Bench.T01.Fixed
open VeriTile.Dist.Frontend.TritonDist
open SourceProgress Execution ConsumerHandoff
noncomputable local instance : DecidableEq Choice := Classical.decEq _
/-- PE0's producer acquires PE1's initial zero under either reading. -/
theorem producer_witness (r : DL.WaitReading) :
    FirstWaitRun r (0,0) [.agent producer0,.agent producer0]
      (afterProducerWait r ConsumerOutput.physicalWriter) := by
  apply first_wait_of_run _ _ (producer_first_wait_exact r ConsumerOutput.physicalWriter).1
  exact .inr (by change 2 ≤ [Choice.agent producer0,.agent producer0].count (.agent producer0); simp)

/-- PE1's consumer acquires the nonzero publication after twelve producer
choices. All 128 peer cells contain the published data. -/
theorem consumer_witness :
    let choices := List.replicate 12 (.agent producer0 : Choice) ++ [.agent consumer0,.agent consumer0]
    ∃ f, FirstWaitRun .eq (1,16) choices f ∧
      f.pc consumer0 = some (.ready (consumerContinue [some (.of .nat 1)])) ∧
      ∀ k : Fin 128, f.mem.cell ⟨.global 1,"queue",k.val⟩ = .real 11 := by
  dsimp only
  obtain ⟨p,f,c,cut,mem,park,waiting,step_,fire,run,pc,_,_,words⟩ :=
    physical_acquire ConsumerOutput.physicalWriter rfl
  refine ⟨f,first_wait_of_run _ _ run (.inr ?_),pc,fun k => (words k).2⟩
  change 2 ≤ (List.replicate 12 (Choice.agent producer0) ++ [Choice.agent consumer0,Choice.agent consumer0]).count (Choice.agent consumer0)
  rw [List.count_append]
  have twice : [Choice.agent consumer0, Choice.agent consumer0].count (.agent consumer0) = 2 := by simp
  omega

#axiomsClean producer_witness
#axiomsClean consumer_witness

end VeriTile.Tests.T01FirstWaitRun
