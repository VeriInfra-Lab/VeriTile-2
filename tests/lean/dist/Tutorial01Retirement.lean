import bench.dist.tutorials.T01.Proofs.Retirement
import tests.lean.dist.Tutorial01AppendixScope

namespace VeriTile.Tests.T01FirstRound
open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Bench.T01.Fixed Execution ConsumerOutput HostSignals Retirement
open VeriTile.Tests

/-- Keep all synchronization events of the first complete round on both
actors of the existing Appendix A transcription. Later reuse needs its
own phase relation. -/
def handRound : VeriTile.Dist.Trace :=
  (AppendixScope.appendixSync .eq Tutorial01.producer).take 6 ++
  (AppendixScope.appendixSync .eq Tutorial01.consumer).take 6

set_option maxRecDepth 75000 in
theorem hand_round : firstRoundTrace = handRound := by rfl'

/-- The equality is realized by the original fixed EQ launch, starting from
the admitted host allocation. The last word and the first and last output
lanes are read back from this same configuration. -/
theorem scheduled_first_round :
    let l := hostLaunch .eq physicalWriter
    ∃ typed f, install hostWords rawHost = .ok typed ∧
      Run l (l.initial (Output.algorithmState typed)) firstRoundSchedule f ∧ f.trace = handRound ∧
      f.mem.cell ⟨.global 1,"signal",0⟩ = .of .nat 2 ∧
      Output.fp32At? f.mem ⟨.global 1,"output",0⟩ = some (.of .fp32 (some (11 : ℝ))) ∧
      Output.fp32At? f.mem ⟨.global 1,"output",127⟩ = some (.of .fp32 (some (11 : ℝ))) := by
  obtain ⟨typed,f,adm,run,trace,returned,words⟩ := first_retirement
  have ht : typed = typedFixture := Except.ok.inj (adm.symm.trans installsPhysicalWords)
  subst typed
  exact ⟨_,f,adm,run,trace.trans hand_round,returned,words 0,words 127⟩

#axiomsClean hand_round
#axiomsClean scheduled_first_round
#print_trust_assumptions scheduled_first_round
end VeriTile.Tests.T01FirstRound
