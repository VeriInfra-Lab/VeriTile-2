import bench.dist.tutorials.T01.Proofs.SourceProgress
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
open SourceProgress Generations

/-- The actual second iteration of PE1/PID16 is blocked on slot four. From
that same state PE0/PID4 can enter and issue its own EQ for zero on that slot.
Only the producer runs in the extension; the item-zero output stays intact. -/
theorem peer_enabled :
    let producer4 := ctaAgent (0,4)
    let l := hostLaunch .eq physicalWriter
    ∃ (before parked last : Config VeriTile.Dist.Frontend.TritonDist.Cursor)
      (k : List (Option MemCell) → VeriTile.Dist.Frontend.TritonDist.Cursor),
      Run l (l.initial hostState) (firstRoundSchedule ++ [.agent consumer0]) before ∧
      (¬ ∃ t, step l before (.agent consumer0) t) ∧
      step l before (.agent producer4) parked ∧
      step l parked (.agent producer4) last ∧
      last.pc producer4 = some (.ready (k [some (.of .nat 0)])) ∧
      last.trace = firstRoundTrace ++ [(producer4,firstWait .eq 1 4 0)] ∧
      (last.mem.cell ⟨.global 1,"signal",4⟩).readAs .nat = some 0 ∧
      Output.fp32At? last.mem ⟨.global 1,"output",127⟩ = some (.of .fp32 (some (11 : ℝ))) := by
  dsimp only
  obtain ⟨before,_,run,tr,_,_,zero,no,output⟩ := second_wait
  obtain ⟨p,k,entry,pc,hist,_,frame,_⟩ :=
    fresh_can_park .eq (w := physicalWriter) rfl run 0 4 (by
      change .agent (.cta ⟨0,[4]⟩) ∉ (List.replicate 12 (.agent producer0) ++ List.replicate 12 (.agent consumer0) ++ [.agent consumer0] : Schedule)
      simp [producer0,consumer0])
  have pt : p.trace = firstRoundTrace := by
    change p.history.filterMap _ = _
    rw [hist,List.filterMap_append]
    simpa [Occurrence.event?] using tr
  have word : (p.mem.cell (signal 1 (position 8))).readAs .nat = some (threshold 8) := by
    rw [frame]; exact zero
  have free : ¬ InFlight p.trace (signal 1 (position 8)) := by
    rw [pt]
    rintro ⟨t,positive,_⟩
    have none_ : t.pending firstRoundTrace = 0 := by rfl'
    omega
  have st := fire_word .eq physicalWriter p 1 8 word free k pc
  refine ⟨before,p,_,k,run,no,entry,st,?_,?_,?_,?_⟩
  · exact Function.update_self (actor 1 8) (some (.ready (k [some (.of .nat 0)]))) p.pc
  · change (p.history ++ [_]).filterMap _ = _
    rw [List.filterMap_append]; change p.trace ++ [_] = _; rw [pt]; rfl
  · change (p.mem.cell _).readAs .nat = some 0
    rw [frame,zero]
  · change Output.fp32At? p.mem _ = _
    simpa [Output.fp32At?,frame] using output 127

#axiomsClean peer_enabled
#print_trust_assumptions peer_enabled

end VeriTile.Tests.T01FirstRound
