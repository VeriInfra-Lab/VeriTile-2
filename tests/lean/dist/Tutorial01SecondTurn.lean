import bench.dist.tutorials.T01.Proofs.SecondTurn

namespace VeriTile.Tests.T01SecondTurn
open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Bench.T01.Fixed Execution SourceProgress Generations ConsumerOutput HostSignals Retirement SecondTurn

/-- The admitted 40-CTA launch reaches the concrete producer continuation.
The prior consumer store survives, the next input block has two separated
readbacks and the second consumer wait remains on the same physical word. -/
theorem admitted_second_turn :
    let l := hostLaunch .eq physicalWriter
    ∃ (typed : DistState) (f : Config Cursor) (ck : List (Option MemCell) → Cursor),
      install hostWords rawHost = .ok typed ∧
      Run l (l.initial (Output.algorithmState typed)) SecondTurn.schedule f ∧
      f.trace[12]? = handWait Bool.true item4 ∧
      f.pc producer4 = some (.ready (producerContinue [some (.of .nat 0)])) ∧
      f.pc consumer0 = some (.waiting ⟨consumer0,firstWait .eq 1 4 1,.noValue⟩ [] ck) ∧
      (f.mem.cell ⟨.global 1,"signal",4⟩).readAs .nat = some 0 ∧
      f.mem.cell ⟨.global 0,"input",512⟩ = .real 11 ∧
      f.mem.cell ⟨.global 0,"input",639⟩ = .real 11 ∧
      Output.fp32At? f.mem ⟨.global 1,"output",127⟩ = some (.of .fp32 (some (11 : ℝ))) := by
  dsimp only
  obtain ⟨typed,_,f,ck,adm,_,_,run,pc,wait,tr,_,word,_,_,_,ins,outs,_,_⟩ := SecondTurn.admitted_firing
  have eq_ : typed=typedFixture := Except.ok.inj (adm.symm.trans installsPhysicalWords)
  subst typed
  refine ⟨_,f,ck,adm,run,?_,pc,wait,word,ins 0,ins 127,outs 127⟩
  rw [tr,item_four_geometry.2.1]
  rfl'

/-- The Appendix projection retains the distinct actor/thresholds, and a
different source item does not name the slot-four wait. -/
theorem rejects_wrong_turn :
    handWait Bool.false item4 ≠ handWait Bool.true item4 ∧
    handWait Bool.true (⟨5,by decide⟩ : Fin inputItems) ≠ handWait Bool.true item4 := by decide

#axiomsClean admitted_second_turn
#axiomsClean rejects_wrong_turn
#print_trust_assumptions admitted_second_turn
end VeriTile.Tests.T01SecondTurn
