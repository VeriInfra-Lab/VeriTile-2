import bench.dist.tutorials.T01.Proofs.SecondPublish

namespace VeriTile.Tests.T01SecondPublish
open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Bench.T01.Fixed
open Execution HostSignals ConsumerOutput Generations Retirement SecondTurn SecondPublish
set_option maxRecDepth 75000

/-- One host-admitted 38-choice run keeps the same consumer continuation across
the failed EQ1, producer EQ0, payload, SET1 and successful EQ1 at slot four. -/
theorem same_waiter_reads_item_four :
    ∃ (typed : DistState) (parked zero final : Config Cursor) (k : List (Option MemCell) → Cursor),
      let launch := hostLaunch .eq physicalWriter
      install hostWords rawHost = .ok typed ∧
      Run launch (launch.initial (Output.algorithmState typed)) (firstRoundSchedule ++ [.agent consumer0]) parked ∧
      (¬ ∃ next, step launch parked (.agent consumer0) next) ∧
      parked.pc consumer0 = some (.waiting (waitAt .eq 1 9) [] k) ∧
      Run launch parked [.agent producer4,.agent producer4] zero ∧
      zero.pc consumer0 = some (.waiting (waitAt .eq 1 9) [] k) ∧
      (zero.mem.cell peerWord).readAs .nat = some 0 ∧
      Run launch zero (List.replicate 10 (.agent producer4) ++ [.agent consumer0]) final ∧
      Run launch (launch.initial (Output.algorithmState typed))
        (SecondTurn.schedule ++ List.replicate 10 (.agent producer4) ++ [.agent consumer0]) final ∧
      final.trace.getLast? = handWait Bool.false item4 ∧
      final.pc consumer0 = some (.ready (k [some (.of .nat 1)])) ∧
      (final.mem.cell peerWord).readAs .nat = some 1 ∧
      ∀ j : Fin 128, final.mem.cell ⟨.global 1,"queue",512+j.val⟩ = zero.mem.cell ⟨.global 0,"input",512+j.val⟩ := by
  obtain ⟨typed,p,z,f,k,ins,first,no,pc,link,_,flag,wait,rest,run,ready,w,trace,payload⟩ :=
    slot_four_publish_and_acquire
  refine ⟨typed,p,z,f,k,ins,first,no,pc,link,wait,flag,rest,run,?_,ready,w,payload⟩
  rw [trace,List.getLast?_append,item_four_geometry.2.2.1]; rfl

example : (SecondTurn.schedule ++ List.replicate 10 (Choice.agent producer4) ++ [Choice.agent consumer0]).length = 38 := by decide

#axiomsClean same_waiter_reads_item_four
#print_trust_assumptions same_waiter_reads_item_four
end VeriTile.Tests.T01SecondPublish
