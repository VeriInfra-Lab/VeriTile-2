import bench.dist.tutorials.T04.Proofs.RepairedSource
import bench.dist.tutorials.T04.Proofs.SignalBeforeDelivery
import VeriTile.Staging.Dist.TritonDistProgram
import tests.lean.dist.FetchAddObservation

namespace VeriTile.Tests.Tutorial04Repaired
open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Bench.T04
open SignalBeforeDelivery (addr writer writerLane reader readerLane firstSrc firstDst flag launch)
open VeriTile.Tests.FetchAddObservation (putCellWrites)

private def sourceCase (dispatch reverse : Bool) := Repaired.sample (!dispatch) reverse Bool.false
private def observed (a : Agent) (g : SiteEvent) : Agent × Event :=
  let e := g.emission a
  (e.actor,e.event)

/-- Writer's true quoted prefix through its elected SET, and the matching
last EQ from the reciprocal quoted CTA. Other peer instructions are outside
this communication projection. -/
noncomputable def quotedHistory (d : Bool) : Option Trace := do
  let sender ← Repaired.issued (sourceCase d Bool.false)
  let recipient ← Repaired.issued (sourceCase d Bool.true)
  return sender.dropLast.map (observed writer) ++ [observed reader (←recipient.getLast?)]

/-- Physical memory after the actual staging instructions of the source. The
separate S4 counting view starts the signed int64 signal at zero. -/
private noncomputable def communicationInput (d : Bool) : DistState :=
  { (DistState.single default) with
    numRanks := 2
    cell := fun p =>
      if p = flag then (MemCell.of .nat 0)
      else if p.space = .global 0 then
        (Repaired.firstCell (sourceCase d Bool.false) p.region p.offset).getD (SignalBeforeDelivery.bf16Cell 7)
      else SignalBeforeDelivery.bf16Cell 7 }

private theorem source_word (d : Bool) : (communicationInput d).cell (firstSrc d) = SignalBeforeDelivery.bf16Cell 9 := by
  have h := (Repaired.source_payload (!d) Bool.false Bool.false).1
  cases d <;> exact congrArg (fun q => Option.getD q (SignalBeforeDelivery.bf16Cell 7)) h

private theorem completion_excludes_this_cut (d : Bool) {P : Type} (s : Config P)
    (h : s.pending.map Outstanding.transfer = (if d then [SignalBeforeDelivery.headerPut,SignalBeforeDelivery.dataPut d] else [SignalBeforeDelivery.dataPut d])) :
    ¬ Complete s := by
  intro done
  have mem : SignalBeforeDelivery.dataPut d ∈ s.pending.map Outstanding.transfer := by rw [h]; cases d <;> simp
  obtain ⟨o, inPending, eq⟩ := List.mem_map.mp mem
  have clean := done.2 o inPending
  rw [eq] at clean
  cases clean

/-- In the same run, the counted entry/exit waits actually fire; the trace
matches the public quotations for the two physical peers. SET and EQ both
precede PE1's data delivery. The prefix is incomplete because of the M1
completion binding; the next delivery replaces the old BF16 7 with PE0's 9. -/
theorem actual_visits_signal_before_data (d : Bool) :
    ∃ cs mid last, Run (launch d putCellWrites) ((launch d putCellWrites).initial (communicationInput d)) cs mid ∧
      quotedHistory d = some mid.trace ∧ ¬ Complete mid ∧
      mid.history.getLast? = some (.issued reader SignalBeforeDelivery.poll) ∧
      (mid.mem.cell flag).readAs .nat = some 2 ∧
      mid.mem.cell (firstDst d) = SignalBeforeDelivery.bf16Cell 7 ∧ InFlight mid.trace (firstDst d) ∧
      step (launch d putCellWrites) mid (.delivery 5) last ∧ last.mem.cell (firstDst d) = SignalBeforeDelivery.bf16Cell 9 := by
  obtain ⟨cs,mid,last,run,wait_,_,hist,signal,stale,flight,pending,delivery,new⟩ :=
    SignalBeforeDelivery.signal_before_delivery d putCellWrites (communicationInput d)
  refine ⟨cs,mid,last,run,?_,completion_excludes_this_cut d mid pending,wait_,signal,?_,flight,delivery,new.trans (source_word d)⟩
  · unfold quotedHistory sourceCase
    rw [Repaired.quoted_visits,Repaired.quoted_visits,hist]
    cases d <;> rfl'
  · rw [stale]; cases d <;> rfl

/-- Mutation control: an additional quiet wait on the issuing CTA's delivery count blocks the early announcement. -/
example (d : Bool) := SignalBeforeDelivery.quiet_blocks_before_publication d putCellWrites (communicationInput d)
example := actual_visits_signal_before_data Bool.false
example := actual_visits_signal_before_data Bool.true
example := Repaired.source_header Bool.false Bool.true Bool.true
example := Repaired.source_payload Bool.true Bool.false Bool.true
#axiomsClean actual_visits_signal_before_data
#print_trust_assumptions actual_visits_signal_before_data
end VeriTile.Tests.Tutorial04Repaired
