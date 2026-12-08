import bench.dist.tutorials.T06.CounterRuns
import bench.dist.tutorials.T06.FinalRead
import bench.dist.tutorials.T06.K11Offset

namespace VeriTile.Tests.T06Handoff
open VeriTile.Triton VeriTile.Dist
open VeriTile.Bench.T06.TransferHandoff

private def sevens : DistState :=
  { (DistState.single default) with
    numRanks := 4
    cell := fun p => if p = src ∨ p = own then .of .real 14 else .of .real 0 }

/-- Four ranks contribute seven at the selected row. Both per-node partials
are fourteen. Delivery and final reduction put twenty-eight in rank 3's
physical output. -/
theorem fourSevens :
    let w := FetchAddObservation.putCellWrites
    let s := sevens
    ∃ f, Run (launch Bool.true w) ((launch Bool.true w).initial s)
      [.agent writer,.agent writer,.delivery 1,.agent reader,.agent reader,.agent reader,.agent writer] f ∧
      Complete f ∧ f.mem.cell out = .of .real 28 ∧ HB (launch Bool.true w) f.history remote 2 5 := by
  dsimp only
  obtain ⟨f,run,done,value,edge⟩ := coveredS7 FetchAddObservation.putCellWrites sevens
    (fun _ _ => (7 : ℝ)) (by norm_num [sevens]) (by norm_num [sevens])
  exact ⟨f,run,done,by rw [value]; change MemCell.of .real ((7+7)+(7+7) : ℝ) = _; norm_num,edge⟩

private def distinctPartials : DistState :=
  { (DistState.single default) with numRanks := 4, cell := fun p =>
      if p = (src : Addr) then MemCell.of .real 3
      else if p = (own : Addr) then MemCell.of .real 7 else MemCell.of .real 0 }

/-- Ranks contribute 1, 2, 3, and 4. Duplicating either physical partial
would yield 6 or 14, so neither duplicated read can produce 10. -/
theorem fourDistinct :
    let w := FetchAddObservation.putCellWrites
    ∃ f, Run (launch Bool.true w) ((launch Bool.true w).initial distinctPartials)
      [.agent writer,.agent writer,.delivery 1,.agent reader,.agent reader,.agent reader,.agent writer] f ∧
      Complete f ∧ f.mem.cell out = .of .real 10 ∧ HB (launch Bool.true w) f.history remote 2 5 := by
  dsimp only
  have separate : own ≠ src := by decide
  obtain ⟨f,run,done,value,edge⟩ := coveredS7 FetchAddObservation.putCellWrites distinctPartials
    (fun r _ => ![(1 : ℝ), 2, 3, 4] r) (by norm_num [distinctPartials]) (by
      simp only [distinctPartials, if_neg separate]
      change MemCell.of .real (7 : ℝ) = MemCell.of .real ((3+4) : ℝ)
      norm_num)
  refine ⟨f,run,done,?_,edge⟩
  rw [value]
  rw [T06Order.reduceScatterCell]
  norm_num [Fin.sum_univ_succ]

#axiomsClean fourDistinct
#print_trust_assumptions fourDistinct
#axiomsClean fourSevens
#print_trust_assumptions fourSevens
#print_trust_assumptions VeriTile.Bench.T06.K11Offset.deleted_acquire_changes_flag

/-- The general same-cell race criterion instantiated on an actual
four-step path. The final two occurrences are delivery and the physical
two-cell tile; the uncovered reader fires with no intervening observation. -/
theorem fourStepsRace :
    let l := launch Bool.false FetchAddObservation.putCellWrites
    ∃ f, Run l (l.initial distinctPartials)
      [.agent writer,.agent writer,.delivery 1,.agent reader] f ∧ DataRace l f.history := by
  obtain ⟨f,run,h⟩ := uncovered_trace FetchAddObservation.putCellWrites distinctPartials 3 7
    (by simp [distinctPartials]) (by simp [distinctPartials,show own ≠ src by decide])
  refine ⟨f,run,race_after_unobserved_delivery (i := 2) (j := 3) (ticket := 1)
    (by rw [h]; rfl) (by rw [h]; rfl) ?_ (by decide) ?_ ?_⟩
  · simp [Occurrence.access]
  · intro k lo hi a e m atSite
    have eq : k = 3 := by omega
    subst k
    simp [h,Occurrence.event?] at atSite
  · rw [h]; simp [Occurrence.event?]

#axiomsClean fourStepsRace
#print_trust_assumptions fourStepsRace

example := VeriTile.Bench.T06.K11Offset.erase_acquire_keep_reset
example := VeriTile.Bench.T06.K11Offset.kept_acquire_blocks_early_reset
example := count_deliveries (fun _ => 7) [] 1 6 2 1 [1,0]
private def sixPeers : DistState :=
  { (DistState.single default) with numRanks := 6, cell := fun p =>
      if p = ⟨.global 1,"rs_per_node",2⟩ then .of .nat 19 else .of .nat 23 }

/-- Two source-derived transfers share a counter. The second delivers 19
over 23 on PE 5; the explicitly enabled one-count observation still cannot
make the PE 3 word available to a load. -/
example :
    let l := CompletionIdentity.launch FetchAddObservation.putCellWrites
    ∃ f, Run l (l.initial sixPeers) [.agent writer,.agent writer,.agent writer,.agent writer,.delivery 3] f ∧
      f.mem.cell ⟨.global 5,"p2p",0⟩ = .of .nat 19 ∧
      ∀ final vs, ¬ FireGroup l reader f.toMachine
        [⟨reader,.access .load remote .plain,.noValue⟩] final vs := by
  obtain ⟨f,run,copied,_,blocked⟩ := wrong_delivery_does_not_enable_load FetchAddObservation.putCellWrites sixPeers
  exact ⟨f,run,copied,blocked⟩
example := physical_pending_refusal FetchAddObservation.putCellWrites distinctPartials
example := issuer_per_launch 1 6 2 1 1
example := cumulative_k12_count 3 7 (by decide)

open private issue issued deliver reduceStep appendRun launchWith put idle deliveredHistory
  from bench.dist.tutorials.T06.TransferHandoff


/-- The issuer count is one after its PE5 copy. That genuine acquire fires as
the first group member considered on its own, but appending the PE3 load in
the second position makes the entire atomic group impossible. -/
theorem satisfied_prefix_then_pending_load :
    let l := CompletionIdentity.launch FetchAddObservation.putCellWrites
    let wait : Emission := ⟨reader,.wait (.delivered writer) .ge 1 (.shmem .acquire),.noValue⟩
    let loadPE3 : Emission := ⟨reader,.access .load remote .plain,.noValue⟩
    ∃ f, Run l (l.initial sixPeers) [.agent writer,.agent writer,.agent writer,.agent writer,.delivery 3] f ∧
      f.mem.cell ⟨.global 5,"p2p",0⟩ = .of .nat 19 ∧
      (∃ post, FireGroup l reader f.toMachine [wait] post [none]) ∧
      (∀ post values, ¬ FireGroup l reader f.toMachine [wait,loadPE3] post values) := by
  let w := FetchAddObservation.putCellWrites
  obtain ⟨f,run,pending,_,copied,waits⟩ := CompletionIdentity.oneCountIsNotCoverage w sixPeers
  have flight : InFlight f.trace remote := by
    apply reachable_pending_inFlight run (o := ⟨writer,VeriTile.Tests.T06Put.k12 1 6 2 0 1,1,some [sixPeers.cell src]⟩)
    · rw [pending]; exact List.mem_singleton.mpr rfl
    · decide
  refine ⟨f,run,copied,⟨_,.cons ?_ ?_ ?_ waits (.nil _)⟩,pending_blocks_load_after flight [_] []⟩
  · intro k p m atCell; cases atCell
  · intro k p m atCell; cases atCell
  · rintro (⟨_,_,_,_,_,_,_,_,_,_,_,bad,_⟩ | ⟨⟨_,_,bad⟩,_⟩) <;> cases bad

/-- Choosing the ready PE3 reader first consumes the stale destination zero
and its local seven. On this schedule the issuer's first segment is still pending. -/
theorem read_before_issue :
    let w := FetchAddObservation.putCellWrites
    let l := launch Bool.false w
    ∃ f, Run l (l.initial distinctPartials) [.agent reader] f ∧
      f.history = [.segment reader {remote,own} {out}] ∧ f.mem.cell out = .of .real 7 ∧
      f.pc writer = some (.ready Bool.false) := by
  let w := FetchAddObservation.putCellWrites
  let l := launch Bool.false w
  obtain ⟨f,read,final,hist,pc,_⟩ := reduceStep Bool.false w (l.initial distinctPartials) (by rfl')
    (by intro p ⟨t,h,_⟩; simp [Launch.initial,Machine.trace,Transfer.pending] at h) 0 7
    (by rfl') (by rfl')
  refine ⟨f,.cons read (.nil _),hist,?_,?_⟩
  · rw [final,w.read_same]; norm_num
  · rw [pc,Function.update_of_ne (by decide : writer ≠ reader)]; rfl
#axiomsClean satisfied_prefix_then_pending_load
#axiomsClean read_before_issue

/-- The negative control announces arrival but does not acquire any issuer. -/
def rendezvousArrival : Emission := ⟨reader,.bump ⟨.rendezvous 1,.add,1,.shmem .release⟩,.noValue⟩
/-- The T06 residual put and final tile with a PE3 rendezvous arrival in the observation slot. -/
noncomputable def rendezvousControl (w : CellWrites) : Launch Bool := launchWith Bool.true w rendezvousArrival
private def prefixHistory : History := deliveredHistory ++ [.segment reader ∅ ∅,.issued reader rendezvousArrival]

/-- The reader issues a rendezvous ADD, increasing that counter to one, between
PE1's physical delivery and PE3's two-cell read. This event cannot observe
the issued transfer's completion counter. The PE3 output still reads ten. -/
theorem rendezvous_without_coverage (s : DistState) (w : CellWrites)
    (source : s.cell src = MemCell.of .real 3) (localValue : s.cell own = MemCell.of .real 7) :
    let l := rendezvousControl w
    ∃ f, Run l (l.initial s) [.agent writer,.agent writer,.delivery 1,.agent reader,.agent reader,.agent reader] f ∧
      f.history[2]? = some (.delivered writer packet 1) ∧
      f.history[4]? = some (.issued reader rendezvousArrival) ∧
      f.history[5]? = some (.segment reader {remote,own} {out}) ∧
      f.count? l.initialCount (.rendezvous 1) = some 1 ∧
      f.mem.cell out = MemCell.of .real 10 ∧ DataRace l f.history := by
  let l := launchWith Bool.true w rendezvousArrival
  obtain ⟨mid,del,word,frame,hist,drained,pcs⟩ := deliver Bool.true w s rendezvousArrival
  have ready : mid.pc reader = some (.ready Bool.false) := by rw [pcs]; rfl'
  let parked : Config Bool := {mid with
    history := mid.history ++ [.segment reader ∅ ∅]
    pc := Function.update mid.pc reader (some (.waiting rendezvousArrival [] (fun _ => Bool.true)))}
  let marked : Config Bool := {parked with
    history := parked.history ++ [.issued reader rendezvousArrival]
    pc := Function.update parked.pc reader (some (.ready Bool.true))}
  have enter : step l mid (.agent reader) parked := by
    apply step.segment (pc := Bool.false) (seg := idle reader) (mem := mid.mem) ready rfl rfl (by simp [idle]) rfl
  have fire : step l parked (.agent reader) marked := by
    refine step.fire (h := rendezvousArrival) (t := []) (k := fun _ => Bool.true) (values := [none])
      (final := marked.toMachine) (by simp [parked]) ?_ ?_
    · intro e he; obtain rfl := List.mem_singleton.mp he; decide
    · refine .cons ?_ ?_ ?_ (Fire.bump reader _ 0 ?_) (.nil _)
      · intro k p m hm; cases hm
      · intro k p m hm; cases hm
      · rintro (⟨o,ho,_⟩ | ⟨_,o,ho,_⟩) <;> simp [parked,drained] at ho
      · intro _; change some (Counter.value _ _ _) = _
        rw [show parked.trace = deliveredHistory.filterMap Occurrence.event? by simp [parked,Machine.trace,hist,Occurrence.event?]]
        rfl
  have through : marked.history = prefixHistory := by simp [marked,parked,prefixHistory,hist,List.append_assoc]
  have available (p : Addr) : ¬ InFlight marked.trace p := by
    intro ⟨t,live,_⟩
    change 0 < t.pending (marked.history.filterMap Occurrence.event?) at live
    rw [through] at live
    by_cases eq : t = packet
    · subst t; exact (by decide : ¬ 0 < packet.pending (prefixHistory.filterMap Occurrence.event?)) live
    · simp [prefixHistory,deliveredHistory,Occurrence.event?,put,rendezvousArrival,Transfer.pending,Ne.symm eq] at live
  obtain ⟨f,read,result,last,_,_⟩ := reduceStep Bool.true w marked (by simp [marked]) available 3 7
    (word.trans source) ((frame own (by decide)).trans localValue) rendezvousArrival
  have log : f.history = prefixHistory ++ [.segment reader {remote,own} {out}] := last.trans (by rw [through])
  refine ⟨f,appendRun (issue Bool.true w s rendezvousArrival) (.cons del (.cons enter (.cons fire (.cons read (.nil _))))),
    by rw [log];rfl,by rw [log];rfl,by rw [log];rfl,?_,?_,?_⟩
  · change some (Counter.value _ (f.history.filterMap Occurrence.event?) _) = _
    rw [log]; rfl
  · rw [result,w.read_same]; norm_num
  · apply race_after_unobserved_delivery (i := 2) (j := 5) (ticket := 1) (read := .segment reader {remote,own} {out})
      (by rw [log]; rfl) (by rw [log]; rfl) (by simp [Occurrence.access]) (by decide)
    · intro k lo hi a e m atSite
      interval_cases k <;> simp [log,prefixHistory,deliveredHistory,Occurrence.event?,rendezvousArrival] at atSite
      obtain ⟨_,rfl⟩ := atSite
      simp [Event.acquireOf?]
    · rw [log]; simp [prefixHistory,deliveredHistory,Occurrence.event?,rendezvousArrival]
      exact ⟨fun _ _ _ h => (by cases h), (by decide)⟩
#axiomsClean rendezvous_without_coverage
#print_trust_assumptions rendezvous_without_coverage
#print_trust_assumptions satisfied_prefix_then_pending_load
#print_trust_assumptions read_before_issue
end VeriTile.Tests.T06Handoff
