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
    (by rw [h]; rfl) (by rw [h]; rfl) ?_ (by decide) ?_⟩
  · simp [Occurrence.access]
  · intro k lo hi a e m atSite
    have eq : k = 3 := by omega
    subst k
    simp [h,Occurrence.event?] at atSite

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

end VeriTile.Tests.T06Handoff
