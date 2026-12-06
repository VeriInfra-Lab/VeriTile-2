import bench.dist.tutorials.T08.Proofs.CounterPublication
import tests.lean.dist.FetchAddObservation
import VeriTile.Dist.Meta.PrintTrustAssumptions

namespace VeriTile.Tests.T08CounterRepair
open VeriTile.Dist VeriTile.Triton VeriTile.Bench.T08
open K19Repair

private def machine : Machine :=
  let s := {DistState.single default with numRanks := 2}
  ⟨(s.putCell Overlap.counter (.of .nat 0)).putCell Overlap.ready (.of .nat 0), [], []⟩

private def l := FetchAddObservation.launch FetchAddObservation.putCellWrites

/-- Both choices of the leading writer issue two signed updates and one
ready SET from physical zero. Read back 2 and 1 and check both stores' HB. -/
theorem publication (first : Bool) :
    let a := afterAdd l machine first
    let b := afterAdd l a (!first)
    let ready := l.cells.put b.mem Overlap.ready (.of .nat 1)
    Fire l machine (rmw first) a.mem machine.pending (some (.of .nat 0)) ∧
    Fire l a (rmw (!first)) b.mem a.pending (some (.of .nat 1)) ∧
    Fire l b (signal (!first)) ready b.pending none ∧
    ready.cell Overlap.counter = .of .nat 2 ∧ ready.cell Overlap.ready = .of .nat 1 ∧
    HB l (pairHistory first) (payload first) 0 4 ∧ HB l (pairHistory first) (payload (!first)) 2 4 := by
  obtain ⟨one,two,set,_,_,cnt,flag⟩ := physical_two l machine first (by
    unfold machine
    rw [DistState.cell_putCell_ne _ (by decide : Overlap.counter ≠ Overlap.ready), DistState.cell_putCell])
  exact ⟨one,two,set,cnt,flag,both_stores l first⟩

/-- A non-publishing update and the different physical counter/ready slots for row 128. -/
example : inspect 0 1 0 (.of .nat 0) = some (update 0 0,.of .nat 1,none) ∧
    inspect 0 0 128 (.of .nat 1) = some (update 0 1,.of .nat 2,some (Publication.set 0 1)) :=
  ⟨source_returns.1,source_returns.2.2.2.2⟩

example : [Bool.false,Bool.true].foldl (fun cell who => transform (pidFor who) 0 cell)
    (.of .nat 0) = .of .nat 2 := (finite_count [Bool.false,Bool.true] 0 (by decide)).1

#axiomsClean publication
#print_trust_assumptions publication
end VeriTile.Tests.T08CounterRepair
