import VeriTile.Dist.Exec
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! #1787. The model gives a distributed launch a single start map. Its
rank slices, not individual CTAs or threads, are the per-rank launches. -/

namespace VeriTile.Dist

/-- Every rank has a nonempty slice of the same launch. No active cursor
lies outside those slices, and the state advertises precisely their count.
The contents of memory and the legality of accesses are separate obligations. -/
structure RankJob (n : Nat) (l : Launch P) (s : DistState) : Prop where
  positive : 0 < n
  size : s.numRanks = n
  bounded : ∀ a, (l.start a).isSome → a.rankOf < n
  represented : ∀ r : Fin n, ∃ a, a.rankOf = r.val ∧ (l.start a).isSome

/-- The rank slices partition the active agents. Distinct agents on a
rank need not have distinct rank indices. -/
theorem RankJob.unique_rank {l : Launch P} {s : DistState} (job : RankJob n l s)
    {a : Agent} (active : (l.start a).isSome) :
    ∃! r : Fin n, a.rankOf = r.val :=
  ⟨⟨a.rankOf, job.bounded a active⟩, rfl, fun _ h => Fin.ext h.symm⟩

#axiomsClean RankJob.unique_rank
/--
info: Trust assumptions used by RankJob.unique_rank:
  none
-/
#guard_msgs in
#print_trust_assumptions RankJob.unique_rank

end VeriTile.Dist
