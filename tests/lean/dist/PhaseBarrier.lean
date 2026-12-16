/- S6.4/#63 clients of `PhaseBarrier.phaseBarrier_correct`
(`VeriTile/Staging/Dist/Protocol/PhaseBarrier.lean`).

1. The two-rank, two-generation `phaseExample` of the S6.1 draft meets every
   hypothesis on a concrete launch, so the theorem applies to it.
2. The negative example of #63: rank 1 skips its second generation. Rank 0's
   generation-1 wait needs four arrivals and only three are ever issued, so no
   schedule completes: `Completes` fails. -/
import VeriTile.Staging.Dist.Protocol.PhaseBarrier
import VeriTile.Dist.Meta.PrintTrustAssumptions

namespace VeriTile.Dist.Protocol.PhaseBarrierClient
open VeriTile.Dist VeriTile.Dist.Protocol VeriTile.Dist.Protocol.Examples
open VeriTile.Dist.Protocol.PhaseBarrier

def env : Launch Unit :=
  { exampleEnv writes with
    roster := fun c => if c = phaseExample.counter then some phaseExample.members else none }

abbrev phaseLaunch := launch env phaseExample.body

theorem valid (body : Agent → Option (List Instr)) : phaseExample.Valid (launch env body) := by
  constructor
  · decide
  · decide
  · decide
  · trivial
  · rfl
  · rfl
  · decide
  · decide
  · intro n _ a _ k
    exact ⟨⟨trivial, Or.inr rfl⟩, ⟨trivial, Or.inr rfl⟩, ⟨trivial, Or.inr rfl⟩⟩
  · intro _ _ _ _ _; exact ⟨rfl, rfl, trivial, trivial⟩

/-- The theorem applied to the concrete example; its hypotheses are all discharged. -/
example : Outcome phaseLaunch exampleState (fun final => final =
    phaseExample.sequentialWrites.foldl (fun s pv => writes.put s pv.1 pv.2) exampleState) :=
  phaseExample.phaseBarrier_correct _ _ (launch_sound _ _ (by
    intro a c active hc
    simp only [PhaseBarrier.body] at active
    split at active
    · rename_i hm; simp [phaseExample] at hm; rcases hm with rfl | rfl <;> cases hc
    · cases active)
    phaseExample_rosters) (valid _) (launch_realizes _ _)

/-- Rank 1 runs only generation 0; rank 0 runs both. -/
def skipPhases (a : Agent) : Nat := if a = .rank 1 then 1 else 2

abbrev skipLaunch := launch env (phaseExample.bodyUpTo skipPhases)

/-- One participant skipping a phase deadlocks: no schedule completes. -/
theorem skip_not_completes (s : DistState) : ¬ Completes skipLaunch s := by
  rintro ⟨sched, f, run, done, -⟩
  obtain ⟨enc, real⟩ := phaseExample.real_of_realizes (l := skipLaunch) (launch_realizes _ _)
  have hph : ∀ a, skipPhases a ≤ phaseExample.phases := by
    intro a; unfold skipPhases; split <;> decide
  have inv := (Inv.initial (s := s) real).run (valid _) hph real run
  have h0 : Agent.rank 0 ∈ phaseExample.members := by decide
  have h1 : Agent.rank 1 ∈ phaseExample.members := by decide
  -- rank 0 completed: it issued both of its waits
  obtain ⟨code, -, cur, eq⟩ := inv.agents _ h0
  rw [done.1] at cur
  change code = [] at cur
  subst cur
  have w0 : phaseExample.wts (issuedBy (.rank 0) f.history) = 2 := by
    have := congrArg phaseExample.wts eq
    simpa [emits, emits_entry, wts_gens, skipPhases] using this
  -- rank 1 issued at most its single arrival
  have a1 : phaseExample.arrs (issuedBy (.rank 1) f.history) ≤ 1 := by
    have := arrs_le_of_prefix (b := phaseExample) (inv.issued_prefix h1)

    simpa [arrs_gens, skipPhases] using this
  have := inv.lag _ h0 _ h1
  omega

#axiomsClean phaseBarrier_correct
#axiomsClean skip_not_completes
#print_trust_assumptions phaseBarrier_correct

end VeriTile.Dist.Protocol.PhaseBarrierClient
