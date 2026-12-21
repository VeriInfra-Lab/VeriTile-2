import VeriTile.Staging.Dist.Protocol.RingQueue
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! #61 client of `ringQueue_correct`: the three-slot, ten-item ring on the
example environment. Every complete run returns item nine's payload, some
race-free run completes, and the reachable races of the negative examples show
that the reuse, epoch-bit and initialization hypotheses cannot be dropped. -/

namespace VeriTile.Tests.RingQueue
open VeriTile.Dist VeriTile.Dist.Protocol VeriTile.Dist.Protocol.RingQueue
open VeriTile.Dist.Protocol.Examples

/-- The client launch of the three-slot ring on the example environment. -/
abbrev ring := launch (exampleEnv writes) threeStage.body

theorem ring_outcome :
    Outcome ring threeStageInitial (fun final => final = threeStage.sequential ring.cells threeStageInitial) :=
  threeStage.ringQueue_correct _ _ (launch_sound _ _ (by
    intro a c active hc
    simp only [RingQueue.body] at active
    split at active <;> rename_i h
    · subst a; cases hc; rfl
    · split at active
      · rename_i he; subst a; cases hc; rfl
      · cases active) (launch_rosters _ _ (by
    intro a entry active
    simp only [RingQueue.body] at active
    split at active
    · cases active; rfl
    · split at active
      · cases active; rfl
      · cases active))) (launch_realizes _ _) (threeStage_accessible _)
    (fun _ => ⟨rfl, rfl⟩) threeStage_reuse threeStage_bits

/-- Every complete run, under every schedule, leaves item nine in its output cell. -/
theorem ring_item_nine :
    ∀ sched final, Run ring (ring.initial threeStageInitial) sched final → Complete final →
      (final.mem.cell (threeStage.address (.output ⟨9, by decide⟩ ⟨0, by decide⟩))).readAs .nat =
        some 19 := by
  intro sched final run done
  rw [ring_outcome.1.2 sched final run done]
  rfl

/-- Some run completes, and no reachable configuration races or faults. -/
theorem ring_completes_safely :
    Completes ring threeStageInitial ∧ DRF ring threeStageInitial ∧
      ∀ sched final, Run ring (ring.initial threeStageInitial) sched final → ¬ Fault ring final :=
  ⟨ring_outcome.2, ring_outcome.1.1.2.1, ring_outcome.1.1.2.2⟩

/-- The two named negative examples violate exactly the hypothesis they drop,
and their launches race, so `Outcome` fails for them. -/
example : ¬ missingEmpty.WaitsOnReuse ∧ ¬ stageModulus.UsesEpochBit :=
  ⟨missingEmpty_rejected, stageModulus_rejected⟩

/-! Each negative example keeps every other hypothesis, so it drops exactly one. -/
example : missingEmpty.UsesEpochBit ∧ missingEmpty.Initialized threeStageInitial ∧
    ∀ symm, missingEmpty.AccessibleIn symm :=
  ⟨fun _ => rfl, fun _ => ⟨rfl, rfl⟩, fun _ c => by
    cases c <;> simp [missingEmpty, threeStage, tiledThreeStage, AccessibleAt, Accessible,
      Agent.within, Agent.cta?, Agent.rankOf]⟩

example : stageModulus.WaitsOnReuse ∧ stageModulus.Initialized threeStageInitial ∧
    ∀ symm, stageModulus.AccessibleIn symm :=
  ⟨fun i hi => by simpa [stageModulus, threeStage, tiledThreeStage] using hi, fun _ => ⟨rfl, rfl⟩,
    fun _ c => by
    cases c <;> simp [stageModulus, threeStage, tiledThreeStage, AccessibleAt, Accessible,
      Agent.within, Agent.cta?, Agent.rankOf]⟩

example : threeStage.WaitsOnReuse ∧ threeStage.UsesEpochBit ∧ ∀ symm, threeStage.AccessibleIn symm :=
  ⟨threeStage_reuse, threeStage_bits, threeStage_accessible⟩

theorem missingEmpty_not_outcome :
    ¬ Outcome (launch (exampleEnv writes) missingEmpty.body) threeStageInitial
      (fun final => final = missingEmpty.sequential writes threeStageInitial) := by
  intro h
  obtain ⟨sched, final, run, race⟩ := ParityRace.missingEmpty_races
  exact h.1.1.2.1 sched final run race

theorem stageModulus_not_outcome :
    ¬ Outcome (launch (exampleEnv writes) stageModulus.body) threeStageInitial
      (fun final => final = stageModulus.sequential writes threeStageInitial) := by
  intro h
  obtain ⟨sched, final, run, race⟩ := ParityRace.stageModulus_races
  exact h.1.1.2.1 sched final run race

theorem uninitialized_not_outcome :
    ¬ Outcome ring exampleState (fun final => final = threeStage.sequential writes exampleState) := by
  intro h
  obtain ⟨_, sched, final, run, race⟩ := ParityRace.uninitialized_races
  exact h.1.1.2.1 sched final run race

#axiomsClean ring_outcome
#axiomsClean ring_item_nine
#axiomsClean missingEmpty_not_outcome
#axiomsClean stageModulus_not_outcome
#axiomsClean uninitialized_not_outcome
/--
info: Trust assumptions used by VeriTile.Dist.Protocol.RingQueue.ringQueue_correct:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Dist.Protocol.RingQueue.ringQueue_correct
#print_trust_assumptions ring_item_nine

end VeriTile.Tests.RingQueue
