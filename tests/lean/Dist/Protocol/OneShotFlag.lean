import VeriTile.Dist.Meta.PrintTrustAssumptions
import VeriTile.Staging.Dist.Protocol.OneShotFlag

/-! S6.3/#62 clients of `OneShotFlag.oneShotFlag_correct`
(`VeriTile/Staging/Dist/Protocol/OneShotFlag.lean`).

1. The draft's two-word `flagExample`, published by direct stores or by the
   completion of an NBI put from global staging cells, meets every hypothesis on
   a concrete launch, so the theorem applies to both forms.
2. A reader whose acquire scope does not cover the writer (a GPU-scoped acquire
   on rank 1 against the rank-0 writer) fails `Valid.visible`. -/
namespace VeriTile.Tests.OneShotFlag
open VeriTile VeriTile.Dist VeriTile.Dist.Protocol VeriTile.Dist.Protocol.Examples

abbrev flagLaunch (viaPut : Bool) := launch (exampleEnv writes) (flagExample viaPut).body

theorem flag_valid (viaPut : Bool) : (flagExample viaPut).Valid (flagLaunch viaPut) exampleState := by
  constructor
  · cases viaPut <;> decide
  · cases viaPut <;> decide
  · cases viaPut <;> decide
  · intro h; cases h
  · cases viaPut <;> decide
  · rfl
  · cases viaPut <;> decide
  · cases viaPut <;> decide
  · intro _ _ _ _
    cases viaPut
    · exact ⟨rfl, rfl, trivial, trivial⟩
    · exact ⟨rfl, rfl, Or.inl rfl⟩
  · intro _ _ p hp
    cases viaPut <;> simp [OneShotFlag.staged, flagExample] at hp
    rcases hp with rfl | rfl <;> exact ⟨0, rfl⟩

theorem flag_sound (viaPut : Bool) : SoundLaunch (flagLaunch viaPut) :=
  launch_sound _ _ (by
    intro a c active hc
    simp only [OneShotFlag.body] at active
    split at active
    · rename_i he; subst a; cases hc
    · split at active
      · rename_i hm; simp [flagExample] at hm; subst a; cases hc
      · cases active) (launch_rosters _ _ (by
    intro a entry active
    simp only [OneShotFlag.body] at active
    split at active
    · cases active; cases viaPut <;> rfl
    · split at active
      · cases active; cases viaPut <;> rfl
      · cases active))

/-- Both publication forms satisfy every premise, so the theorem is not vacuous. -/
theorem flag_outcome (viaPut : Bool) : Outcome (flagLaunch viaPut) exampleState (fun final => final =
    (flagExample viaPut).sequentialWrites.foldl (fun s pv => writes.put s pv.1 pv.2) exampleState) :=
  OneShotFlag.oneShotFlag_correct _ _ _ (flag_sound viaPut) (flag_valid viaPut) (launch_realizes _ _)

/-- A GPU-scoped acquire on rank 1 does not cover the rank-0 writer: such a
reader fails `Valid.visible`, so the theorem does not apply to it. -/
theorem gpu_scope_not_valid :
    ¬ ({ flagExample false with acquire := .atomic .gpu .acquire } : OneShotFlag).Valid
      (launch (exampleEnv writes) ({ flagExample false with acquire := .atomic .gpu .acquire } : OneShotFlag).body)
      exampleState := by
  intro v
  exact Nat.noConfusion (v.visible (.rank 1) (by decide) ⟨.global 1, "protocol", 1⟩ (by decide)).2.2.2

#axiomsClean OneShotFlag.oneShotFlag_correct
#axiomsClean flag_outcome
#axiomsClean gpu_scope_not_valid
#print_trust_assumptions OneShotFlag.oneShotFlag_correct
#print_trust_assumptions flag_outcome

end VeriTile.Tests.OneShotFlag
