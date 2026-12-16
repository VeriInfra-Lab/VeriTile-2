/- #1298: regressions for the ring protocol of the warp-specialised mbarrier GEMM
(`VeriTile/Dist/MbarrierRing.lean`). A witness that the safe kernel reaches a
read in every reading, so its safety theorem is not vacuous, and the audits of
the headline theorems. -/
import VeriTile.Dist.MbarrierRing
import VeriTile.Dist.Meta.PrintTrustAssumptions

namespace VeriTile.Tests.MbarrierRing
open VeriTile.Dist.MbarrierRing

/-- Non-vacuity: at the pinned `num_stages = 2`, with three iterations, the
`% 2` kernel runs two iterations, copies iteration 2 into slot 0 and then reads
slot 0 for iteration 2, its second use, in both readings. -/
theorem barrierPipe_reaches_reuse (r : Reading) :
    ∃ s : State 2, (barrierPipe 2 (by decide) 3 r).Reachable s ∧ s.cp = .read ∧ s.j = 2 := by
  have pass : ∀ c p, c % 2 ≠ p → p < 2 → r.passes c p := by
    intro c p hc hp; cases r <;> simp [Reading.passes] <;> omega
  have h := (barrierPipe 2 (by decide) 3 r).seqState_reachable 2 (show 2 ≤ 3 by decide) (by
    intro ko hko
    obtain rfl | rfl : ko = 0 ∨ ko = 1 := by omega
    all_goals exact ⟨by simpa [barrierPipe] using pass 0 1 (by decide) (by decide),
      by simpa [barrierPipe] using pass 1 0 (by decide) (by decide)⟩)
  have r1 := h.step (.producerWait _ rfl (show 2 < 3 by decide)
    (by simp [Kernel.seqState, Kernel.slot, uses, barrierPipe]
        exact pass 1 0 (by decide) (by decide)))
  have r2 := r1.step (.producerIssue _ rfl)
  have r3 := r2.step (.land _ ⟨0, Kernel.stages_pos _⟩ 2
    (by simp [Kernel.seqState, Kernel.slot, uses, barrierPipe]))
  have r4 := r3.step (.producerArrive _ rfl)
  have r5 := r4.step (.complete _ ⟨0, Kernel.stages_pos _⟩
    (by simp [Kernel.seqState, Kernel.slot, uses, barrierPipe])
    (by simp [Kernel.seqState, Kernel.slot, uses, barrierPipe]))
  have r6 := r5.step (.consumerWait _ rfl (show 2 < 3 by decide)
    (by simp [Kernel.seqState, Kernel.slot, uses, barrierPipe]
        exact pass 2 1 (by decide) (by decide)))
  exact ⟨_, r6, rfl, rfl⟩

/-- Non-vacuity for every `num_stages`, trip count and reading: the `% 2` kernel
runs all its iterations one after the other. -/
theorem barrierPipe_runs_all (ns : Nat) (hns : 0 < ns) (n : Nat) (r : Reading) :
    (barrierPipe ns hns n r).Reachable ((barrierPipe ns hns n r).seqState n) := by
  refine (barrierPipe ns hns n r).seqState_reachable n (Nat.le_refl _) fun ko _ => ?_
  simp only [barrierPipe]
  rcases Nat.mod_two_eq_zero_or_one (ko / ns) with e | e <;> cases r <;>
    simp only [Reading.passes, e, Nat.zero_xor, Nat.xor_self] <;> omega

/-- The safety theorem applies to that state: slot 0 holds iteration 2. -/
example (r : Reading) : ∃ s : State 2, (barrierPipe 2 (by decide) 3 r).Reachable s ∧
    s.cp = .read ∧ s.tag ⟨0, by decide⟩ = some 2 := by
  obtain ⟨s, h, hr, hj⟩ := barrierPipe_reaches_reuse r
  refine ⟨s, h, hr, ?_⟩
  have := (barrierPipe_safe 2 (by decide) 3 r h).1 hr
  rw [hj] at this; simpa [Kernel.slot, barrierPipe] using this

#axiomsClean barrierPipe_safe
#axiomsClean Kernel.sound_safe
#axiomsClean upstream_exact_rejected
#axiomsClean upstream_lowBit_odd_rejected
#axiomsClean upstream_lowBit_even_safe
#axiomsClean offByOne_rejected
#axiomsClean noEmptyWait_overwrites
#axiomsClean noEmptyWait_twoPhasesBehind
#axiomsClean barrierPipe_reaches_reuse
#axiomsClean barrierPipe_runs_all
#axiomsClean Kernel.sound_producer_lag

#print_trust_assumptions barrierPipe_safe
#print_trust_assumptions upstream_exact_rejected
#print_trust_assumptions upstream_lowBit_odd_rejected

end VeriTile.Tests.MbarrierRing
