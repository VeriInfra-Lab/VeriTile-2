import VeriTile.Dist.FiniteRuns
import tests.lean.dist.FaultPendingAccess

/-! #1786. The same three scheduler choices leave an unbound transfer
or a required, inaccessible completion. Only the former may be terminal
and complete. Neither example claims safety. -/

namespace VeriTile.Tests.FiniteRuns
open VeriTile.Dist FaultPendingAccess FaultPendingAccess.BadPut

private theorem three (sig : Option Bump) (σ : DistState) :
    ∀ cs f, Run (launch sig) ((launch sig).initial σ) cs f → cs.length ≤ 3 := by
  intro cs f run
  cases run with
  | nil => decide
  | cons s1 r1 =>
    obtain rfl := from0 sig σ s1
    cases r1 with
    | nil => exact Nat.le_succ_of_le (Nat.le_succ _)
    | cons s2 r2 =>
      obtain rfl := from1 sig σ s2
      cases r2 with
      | nil => exact Nat.le_succ _
      | cons s3 r3 =>
        obtain rfl := from2 sig σ s3
        cases r3 with
        | nil => exact Nat.le_refl _
        | cons s4 _ => exact absurd s4 (stuck3 sig σ)

/-- This actual maximal prefix reaches the bound. W5 allows the pending
unbound put at return, even though the launch has a separate fault. -/
theorem unbound (σ : DistState) :
    Complete (c3 none σ) ∧ CanCompleteFromEveryPrefix (launch none) σ := by
  have progress := (badPut σ).2.2.2.2.2.1
  exact ⟨progress.complete_of_no_step (run3 none σ) (fun _ _ => stuck3 none σ),
    canComplete_of_bounded 3 (three none σ)
      (fun _ _ r => progress.complete_of_no_step r)⟩

/-- A length bound, sound launch and race freedom alone do not suffice.
The very same choices still reach a terminal prefix, but W5 no longer
permits completion once the transfer has a completion signal. -/
theorem bound_signal (σ : DistState) :
    let l := launch (some signal)
    let f := c3 (some signal) σ
    SoundLaunch l ∧ DRF l σ ∧
    (∀ cs g, Run l (l.initial σ) cs g → cs.length ≤ 3) ∧
    Run l (l.initial σ) [.agent actor, .agent actor, .agent actor] f ∧
    (∀ c g, ¬ step l f c g) ∧ ¬ Complete f ∧ ¬ CanCompleteFromEveryPrefix l σ := by
  have incomplete : ¬ Complete (c3 (some signal) σ) := by
    intro done
    have := done.2 ⟨actor, t (some signal), 1, none⟩ (by simp [c3, c2, m2])
    simp [t] at this
  exact ⟨sound _, drf _ _, three _ _, run3 _ _, fun _ _ => stuck3 _ _, incomplete,
    fun progress => incomplete (progress.complete_of_no_step (run3 _ _) (fun _ _ => stuck3 _ _))⟩

#axiomsClean three
#print_trust_assumptions three
#axiomsClean unbound
#print_trust_assumptions unbound
#axiomsClean bound_signal
#print_trust_assumptions bound_signal

end VeriTile.Tests.FiniteRuns
