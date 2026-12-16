import VeriTile.Dist.Judgment
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! #1786. Finite maximal executions of the shared event model.
One step is one scheduler choice, including a whole firing group or a delivery.
No time, fairness or hardware forward-progress premise is used. -/

namespace VeriTile.Dist

/-- A finite prefix with no enabled agent or delivery must already be
complete if every prefix has a completing continuation. -/
theorem CanCompleteFromEveryPrefix.complete_of_no_step {l : Launch P} {init : DistState}
    (progress : CanCompleteFromEveryPrefix l init) {cs f}
    (run : Run l (l.initial init) cs f)
    (terminal : ∀ c g, ¬ step l f c g) : Complete f := by
  obtain ⟨_, _, suffix, done⟩ := progress _ _ run
  cases suffix with
  | nil => exact done
  | cons first _ => exact (terminal _ _ first).elim

/-- A natural-valued budget may depend on ghost state. A step must
produce a strictly smaller budget, for every scheduler choice. -/
theorem Run.length_le_of_decreasing {l : Launch P}
    (I : Config P → Nat → Prop)
    (decreases : ∀ {s n c t}, I s n → step l s c t → ∃ m < n, I t m)
    {s cs f} (run : Run l s cs f) {n} (start : I s n) : cs.length ≤ n := by
  induction run generalizing n with
  | nil => exact Nat.zero_le _
  | cons first _ ih =>
    obtain ⟨m, lt, next⟩ := decreases start first
    exact Nat.succ_le_of_lt (lt_of_le_of_lt (ih next) lt)

/-- With a uniform bound, ruling out incomplete terminal runs also
suffices for prefix completion. No choice of a fair scheduler is needed. -/
theorem canComplete_of_bounded {l : Launch P} {init : DistState} (bound : Nat)
    (short : ∀ cs f, Run l (l.initial init) cs f → cs.length ≤ bound)
    (finish : ∀ cs f, Run l (l.initial init) cs f → (∀ c g, ¬ step l f c g) → Complete f) :
    CanCompleteFromEveryPrefix l init := by
  have snoc : ∀ {s cs f c g}, Run l s cs f → step l f c g → Run l s (cs ++ [c]) g := by
    intro s cs f c g r st
    induction r with
    | nil => exact .cons st (.nil _)
    | cons h _ ih => exact .cons h (ih st)
  intro cs f run
  suffices ∀ n cs f, Run l (l.initial init) cs f → bound ≤ cs.length + n →
      ∃ rest g, Run l f rest g ∧ Complete g from this bound cs f run (by omega)
  intro n
  induction n with
  | zero =>
    intro ds g r h
    refine ⟨[], g, .nil _, finish _ _ r ?_⟩
    intro c u st
    have := short _ _ (snoc r st)
    simp only [List.length_append, List.length_singleton] at this
    omega
  | succ n ih =>
    intro ds g r h
    by_cases enabled : ∃ c u, step l g c u
    · obtain ⟨c, u, st⟩ := enabled
      obtain ⟨rest, v, suffix, done⟩ := ih _ _ (snoc r st) (by simp; omega)
      exact ⟨c :: rest, v, .cons st suffix, done⟩
    · exact ⟨[], g, .nil _, finish _ _ r (fun c u st => enabled ⟨c, u, st⟩)⟩

#axiomsClean CanCompleteFromEveryPrefix.complete_of_no_step
#print_trust_assumptions CanCompleteFromEveryPrefix.complete_of_no_step
#axiomsClean Run.length_le_of_decreasing
#print_trust_assumptions Run.length_le_of_decreasing
#axiomsClean canComplete_of_bounded
#print_trust_assumptions canComplete_of_bounded

end VeriTile.Dist
