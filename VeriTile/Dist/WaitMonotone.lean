/- C2, blocking waits stay enabled, for S4.6 (#52). Moved verbatim from
`VeriTile/Staging/Dist/JudgmentSpec.lean` with their proofs, under the same names.
Negative examples: `tests/lean/dist/WaitMonotone.lean`. Satisfiability witnesses for the
reachable `CountMonotone`: `tests/lean/dist/Tutorial01.lean` (`signal_countMonotone`,
`phase_countMonotone`) and `tests/lean/dist/StorePublication.lean` (`tail_countMonotone`). -/
import VeriTile.Dist.Exec

namespace VeriTile.Dist

/-- Signed (#47). C2, S4.6/#52. Only monotone threshold comparisons have this property;
a set that decreases the counter or equality with a threshold can disable a wait. -/
theorem wait_enabled_mono {init : Counter → Nat} {c : Counter} {n : Nat} {pre post : Trace}
    (prefixOf : pre <+: post) (monotone : c.SetsMonotone init post)
    (enabled : Cmp.ge.holds (c.value init pre) n) : Cmp.ge.holds (c.value init post) n :=
  Counter.ge_stable monotone prefixOf enabled

/-- Signed (#47, re-signed 2026-11-26, via threshold_stays_enabled). S4.6/#52. State-level C2 covers physical words as well as abstract
counters. Every step from a configuration reachable from `l.initial σ₀` that
can modify the counter must preserve its type and not decrease it. Equality
waits do not satisfy threshold stability. Unreachable configurations are
excluded: over all configurations no launch satisfies this (#47, 2026-11-25). -/
def CountMonotone (l : Launch P) (σ₀ : DistState) (c : Counter) : Prop :=
  ∀ {pre s t action n}, Run l (l.initial σ₀) pre s → step l s action t →
    s.count? l.initialCount c = some n → ∃ m ≥ n, t.count? l.initialCount c = some m

private theorem Run.snoc {l : Launch P} {s t u : Config P} {xs : Schedule} {c : Choice}
    (run : Run l s xs t) (last : step l t c u) : Run l s (xs ++ [c]) u := by
  induction run with
  | nil => exact .cons last (.nil _)
  | cons first _ ih => exact .cons first (ih last)

/-- C2 at state level, S4.6/#52: a threshold that holds at a reachable
configuration stays enabled along any run whose steps never decrease the
counter. Signed (#47), re-signed 2026-11-26 with the reachable `CountMonotone`. -/
theorem threshold_stays_enabled {l : Launch P} {σ₀ : DistState} {c : Counter} {s t : Config P}
    {pre sched n old} (mono : CountMonotone l σ₀ c) (reach : Run l (l.initial σ₀) pre s)
    (run : Run l s sched t) (seen : s.count? l.initialCount c = some old) (enabled : n ≤ old) :
    ∃ v ≥ n, t.count? l.initialCount c = some v := by
  induction run generalizing pre old with
  | nil => exact ⟨old,enabled,seen⟩
  | cons first _ ih =>
    obtain ⟨m, ge, found⟩ := mono reach first seen
    exact ih (reach.snoc first) found (enabled.trans ge)

end VeriTile.Dist
