import tests.lean.dist.Judgment

/-! Regression for the finite-prefix progress predicate selected for T01. -/
namespace VeriTile.Bench.T01.Fixed
open VeriTile.Dist
open VeriTile.Tests.Judgment (launch actor opened openStep openedStuck)

/-- The CTA really enters its wait. From this nonempty reachable prefix
there is no continuation to a complete configuration. -/
theorem blockedPrefixCannotComplete (w : CellWrites) (s : DistState) :
    ¬ CanCompleteFromEveryPrefix (launch w) s := by
  intro extend
  obtain ⟨rest, g, run, done_⟩ := extend [.agent actor] (opened w s)
    (.cons (openStep w s) (.nil _))
  cases run with
  | nil =>
    have active := done_.1 actor
    simp [opened] at active
  | cons first _ => exact openedStuck first

#axiomsClean blockedPrefixCannotComplete

end VeriTile.Bench.T01.Fixed
