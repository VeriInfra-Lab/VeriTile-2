import VeriTile.Dist.Judgment
import VeriTile.Dist.WaitMonotone

/-! Unsigned C5 definitions for #1786 and #275. The event model can deliver a
pending operation even when every actor is waiting. A stuck configuration
must exclude those choices as well. -/

namespace VeriTile.Dist

/-- At least one live cursor, and neither an agent step nor a delivery. -/
def Stuck (l : Launch P) (f : Config P) : Prop :=
  (∃ a, f.pc a ≠ none) ∧ ∀ c g, ¬ step l f c g

end VeriTile.Dist
