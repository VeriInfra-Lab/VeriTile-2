import VeriTile.Dist.Assumptions

/-! B3(b): the source-facing guard selects the private marker insertion plan.
Like T05's A12 interpretation, this is a judgment of admissible source
lowering, not a proof of translation correctness or progress. -/

namespace VeriTile.Dist.CurrentStreamOrder

/-- One marker per required local completion, and the successor's wait at its
start boundary. The enclosing source translation must place these at the
actual cuts and establish the complete private footprint/roster. -/
structure MarkerPlan where
  completionReleases : List (Agent × Event)
  startWait : Agent × Event

def Bookkeeping.plan (b : Bookkeeping) (u : Use) : MarkerPlan :=
  ⟨b.participants.map (fun a => (a, b.release)), (u.second.issuer, b.acquire)⟩

/-- Select precisely the model-private markers admitted by the named source
interpretation of this use. No constructor supplies a source order from
eligibility alone. -/
inductive SourceHandoff (u : Use) (b : Bookkeeping) : MarkerPlan → Prop where
  | pinned (order : Assumption.same_rank_current_stream_order u) (valid : b.Valid u) :
      SourceHandoff u b (b.plan u)

theorem SourceHandoff.requiresOrder {u : Use} {b : Bookkeeping} {p : MarkerPlan}
    (h : SourceHandoff u b p) : Assumption.same_rank_current_stream_order u := by
  cases h with
  | pinned order _ => exact order

end VeriTile.Dist.CurrentStreamOrder
