import VeriTile.Dist.Assumptions

namespace VeriTile.Dist.StreamJoinOrder

/-- A source translation may insert only this plan, at the identified
completion/start cuts, when the source guard and private-word checks hold. -/
inductive SourceHandoff (u : Use) (b : Bookkeeping) (initial : DistState) : MarkerPlan → Prop where
  | pinned (order : Assumption.same_rank_stream_join_order u) (valid : b.Valid u initial) :
      SourceHandoff u b initial (b.plan u)

theorem SourceHandoff.requiresOrder {u : Use} {b : Bookkeeping} {initial plan}
    (h : SourceHandoff u b initial plan) : Assumption.same_rank_stream_join_order u := by
  cases h with | pinned order _ => exact order

end VeriTile.Dist.StreamJoinOrder
