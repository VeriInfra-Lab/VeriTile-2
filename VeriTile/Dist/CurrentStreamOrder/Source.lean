import VeriTile.Dist.Assumptions
import VeriTile.Dist.HB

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

theorem SourceHandoff.plan_eq {u : Use} {b : Bookkeeping} {plan : MarkerPlan}
    (h : SourceHandoff u b plan) : plan = b.plan u := by
  cases h
  rfl

theorem SourceHandoff.valid {u : Use} {b : Bookkeeping} {plan : MarkerPlan}
    (h : SourceHandoff u b plan) : b.Valid u := by
  cases h with
  | pinned _ valid => exact valid

/-- A realized, guarded handoff in one actual finite run (#756). The indices
refer to the selected plan's own release entries and wait, in the very
configuration's history used by the later HB judgment. The source interpreter
still identifies each completion cut; the signed Run supplies the execution
and successful wait, not a source translation or a progress theorem. -/
structure GuardedHistory {P : Type} (l : Launch P) (u : Use) (b : Bookkeeping)
    (plan : MarkerPlan) (final : Config P) (waitAt : Nat) where
  source : SourceHandoff u b plan
  initial : DistState
  schedule : Schedule
  run : Run l (l.initial initial) schedule final
  initialZero : (initial.cell b.word).readAs .nat = some 0
  completionAt : Agent → Nat
  releaseAt : Agent → Nat
  beforeRelease : ∀ entry ∈ plan.completionReleases,
    completionAt entry.1 < releaseAt entry.1
  atCompletion : ∀ entry ∈ plan.completionReleases, ∃ x,
    final.history[completionAt entry.1]? = some x ∧ x.program? = some entry.1
  beforeWait : ∀ entry ∈ plan.completionReleases, releaseAt entry.1 < waitAt
  atRelease : ∀ entry ∈ plan.completionReleases,
    final.history[releaseAt entry.1]? = some (.issued entry.1 ⟨entry.1, entry.2, .noValue⟩)
  atWait : final.history[waitAt]? =
    some (.issued plan.startWait.1 ⟨plan.startWait.1, plan.startWait.2, .noValue⟩)

theorem GuardedHistory.requiresOrder {l : Launch P} {u b plan final waitAt}
    (g : GuardedHistory l u b plan final waitAt) :
    Assumption.same_rank_current_stream_order u :=
  g.source.requiresOrder

/-- The source-facing HB theorem now names the history of the very run
indexed by its guarded plan. Take both event cuts from the selected plan,
not from an independent raw `Cuts` supplied for an arbitrary history. -/
theorem sourceCompletion {l : Launch P} {final : Config P} {j : Nat}
    (u : Use) (b : Bookkeeping) (plan : MarkerPlan)
    (g : GuardedHistory l u b plan final j)
    (onlyAdds : ∀ x ∈ final.history.take j, x.onlyAddsTo (.word b.word))
    (p : Addr) (a : Agent) (ha : a ∈ b.participants) :
    HB l final.history p (g.completionAt a) j := by
  have planEq := g.source.plan_eq
  subst plan
  have member : (a, b.release) ∈ (b.plan u).completionReleases :=
    List.mem_map.mpr ⟨a, ha, rfl⟩
  obtain ⟨x, hx, hp⟩ := g.atCompletion _ member
  have atRelease := g.atRelease _ member
  have atWait := g.atWait
  have first : DirectHB l final.history p (g.completionAt a) (g.releaseAt a) :=
    ⟨x, _, hx, atRelease, g.beforeRelease _ member, Or.inl ⟨a, hp, rfl⟩⟩
  have same : a.rankOf = u.second.issuer.rankOf :=
    (g.source.valid.2.2.2.2 a ha).trans g.requiresOrder.1.2.1.symm
  apply (Relation.TransGen.single first).trans
  apply CountingEdge.hb
  exact ⟨a, b.release, u.second.issuer, .word b.word, 1, .atomic .gpu .release, .ge,
    b.participants.length, .atomic .gpu .acquire, g.beforeWait _ member,
    by simp [atRelease, Occurrence.event?], rfl,
    by simp [atWait, Bookkeeping.plan, Bookkeeping.acquire, Occurrence.event?], Or.inl rfl,
    by simp [Counter.IsBarrier],
    fun k x _ hk hx => onlyAdds x (List.mem_of_getElem? ((List.getElem?_take_of_lt hk).trans hx)),
    by simp [Mode.Pairs, Scope.covers, MemOrder.releases, MemOrder.acquires, same]⟩

end VeriTile.Dist.CurrentStreamOrder
