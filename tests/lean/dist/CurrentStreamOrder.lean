import tests.lean.dist.Tutorial05Stream
import VeriTile.Dist.Meta.PrintTrustAssumptions
import VeriTile.Meta.StatementAudit

/-! #729: each named source use instantiates the same scope proof and the
signed add-only counting edge. Source submission facts and actual trace
cutpoints remain explicit hypotheses; these are not whole-kernel proofs. -/

namespace VeriTile.Tests.CurrentStreamOrder
open VeriTile.Dist
open VeriTile.Dist.CurrentStreamOrder
open VeriTile.Tests.T05Pilot

/-- The actual indexed history at a successful wait. Each required local
participant contributes exactly once, after its completion. The private word
is initially zero; source accesses are excluded by the complete footprint.
The indices describe occurrences in a legal execution, not a liveness claim. -/
structure Cuts (u : Use) (b : Bookkeeping) (h : History) (j : Nat) where
  initial : DistState
  zero : (initial.cell b.word).readAs .nat = some 0
  completed : Agent → Nat → Prop
  releaseAt : Agent → Nat
  beforeRelease : ∀ a ∈ b.participants, ∃ k < releaseAt a, completed a k ∧
    ∃ x, h[k]? = some x ∧ x.program? = some a
  beforeWait : ∀ a ∈ b.participants, releaseAt a < j
  atRelease : ∀ a ∈ b.participants,
    h[releaseAt a]? = some (.issued a ⟨a, b.release, .noValue⟩)
  atWait : (h[j]? >>= Occurrence.event?) = some (u.second.issuer, b.acquire)
  onlyAdds : ∀ x ∈ h.take j, x.onlyAddsTo (.word b.word)
  rosterExact : ∀ k < j, ∀ a e,
    (h[k]? >>= Occurrence.event?) = some (a, e) →
    (∃ bump, e.bump? = some bump ∧ bump.counter = .word b.word) →
      a ∈ b.participants ∧ k = releaseAt a

/-- The trace proof reuses the existing signed counting rule, with the actual
private counter, wait threshold and positions, not a guessed HB premise. -/
theorem countedLocalHandoff {l : Launch P} {h : History} {j : Nat}
    (u : Use) (hu : u.Admitted) (b : Bookkeeping) (hb : b.Valid u)
    (cuts : Cuts u b h j) (p : Addr) (a : Agent) (ha : a ∈ b.participants) :
    HB l h p (cuts.releaseAt a) j := by
  have same : a.rankOf = u.second.issuer.rankOf :=
    (hb.2.2.2.2 a ha).trans hu.2.1.symm
  apply CountingEdge.hb
  exact ⟨a, b.release, u.second.issuer, .word b.word, 1, .atomic .gpu .release,
    b.participants.length, .atomic .gpu .acquire, cuts.beforeWait a ha,
    by simp [cuts.atRelease a ha, Occurrence.event?], rfl, cuts.atWait, cuts.onlyAdds,
    by simp [Mode.Pairs, Scope.covers, MemOrder.releases, MemOrder.acquires, same]⟩

/-- The specified source completion precedes the successor's acquire/start
boundary, by local program order followed by the existing counting edge. -/
theorem completionToStart {l : Launch P} {h : History} {j : Nat}
    (u : Use) (hu : u.Admitted) (b : Bookkeeping) (hb : b.Valid u)
    (cuts : Cuts u b h j) (p : Addr) (a : Agent) (ha : a ∈ b.participants) :
    ∃ k < j, cuts.completed a k ∧ HB l h p k j := by
  obtain ⟨k, lt, hc, x, hx, hp⟩ := cuts.beforeRelease a ha
  have first : DirectHB l h p k (cuts.releaseAt a) :=
    ⟨x, _, hx, cuts.atRelease a ha, lt, Or.inl ⟨a, hp, rfl⟩⟩
  exact ⟨k, lt.trans (cuts.beforeWait a ha), hc,
    (Relation.TransGen.single first).trans (countedLocalHandoff u hu b hb cuts p a ha)⟩

/-- All rows must establish genuine positive eligibility (including both
endpoint ranks); the negative scope guarantee does not make a bad row vacuous. -/
structure Checked (u : Use) : Prop where
  admitted : u.Admitted
  sameRank : u.first.issuer.rankOf = u.second.issuer.rankOf
  localPair : ∀ b : Bookkeeping, b.Valid u → ∀ a ∈ b.participants, ∀ reach p,
    SyncEdge reach p (a, b.release) (u.second.issuer, b.acquire)
  noRemote : ∀ b : Bookkeeping, ∀ a dst : Agent, a.rankOf ≠ dst.rankOf → ∀ reach p,
    ¬ SyncEdge reach p (a, b.release) (dst, b.acquire)
  handoff : ∀ {P : Type} (l : Launch P) h j (b : Bookkeeping),
    b.Valid u → ∀ cuts : Cuts u b h j, ∀ p a, a ∈ b.participants →
    ∃ k < j, cuts.completed a k ∧ HB l h p k j

theorem checked (u : Use) (h : u.Admitted) : Checked u where
  admitted := h
  sameRank := Use.sameRank h
  localPair b hb a ha reach p := b.localPair u h hb (a := a) ha reach p
  noRemote b _ _ diff reach p := b.noRemotePair reach p diff
  handoff _ _ _ b hb cuts p a ha := completionToStart u h b hb cuts p a ha

/-- Keep the semantic-source premise visible to the trust reporter. It is
conditional and supplies no source progress or remote-completion theorem. -/
theorem sourceCompletion (u : Use) (completed started : Nat → Prop)
    (h : Assumption.same_rank_current_stream_order u completed started)
    (hs : started j) : ∃ i < j, completed i := h.2 j hs

/--
info: Trust assumptions used by sourceCompletion:
  same_rank_current_stream_order (semantic source)
-/
#guard_msgs in
#print_trust_assumptions sourceCompletion

/-- Indices and stream tokens are supplied by the invocation, not inferred
from Python variable names. The site strings identify distinct source actions. -/
def queuedUse (a b : Agent) (first second : String) (s t : StreamId) (i j : Nat) : Use :=
  ⟨s, ⟨a, first, 0⟩, ⟨b, second, 0⟩, i, .queued t j⟩

def hostUse (a b : Agent) (first second : String) (s t : StreamId) (i j : Nat)
    (waited : Prop) : Use :=
  ⟨s, ⟨a, first, 0⟩, ⟨b, second, 0⟩, i, .hostConsumer t j waited⟩

def t05CopyToK11 (r : Rank) (lane : Nat) (s t : StreamId) (i j : Nat) : Use :=
  queuedUse (Stream.host r) (Stream.lane r lane) "T05:180-205" "T05:216" s t i j

theorem t05CopyToK11_checked (r : Rank) (lane : Nat) (s t : StreamId) (i j : Nat)
    (hr : s.rank = r) (hs : t = s) (ho : i < j) :
    Checked (t05CopyToK11 r lane s t i j) := by
  apply checked
  simp [t05CopyToK11, queuedUse, Use.Admitted, Agent.rankOf, Stream.host, Stream.lane, hr, hs, ho]

def t05K11ToK10 (r : Rank) (lane tile : Nat) (s t : StreamId) (i j : Nat) : Use :=
  queuedUse (Stream.lane r lane) (Stream.tile r tile) "T05:216/K11:168" "T05:219" s t i j

theorem t05K11ToK10_checked (r : Rank) (lane tile : Nat) (s t : StreamId) (i j : Nat)
    (hr : s.rank = r) (hs : t = s) (ho : i < j) :
    Checked (t05K11ToK10 r lane tile s t i j) := by
  apply checked
  simp [t05K11ToK10, queuedUse, Use.Admitted, Agent.rankOf, Stream.lane, Stream.tile, hr, hs, ho]

def t06ScatterToBarrier (r : Rank) (s t : StreamId) (i j : Nat) : Use :=
  queuedUse (Agent.rank r) (Agent.rank r) "T06:333-338" "T06:344" s t i j

theorem t06ScatterToBarrier_checked (r : Rank) (s t : StreamId) (i j : Nat)
    (hr : s.rank = r) (hs : t = s) (ho : i < j) :
    Checked (t06ScatterToBarrier r s t i j) := by
  apply checked
  simp [t06ScatterToBarrier, queuedUse, Use.Admitted, Agent.rankOf, hr, hs, ho]

def t06ReduceToPut (r : Rank) (s t : StreamId) (i j : Nat) : Use :=
  queuedUse (Agent.rank r) (Agent.rank r) "T06:349-354" "T06:366-374" s t i j

theorem t06ReduceToPut_checked (r : Rank) (s t : StreamId) (i j : Nat)
    (hr : s.rank = r) (hs : t = s) (ho : i < j) :
    Checked (t06ReduceToPut r s t i j) := by
  apply checked
  simp [t06ReduceToPut, queuedUse, Use.Admitted, Agent.rankOf, hr, hs, ho]

def t06ReduceToLocalCopy (r : Rank) (s t : StreamId) (i j : Nat) : Use :=
  queuedUse (Agent.rank r) (Agent.rank r) "T06:349-354" "T06:359-363" s t i j

theorem t06ReduceToLocalCopy_checked (r : Rank) (s t : StreamId) (i j : Nat)
    (hr : s.rank = r) (hs : t = s) (ho : i < j) :
    Checked (t06ReduceToLocalCopy r s t i j) := by
  apply checked
  simp [t06ReduceToLocalCopy, queuedUse, Use.Admitted, Agent.rankOf, hr, hs, ho]

def t06BarrierToFinalReduce (r : Rank) (s t : StreamId) (i j : Nat) : Use :=
  queuedUse (Agent.rank r) (Agent.rank r) "T06:398" "T06:405-406" s t i j

theorem t06BarrierToFinalReduce_checked (r : Rank) (s t : StreamId) (i j : Nat)
    (hr : s.rank = r) (hs : t = s) (ho : i < j) :
    Checked (t06BarrierToFinalReduce r s t i j) := by
  apply checked
  simp [t06BarrierToFinalReduce, queuedUse, Use.Admitted, Agent.rankOf, hr, hs, ho]

def t07CopyToSignal (r : Rank) (s t : StreamId) (i j : Nat) : Use :=
  queuedUse (Agent.rank r) (Agent.rank r) "T07:325-331" "T07:333-334" s t i j

theorem t07CopyToSignal_checked (r : Rank) (s t : StreamId) (i j : Nat)
    (hr : s.rank = r) (hs : t = s) (ho : i < j) :
    Checked (t07CopyToSignal r s t i j) := by
  apply checked
  simp [t07CopyToSignal, queuedUse, Use.Admitted, Agent.rankOf, hr, hs, ho]

def t07ForwardToSignal (r : Rank) (s t : StreamId) (i j : Nat) : Use :=
  queuedUse (Agent.rank r) (Agent.rank r) "T07:351-357" "T07:359-360" s t i j

theorem t07ForwardToSignal_checked (r : Rank) (s t : StreamId) (i j : Nat)
    (hr : s.rank = r) (hs : t = s) (ho : i < j) :
    Checked (t07ForwardToSignal r s t i j) := by
  apply checked
  simp [t07ForwardToSignal, queuedUse, Use.Admitted, Agent.rankOf, hr, hs, ho]

def t07LocalCopyToSignal (r : Rank) (s t : StreamId) (i j : Nat) : Use :=
  queuedUse (Agent.rank r) (Agent.rank r) "T07:507" "T07:508-509" s t i j

theorem t07LocalCopyToSignal_checked (r : Rank) (s t : StreamId) (i j : Nat)
    (hr : s.rank = r) (hs : t = s) (ho : i < j) :
    Checked (t07LocalCopyToSignal r s t i j) := by
  apply checked
  simp [t07LocalCopyToSignal, queuedUse, Use.Admitted, Agent.rankOf, hr, hs, ho]

def t08ReduceToHostConsumer (r : Rank) (s t : StreamId) (i j : Nat) (waited : Prop) : Use :=
  hostUse (Agent.rank r) (Agent.rank r) "T08:422-424" "T08:514-522" s t i j waited

theorem t08ReduceToHostConsumer_checked (r : Rank) (s t : StreamId) (i j : Nat) (waited : Prop)
    (hr : s.rank = r) (hs : t = s) (ho : i ≤ j) (hw : waited) :
    Checked (t08ReduceToHostConsumer r s t i j waited) := by
  apply checked
  simp [t08ReduceToHostConsumer, hostUse, Use.Admitted, Agent.rankOf, hr, hs, ho, hw]

def t01ResetToK1 (r : Rank) (s t : StreamId) (i j : Nat) : Use :=
  queuedUse (Agent.rank r) (Agent.rank r) "T01:188" "T01:191-204" s t i j

theorem t01ResetToK1_checked (r : Rank) (s t : StreamId) (i j : Nat)
    (hr : s.rank = r) (hs : t = s) (ho : i < j) :
    Checked (t01ResetToK1 r s t i j) := by
  apply checked
  simp [t01ResetToK1, queuedUse, Use.Admitted, Agent.rankOf, hr, hs, ho]

def d1LaunchToCopy (r : Rank) (s t : StreamId) (i j : Nat) : Use :=
  queuedUse (Agent.rank r) (Agent.rank r) "D1:177-179" "D1:189-199" s t i j

theorem d1LaunchToCopy_checked (r : Rank) (s t : StreamId) (i j : Nat)
    (hr : s.rank = r) (hs : t = s) (ho : i < j) :
    Checked (d1LaunchToCopy r s t i j) := by
  apply checked
  simp [d1LaunchToCopy, queuedUse, Use.Admitted, Agent.rankOf, hr, hs, ho]

def d6FullMeshPush (r : Rank) (s t : StreamId) (i j : Nat) : Use :=
  queuedUse (Agent.rank r) (Agent.rank r) "AG:96" "AG:97" s t i j

theorem d6FullMeshPush_checked (r : Rank) (s t : StreamId) (i j : Nat)
    (hr : s.rank = r) (hs : t = s) (ho : i < j) :
    Checked (d6FullMeshPush r s t i j) := by
  apply checked
  simp [d6FullMeshPush, queuedUse, Use.Admitted, Agent.rankOf, hr, hs, ho]

def d6FullMeshPull (r : Rank) (s t : StreamId) (i j : Nat) : Use :=
  queuedUse (Agent.rank r) (Agent.rank r) "AG:123" "AG:124" s t i j

theorem d6FullMeshPull_checked (r : Rank) (s t : StreamId) (i j : Nat)
    (hr : s.rank = r) (hs : t = s) (ho : i < j) :
    Checked (d6FullMeshPull r s t i j) := by
  apply checked
  simp [d6FullMeshPull, queuedUse, Use.Admitted, Agent.rankOf, hr, hs, ho]

def d6RingPush1D (r : Rank) (s t : StreamId) (i j : Nat) : Use :=
  queuedUse (Agent.rank r) (Agent.rank r) "AG:155" "AG:156" s t i j

theorem d6RingPush1D_checked (r : Rank) (s t : StreamId) (i j : Nat)
    (hr : s.rank = r) (hs : t = s) (ho : i < j) :
    Checked (d6RingPush1D r s t i j) := by
  apply checked
  simp [d6RingPush1D, queuedUse, Use.Admitted, Agent.rankOf, hr, hs, ho]

def d6RingPushNUMA (r : Rank) (s t : StreamId) (i j : Nat) : Use :=
  queuedUse (Agent.rank r) (Agent.rank r) "AG:198" "AG:199" s t i j

theorem d6RingPushNUMA_checked (r : Rank) (s t : StreamId) (i j : Nat)
    (hr : s.rank = r) (hs : t = s) (ho : i < j) :
    Checked (d6RingPushNUMA r s t i j) := by
  apply checked
  simp [d6RingPushNUMA, queuedUse, Use.Admitted, Agent.rankOf, hr, hs, ho]

def d6RingPushInterNode (r : Rank) (s t : StreamId) (i j : Nat) : Use :=
  queuedUse (Agent.rank r) (Agent.rank r) "AG:290" "AG:291" s t i j

theorem d6RingPushInterNode_checked (r : Rank) (s t : StreamId) (i j : Nat)
    (hr : s.rank = r) (hs : t = s) (ho : i < j) :
    Checked (d6RingPushInterNode r s t i j) := by
  apply checked
  simp [d6RingPushInterNode, queuedUse, Use.Admitted, Agent.rankOf, hr, hs, ho]

def d6FullMeshInterNodeLocal (r : Rank) (s t : StreamId) (i j : Nat) : Use :=
  queuedUse (Agent.rank r) (Agent.rank r) "AG:423-430" "AG:431" s t i j

theorem d6FullMeshInterNodeLocal_checked (r : Rank) (s t : StreamId) (i j : Nat)
    (hr : s.rank = r) (hs : t = s) (ho : i < j) :
    Checked (d6FullMeshInterNodeLocal r s t i j) := by
  apply checked
  simp [d6FullMeshInterNodeLocal, queuedUse, Use.Admitted, Agent.rankOf, hr, hs, ho]

def d6FullMeshInterNodeForward (r : Rank) (s t : StreamId) (i j : Nat) : Use :=
  queuedUse (Agent.rank r) (Agent.rank r) "AG:441-448" "AG:449" s t i j

theorem d6FullMeshInterNodeForward_checked (r : Rank) (s t : StreamId) (i j : Nat)
    (hr : s.rank = r) (hs : t = s) (ho : i < j) :
    Checked (d6FullMeshInterNodeForward r s t i j) := by
  apply checked
  simp [d6FullMeshInterNodeForward, queuedUse, Use.Admitted, Agent.rankOf, hr, hs, ho]

/-! Rejections: the same shared marker, rank or accessor label alone cannot
supply an edge. The host consumer needs actual prefix coverage. -/

def testStream (r id : Nat) : StreamId := ⟨r, id⟩

theorem differentRank (r : Rank) :
    ¬ (queuedUse (.rank r) (.rank (r+1)) "A" "B" (testStream r 0)
      (testStream r 0) 0 1).Admitted := by
  simp [queuedUse, Use.Admitted, Agent.rankOf, testStream]

theorem differentStream (r : Rank) :
    ¬ (t01ResetToK1 r (testStream r 0) (testStream r 1) 0 1).Admitted := by
  simp [t01ResetToK1, queuedUse, Use.Admitted, Agent.rankOf, testStream]

theorem notSubmittedInOrder (r : Rank) :
    ¬ (t06ScatterToBarrier r (testStream r 0) (testStream r 0) 1 0).Admitted := by
  simp [t06ScatterToBarrier, queuedUse, Use.Admitted, Agent.rankOf, testStream]

theorem sameAction (r : Rank) :
    ¬ (queuedUse (.rank r) (.rank r) "A" "A" (testStream r 0)
      (testStream r 0) 0 1).Admitted := by
  simp [queuedUse, Use.Admitted]

theorem hostReturnIsNotWait (r : Rank) :
    ¬ (t08ReduceToHostConsumer r (testStream r 0) (testStream r 0) 0 1 False).Admitted := by
  simp [t08ReduceToHostConsumer, hostUse, Use.Admitted]

theorem hostWrongPrefix (r : Rank) :
    ¬ (t08ReduceToHostConsumer r (testStream r 0) (testStream r 0) 2 1 True).Admitted := by
  simp [t08ReduceToHostConsumer, hostUse, Use.Admitted]

theorem hostWrongStream (r : Rank) :
    ¬ (t08ReduceToHostConsumer r (testStream r 0) (testStream r 1) 0 1 True).Admitted := by
  simp [t08ReduceToHostConsumer, hostUse, Use.Admitted, testStream]

theorem markersCannotCrossRanks (b : Bookkeeping) (r : Rank) (reach : ShmemReach) (p : Addr) :
    ¬ SyncEdge reach p (Agent.rank r, b.release) (Agent.rank (r+1), b.acquire) :=
  b.noRemotePair reach p (by simp [Agent.rankOf])

theorem aliasRejected (u : Use) (b : Bookkeeping) (h : b.word ∈ b.reserved) :
    ¬ b.Valid u := fun hv => hv.2.1 h

theorem duplicateParticipantRejected (u : Use) (word : Addr) (reserved : Set Addr) (a : Agent) :
    ¬ (Bookkeeping.mk word reserved [a, a]).Valid u := by
  simp [Bookkeeping.Valid]

theorem emptyRosterRejected (u : Use) (word : Addr) (reserved : Set Addr) :
    ¬ (Bookkeeping.mk word reserved []).Valid u := by
  simp [Bookkeeping.Valid]

theorem foreignParticipantRejected (u : Use) (b : Bookkeeping)
    (ha : a ∈ b.participants) (hr : a.rankOf ≠ u.stream.rank) :
    ¬ b.Valid u := fun hv => hr (hv.2.2.2.2 a ha)

theorem foreignWordRejected (u : Use) (b : Bookkeeping)
    (hr : b.word.space ≠ .global u.stream.rank) :
    ¬ b.Valid u := fun hv => hr hv.1

/-- The existing T05 join uses the actual second shadow word. This positive
control has two distinct local lanes and a wait for exactly two increments;
the per-row theorem is not restricted to two lanes. -/
def twoLaneJoin (r : Rank) (reserved : Set Addr) : Bookkeeping :=
  ⟨Stream.mark r true, reserved, [Stream.lane r 0, Stream.lane r 1]⟩

theorem twoLaneJoin_valid (r : Rank) (s t : StreamId) (i j : Nat)
    (reserved : Set Addr) (hr : s.rank = r) (fresh : Stream.mark r true ∉ reserved) :
    (twoLaneJoin r reserved).Valid (t05K11ToK10 r 0 0 s t i j) := by
  simp [twoLaneJoin, Bookkeeping.Valid, t05K11ToK10, queuedUse, Stream.mark,
    Stream.lane, Agent.rankOf, hr]
  exact fresh

theorem twoLaneJoin_count (r : Rank) (reserved : Set Addr) :
    (twoLaneJoin r reserved).acquire =
      .wait (Stream.streamCounter r true) .ge 2 (.atomic .gpu .acquire) := rfl

theorem hostWaitDoesNotImplyProgress (u : Use) (h : u.Admitted) :
    Assumption.same_rank_current_stream_order u (fun _ => False) (fun _ => False) :=
  ⟨h, by simp⟩

#axiomsClean countedLocalHandoff
#axiomsClean completionToStart
#axiomsClean checked
#axiomsClean sourceCompletion
#axiomsClean t05CopyToK11_checked
#axiomsClean t05K11ToK10_checked
#axiomsClean t06ScatterToBarrier_checked
#axiomsClean t06ReduceToPut_checked
#axiomsClean t06ReduceToLocalCopy_checked
#axiomsClean t06BarrierToFinalReduce_checked
#axiomsClean t07CopyToSignal_checked
#axiomsClean t07ForwardToSignal_checked
#axiomsClean t07LocalCopyToSignal_checked
#axiomsClean t08ReduceToHostConsumer_checked
#axiomsClean t01ResetToK1_checked
#axiomsClean d1LaunchToCopy_checked
#axiomsClean d6FullMeshPush_checked
#axiomsClean d6FullMeshPull_checked
#axiomsClean d6RingPush1D_checked
#axiomsClean d6RingPushNUMA_checked
#axiomsClean d6RingPushInterNode_checked
#axiomsClean d6FullMeshInterNodeLocal_checked
#axiomsClean d6FullMeshInterNodeForward_checked
#axiomsClean differentRank
#axiomsClean differentStream
#axiomsClean notSubmittedInOrder
#axiomsClean sameAction
#axiomsClean hostReturnIsNotWait
#axiomsClean hostWrongPrefix
#axiomsClean hostWrongStream
#axiomsClean markersCannotCrossRanks
#axiomsClean aliasRejected
#axiomsClean duplicateParticipantRejected
#axiomsClean emptyRosterRejected
#axiomsClean foreignParticipantRejected
#axiomsClean foreignWordRejected
#axiomsClean twoLaneJoin_valid
#axiomsClean twoLaneJoin_count
#axiomsClean hostWaitDoesNotImplyProgress

end VeriTile.Tests.CurrentStreamOrder
