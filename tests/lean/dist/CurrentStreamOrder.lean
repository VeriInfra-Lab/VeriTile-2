import tests.lean.dist.Tutorial05Stream
import VeriTile.Dist.CurrentStreamOrder.Source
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
  exact ⟨a, b.release, u.second.issuer, .word b.word, 1, .atomic .gpu .release, .ge,
    b.participants.length, .atomic .gpu .acquire, cuts.beforeWait a ha,
    by simp [cuts.atRelease a ha, Occurrence.event?], rfl, cuts.atWait, Or.inl rfl,
    by simp [Counter.IsBarrier],
    fun k x _ hi hx => cuts.onlyAdds x (List.mem_of_getElem? (by rwa [List.getElem?_take_of_lt hi])),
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
  sourcePlan : ∀ b : Bookkeeping, Assumption.same_rank_current_stream_order u →
    b.Valid u → SourceHandoff u b (b.plan u)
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
  sourcePlan _ order valid := .pinned order valid
  localPair b hb a ha reach p := b.localPair u h hb (a := a) ha reach p
  noRemote b _ _ diff reach p := b.noRemotePair reach p diff
  handoff _ _ _ b hb cuts p a ha := completionToStart u h b hb cuts p a ha

/-- The source interpretation selects the bookkeeping plan, then the signed
counting rule proves the completion-to-start connection at actual trace
cuts. It supplies no arbitrary completion predicates or progress result. -/
theorem sourceCompletion {l : Launch P} {h : History} {j : Nat}
    (u : Use) (b : Bookkeeping) (plan : MarkerPlan) (source : SourceHandoff u b plan)
    (cuts : Cuts u b h j) (p : Addr) (a : Agent) (ha : a ∈ b.participants) :
    plan = b.plan u ∧ ∃ k < j, cuts.completed a k ∧ HB l h p k j := by
  cases source with
  | pinned order valid =>
    exact ⟨rfl, completionToStart u order.1 b valid cuts p a ha⟩

/-- Regression for the review's contradiction probe: neither choosing
completion=False/start=True nor applying the opaque guard as a function
is a well-typed operation. Eligibility cannot prove the guard for free. -/
theorem opaqueOrderRegression (u : Use) (_h : Assumption.same_rank_current_stream_order u)
    (_eligible : u.Admitted) : True := by
  fail_if_success
    have bad : Prop := Assumption.same_rank_current_stream_order u
      (fun _ : Nat => False) (fun _ : Nat => True)
  fail_if_success
    have bad : False := _h.2 0 trivial
  fail_if_success
    have bad : False := _h.2
  fail_if_success
    have free : Assumption.same_rank_current_stream_order u := ⟨_eligible, trivial⟩
  trivial

theorem noHandoffWithoutOrder (u : Use) (b : Bookkeeping) (plan : MarkerPlan)
    (missing : ¬ Assumption.same_rank_current_stream_order u) :
    ¬ SourceHandoff u b plan := fun h => missing h.requiresOrder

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

def hostUse (a b : Agent) (first second : String) (s : StreamId) (i : Nat)
    (wait : HostWait) : Use :=
  ⟨s, ⟨a, first, 0⟩, ⟨b, second, 0⟩, i, .hostConsumer wait⟩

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

/-- T08 uses the successful device-wide host synchronization at 515, not
the queued cross-stream wait at 424 or the return at 426. The recorded host
history must establish the actual submission, call, return and consumer. -/
def t08HostWait (r : Rank) (history : List HostOccurrence)
    (callAt returnAt consumerAt : Nat) : HostWait :=
  ⟨history, .device r, "T08:515", callAt, returnAt, consumerAt⟩

def t08ReduceToHostConsumer (r : Rank) (s : StreamId) (i : Nat)
    (history : List HostOccurrence) (callAt returnAt consumerAt : Nat) : Use :=
  hostUse (Agent.rank r) (Agent.rank r) "T08:422-423" "T08:519-522" s i
    (t08HostWait r history callAt returnAt consumerAt)

theorem t08ReduceToHostConsumer_checked (r : Rank) (s : StreamId) (i : Nat)
    (history : List HostOccurrence) (callAt returnAt consumerAt : Nat)
    (hr : s.rank = r)
    (coverage : (t08HostWait r history callAt returnAt consumerAt).Covers s
      ⟨.rank r, "T08:422-423", 0⟩ ⟨.rank r, "T08:519-522", 0⟩ i) :
    Checked (t08ReduceToHostConsumer r s i history callAt returnAt consumerAt) := by
  apply checked
  have distinct : ("T08:422-423", (0 : Nat)) ≠ ("T08:519-522", 0) := by decide
  exact ⟨hr.symm, hr.symm, distinct, coverage⟩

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

/-! Concrete host-history controls. The generalized use accepts either a
blocking device synchronization or a blocking synchronization of the actual
stream. The T08 row selects the former at its pinned site. -/

def t08Producer (r : Rank) : Action := ⟨.rank r, "T08:422-423", 0⟩
def t08Consumer (r : Rank) : Action := ⟨.rank r, "T08:519-522", 0⟩

def hostHistory (r : Rank) (s : StreamId) (target : HostSyncTarget)
    (site : String) (success : Bool) : List HostOccurrence :=
  [.submit s (t08Producer r), .syncCall target site, .syncReturn 1 success,
    .consumer (t08Consumer r)]

def genericHostUse (r : Rank) (s : StreamId) (w : HostWait) : Use :=
  hostUse (.rank r) (.rank r) "T08:422-423" "T08:519-522" s 0 w

theorem t08DeviceWaitPositive (r id : Nat) :
    Checked (t08ReduceToHostConsumer r (testStream r id) 0
      (hostHistory r (testStream r id) (.device r) "T08:515" true) 1 2 3) := by
  apply t08ReduceToHostConsumer_checked
  · rfl
  · simp [HostWait.Covers, HostSyncTarget.covers, t08HostWait, hostHistory,
      testStream, t08Producer, t08Consumer]

theorem actualStreamWaitPositive (r id : Nat) :
    Checked (genericHostUse r (testStream r id)
      ⟨hostHistory r (testStream r id) (.stream (testStream r id)) "sync" true,
        .stream (testStream r id), "sync", 1, 2, 3⟩) := by
  apply checked
  simp [genericHostUse, hostUse, Use.Admitted, HostWait.Covers, HostSyncTarget.covers,
    hostHistory, t08Producer, t08Consumer, testStream, Agent.rankOf]

/-- The original exploit cannot supply True in place of an identified
host history and covering host-synchronization witness. -/
theorem hostTrueNotCoverage (_r : Rank) : True := by
  fail_if_success
    have bad : Use := hostUse (.rank _r) (.rank _r) "A" "B" (testStream _r 0) 0 True
  fail_if_success
    have bad : Checked (t08ReduceToHostConsumer _r (testStream _r 0) 0 [] 1 2 3) :=
      t08ReduceToHostConsumer_checked _r (testStream _r 0) 0 [] 1 2 3 rfl trivial
  trivial

theorem hostReturnIsNotWait (r : Rank) :
    ¬ (t08ReduceToHostConsumer r (testStream r 0) 0
      [.submit (testStream r 0) (t08Producer r), .ordinaryReturn "T08:426",
        .syncReturn 1 true, .consumer (t08Consumer r)] 1 2 3).Admitted := by
  simp [t08ReduceToHostConsumer, t08HostWait, hostUse, Use.Admitted,
    HostWait.Covers]

theorem streamJoinIsNotHostWait (r : Rank) :
    ¬ (t08ReduceToHostConsumer r (testStream r 0) 0
      [.submit (testStream r 0) (t08Producer r),
        .streamJoin (testStream r 1) (testStream r 0) "T08:424",
        .syncReturn 1 true, .consumer (t08Consumer r)] 1 2 3).Admitted := by
  simp [t08ReduceToHostConsumer, t08HostWait, hostUse, Use.Admitted,
    HostWait.Covers]

theorem hostWrongPrefix (r : Rank) :
    ¬ (t08ReduceToHostConsumer r (testStream r 0) 2
      [.ordinaryReturn "earlier", .syncCall (.device r) "T08:515",
        .submit (testStream r 0) (t08Producer r), .syncReturn 1 true,
        .consumer (t08Consumer r)] 1 3 4).Admitted := by
  simp [t08ReduceToHostConsumer, t08HostWait, hostUse, Use.Admitted,
    HostWait.Covers]

theorem hostWrongStream (r : Rank) :
    ¬ (genericHostUse r (testStream r 0)
      ⟨hostHistory r (testStream r 0) (.stream (testStream r 1)) "sync" true,
        .stream (testStream r 1), "sync", 1, 2, 3⟩).Admitted := by
  simp [genericHostUse, hostUse, Use.Admitted, HostWait.Covers, HostSyncTarget.covers,
    testStream]

theorem hostWrongDevice (r : Rank) :
    ¬ (genericHostUse r (testStream r 0)
      ⟨hostHistory r (testStream r 0) (.device (r+1)) "sync" true,
        .device (r+1), "sync", 1, 2, 3⟩).Admitted := by
  simp [genericHostUse, hostUse, Use.Admitted, HostWait.Covers, HostSyncTarget.covers,
    testStream]

theorem hostFailedSync (r : Rank) :
    ¬ (t08ReduceToHostConsumer r (testStream r 0) 0
      (hostHistory r (testStream r 0) (.device r) "T08:515" false) 1 2 3).Admitted := by
  simp [t08ReduceToHostConsumer, t08HostWait, hostUse, Use.Admitted,
    HostWait.Covers, hostHistory]

theorem hostWrongReturn (r : Rank) :
    ¬ (t08ReduceToHostConsumer r (testStream r 0) 0
      [.submit (testStream r 0) (t08Producer r), .syncCall (.device r) "T08:515",
        .syncReturn 0 true, .consumer (t08Consumer r)] 1 2 3).Admitted := by
  simp [t08ReduceToHostConsumer, t08HostWait, hostUse, Use.Admitted,
    HostWait.Covers]

theorem hostReturnBeforeCall (r : Rank) :
    ¬ (t08ReduceToHostConsumer r (testStream r 0) 0
      [.submit (testStream r 0) (t08Producer r), .syncReturn 2 true,
        .syncCall (.device r) "T08:515", .consumer (t08Consumer r)] 2 1 3).Admitted := by
  simp [t08ReduceToHostConsumer, t08HostWait, hostUse, Use.Admitted,
    HostWait.Covers]

theorem hostWrongSite (r : Rank) :
    ¬ (t08ReduceToHostConsumer r (testStream r 0) 0
      (hostHistory r (testStream r 0) (.device r) "other-call" true) 1 2 3).Admitted := by
  simp [t08ReduceToHostConsumer, t08HostWait, hostUse, Use.Admitted,
    HostWait.Covers, hostHistory]

theorem hostConsumerBeforeReturn (r : Rank) :
    ¬ (t08ReduceToHostConsumer r (testStream r 0) 0
      [.submit (testStream r 0) (t08Producer r), .syncCall (.device r) "T08:515",
        .consumer (t08Consumer r), .syncReturn 1 true] 1 3 2).Admitted := by
  simp [t08ReduceToHostConsumer, t08HostWait, hostUse, Use.Admitted,
    HostWait.Covers]

theorem hostWrongSubmission (r : Rank) :
    ¬ (t08ReduceToHostConsumer r (testStream r 0) 0
      [.submit (testStream r 0) ⟨.rank r, "unrelated", 0⟩,
        .syncCall (.device r) "T08:515", .syncReturn 1 true,
        .consumer (t08Consumer r)] 1 2 3).Admitted := by
  simp [t08ReduceToHostConsumer, t08HostWait, hostUse, Use.Admitted,
    HostWait.Covers]

theorem hostWrongConsumer (r : Rank) :
    ¬ (t08ReduceToHostConsumer r (testStream r 0) 0
      [.submit (testStream r 0) (t08Producer r), .syncCall (.device r) "T08:515",
        .syncReturn 1 true, .consumer ⟨.rank r, "other-consumer", 0⟩] 1 2 3).Admitted := by
  simp [t08ReduceToHostConsumer, t08HostWait, hostUse, Use.Admitted,
    HostWait.Covers]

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

#axiomsClean countedLocalHandoff
#axiomsClean completionToStart
#axiomsClean checked
#axiomsClean sourceCompletion
#axiomsClean opaqueOrderRegression
#axiomsClean noHandoffWithoutOrder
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
#axiomsClean t08DeviceWaitPositive
#axiomsClean actualStreamWaitPositive
#axiomsClean hostTrueNotCoverage
#axiomsClean hostReturnIsNotWait
#axiomsClean streamJoinIsNotHostWait
#axiomsClean hostWrongPrefix
#axiomsClean hostWrongStream
#axiomsClean hostWrongDevice
#axiomsClean hostFailedSync
#axiomsClean hostWrongReturn
#axiomsClean hostReturnBeforeCall
#axiomsClean hostWrongSite
#axiomsClean hostConsumerBeforeReturn
#axiomsClean hostWrongSubmission
#axiomsClean hostWrongConsumer
#axiomsClean markersCannotCrossRanks
#axiomsClean aliasRejected
#axiomsClean duplicateParticipantRejected
#axiomsClean emptyRosterRejected
#axiomsClean foreignParticipantRejected
#axiomsClean foreignWordRejected
#axiomsClean twoLaneJoin_valid
#axiomsClean twoLaneJoin_count

end VeriTile.Tests.CurrentStreamOrder
