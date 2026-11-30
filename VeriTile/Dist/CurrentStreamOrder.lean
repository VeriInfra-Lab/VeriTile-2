import VeriTile.Dist.Event.Access

/-! B3(b), #729: local completion-to-start handoffs. The actual source stream
identity, submission order and host-wait coverage are caller obligations.
The representation below adds no primitive or synchronization rule. -/

namespace VeriTile.Dist.CurrentStreamOrder

/-- Identity within a source invocation, not the name of a stream accessor. -/
structure StreamId where
  rank : Rank
  id : Nat
  deriving DecidableEq

structure Action where
  issuer : Agent
  site : String
  occurrence : Nat
  deriving DecidableEq

/-- A host synchronization names an actual device (modeled by its issuing
rank), or one particular stream of a device. Neither an ordinary return nor
a queued device-to-device wait is a blocking host synchronization. -/
inductive HostSyncTarget where
  | device (rank : Rank)
  | stream (stream : StreamId)
  deriving DecidableEq

def HostSyncTarget.covers (target : HostSyncTarget) (s : StreamId) : Prop :=
  match target with
  | .device r => s.rank = r
  | .stream t => s = t

/-- Host occurrences from the selected source invocation. A synchronization
return refers to its actual host call position; an ordinary return or stream
join is deliberately a different constructor. -/
inductive HostOccurrence where
  | submit (stream : StreamId) (action : Action)
  | syncCall (target : HostSyncTarget) (site : String)
  | syncReturn (callAt : Nat) (success : Bool)
  | ordinaryReturn (site : String)
  | streamJoin (waiting source : StreamId) (site : String)
  | consumer (action : Action)
  deriving DecidableEq

/-- The source interpreter supplies the invocation's ordered host occurrences,
the actual synchronization target and its call, successful return and consumer
cuts. These are source facts, not an asserted completion of GPU work. -/
structure HostWait where
  history : List HostOccurrence
  target : HostSyncTarget
  site : String
  callAt : Nat
  returnAt : Nat
  consumerAt : Nat

/-- A successful blocking synchronization covers a submitted prefix only if
the identified submission preceded the call, the target contains its stream,
and the matching successful return preceded the actual local consumer.
All cuts refer to the same source history. Submissions during or after the
call are not credited to this synchronization. -/
def HostWait.Covers (w : HostWait) (s : StreamId) (first second : Action)
    (submission : Nat) : Prop :=
  w.target.covers s ∧ submission < w.callAt ∧ w.callAt < w.returnAt ∧
  w.returnAt < w.consumerAt ∧
  w.history[submission]? = some (.submit s first) ∧
  w.history[w.callAt]? = some (.syncCall w.target w.site) ∧
  w.history[w.returnAt]? = some (.syncReturn w.callAt true) ∧
  w.history[w.consumerAt]? = some (.consumer second)

inductive Later where
  | queued (stream : StreamId) (submission : Nat)
  | hostConsumer (wait : HostWait)

structure Use where
  stream : StreamId
  first : Action
  second : Action
  submission : Nat
  later : Later

/-- Both endpoints have the issuing rank; the dynamic source actions differ.
The host case requires independent evidence of successful synchronization. -/
def Use.Admitted (u : Use) : Prop :=
  u.first.issuer.rankOf = u.stream.rank ∧
  u.second.issuer.rankOf = u.stream.rank ∧
  (u.first.site, u.first.occurrence) ≠ (u.second.site, u.second.occurrence) ∧
  match u.later with
  | .queued s n => s = u.stream ∧ u.submission < n
  | .hostConsumer wait => wait.Covers u.stream u.first u.second u.submission

theorem Use.sameRank {u : Use} (h : u.Admitted) :
    u.first.issuer.rankOf = u.second.issuer.rankOf :=
  h.1.trans h.2.1.symm

/-- B3(b): the semantic-source interpretation of the particular pair of
actions in a use. As with A12, this is opaque and is used only as an
explicit guard on a source lowering, never as a theorem about arbitrary
completion or start predicates. Eligibility alone cannot establish it. -/
opaque ordered : Use → Prop

/-- The caller supplies the complete reserved footprint (source input, output,
payload, synchronization and other live private cells) and the actual roster of
required completion participants. A launch is not necessarily one participant. -/
structure Bookkeeping where
  word : Addr
  reserved : Set Addr
  participants : List Agent

def Bookkeeping.Valid (b : Bookkeeping) (u : Use) : Prop :=
  b.word.space = .global u.stream.rank ∧ b.word ∉ b.reserved ∧
  b.participants.Nodup ∧ b.participants ≠ [] ∧
  ∀ a ∈ b.participants, a.rankOf = u.stream.rank

def Bookkeeping.release (b : Bookkeeping) : Event :=
  .bump ⟨.word b.word, .add, 1, .atomic .gpu .release⟩

def Bookkeeping.acquire (b : Bookkeeping) : Event :=
  .wait (.word b.word) .ge b.participants.length (.atomic .gpu .acquire)

/-- Only the local scope pair is proved here. The signed counting rule additionally
requires the actual releases and successful wait in an add-only history. -/
theorem Bookkeeping.localPair (b : Bookkeeping) (u : Use) (hu : u.Admitted)
    (hb : b.Valid u) (ha : a ∈ b.participants) (reach : ShmemReach) (p : Addr) :
    SyncEdge reach p (a, b.release) (u.second.issuer, b.acquire) := by
  have same : a.rankOf = u.second.issuer.rankOf := (hb.2.2.2.2 a ha).trans hu.2.1.symm
  exact ⟨.word b.word, .atomic .gpu .release, .atomic .gpu .acquire, rfl, rfl,
    by simp [Mode.Pairs, Scope.covers, MemOrder.releases, MemOrder.acquires, same]⟩

/-- Even if two ranks somehow used the same word, these bookkeeping modes
cannot form a cross-rank synchronization edge. No source atomicity is implied. -/
theorem Bookkeeping.noRemotePair (b : Bookkeeping) (reach : ShmemReach) (p : Addr)
    (different : a.rankOf ≠ dst.rankOf) :
    ¬ SyncEdge reach p (a, b.release) (dst, b.acquire) :=
  not_syncEdge_of_acquire_gpu rfl different

end VeriTile.Dist.CurrentStreamOrder
