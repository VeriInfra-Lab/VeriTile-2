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

inductive Later where
  | queued (stream : StreamId) (submission : Nat)
  | hostConsumer (coveredStream : StreamId) (coveredThrough : Nat)
      (successfulWaitBeforeConsumer : Prop)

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
  | .hostConsumer s n waited => s = u.stream ∧ u.submission ≤ n ∧ waited

theorem Use.sameRank {u : Use} (h : u.Admitted) :
    u.first.issuer.rankOf = u.second.issuer.rankOf :=
  h.1.trans h.2.1.symm

/-- The source premise, not a theorem of GPU scopes: if the second action
starts, the first action's stream-ordered local work has completed. The
completion/start predicates describe boundaries of this particular invocation.
Ineligible actions cannot be supplied as an instance of the premise. -/
def Use.CompletedBeforeStart (u : Use) (completed started : Nat → Prop) : Prop :=
  u.Admitted ∧ ∀ j, started j → ∃ i < j, completed i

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
