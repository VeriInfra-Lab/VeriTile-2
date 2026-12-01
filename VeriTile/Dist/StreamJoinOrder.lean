import VeriTile.Dist.CurrentStreamOrder
import VeriTile.Dist.State

/-! The incoming edge of a source stream join (#768). Positions and actual
stream identities refer to one invocation's host submission history. -/
namespace VeriTile.Dist.StreamJoinOrder
open CurrentStreamOrder (Action StreamId)

structure JoinCall where
  issuer : Rank
  waiting : StreamId
  source : StreamId
  site : String
  deriving DecidableEq

/-- All submissions belonging to the same host operation share one cut.
In particular a join's own event record and wait do not count as work
submitted before or after that very call. Earlier or later calls can see them. -/
structure HostStep where
  submitted : List (StreamId × Action)
  join : Option JoinCall := none

structure Use where
  rank : Rank
  source : StreamId
  waiting : StreamId
  site : String
  history : List HostStep
  callAt : Nat

/-- Enumerate the actual dynamic operations on this stream in host order. -/
def submissions (stream : StreamId) (history : List HostStep) : List Action :=
  history.flatMap fun step =>
    step.submitted.filterMap fun (s, a) => if stream = s then some a else none

def Use.covered (u : Use) : List Action :=
  submissions u.source (u.history.take u.callAt)

def Use.firstLater (u : Use) : Option Action :=
  (submissions u.waiting (u.history.drop (u.callAt + 1))).head?

structure Use.Admitted (u : Use) : Prop where
  sourceRank : u.source.rank = u.rank
  waitingRank : u.waiting.rank = u.rank
  distinct : u.source ≠ u.waiting
  call : u.history[u.callAt]?.bind (·.join) = some ⟨u.rank, u.waiting, u.source, u.site⟩
  unique : (u.covered ++ u.firstLater.toList).Nodup
  localPrefix : ∀ a ∈ u.covered, a.issuer.rankOf = u.rank
  localStart : ∀ a, u.firstLater = some a → a.issuer.rankOf = u.rank

/-- A recorded submission is attributed to its actual issuing rank. The
trace interpreter supplies this for the complete invocation, independently
of which stream or cut the join selects. -/
def WellIssued (history : List HostStep) : Prop :=
  ∀ step ∈ history, ∀ s a, (s, a) ∈ step.submitted → a.issuer.rankOf = s.rank

private theorem submissions_local {history : List HostStep} (good : WellIssued history)
    (ha : a ∈ submissions stream history) : a.issuer.rankOf = stream.rank := by
  obtain ⟨step, member, item⟩ := List.mem_flatMap.mp ha
  obtain ⟨⟨s, b⟩, submitted, hit⟩ := List.mem_filterMap.mp item
  by_cases eq : stream = s
  · subst s
    simp at hit
    subst b
    exact good step member stream a submitted
  · simp [eq] at hit

theorem Use.admit (u : Use) (source : u.source.rank = u.rank)
    (waiting : u.waiting.rank = u.rank) (distinct : u.source ≠ u.waiting)
    (call : u.history[u.callAt]?.bind (·.join) = some ⟨u.rank, u.waiting, u.source, u.site⟩)
    (unique : (u.covered ++ u.firstLater.toList).Nodup) (good : WellIssued u.history) : u.Admitted :=
  ⟨source, waiting, distinct, call, unique,
    fun _ ha => (submissions_local (fun step h => good step (List.mem_of_mem_take h)) ha).trans source,
    fun _ hd => (submissions_local (fun step h => good step (List.mem_of_mem_drop h))
      (List.mem_of_head? hd)).trans waiting⟩

theorem Use.sameRank {u : Use} (h : u.Admitted) (ha : a ∈ u.covered)
    (hd : u.firstLater = some d) : a.issuer.rankOf = d.issuer.rankOf :=
  (h.localPrefix a ha).trans (h.localStart d hd).symm

/-- Conditional interpretation of the identified call, not an assertion that
any covered action actually completes. -/
opaque ordered : Use → Prop

structure Bookkeeping where
  word : Addr
  reserved : Set Addr

/-- The caller identifies every live source/private cell, a fresh rank-local
word, and its machine-level initial value before the first increment. -/
def Bookkeeping.Valid (b : Bookkeeping) (u : Use) (initial : DistState) : Prop :=
  b.word.space = .global u.rank ∧ b.word ∉ b.reserved ∧ (initial.cell b.word).readAs .nat = some 0

def Bookkeeping.release (b : Bookkeeping) : Event :=
  .bump ⟨.word b.word, .add, 1, .atomic .gpu .release⟩

def Bookkeeping.acquire (b : Bookkeeping) (u : Use) : Event :=
  .wait (.word b.word) .ge u.covered.length (.atomic .gpu .acquire)

/-- Actions identify placement boundaries: releases follow completion and
the optional acquire precedes the earliest later submission's execution.
A join without a subsequent action has no start marker. -/
structure MarkerPlan where
  afterCompletion : List (Action × Event)
  beforeStart : Option (Action × Event)

def Bookkeeping.plan (b : Bookkeeping) (u : Use) : MarkerPlan :=
  ⟨u.covered.map (fun a => (a, b.release)), u.firstLater.map (fun d => (d, b.acquire u))⟩

theorem Bookkeeping.noRemote (b : Bookkeeping) (u : Use) (reach : ShmemReach) (p : Addr)
    (different : a.rankOf ≠ d.rankOf) :
    ¬ SyncEdge reach p (a, b.release) (d, b.acquire u) :=
  not_syncEdge_of_acquire_gpu rfl different

theorem Bookkeeping.localPair (b : Bookkeeping) {u : Use} (h : u.Admitted)
    (ha : a ∈ u.covered) (hd : u.firstLater = some d) (reach : ShmemReach) (p : Addr) :
    SyncEdge reach p (a.issuer, b.release) (d.issuer, b.acquire u) :=
  ⟨.word b.word, .atomic .gpu .release, .atomic .gpu .acquire, rfl, rfl,
    by simp [Mode.Pairs, Scope.covers, MemOrder.releases, MemOrder.acquires, Use.sameRank h ha hd]⟩

end VeriTile.Dist.StreamJoinOrder
