import VeriTile.Dist.Assumptions
import VeriTile.Dist.Exec
import VeriTile.Dist.Frontend.TritonDist.Shmem

/-! Lowering of rule (b′), `host_barrier_on_stream` (#721, T06:398),
`documents/dist/PrimitiveSources.md` §5.9. The rule is supported by a
documentation example (E-NV29) and the implementation (decision of 2026-12-03).
Approved by the user on 2026-12-07 (answers Q1–Q5) and signed on 2026-12-08
(§5.9 sign package; decision lists bh and cu) through the roots `Call.plan`,
`Call.RunAdmitted`, `counter_disjoint` and `Call.Admitted.pairs_only_own_rank`
in `FrozenStatements.tsv`.

The rule's preconditions and where they appear here:
(a) put and barrier on the same stream, put first: `Call.covered`, the barrier
    stream's earlier submissions, extended by B3(b) joins into that stream
    (that extension rests on `same_rank_stream_join_order`, #768, not on E-NV29);
(b) every PE of the team executes the barrier: `team` holds one call per team
    PE (`Call.TeamAdmitted` checks membership and distinct PEs; that every team
    PE is present is the caller's obligation);
(c) only the target PE sees the update: the waits run on `d`'s proxy, and
    under `.ownRank` they pair only at `d`'s cells
    (`Call.Admitted.pairs_only_own_rank`). No other PE gets a visibility claim.
    Under `.global` reach the rendezvous edge also orders a third PE's cells
    (`tests/lean/dist/HostBarrierPrefix.lean`), so `Call.RunAdmitted` requires
    the launch's `.ownRank` reach (#1181, owner decision of 2026-12-07);
(d) before its rendezvous arrive each barrier agent runs only its plan
    (`Call.RunsPlanFirst`, guard (B2), owner decision of 2026-12-06): the
    rendezvous edge orders every `HB` predecessor of the arrive, so no B3(b)
    mark, copy-engine write or plain store may precede the arrive on the agent.
    (d) is stated, not derived: no theorem here assumes it. A result that
    claims a happens-before order through a §5.9 plan must assume or prove
    `Call.RunAdmitted` on its launch; a result that only computes or runs the
    plan need not. It does not close the
    route through a `.delivered` wait: every `HB` predecessor of any write to
    a counted `.delivered a` is ordered (for example copy → B3(b) → put issue;
    `delivery_wait_orders_copy` in `tests/lean/dist/HostBarrierPrefix.lean`).
    The delivery wait orders only the counted transfers' payloads; other `HB`
    predecessors that reach the peer through it need a named assumption.

One dynamic call of `nvshmemx_barrier_on_stream(team, stream)` on PE `d` is
lowered over the existing host history `StreamJoinOrder.HostStep` to a proxy
CTA of rank `d` (as A12's copy-engine proxy) that emits, in order:

1. for each issuing agent `a` of each team PE `k`, with `c_a > 0` unsignalled
   transfers in `k`'s stream-ordered prefix, `.wait (.delivered a) .ge c_a (.shmem .acquire)`;
2. the M2 rendezvous `Shmem.Barrier.events`, on the odd `.rendezvous (2 * key + 1)`.

Only existing `.wait`/`.bump` events on existing counters are emitted. The
rule covers unsignalled transfers only: `.delivered a` counts no signalling put. -/

namespace VeriTile.Dist.HostBarrier
open CurrentStreamOrder (Action StreamId)
open StreamJoinOrder (HostStep Use submissions)
open Frontend.TritonDist.Shmem (Barrier TeamRound)

/-- Actions stream-ordered before host step `n` on `stream`: its earlier
submissions and, transitively, the prefix of each stream joined into it
before `n` (B3(b)). A join's own record and wait share the join's cut. -/
def coveredAt (history : List HostStep) : StreamId → Nat → List Action
  | _, 0 => []
  | stream, n + 1 => coveredAt history stream n ++
      match history[n]? with
      | none => []
      | some step => submissions stream [step] ++
          match step.join with
          | some j => if j.waiting = stream then coveredAt history j.source n else []
          | none => []

/-- The join uses that `coveredAt` draws on, at their own cuts. -/
def joinsAt (history : List HostStep) : StreamId → Nat → List Use
  | _, 0 => []
  | stream, n + 1 => joinsAt history stream n ++
      match history[n]?.bind (·.join) with
      | some j => if j.waiting = stream then
          ⟨j.issuer, j.source, j.waiting, j.site, history, n⟩ :: joinsAt history j.source n else []
      | none => []

/-- One PE's call of the barrier at host step `callAt` on `stream`. `proxy`
is the barrier agent: a CTA of `rank`, as A12. `Admitted` excludes only the
issuers of the covered prefix; that the proxy differs from every other agent of
the launch (for example K13's CTAs), as A12 fixes distinct PIDs, is the
caller's obligation. -/
structure Call where
  rank : Rank
  stream : StreamId
  site : String
  history : List HostStep
  callAt : Nat
  proxy : Agent

/-- Supplied by the kernel translation: the issuing agents of one dynamic
action and how many unsignalled transfers each issues in it. -/
abbrev Issued := Action → List (Agent × Nat)

def Call.covered (b : Call) : List Action := (coveredAt b.history b.stream b.callAt).dedup

def Call.joins (b : Call) : List Use := joinsAt b.history b.stream b.callAt

/-- `c_a`: the unsignalled transfers of `a` in the covered prefix. -/
def Call.count (b : Call) (issued : Issued) (a : Agent) : Nat :=
  ((b.covered.flatMap issued).filter (·.1 = a)).map (·.2) |>.sum

def Call.issuers (b : Call) (issued : Issued) : List Agent :=
  ((b.covered.flatMap issued).map (·.1)).dedup

/-- The wait for `c_a`, emitted only when `c_a > 0`. -/
def Call.waits (k : Call) (issued : Issued) : List Event :=
  (k.issuers issued).filterMap fun a =>
    if 0 < k.count issued a then some (.wait (.delivered a) .ge (k.count issued a) (.shmem .acquire))
    else none

/-- The events of PE `d`'s barrier agent. `team` holds the same dynamic
barrier's call on every team PE; each `c_a` comes from its issuer's own PE.
A result that claims a happens-before order through this plan must assume or
prove `RunAdmitted d team issued round l h` on its launch `l` and the run's
history `h`; no theorem in this module assumes it yet. -/
-- d waits on every team issuer: under `.ownRank` an acquire on k orders none of d's cells.
def Call.plan (d : Call) (team : List Call) (issued : Issued) (round : TeamRound) : List Event :=
  team.flatMap (·.waits issued) ++ (⟨d.proxy, round, team.length⟩ : Barrier).events

/-- The source facts and the B3(b) premise for each join the coverage uses.
Not claimed: that every unsignalled transfer of a counted agent lies either in
the covered prefix or after its PE's barrier (the caller's per-launch roster). -/
structure Call.Admitted (b : Call) (issued : Issued) : Prop where
  streamRank : b.stream.rank = b.rank
  proxyCta : ∃ pid, b.proxy = .cta ⟨b.rank, pid⟩
  submitted : ∃ a, (b.stream, a) ∈ ((b.history[b.callAt]?).map (·.submitted)).getD []
  joins : ∀ u ∈ b.joins, Assumption.same_rank_stream_join_order u
  localIssuers : ∀ x ∈ b.covered, ∀ e ∈ issued x, e.1.rankOf = b.rank
  proxyFresh : ∀ x ∈ b.covered, ∀ e ∈ issued x, e.1 ≠ b.proxy

/-- The team of one dynamic barrier, seen from PE `d`: `d` takes part, each PE
appears once, and every member is admitted. Precondition (b), that every PE of
the team executes the barrier, additionally needs `team` to contain a call for
each team PE; the caller supplies that list. -/
structure Call.TeamAdmitted (d : Call) (team : List Call) (issued : Issued) : Prop where
  member : d ∈ team
  distinct : (team.map (·.rank)).Nodup
  admitted : ∀ k ∈ team, k.Admitted issued

/-- The events that program agent `a` issues in `h`, in order. -/
def agentEvents (a : Agent) (h : List Occurrence) : List Event := h.filterMap fun
  | .issued b x => if b = a then some x.event else none
  | _ => none

/-- Precondition (d), guard (B2) (owner decision of 2026-12-06, #1181). Only
the agent's own program issues events as the agent. Until it has issued its
rendezvous arrive, `b`'s barrier agent issues only the events of `plan`, in
order and as their actor, and its segments access no cell. The plan ends with
the rendezvous wait, so its first `length - 1` events end with the arrive.
Occurrences after the arrive, such as a B3(b) release after the rendezvous
wait, are not restricted. Events are counted from the start of `h`, so (d)
constrains only the agent's first barrier call in `h`; `Call.RunAdmitted`
therefore admits one arrive per agent. -/
def Call.RunsPlanFirst (b : Call) (plan : List Event) (h : List Occurrence) : Prop :=
  (∀ (i : Nat) a (e : Emission), h[i]? = some (Occurrence.issued a e) → e.actor = b.proxy → a = b.proxy) ∧
  ∀ i x, h[i]? = some x → x.program? = some b.proxy →
    (agentEvents b.proxy (h.take i)).length + 1 < plan.length →
      match x with
      | .issued _ e => e.actor = b.proxy ∧ plan[(agentEvents b.proxy (h.take i)).length]? = some e.event
      | .segment _ r w => r = ∅ ∧ w = ∅
      | .delivered .. => True

/-- Precondition (d) for every member of the team, on the run's history `h`. -/
def Call.TeamRunsPlanFirst (team : List Call) (issued : Issued) (round : TeamRound)
    (h : List Occurrence) : Prop :=
  ∀ k ∈ team, k.RunsPlanFirst (k.plan team issued round) h

/-- The rendezvous waits for at least one arrival per phase. -/
theorem Call.TeamAdmitted.length_pos {d : Call} {team : List Call} {issued : Issued}
    (h : d.TeamAdmitted team issued) : 0 < team.length :=
  List.length_pos_of_mem h.member

/-- No wait of the plan is on `d`'s own proxy: a member on another PE has its
issuers on that PE, and `d`'s own prefix excludes the proxy. -/
theorem Call.TeamAdmitted.proxy_not_awaited {d : Call} {team : List Call} {issued : Issued}
    (h : d.TeamAdmitted team issued) : ∀ k ∈ team, ∀ a ∈ k.issuers issued, a ≠ d.proxy := by
  intro k hk a ha same
  obtain ⟨e, he, rfl⟩ := List.mem_map.mp (List.mem_dedup.mp ha)
  obtain ⟨x, hx, hex⟩ := List.mem_flatMap.mp he
  have adm := h.admitted k hk
  by_cases rank : k.rank = d.rank
  · cases List.inj_on_of_nodup_map h.distinct hk h.member rank
    exact adm.proxyFresh x hx e hex same
  · obtain ⟨pid, hp⟩ := (h.admitted d h.member).proxyCta
    have := adm.localIssuers x hx e hex
    rw [same, hp] at this
    exact rank this.symm

/-- Precondition (c): an edge into `d`'s barrier agent under `.ownRank` orders
only cells of `d`'s own rank, so no other PE gets a visibility claim. -/
theorem Call.Admitted.pairs_only_own_rank {d : Call} {issued : Issued} (h : d.Admitted issued)
    {p : Addr} {a : Agent} {m m' : MemOrder}
    (pairs : Mode.Pairs .ownRank p a d.proxy (.shmem m) (.shmem m')) : p.space = .global d.rank := by
  obtain ⟨pid, hp⟩ := h.proxyCta
  obtain ⟨_, _, reach | own⟩ := pairs
  · cases reach
  · rw [own, hp]; rfl

/-- The host barrier's rendezvous counter: M2's odd encoding of its key. -/
def counter (round : TeamRound) : Counter := .rendezvous (2 * round.key + 1)

theorem counter_eq (b : Barrier) : counter b.round = b.counter := rfl

/-- The barrier arrivals of agent `a` in `h`: its bumps, counted by actor as
`RoundEdge` counts them, on any phase or rendezvous counter. -/
def barrierArrivals (a : Agent) (h : List Occurrence) : Nat :=
  (h.filterMap Occurrence.event?).countP fun ae => ae.1 = a &&
    match ae.2.bump?.map (·.counter) with
    | some (Counter.phase ..) | some (Counter.rendezvous ..) => Bool.true
    | _ => Bool.false

/-- The admission that a result claiming a happens-before order through a §5.9
plan must assume or prove on its launch (#1181); the §5.9 sign package lists
each cited result. On launch `l` and the run's history `h`: the call
team is admitted; every member runs its plan first (d); the launch has
`.ownRank` reach, so an edge into a member pairs only at its own rank's cells
(precondition (c), `Call.Admitted.pairs_only_own_rank`; owner decision of
2026-12-07, #1181); the rendezvous roster of the host counter is exactly the
team's barrier agents; and each of them
arrives at most once in `h` on any barrier counter, the host counter or
another. Then the only `RoundEdge` that starts at a member is its plan's
arrive on the host counter, which (d) guards. -/
def Call.RunAdmitted {P : Type} (d : Call) (team : List Call) (issued : Issued) (round : TeamRound)
    (l : Launch P) (h : List Occurrence) : Prop :=
  d.TeamAdmitted team issued ∧ Call.TeamRunsPlanFirst team issued round h ∧
    l.reach = .ownRank ∧ l.roster (counter round) = some (team.map (·.proxy)) ∧
    ∀ k ∈ team, barrierArrivals k.proxy h ≤ 1

/-- Host-barrier keys are disjoint from every device-barrier key. A device
NVSHMEM barrier or sync of the invocation (`Shmem.Barrier`, also through
`Instances`) uses the odd encoding of a device team key; the grid (A9, W4)
and `barrier_blocks`/`sync_blocks` rendezvous are even. A host key chosen
outside the device team keys therefore meets none of them. -/
theorem counter_disjoint {deviceKeys : List Nat} {round : TeamRound}
    (fresh : round.key ∉ deviceKeys) :
    (∀ b : Barrier, b.round.key ∈ deviceKeys → counter round ≠ b.counter) ∧
      ∀ k, counter round ≠ .rendezvous (2 * k) := by
  constructor
  · intro b mem eq
    simp only [counter, Barrier.counter, Counter.rendezvous.injEq] at eq
    exact fresh (by rw [show round.key = b.round.key by omega]; exact mem)
  · intro k eq
    simp only [counter, Counter.rendezvous.injEq] at eq
    omega

end VeriTile.Dist.HostBarrier
