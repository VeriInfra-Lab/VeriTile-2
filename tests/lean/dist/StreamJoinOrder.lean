import VeriTile.Dist.Meta.PrintTrustAssumptions
import VeriTile.Dist.StreamJoinOrder.Source
import bench.dist.tutorials.T06.StreamJoins
import VeriTile.Meta.StatementAudit

namespace VeriTile.Tests.StreamJoinOrder
open VeriTile.Dist
open VeriTile.Dist.CurrentStreamOrder (Action StreamId)
open VeriTile.Dist.StreamJoinOrder

/-- Actual stream tokens supplied for one invocation, not stream accessor names. -/
structure Streams where
  current : Nat
  reduction : Nat
  p2p : Nat
  /-- T08's `rs_stream`. -/
  rs : Nat

/-- T06 sites, and `t08Return`: T08:424 `current_stream.wait_stream(rs_stream)` (#1274). -/
inductive Site | scatter | returnFromLoop | p2p | entry | t08Return

def Site.use (site : Site) (r : Rank) (s : Streams) (history : List HostStep) (cut : Nat) : Use :=
  let (line, src, dst) := match site with
    | .scatter => ("T06:346", s.current, s.reduction)
    | .returnFromLoop => ("T06:376", s.reduction, s.current)
    | .p2p => ("T06:390", s.current, s.p2p)
    | .entry => ("T06:424", s.current, s.reduction)
    | .t08Return => ("T08:424", s.rs, s.current)
  ⟨r, ⟨r, src⟩, ⟨r, dst⟩, line, history, cut⟩

structure Checked (u : Use) : Prop where
  eligible : u.Admitted
  sameRank : ∀ a ∈ u.covered, ∀ d, u.firstLater = some d → a.issuer.rankOf = d.issuer.rankOf
  localPair : ∀ b : Bookkeeping, ∀ a ∈ u.covered, ∀ d, u.firstLater = some d → ∀ reach p,
    SyncEdge reach p (a.issuer, b.release) (d.issuer, b.acquire u)
  noRemote : ∀ b : Bookkeeping, ∀ a d : Agent, a.rankOf ≠ d.rankOf → ∀ reach p,
    ¬ SyncEdge reach p (a, b.release) (d, b.acquire u)
  markers : ∀ b initial, Assumption.same_rank_stream_join_order u → b.Valid u initial →
    SourceHandoff u b initial (b.plan u)

/-- A table row binds a direction and a source line. The host interpreter
supplies its real submissions and call position. It need not supply either
the rank equality of the two actions or a cross-rank exclusion theorem. -/
def RowChecks (site : Site) : Prop := ∀ r s hist pos, let u := site.use r s hist pos
  WellIssued hist → u.source ≠ u.waiting →
  hist[pos]?.bind (·.join) = some ⟨r, u.waiting, u.source, u.site⟩ → (u.covered ++ u.firstLater.toList).Nodup → Checked u

private theorem checkRow (site : Site) : RowChecks site := by
  intro r s hist pos u good distinct atCall unique
  have h := u.admit (by cases site <;> rfl) (by cases site <;> rfl) distinct atCall unique good
  exact ⟨h, fun _ ha _ hd => Use.sameRank h ha hd,
    fun b _ ha _ hd => b.localPair h ha hd, fun b _ _ diff reach p => b.noRemote u reach p diff,
    fun _ _ order valid => .pinned order valid⟩

theorem t06_346 : RowChecks .scatter := checkRow _
theorem t06_376 : RowChecks .returnFromLoop := checkRow _
theorem t06_390 : RowChecks .p2p := checkRow _
theorem t06_424 : RowChecks .entry := checkRow _
theorem t08_424 : RowChecks .t08Return := checkRow _

#axiomsClean t06_346
#axiomsClean t06_376
#axiomsClean t06_390
#axiomsClean t06_424
#axiomsClean t08_424

/-- The opaque guard cannot be instantiated with arbitrary endpoint
predicates; eligibility alone does not give the guard or authorize a plan. -/
example (u : Use) (_h : Assumption.same_rank_stream_join_order u) (_elig : u.Admitted) : True := by
  fail_if_success
    have bad : Prop := Assumption.same_rank_stream_join_order u
      (fun _ : Nat => False) (fun _ : Nat => True)
  fail_if_success
    have bad : False := _h.2
  fail_if_success
    have free : Assumption.same_rank_stream_join_order u := ⟨_elig, trivial⟩
  trivial

example (missing : ¬Assumption.same_rank_stream_join_order u) :
    ¬ SourceHandoff u b initial plan := fun h => missing h.requiresOrder

/--
info: Trust assumptions used by VeriTile.Dist.StreamJoinOrder.SourceHandoff.requiresOrder:
  same_rank_stream_join_order (semantic source)
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Dist.StreamJoinOrder.SourceHandoff.requiresOrder

-- #1301: the bare guard is reported under its owner, like `CurrentStreamOrder.ordered`.
theorem bareOrdered (u : Use) (h : StreamJoinOrder.ordered u) : StreamJoinOrder.ordered u := h

/--
info: Trust assumptions used by VeriTile.Tests.StreamJoinOrder.bareOrdered:
  same_rank_stream_join_order (semantic source)
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Tests.StreamJoinOrder.bareOrdered

/- A host-submission slice of a two-node invocation with one local rank,
overlap disabled. The context is supplied, as required by #721. The slice
contains a caller prefix and both ring iterations. The CUDA record/wait
submissions of each join share a host cut with their own call. -/
private def streams : Streams := ⟨0, 1, 2, 3⟩
private def stream (id : Nat) : StreamId := ⟨0, id⟩
private def act (site : String) (n : Nat := 0) (r : Rank := 0) : Action :=
  ⟨.cta ⟨r, []⟩, site, n⟩
private def submit (s : Nat) (a : Action) : HostStep := ⟨[(stream s, a)], none⟩
private def join (site : String) (s t : Nat) (n : Nat := 0) : HostStep :=
  ⟨[(stream s, act (site ++ "/record") n), (stream t, act (site ++ "/wait") n)],
    some ⟨0, stream t, stream s, site⟩⟩
private def trace : List HostStep := [
  submit 0 (act "caller"), join "T06:424" 0 1, submit 0 (act "T06:426"),
  join "T06:390" 0 2, submit 0 (act "T06:294"), submit 0 (act "T06:344"),
  join "T06:346" 0 1, submit 1 (act "T06:349"), submit 1 (act "T06:366"),
  submit 0 (act "T06:294" 1), submit 0 (act "T06:344" 1), join "T06:346" 0 1 1,
  submit 1 (act "T06:349" 1), submit 1 (act "T06:360" 1),
  join "T06:376" 1 0, submit 0 (act "T06:398"), submit 0 (act "T06:406")]
private def useAt (site : Site) (pos : Nat) := site.use 0 streams trace pos

example : (useAt .entry 1).covered = [act "caller"] ∧
    (useAt .entry 1).firstLater = some (act "T06:346/wait") := by decide
example : (useAt .p2p 3).covered = [act "caller", act "T06:424/record", act "T06:426"] ∧
    (useAt .p2p 3).firstLater = none := by decide
example : (useAt .scatter 6).covered =
    [act "caller", act "T06:424/record", act "T06:426", act "T06:390/record",
     act "T06:294", act "T06:344"] ∧ (useAt .scatter 6).firstLater = some (act "T06:349") := by decide
example : (useAt .returnFromLoop 14).covered =
    [act "T06:424/wait", act "T06:346/wait", act "T06:349", act "T06:366",
     act "T06:346/wait" 1, act "T06:349" 1, act "T06:360" 1] ∧
    (useAt .returnFromLoop 14).firstLater = some (act "T06:398") := by decide

private theorem traceIssued : WellIssued trace := by
  simp [WellIssued, trace, submit, join, act, stream, Agent.rankOf]
  repeat' apply And.intro
  all_goals rintro s a (⟨rfl, rfl⟩ | ⟨rfl, rfl⟩) <;> rfl


example : Checked (useAt .entry 1) := t06_424 0 streams trace 1 traceIssued (by decide) rfl (by decide)
example : Checked (useAt .p2p 3) := t06_390 0 streams trace 3 traceIssued (by decide) rfl (by decide)
example : Checked (useAt .scatter 6) := t06_346 0 streams trace 6 traceIssued (by decide) rfl (by decide)
example : Checked (useAt .returnFromLoop 14) :=
  t06_376 0 streams trace 14 traceIssued (by decide) rfl (by decide)

/- T08 (#1274): call i's reset on `rs_stream` (3), the T08:424 join into the
current stream (0), then call i+1's T08:391 record, the first later
current-stream submission. -/
private def t08Trace : List HostStep := [
  submit 3 (act "RS:828"), submit 3 (act "RS:830"), join "T08:424" 3 0,
  submit 0 (act "T08:391/record" 1), submit 0 (act "T08:403-415" 1)]

example : (Site.t08Return.use 0 streams t08Trace 2).covered = [act "RS:828", act "RS:830"] ∧
    (Site.t08Return.use 0 streams t08Trace 2).firstLater = some (act "T08:391/record" 1) := by
  decide

private theorem t08TraceIssued : WellIssued t08Trace := by
  simp [WellIssued, t08Trace, submit, join, act, stream, Agent.rankOf]
  all_goals rintro s a (⟨rfl, rfl⟩ | ⟨rfl, rfl⟩) <;> rfl

example : Checked (Site.t08Return.use 0 streams t08Trace 2) :=
  t08_424 0 streams t08Trace 2 t08TraceIssued (by decide) rfl (by decide)

private def book : Bookkeeping :=
  ⟨⟨.global 0, "T06.join", 6⟩, {⟨.global 0, "payload", 0⟩}⟩

example (initial : DistState) : book.Valid (useAt .scatter 6)
    (initial.putCell book.word (.of .nat 0)) := by
  refine ⟨rfl, ?_, ?_⟩
  · change (⟨.global 0, "T06.join", 6⟩ : Addr) ≠ ⟨.global 0, "payload", 0⟩
    decide
  · rw [DistState.cell_putCell]; rfl

example : (book.plan (useAt .scatter 6)).afterCompletion.length = 6 ∧
    (book.plan (useAt .scatter 6)).beforeStart =
      some (act "T06:349", .wait (.word book.word) .ge 6 (.atomic .gpu .acquire)) := by
  constructor <;> rfl

example : (book.plan (useAt .p2p 3)).beforeStart = none := rfl

example (initial : DistState) :
    ¬ ({book with reserved := {book.word}} : Bookkeeping).Valid (useAt .scatter 6) initial :=
  fun h => h.2.1 rfl

example (initial : DistState) :
    ¬ book.Valid (useAt .scatter 6) (initial.putCell book.word (.of .nat 1)) := by
  intro valid
  have zero := valid.2.2
  rw [DistState.cell_putCell] at zero
  contradiction

/-- A dynamic action identity cannot be both a completed operation and the
newly starting operation on the distinct stream. -/
private def reused : Use :=
  Site.entry.use 0 streams [submit 0 (act "same"), join "T06:424" 0 1,
    submit 1 (act "same")] 1
example : ¬ reused.Admitted := fun h =>
  (by decide : ¬(reused.covered ++ reused.firstLater.toList).Nodup) h.unique

private def foreign : Use :=
  Site.entry.use 0 streams [submit 0 (act "caller" 0 1), join "T06:424" 0 1,
    submit 1 (act "after")] 1
example : ¬ foreign.Admitted := by
  intro h
  have eq := Use.sameRank h (a := act "caller" 0 1) (d := act "after") (by decide) rfl
  contradiction

/-- The two T06:346 calls in the pinned two-node trace have distinct words.
The return join issues a start marker and the empty T06:390 successor issues none. -/
example :
    let mark := fun (site : Site) (cut : Nat) =>
      VeriTile.Bench.T06.StreamJoins.book ∅
        (VeriTile.Bench.T06.StreamJoins.key 0 (useAt site cut))
    (mark .scatter 6).word ≠ (mark .scatter 11).word ∧
    ((mark .p2p 3).plan (useAt .p2p 3)).beforeStart = none ∧
    (((mark .returnFromLoop 14).plan (useAt .returnFromLoop 14)).beforeStart.map Prod.fst =
      some (act "T06:398")) := by decide

#print axioms VeriTile.Bench.T06.StreamJoins.sourceHandoff
#print_trust_assumptions VeriTile.Bench.T06.StreamJoins.sourceHandoff

end VeriTile.Tests.StreamJoinOrder
