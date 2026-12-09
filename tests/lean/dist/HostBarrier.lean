import VeriTile.Dist.HostBarrier
import VeriTile.Dist.HB
import VeriTile.Meta.StatementAudit
import tests.lean.dist.Tutorial06Put

/-! Rule (b′), supported by a documentation example (E-NV29) and the
implementation (decision of 2026-12-03, #721). The T06 positive instance hooks
in once #955 and #983 merge; until then the positive and negative runs use the
one-put K12 launch of `Tutorial06Put`. -/

namespace VeriTile.Tests.HostBarrier
open VeriTile.Dist
open VeriTile.Dist.CurrentStreamOrder (Action StreamId)
open VeriTile.Dist.StreamJoinOrder (HostStep)
open VeriTile.Dist.HostBarrier
open VeriTile.Dist.Frontend.TritonDist.Shmem (Barrier TeamRound)

/-! ## 1. Coverage over the T06 host history

The two-node, one-local-rank slice of `tests/lean/dist/StreamJoinOrder.lean`,
for rank `r`. K12 (T06:366) is the only covered action with a transfer: one
CTA (`num_p2p_sms = 1`) issues one unsignalled put. The second iteration's
T06:360 is the host-local copy. -/

private def stream (r : Rank) (id : Nat) : StreamId := ⟨r, id⟩
private def act (r : Rank) (site : String) (n : Nat := 0) : Action := ⟨.cta ⟨r, []⟩, site, n⟩
private def submit (r : Rank) (s : Nat) (a : Action) : HostStep := ⟨[(stream r s, a)], none⟩
private def join (r : Rank) (site : String) (s t : Nat) (n : Nat := 0) : HostStep :=
  ⟨[(stream r s, act r (site ++ "/record") n), (stream r t, act r (site ++ "/wait") n)],
    some ⟨r, stream r t, stream r s, site⟩⟩
private def trace (r : Rank) : List HostStep := [
  submit r 0 (act r "caller"), join r "T06:424" 0 1, submit r 0 (act r "T06:426"),
  join r "T06:390" 0 2, submit r 0 (act r "T06:294"), submit r 0 (act r "T06:344"),
  join r "T06:346" 0 1, submit r 1 (act r "T06:349"), submit r 1 (act r "T06:366"),
  submit r 0 (act r "T06:294" 1), submit r 0 (act r "T06:344" 1), join r "T06:346" 0 1 1,
  submit r 1 (act r "T06:349" 1), submit r 1 (act r "T06:360" 1),
  join r "T06:376" 1 0, submit r 0 (act r "T06:398"), submit r 0 (act r "T06:406")]

/-- The same history without the T06:376 join. -/
private def unjoined (r : Rank) : List HostStep := (trace r).eraseIdx 14

private def k12 (r : Rank) : Agent := .cta ⟨r, [0]⟩
private def issued : Issued := fun x =>
  if x.site = "T06:366" then [(k12 x.issuer.rankOf, 1)] else []

private def call (r : Rank) (h : List HostStep) (pos : Nat) : Call :=
  ⟨r, stream r 0, "T06:398", h, pos, .cta ⟨r, [1]⟩⟩
private def round : TeamRound := ⟨0, 1⟩
private def teamOf (joined : Bool) : List Call :=
  if joined then [call 0 (trace 0) 15, call 1 (trace 1) 15]
  else [call 0 (unjoined 0) 14, call 1 (unjoined 1) 14]

/-- With the join, K12 is in the prefix of 398 and PE 0 waits for both
K12 CTAs before the M2 rendezvous. -/
theorem joined_plan : act 0 "T06:366" ∈ (call 0 (trace 0) 15).covered ∧
    (call 0 (trace 0) 15).plan (teamOf Bool.true) issued round =
      [.wait (.delivered (k12 0)) .ge 1 (.shmem .acquire),
       .wait (.delivered (k12 1)) .ge 1 (.shmem .acquire),
       .bump ⟨.rendezvous 1, .add, 1, .shmem .release⟩,
       .wait (.rendezvous 1) .ge 2 (.shmem .acquire)] := by decide

/-- The joins the coverage draws on: 376 and, through the reduction stream,
424 and both 346 calls. -/
example : (call 0 (trace 0) 15).joins.map (fun u => (u.site, u.callAt)) =
    [("T06:376", 14), ("T06:424", 1), ("T06:346", 6), ("T06:346", 11)] := by decide

/-- Without the join, K12 is not covered and the plan is the bare rendezvous. -/
theorem unjoined_plan : act 0 "T06:366" ∉ (call 0 (unjoined 0) 14).covered ∧
    (call 0 (unjoined 0) 14).plan (teamOf Bool.false) issued round =
      [.bump ⟨.rendezvous 1, .add, 1, .shmem .release⟩,
       .wait (.rendezvous 1) .ge 2 (.shmem .acquire)] := by decide

/-- Admission holds given the B3(b) premise of each join used. -/
example (order : ∀ u ∈ (call 0 (trace 0) 15).joins, Assumption.same_rank_stream_join_order u) :
    (call 0 (trace 0) 15).Admitted issued :=
  ⟨rfl, ⟨[1], rfl⟩, ⟨act 0 "T06:398", by decide⟩, order, by decide, by decide⟩

#axiomsClean joined_plan
#axiomsClean unjoined_plan

/-! ## 2. Key disjointness -/

/-- The host key reuses M2's odd encoding; a key outside the device team keys
meets no device NVSHMEM barrier, grid or block rendezvous. -/
theorem host_key_disjoint (deviceKeys : List Nat) (key phase : Nat) (fresh : key ∉ deviceKeys) :
    (∀ b : Barrier, b.round.key ∈ deviceKeys → counter ⟨key, phase⟩ ≠ b.counter) ∧
      (∀ r k, counter ⟨key, phase⟩ ≠ .rendezvous (4 * Nat.pair r k)) ∧
      (∀ k, counter ⟨key, phase⟩ ≠ .rendezvous (4 * k + 2)) ∧
      ∀ k, counter ⟨key, phase⟩ ≠ .rendezvous (2 * k) := by
  obtain ⟨device, even⟩ := counter_disjoint (round := ⟨key, phase⟩) fresh
  exact ⟨device, fun r k => by rw [show 4 * Nat.pair r k = 2 * (2 * Nat.pair r k) by ring]; exact even _,
    fun k => by rw [show 4 * k + 2 = 2 * (2 * k + 1) by ring]; exact even _, even⟩

/-- A device barrier on the host key's own number would collide. -/
example : counter ⟨5, 1⟩ = (⟨.cta ⟨0, []⟩, ⟨5, 2⟩, 2⟩ : Barrier).counter := rfl

/-- Closed instance (#834): host key 5 is outside the device keys `[0, 2]`, so
its counter misses the device barrier on key 2 and the even rendezvous 6. -/
theorem host_key_five_disjoint :
    counter ⟨5, 1⟩ ≠ (⟨.cta ⟨0, []⟩, ⟨2, 1⟩, 2⟩ : Barrier).counter ∧
      counter ⟨5, 1⟩ ≠ .rendezvous (2 * 3) :=
  have h := counter_disjoint (deviceKeys := [0, 2]) (round := ⟨5, 1⟩) (by decide)
  ⟨h.1 _ (by decide), h.2 3⟩

#axiomsClean host_key_disjoint
#axiomsClean host_key_five_disjoint

/-! ## 3. A minimal launch: one unsignalled K12 put from PE 1 to PE 3

The put of `Tutorial06Put` (`num_p2p_sms = 1`, T06:211). Rank 1 submits K12
on its reduction stream and the barrier on its current stream, with or
without the 376 join between them; rank 3 submits only the barrier. Each
PE's proxy CTA `[1]` runs its lowered plan. Proxy 3 then reads the
destination: it stands in for K13 at T06:405, which the registered 398 → 405
order places after the barrier. -/

private def put : Transfer := T06Put.k12 1 4 2 0 1
private def writer : Agent := T06Put.actor
private def proxy (r : Rank) : Agent := .cta ⟨r, [1]⟩
private def k12Act : Action := act 1 "T06:366"
private def minIssued : Issued := fun x => if x = k12Act then [(writer, 1)] else []
private def host1 (joined : Bool) : List HostStep :=
  if joined then [submit 1 1 k12Act, join 1 "T06:376" 1 0, submit 1 0 (act 1 "T06:398")]
  else [submit 1 1 k12Act, submit 1 0 (act 1 "T06:398")]
private def host3 : List HostStep := [submit 3 0 (act 3 "T06:398")]
private def minTeam (joined : Bool) : List Call :=
  [call 1 (host1 joined) (if joined then 2 else 1), call 3 host3 0]

private def waitD : Event := .wait (.delivered writer) .ge 1 (.shmem .acquire)
private def bumpR : Event := .bump ⟨.rendezvous 1, .add, 1, .shmem .release⟩
private def waitR : Event := .wait (.rendezvous 1) .ge 2 (.shmem .acquire)

private def events (joined : Bool) (a : Agent) : List Event :=
  if a = writer then [.initiate put]
  else if a = proxy 1 then (call 1 (host1 joined) (if joined then 2 else 1)).plan (minTeam joined) minIssued round
  else if a = proxy 3 then (call 3 host3 0).plan (minTeam joined) minIssued round
  else []

private theorem events_writer (j : Bool) : events j writer = [.initiate put] := by
  cases j <;> decide
private theorem events_joined : events Bool.true (proxy 1) = [waitD, bumpR, waitR] ∧
    events Bool.true (proxy 3) = [waitD, bumpR, waitR] := by decide
private theorem events_unjoined : events Bool.false (proxy 1) = [bumpR, waitR] ∧
    events Bool.false (proxy 3) = [bumpR, waitR] := by decide

private def idle (a : Agent) : Segment := ⟨a, some, fun _ => ∅, fun _ => ∅⟩
private def readDst : Segment := ⟨proxy 3, some, fun _ => {T06Put.dst}, fun _ => ∅⟩

private def launch (joined : Bool) (w : CellWrites) : Launch Nat where
  program a := ⟨fun pc => if a = proxy 3 ∧ pc = (events joined a).length then readDst else idle a,
    fun pc _ => match (events joined a)[pc]? with
      | some e => .emitGroup ⟨a, e, .noValue⟩ [] (fun _ => pc + 1)
      | none => .finish⟩
  start a := if a = writer ∨ a = proxy 1 ∨ a = proxy 3 then some 0 else none
  symm := fun _ => Bool.true
  reach := .ownRank
  gridRank := fun _ => 1
  abstractInitial := fun _ => 0
  roster := fun c => if c = .rendezvous 1 then some [proxy 1, proxy 3] else none
  cells := w

private theorem p3w : proxy 3 ≠ writer := by decide
private theorem wp3 : writer ≠ proxy 3 := by decide
private theorem p1w : proxy 1 ≠ writer := by decide
private theorem wp1 : writer ≠ proxy 1 := by decide
private theorem p13 : proxy 1 ≠ proxy 3 := by decide
private theorem p31 : proxy 3 ≠ proxy 1 := by decide

-- One simp set serves every step obligation, so some arguments go unused per goal.
set_option linter.unusedSimpArgs false in
private theorem prefixRun (w : CellWrites) (σ : DistState) :
    ∃ mid, Run (launch Bool.true w) ((launch Bool.true w).initial σ)
        [.agent writer, .agent writer, .agent (proxy 3)] mid ∧ mid.history =
          [.segment writer ∅ ∅, .issued writer ⟨writer, .initiate put, .noValue⟩, .segment (proxy 3) ∅ ∅] ∧
        mid.pending = [⟨writer, put, 1, some [σ.cell T06Put.src]⟩] ∧
        mid.pc (proxy 3) = some (.waiting ⟨proxy 3, waitD, .noValue⟩ [] (fun _ => 0 + 1)) := by
  refine ⟨_, .cons (.segment (a := writer) (pc := 0) ?_ rfl rfl ?_ rfl)
    (.cons (.fire (a := writer) (k := fun _ => 0 + 1) ?_ ?_
      (.cons ?_ ?_ ?_ (.initiate writer put rfl) (.nil _)))
    (.cons (.segment (a := proxy 3) (pc := 0) ?_ rfl ?_ ?_ rfl) (.nil _))), ?_, ?_, ?_⟩
  all_goals
    simp [launch, Launch.initial, Function.update, events_writer,
      events_joined.1, events_joined.2, events_unjoined.1, events_unjoined.2, idle, readDst, Next.cursor,
      Machine.trace, p3w, wp3, p1w, wp1, p13, p31]
  · decide
  · intro kind p m h
    change (kind,p,m) ∈ [(.load,T06Put.src,.plain)] at h
    simp at h; obtain ⟨_,rfl,_⟩ := h; exact ⟨trivial,Or.inl rfl⟩
  · simp [Occurrence.event?, InFlight, Transfer.pending]
  · simp [PendingFence]
  · exact ⟨rfl, _, rfl, rfl⟩

private theorem putDst : put.dst = [T06Put.dst] := rfl

/-- Positive: while the unsignalled K12 put is pending, proxy 3's `.ge 1`
wait on the writer's delivery counter is not enabled; after the delivery it fires. -/
theorem pending_wait_blocked_then_fires (w : CellWrites) (σ : DistState) :
    ∃ mid, Run (launch Bool.true w) ((launch Bool.true w).initial σ)
        [.agent writer, .agent writer, .agent (proxy 3)] mid ∧
      InFlight mid.trace T06Put.dst ∧
      (¬ ∃ u, step (launch Bool.true w) mid (.agent (proxy 3)) u) ∧
      ∃ after, step (launch Bool.true w) mid (.delivery 1) after ∧
        ∃ u, step (launch Bool.true w) after (.agent (proxy 3)) u ∧
          u.history.getLast? = some (.issued (proxy 3) ⟨proxy 3, waitD, .noValue⟩) := by
  obtain ⟨mid, run, hist, pend, atPC⟩ := prefixRun w σ
  have count : mid.count? (launch Bool.true w).initialCount (.delivered writer) = some 0 := by
    simp [Machine.count?, Counter.value, Machine.trace, hist, Occurrence.event?, Event.bump?,
      Launch.initialCount, launch]
  have noAccess : waitD.accesses = [] := rfl
  refine ⟨mid, run, ⟨put, ?_, by simp [putDst]⟩, step_not_enabled_of_blocked atPC
    ⟨[], ⟨proxy 3, waitD, .noValue⟩, [], mid.toMachine, [], rfl, .nil _,
      fun _ _ _ h => by simp [noAccess] at h, fun _ _ _ h => by simp [noAccess] at h,
      Or.inr ⟨_, _, _, _, 0, rfl, rfl, count, by simp [Cmp.holds]⟩⟩, ?_⟩
  · change 0 < put.pending (mid.history.filterMap Occurrence.event?)
    rw [hist]; decide
  refine ⟨_, step.deliver (pre := []) (post := []) (o := ⟨writer, put, 1, some [σ.cell T06Put.src]⟩)
    (b := ⟨.delivered writer, .add, 1, .shmem .release⟩) (old := 0) (by simp [pend]) rfl
    (fun _ => count) (by simp) (fun _ h => by cases h) ?_ (by simp), ?_⟩
  · intro kind p m h
    change (kind,p,m) ∈ [(.store,T06Put.dst,.plain)] at h
    simp at h; obtain ⟨_,rfl,_⟩ := h; exact ⟨trivial,Or.inr rfl⟩
  refine ⟨_, .fire (a := proxy 3) atPC (fun x hx => by simp at hx; subst hx; decide)
    (.cons (fun _ _ _ h => by simp [noAccess] at h) (fun _ _ _ h => by simp [noAccess] at h)
      (by simp [PendingFence, waitD]) (.wait _ _ _ _ _ 1 ?_ (le_refl 1)) (.nil _)), by simp⟩
  simp [Machine.count?, Counter.value, Machine.trace, hist, Occurrence.event?, Event.bump?,
    Launch.initialCount, launch, put, T06Put.k12, writer, T06Put.actor, SignalOp.apply]

#axiomsClean pending_wait_blocked_then_fires

/-! ## 4. Negative: without the join the plan has no wait, and a race is reachable -/

/-- Every direct HB edge out of a delivery ends at an acquire of its
completion counter. With no such acquire in the history, the delivery is HB
before nothing, whatever rendezvous or stream events follow it. -/
private theorem no_hb_of_unobserved {P : Type} {l : Launch P} {h : History} {p : Addr} {i j : Nat}
    {a : Agent} {t : Transfer} {s : Nat} {b : Bump}
    (atI : h[i]? = some (.delivered a t s)) (bound : t.completion = some b)
    (unobserved : ∀ (k : Nat) (y : Occurrence), h[k]? = some y → ∀ e ∈ y.event?, ∀ m : Mode,
      e.2.acquireOf? ≠ some (b.counter, m))
    (no_arrival : ∀ (r : Nat) n o, (h[r]? >>= Occurrence.event?) ≠ some (a, .bump ⟨.rendezvous n, .add, 1, .shmem o⟩)) :
    ¬ HB l h p i j := by
  have direct : ∀ k, ¬ DirectHB l h p i k := by
    rintro k ⟨x, y, hx, hy, _, po | round | init | sync | count | m6 | quiet⟩
    all_goals rw [atI] at hx; cases hx
    · obtain ⟨_, bad, _⟩ := po
      simp [Occurrence.program?] at bad
    · obtain ⟨_, _, _, _, _, _, _, _, _, _, _, _, _, _, _, ev, _⟩ := round
      simp [atI, Occurrence.event?] at ev
    · obtain ⟨_, _, ev, _⟩ := init
      simp [Occurrence.event?] at ev
    · obtain ⟨e1, e2, _, _, ev1, ev2, _, _, c, m, m', rel, acq, _⟩ := sync
      simp [Occurrence.event?] at ev1
      subst ev1
      simp [Event.releaseOf?, bound] at rel
      exact unobserved k y hy e2 ev2 m' (by rw [acq, ← rel.1])
    · obtain ⟨_, event, _, c, _, _, _, n, m', _, ev1, bump, ev2, _⟩ := count
      simp [atI, Occurrence.event?] at ev1
      obtain ⟨_, rfl⟩ := ev1
      simp [Event.bump?, bound] at bump
      obtain ⟨y', hy', ev2'⟩ := Option.bind_eq_some_iff.mp ev2
      rw [hy] at hy'
      cases hy'
      exact unobserved k y hy _ ev2' m' (by simp [Event.acquireOf?, bump])
    · obtain ⟨_, _, _, r, n, o, del, -, arr, -⟩ := m6
      rw [atI] at del; cases del
      exact no_arrival r n o arr
    · obtain ⟨_, _, _, q, _, _, _, m, del, _, ⟨c, hc, hcount⟩, _, _, wait⟩ := quiet.counted
      rw [atI] at del; cases del
      obtain ⟨y', hy', ev⟩ := Option.bind_eq_some_iff.mp wait
      have hb : b.counter = .delivered a := by
        rw [bound] at hc; cases hc; exact hcount
      exact unobserved q y' hy' _ ev m (by simp [Event.acquireOf?, hb])
  intro hb
  obtain ⟨k, first, _⟩ := Relation.TransGen.head'_iff.mp hb
  exact direct k first

#axiomsClean no_hb_of_unobserved

/-- The uncovered run: K12 is issued and delivered, both proxies pass the
rendezvous, and proxy 3 then reads the destination. -/
private def raceHistory : History :=
  [.segment writer ∅ ∅, .issued writer ⟨writer, .initiate put, .noValue⟩, .delivered writer put 1,
   .segment (proxy 1) ∅ ∅, .issued (proxy 1) ⟨proxy 1, bumpR, .noValue⟩,
   .segment (proxy 3) ∅ ∅, .issued (proxy 3) ⟨proxy 3, bumpR, .noValue⟩,
   .segment (proxy 3) ∅ ∅, .issued (proxy 3) ⟨proxy 3, waitR, .noValue⟩,
   .segment (proxy 3) {T06Put.dst} ∅]

set_option linter.unusedSimpArgs false in
private theorem uncoveredRun (w : CellWrites) (σ : DistState) :
    ∃ final, Run (launch Bool.false w) ((launch Bool.false w).initial σ)
      [.agent writer, .agent writer, .delivery 1, .agent (proxy 1), .agent (proxy 1),
       .agent (proxy 3), .agent (proxy 3), .agent (proxy 3), .agent (proxy 3), .agent (proxy 3)] final ∧
      final.history = raceHistory := by
  refine ⟨_, .cons (.segment (a := writer) (pc := 0) ?_ rfl rfl ?_ rfl)
    (.cons (.fire (a := writer) (k := fun _ => 0 + 1) ?_ ?_
      (.cons ?_ ?_ ?_ (.initiate writer put rfl) (.nil _)))
    (.cons (.deliver (pre := []) (post := []) (o := ⟨writer, put, 1, some [σ.cell T06Put.src]⟩)
      (b := ⟨.delivered writer, .add, 1, .shmem .release⟩) (old := 0) ?_ rfl ?_ ?_ ?_ ?_ ?_)
    (.cons (.segment (a := proxy 1) (pc := 0) ?_ rfl rfl ?_ rfl)
    (.cons (.fire (a := proxy 1) (k := fun _ => 0 + 1) ?_ ?_
      (.cons ?_ ?_ ?_ (.bump (proxy 1) ⟨.rendezvous 1, .add, 1, .shmem .release⟩ 0 ?_) (.nil _)))
    (.cons (.segment (a := proxy 3) (pc := 0) ?_ rfl rfl ?_ rfl)
    (.cons (.fire (a := proxy 3) (k := fun _ => 0 + 1) ?_ ?_
      (.cons ?_ ?_ ?_ (.bump (proxy 3) ⟨.rendezvous 1, .add, 1, .shmem .release⟩ 1 ?_) (.nil _)))
    (.cons (.segment (a := proxy 3) (pc := 1) ?_ rfl rfl ?_ rfl)
    (.cons (.fire (a := proxy 3) (k := fun _ => 1 + 1) ?_ ?_
      (.cons ?_ ?_ ?_ (.wait (proxy 3) (.rendezvous 1) .ge 2 (.shmem .acquire) 2 ?_ ?_) (.nil _)))
    (.cons (.segment (a := proxy 3) (pc := 2) ?_ rfl rfl ?_ rfl) (.nil _)))))))))), ?_⟩
  all_goals (try
    simp [launch, Launch.initial, Function.update, events_writer,
      events_joined.1, events_joined.2, events_unjoined.1, events_unjoined.2, idle, readDst, Next.cursor,
      Machine.trace, p3w, wp3, p1w, wp1, p13, p31])
  all_goals (try
    simp [bumpR, waitR, waitD, Event.AccessibleBy, Event.accesses,
      Bump.accesses, PendingFence, Machine.count?, Counter.value, Machine.trace, Event.bump?,
      Occurrence.event?, Launch.initialCount, launch, SignalOp.apply, Cmp.holds, Agent.within, Agent.cta?,
      InFlight, Transfer.pending, put, T06Put.k12, writer, T06Put.actor, proxy])
  · rintro _ _ _ rfl rfl rfl; exact ⟨trivial, Or.inr rfl⟩
  · rfl
  · rintro _ _ _ rfl rfl rfl; exact ⟨trivial, Or.inr rfl⟩
  · refine ⟨⟨trivial, Or.inr rfl⟩, fun x lt => absurd lt ?_⟩
    simp only [List.countP_cons, List.countP_nil]
    by_cases hx : x = put <;> simp_all [put, T06Put.k12]
  · rfl

/-- Negative: without the 376 join K12 is outside the barrier's prefix, the
lowering emits no delivery wait, and a run reaches a data race between the
delivery to PE 3 and PE 3's read after the barrier. -/
theorem uncovered_race (w : CellWrites) (σ : DistState) :
    events Bool.false (proxy 3) = [bumpR, waitR] ∧
    ∃ sched final, Run (launch Bool.false w) ((launch Bool.false w).initial σ) sched final ∧
      DataRace (launch Bool.false w) final.history := by
  obtain ⟨final, run, hist⟩ := uncoveredRun w σ
  refine ⟨events_unjoined.2, _, final, run, ?_⟩
  rw [hist]
  have unordered : ¬ HB (launch Bool.false w) raceHistory T06Put.dst 2 9 := by
    refine no_hb_of_unobserved (a := writer) (t := put) (s := 1) rfl rfl ?_ ?_
    intro k y hy e he m
    have : k < 10 := (List.getElem?_eq_some_iff.mp hy).1
    interval_cases k <;> simp [raceHistory] at hy <;> subst hy <;>
      simp [Occurrence.event?] at he <;> subst he <;>
      simp [Event.acquireOf?, bumpR, waitR]
    intro r n o hr
    obtain ⟨y, hy, he⟩ := Option.bind_eq_some_iff.mp hr
    have : r < 10 := (List.getElem?_eq_some_iff.mp hy).1
    interval_cases r <;> simp [raceHistory] at hy <;> subst hy <;>
      simp [Occurrence.event?, bumpR, waitR] at he <;> simp_all [writer, proxy, T06Put.actor]
  refine ⟨2, 9, _, _, T06Put.dst, .store, .load, .plain, .plain, by decide, rfl, rfl, ?_, ?_,
    Or.inl rfl, by simp [Mode.AtomicFor], unordered⟩
  · simp [Occurrence.access, Event.accesses, putDst]
  · simp [Occurrence.access]

theorem uncovered_not_drf (w : CellWrites) (σ : DistState) : ¬ DRF (launch Bool.false w) σ := by
  obtain ⟨_, sched, final, run, race⟩ := uncovered_race w σ
  exact fun drf => drf sched final run race

#axiomsClean uncovered_race
#axiomsClean uncovered_not_drf

/-! ## 5. Admission of a call and of the team -/

/-- The fixture team is admitted, given the B3(b) premise of rank 1's 376 join. -/
theorem fixture_team_admitted
    (order : ∀ u ∈ (call 1 (host1 Bool.true) 2).joins, Assumption.same_rank_stream_join_order u) :
    (call 3 host3 0).TeamAdmitted (minTeam Bool.true) minIssued := by
  refine ⟨by simp [minTeam], by decide, ?_⟩
  intro k hk
  simp only [minTeam, List.mem_cons, List.not_mem_nil, or_false] at hk
  rcases hk with rfl | rfl
  · exact ⟨rfl, ⟨[1], rfl⟩, ⟨act 1 "T06:398", by decide⟩, order, by decide, by decide⟩
  · exact ⟨rfl, ⟨[1], rfl⟩, ⟨act 3 "T06:398", by decide⟩,
      (fun u hu => by rw [show (call 3 host3 0).joins = [] from rfl] at hu; cases hu), by decide,
      by decide⟩

/-- On the admitted fixture, no wait of any member names proxy 3. -/
example (order : ∀ u ∈ (call 1 (host1 Bool.true) 2).joins, Assumption.same_rank_stream_join_order u) :
    ∀ k ∈ minTeam Bool.true, ∀ a ∈ k.issuers minIssued, a ≠ proxy 3 :=
  (fixture_team_admitted order).proxy_not_awaited

/-- Precondition (c): an `.ownRank` edge into proxy 3 orders only PE 3's cells. -/
example (order : ∀ u ∈ (call 1 (host1 Bool.true) 2).joins, Assumption.same_rank_stream_join_order u)
    {p : Addr} {a : Agent} {m m' : MemOrder}
    (pairs : Mode.Pairs .ownRank p a (proxy 3) (.shmem m) (.shmem m')) : p.space = .global 3 :=
  ((fixture_team_admitted order).admitted (call 3 host3 0) (by simp [minTeam])).pairs_only_own_rank pairs

/-- A proxy that is a covered issuer is not admitted (`proxyFresh`). -/
example : ¬ ({ call 1 (host1 Bool.true) 2 with proxy := writer } : Call).Admitted minIssued :=
  fun h => h.proxyFresh k12Act (by decide) (writer, 1) (by decide) rfl

private def remoteIssued : Issued := fun x => if x = k12Act then [(.cta ⟨3, [0]⟩, 1)] else []

/-- A covered issuer on another rank is not admitted (`localIssuers`). -/
example : ¬ (call 1 (host1 Bool.true) 2).Admitted remoteIssued :=
  fun h => absurd (h.localIssuers k12Act (by decide) (.cta ⟨3, [0]⟩, 1) (by decide)) (by decide)

/-- A member whose prefix names PE 3's proxy as an issuer would make proxy 3
wait on its own delivery counter; such a team is not admitted. -/
private def proxyIssued : Issued := fun x => if x = k12Act then [(proxy 3, 1)] else []

example : .wait (.delivered (proxy 3)) .ge 1 (.shmem .acquire) ∈
      (call 3 host3 0).plan (minTeam Bool.true) proxyIssued round ∧
    ¬ (call 3 host3 0).TeamAdmitted (minTeam Bool.true) proxyIssued :=
  ⟨by decide, fun h => absurd ((h.admitted (call 1 (host1 Bool.true) 2) (by simp [minTeam])).localIssuers k12Act (by decide)
    (proxy 3, 1) (by decide)) (by decide)⟩

/-- An empty team would wait for no arrival, and a repeated member would double
the threshold; neither is admitted. -/
example : ¬ (call 3 host3 0).TeamAdmitted [] minIssued := fun h => by cases h.member
example : ¬ (call 3 host3 0).TeamAdmitted [call 3 host3 0, call 3 host3 0] minIssued :=
  fun h => absurd h.distinct (by decide)

#axiomsClean fixture_team_admitted
#axiomsClean VeriTile.Dist.HostBarrier.Call.Admitted.pairs_only_own_rank

end VeriTile.Tests.HostBarrier
