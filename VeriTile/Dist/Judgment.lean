/- S4.4. The judgment definitions moved from the signed staging modules under
unchanged names. `AgentProgram.NextLocal`, `CASGroup` and `SoundLaunch` lie
under the signed `step_comm` (#47). `ImplementsAll`, `Completes` and
`CanCompleteFromEveryPrefix` are signed (decision list bv, #50; recorded by
#1044). The restated source bridge and its definitions are signed (decision
list bw, #820; recorded by #1211). Clients and counterexamples are in
`tests/lean/dist/Judgment.lean` and `tests/lean/dist/JudgmentBridge.lean`. -/
import VeriTile.Dist.HB
import VeriTile.Triton.Concurrent.EventProgramIO

namespace VeriTile.Dist

/-- Signed (#47, via step_comm). Part 2. N6. The event, actor, payload and continuation are determined by the
segment's declared reads and its local state. Required of launch programs. -/
def AgentProgram.NextLocal {P : Type} (p : AgentProgram P) : Prop :=
  ∀ pc σ τ, DistState.AgreesOn ((p.segment pc).reads σ) σ τ →
    DistState.SameLocal (p.segment pc).agent σ τ → p.next pc σ = p.next pc τ

/-- The threads that still run, read off the cursors (decision list ce, A-b1): thread `t`
of CTA `c` runs while an agent containing it has a cursor, that is its rank, its CTA, a
group of its CTA, or the thread itself (`Agent.within`).

- A rank program can issue events as any CTA of its rank (`SoundLaunch.groups` asks only
  `x.actor.within a`), so it keeps every CTA of its rank running. Without this, a transfer
  that a running `.rank r` program issued as `.cta c` into `.shared c` would count as
  touching a dead space while `.cta c` itself has no cursor (regression:
  `tests/lean/dist/FaultPendingLifetime.lean`, `rankIssued`).
- A CTA or group agent keeps every thread id of the CTA running: the model does not record
  which thread ids a CTA or group program covers, or when one of them returns. So
  `.local c t` stays live after thread `t` has returned while its CTA (or one of its groups,
  or its rank) still runs. This over-approximates liveness: it misses some dead accesses
  and never reports a live space as dead.
- A thread agent keeps its own thread running, hence `.local c t` for itself and every
  CTA-lifetime space of `c`, but not the local memory of a sibling thread. -/
def Config.Running (s : Config P) (c : Cta) (t : Nat) : Prop :=
  ∃ a g, s.pc a ≠ none ∧ (Agent.thread c g t).within a

/-- An agent with a cursor only reaches live spaces: whatever an actor inside it may access
(`Accessible`) is live. So `step` needs no liveness premise for the accesses of a segment
or a group (#799); only the completion of a pending transfer can touch a dead space, and
that is a `PendingFault`. -/
theorem Config.live_of_accessible {s : Config P} {a x : Agent} {sp : Space}
    (running : s.pc a ≠ none) (inside : x.within a) (acc : Accessible x sp) : sp.live s.Running := by
  cases sp with
  | global => trivial
  | «local» c t =>
    cases x <;> simp only [Accessible] at acc
    obtain ⟨rfl, rfl⟩ := acc
    exact ⟨a, _, running, inside⟩
  | shared c | fragment c | barrier c | tmem c =>
    simp only [Accessible, Agent.within] at acc
    simp only [Space.live]
    cases a with
    | rank r => exact ⟨0, _, 0, running, by cases x <;> simp_all [Agent.within, Agent.cta?, Agent.rankOf]⟩
    | cta c' => exact ⟨0, _, 0, running, by cases x <;> simp_all [Agent.within, Agent.cta?]⟩
    | group c' g' => exact ⟨0, _, g', running, by cases x <;> simp_all [Agent.within, Agent.cta?]⟩
    | thread c' g' t' => exact ⟨t', _, g', running, by cases x <;> simp_all [Agent.within, Agent.cta?]⟩

/-- A pending transfer is faulty (decision lists cc and ce) when its completion

1. makes an access that its owner may not make (cc, `step.deliver`'s `access` premise);
2. touches a space that is no longer live (`Space.live s.Running`, ce A-b1), for instance
   the shared memory of a CTA that returned without `quiet`;
3. adds to a word that does not read as a natural number (ce B-b, the `counter` premise),
   as the same `add` issued by the agent is a `Fault`; it is checked while the transfer is
   pending, since the engine may try the delivery at any point;
4. signals a word inside its own destination (ce B-b, the `disjointSignal` premise), a
   static property of the transfer.

The other premises of `step.deliver` (`bound`, `ordered`, `free`) are not faults; see the
premise table in `documents/dist/DeliveryPremises.md`. -/
def PendingFault (l : Launch P) (s : Config P) (o : Outstanding) : Prop :=
  ¬ (Event.complete o.transfer).AccessibleBy l.symm o.owner ∨
  (∃ k p m, (k, p, m) ∈ (Event.complete o.transfer).accesses ∧ ¬ p.space.live s.Running) ∨
  (∃ b, o.transfer.completion = some b ∧ b.op = .add ∧ s.count? l.initialCount b.counter = none) ∨
  ∃ b p, o.transfer.completion = some b ∧ b.counter = .word p ∧ p ∈ o.transfer.dst

/-- A configuration is faulty in two ways.

1. An agent has a cursor but no step: a ready segment that cannot run, or a
   waiting group that is not a `BlockedGroup` of its own members.
2. A pending transfer is a `PendingFault`. The access case is decision list cc,
   option (b1), owner's decision of 2026-12-04: it is `step.deliver`'s `access`
   premise, so it covers every access of `Event.complete`: the destination, the
   source of an NBI put and the completion signal word. Initiation checks only
   `Event.accesses (.initiate t)`, which lists no destination and nothing at all
   for an NBI put. Without these cases an illegal transfer stays pending forever
   (no completion signal) or blocks its own delivery and ends in a silent
   deadlock, and is never a `Fault`, although the same access made directly by
   the agent is one. The liveness, counter and signal-word cases are decision
   list ce (owner's decision of 2026-12-05).
   Regressions: `tests/lean/dist/FaultPendingAccess.lean`,
   `tests/lean/dist/FaultPendingLifetime.lean`. -/
def Fault (l : Launch P) (s : Config P) : Prop :=
  (∃ a cursor, s.pc a = some cursor ∧ (¬ ∃ next, step l s (.agent a) next) ∧
    match cursor with
    | .ready _ => True
    | .waiting h t _ => ¬ ((∀ x ∈ h :: t, x.actor.within a) ∧ BlockedGroup l a s.toMachine (h :: t))) ∨
  ∃ o ∈ s.pending, PendingFault l s o

/-- `Completes` is existential (#236, condition 4): it provides a completing,
race-free schedule and does not exclude deadlock on other schedules. -/
def Completes (l : Launch P) (s : DistState) : Prop :=
  ∃ sched final, Run l (l.initial s) sched final ∧ Complete final ∧ ¬ DataRace l final.history

/-- Signed (decision list bv, #50; recorded by #1044). Each reachable finite
prefix admits a finite continuation to completion, including the empty prefix. -/
def CanCompleteFromEveryPrefix (l : Launch P) (s : DistState) : Prop :=
  ∀ sched f, Run l (l.initial s) sched f →
    ∃ rest g, Run l f rest g ∧ Complete g

/-- A multi-event group is exactly one CAS observation and write to the
same word by the same actor. Singleton emissions are ordinary source cuts. -/
def CASGroup (h : Emission) (tail : List Emission) : Prop :=
  tail = [] ∨ ∃ a p expected next scope readOrder writeOrder,
    h = ⟨a,.wait (.word p) .eq expected (.atomic scope readOrder),.noValue⟩ ∧
    tail = [⟨a,.bump ⟨.word p,.set,next,.atomic scope writeOrder⟩,.noValue⟩] ∧
    readOrder.releases = false ∧ writeOrder.acquires = false

/-- #818 B (user, 2026-12-01). The arrivals of `who` at counter `c` in a trace:
its writes of `c`, including the completions it owns. -/
def Trace.arrivals (tr : Trace) (who : Agent) (c : Counter) : Nat :=
  tr.countP fun x => decide (x.1 = who ∧ x.2.bump?.map Bump.counter = some c)

/-- #818 B (user, 2026-12-01: option B, rules R-a, R-b and R-c, and sub-choice 2).
M2's roster and phase discipline of every phase and rendezvous counter `c` in a
trace. Each write of `c` needs a roster `members` of `c`, without duplicates,
with initial count 0. R-a: the write is an `add 1` by a member, and a wait on a
rostered `c` is by a member. R-b: a member makes its arrival `k + 1` only after
it has passed its round-`k` wait. R-c: the wait after a member's `k`-th arrival
is `ge (k * members.length)`, with `k ≥ 1`. A wait on a counter without a roster
is unconstrained. Rostered waits can still deadlock as well: a barrier member that
returns before it arrives leaves the other members blocked at their wait. That is the
documented deadlock limitation (`Completes` does not exclude deadlock on other
schedules), not a `Fault`. -/
def RosterDiscipline (l : Launch P) (tr : Trace) : Prop :=
  ∀ pre x post, tr = pre ++ x :: post → ∀ c, c.IsBarrier →
    (∀ b, x.2.bump? = some b → b.counter = c →
      ∃ members m, l.roster c = some members ∧ members.Nodup ∧ l.initialCount c = 0 ∧
        x.1 ∈ members ∧ b = ⟨c, .add, 1, m⟩ ∧
        (Trace.arrivals pre x.1 c = 0 ∨
          ∃ m', (x.1, .wait c .ge (Trace.arrivals pre x.1 c * members.length) m') ∈ pre)) ∧
    ∀ cmp n m members, x.2 = .wait c cmp n m → l.roster c = some members →
      x.1 ∈ members ∧ cmp = .ge ∧ 0 < Trace.arrivals pre x.1 c ∧
        n = Trace.arrivals pre x.1 c * members.length

structure SoundLaunch (l : Launch P) : Prop where
  localNext : ∀ a, (l.program a).NextLocal
  footprints : ∀ a pc, ((l.program a).segment pc).FootprintSound
  pidLength : ∀ a c, (l.start a).isSome → a.cta? = some c → c.pid.length = l.gridRank c.rank
  groups : ∀ a pc s h t k, (l.program a).next pc s = .emitGroup h t k →
    CASGroup h t ∧ ∀ x ∈ h :: t, x.actor.within a
  /-- A source path can switch between a collective and a participant. It
  cannot manufacture program order between two different sibling lanes. -/
  nestedPath : ∀ s sched f, Run l (l.initial s) sched f →
    ∀ x ∈ f.history, ∀ y ∈ f.history, ∀ a, x.program? = some a → y.program? = some a →
      x.owner.within y.owner ∨ y.owner.within x.owner

  /-- One thread's explicit instructions belong to one source path. CTA
  collective instructions can still be shared by its participants. -/
  uniqueThreadPath : ∀ s sched f, Run l (l.initial s) sched f →
    ∀ x ∈ f.history, ∀ y ∈ f.history, ∀ c g t, x.owner = .thread c g t →
      y.owner = .thread c g t → ∀ a b, x.program? = some a → y.program? = some b → a = b
  /-- #818 B (user, 2026-12-01): M2's scheduler check of the roster and phase is
  an obligation of the launch, on every reachable trace. -/
  rosters : ∀ s sched f, Run l (l.initial s) sched f → RosterDiscipline l f.trace

def Safe (l : Launch P) (s : DistState) : Prop :=
  SoundLaunch l ∧ DRF l s ∧ ∀ sched final, Run l (l.initial s) sched final → ¬ Fault l final

/-- S4.4/#50. A race is a failure even if another schedule completes. Deadlock
alone leaves the universal postcondition vacuous; Completes is separate. -/
def ImplementsAll (l : Launch P) (s : DistState) (spec : Config P → Prop) : Prop :=
  Safe l s ∧ ∀ sched final, Run l (l.initial s) sched final → Complete final → spec final

/-! ## Pending transfers come from emitted initiations

Tools for the pending-transfer case of `Fault` (decision list cc). -/

/-- Some program of `l` emits, in some group, an initiation of `o`'s transfer by `o`'s owner. -/
def Launch.EmitsInitiation (l : Launch P) (o : Outstanding) : Prop :=
  ∃ a pc σ h t k, (l.program a).next pc σ = .emitGroup h t k ∧
    ∃ x ∈ h :: t, x.actor = o.owner ∧ x.event = .initiate o.transfer

private theorem FireGroup.pending_from {l : Launch P} {a : Agent} {m final : Machine} {xs vs}
    (g : FireGroup l a m xs final vs) :
    ∀ o ∈ final.pending, o ∈ m.pending ∨ ∃ x ∈ xs, x.actor = o.owner ∧ x.event = .initiate o.transfer := by
  induction g with
  | nil => exact fun o ho => .inl ho
  | cons _ _ _ fire _ ih =>
    intro o ho
    rcases ih o ho with h | ⟨y, hy, e⟩
    · cases fire with
      | initiate b t _ =>
        rcases List.mem_cons.mp h with rfl | h
        · exact .inr ⟨_, List.mem_cons_self .., rfl, rfl⟩
        · exact .inl h
      | _ => exact .inl h
    · exact .inr ⟨y, List.mem_cons_of_mem _ hy, e⟩

private def PendingInv (l : Launch P) (s : Config P) : Prop :=
  (∀ o ∈ s.pending, l.EmitsInitiation o) ∧
  ∀ a h t k, s.pc a = some (.waiting h t k) → ∃ pc σ, (l.program a).next pc σ = .emitGroup h t k

private theorem PendingInv.step {l : Launch P} {s u : Config P} {c} (i : PendingInv l s)
    (mv : step l s c u) : PendingInv l u := by
  cases mv with
  | @segment a pc seg mem atPC =>
    refine ⟨i.1, fun b h t k hp => ?_⟩
    by_cases hb : b = a
    · subst hb
      simp only [Function.update_self] at hp
      cases e : (l.program b).next pc s.mem <;> simp [e, Next.cursor] at hp
      obtain ⟨rfl, rfl, rfl⟩ := hp
      exact ⟨pc, s.mem, e⟩
    · simp only [Function.update_of_ne hb] at hp; exact i.2 b h t k hp
  | @fire a h t k final values atPC owned events =>
    refine ⟨fun o ho => ?_, fun b h' t' k' hp => ?_⟩
    · rcases events.pending_from o ho with h0 | ⟨x, hx, e⟩
      · exact i.1 o h0
      · obtain ⟨pc, σ, nx⟩ := i.2 a h t k atPC
        exact ⟨a, pc, σ, h, t, k, nx, x, hx, e⟩
    · by_cases hb : b = a
      · subst hb; simp at hp
      · simp only [Function.update_of_ne hb] at hp; exact i.2 b h' t' k' hp
  | @deliver pre post o b old outstanding =>
    refine ⟨fun o' ho' => i.1 o' ?_, i.2⟩
    rw [outstanding]; simp at ho' ⊢; tauto

/-- Every transfer pending on a reachable configuration was initiated, under its
owner, by an emission that some program of the launch issues. -/
theorem Run.pending_within {l : Launch P} {σ : DistState} {sched : Schedule} {f : Config P}
    (run : Run l (l.initial σ) sched f) : ∀ o ∈ f.pending, l.EmitsInitiation o := by
  have go : ∀ {s t : Config P} {cs}, Run l s cs t → PendingInv l s → PendingInv l t := by
    intro s t cs r
    induction r with
    | nil => exact id
    | cons first _ ih => exact fun inv => ih (inv.step first)
  exact (go run ⟨by simp [Launch.initial], fun a h t k hp => by
    cases e : l.start a <;> simp [Launch.initial, e] at hp⟩).1

/-- A static obligation that rules out the first sub-case of the pending-transfer case
of `Fault` (`PendingFault` case 1, an inaccessible completion), not the whole case: the
initiator of every emitted transfer may make every access of its completion. -/
def Launch.TransfersAccessible (l : Launch P) : Prop :=
  ∀ a pc σ h t k, (l.program a).next pc σ = .emitGroup h t k →
    ∀ x ∈ h :: t, ∀ tr, x.event = .initiate tr → (Event.complete tr).AccessibleBy l.symm x.actor

/-- Under `TransfersAccessible`, no reachable configuration has a pending transfer of
`PendingFault` case 1 (an inaccessible completion). Cases 2–4 of the pending-transfer case
of `Fault` can still be reached (`FaultPendingLifetime.lean`: `deadShared` for case 2,
`signalAdd` for case 3, `signalInDst` for case 4). -/
theorem Run.no_inaccessible_pending {l : Launch P} (ok : l.TransfersAccessible) {σ sched f}
    (run : Run l (l.initial σ) sched f) :
    ¬ ∃ o ∈ f.pending, ¬ (Event.complete o.transfer).AccessibleBy l.symm o.owner := by
  rintro ⟨o, ho, bad⟩
  apply bad
  obtain ⟨a, pc, τ, h, t, k, nx, x, hx, own, ev⟩ := run.pending_within o ho
  exact own ▸ ok a pc τ h t k nx x hx _ ev

/-- Adding cursors keeps every space live; so a configuration with fewer cursors
inherits the pending fault of one with more, other fields equal. -/
theorem PendingFault.of_more_cursors {l l' : Launch P} {s u : Config P} {o : Outstanding}
    (symm : l.symm = l'.symm) (init : l.initialCount = l'.initialCount)
    (mem : u.toMachine = s.toMachine) (more : ∀ a, s.pc a ≠ none → u.pc a ≠ none)
    (bad : PendingFault l u o) : PendingFault l' s o := by
  rcases bad with bad | ⟨k, p, m, hp, dead⟩ | ⟨b, hb, add, none_⟩ | signal
  · exact .inl (symm ▸ bad)
  · refine .inr (.inl ⟨k, p, m, hp, fun live => dead ?_⟩)
    have mono : ∀ c t, s.Running c t → u.Running c t :=
      fun c t ⟨a, g, h, w⟩ => ⟨a, g, more a h, w⟩
    cases hs : p.space <;> rw [hs] at live <;> simp only [Space.live] at live ⊢
    all_goals first | trivial | exact mono _ _ live | exact live.imp fun t => mono _ t
  · refine .inr (.inr (.inl ⟨b, hb, add, ?_⟩))
    rw [← init]; have := congrArg (fun m : Machine => m.count? l.initialCount b.counter) mem
    simp only at this; rw [← this]; exact none_
  · exact .inr (.inr (.inr signal))

/-- A launch that never emits an initiation has no pending transfer. -/
theorem Run.no_pending_of_noInitiate {l : Launch P}
    (noInit : ∀ a pc σ h t k, (l.program a).next pc σ = .emitGroup h t k →
      ∀ x ∈ h :: t, ∀ tr, x.event = .initiate tr → False) {σ sched f}
    (run : Run l (l.initial σ) sched f) : ∀ o ∈ f.pending, False := fun o ho => by
  obtain ⟨a, pc, τ, h, t, k, nx, x, hx, _, ev⟩ := run.pending_within o ho
  exact noInit a pc τ h t k nx x hx _ ev

/-! ## Delivery premises that fail forever

`documents/dist/DeliveryPremises.md` lists, for each premise of `step.deliver`, what
catches its failure. The lemmas below back the rows whose answer is
`CanCompleteFromEveryPrefix`: a bound transfer that can never be delivered keeps every
continuation from completing. -/

private theorem FireGroup.keeps {l : Launch P} {a : Agent} {m final : Machine} {xs vs}
    (g : FireGroup l a m xs final vs) :
    (∀ o ∈ m.pending, o ∈ final.pending) ∧ ∃ ext, final.history = m.history ++ ext := by
  induction g with
  | nil => exact ⟨fun _ h => h, [], by simp⟩
  | @cons _ x _ _ _ _ _ _ _ _ _ fire _ ih =>
    obtain ⟨keep, ext, he⟩ := ih
    refine ⟨fun o ho => keep o ?_, .issued a x :: ext, by rw [he]; simp⟩
    cases fire <;> simp [ho]

/-- One step keeps every pending transfer except the one it delivers, and only
appends to the history. A delivered transfer met every premise of `step.deliver`. -/
theorem step.keeps {l : Launch P} {s u : Config P} {c} (mv : step l s c u) :
    (∃ ext, u.history = s.history ++ ext) ∧ ∀ o ∈ s.pending, o ∈ u.pending ∨
      ∃ pre post b, s.pending = pre ++ o :: post ∧ o.transfer.completion = some b ∧
        (∀ prior ∈ pre ++ post, ¬ FencedBefore s.toMachine prior o) ∧
        ∀ k p m, (k,p,m) ∈ (Event.complete o.transfer).accesses →
          ∀ other ∈ pre ++ post, p ∉ other.transfer.dst := by
  cases mv with
  | segment => exact ⟨⟨_, rfl⟩, fun o ho => .inl ho⟩
  | fire _ _ events =>
    obtain ⟨keep, he⟩ := events.keeps
    exact ⟨he, fun o ho => .inl (keep o ho)⟩
  | @deliver pre post o' b old outstanding bound _ ordered _ _ free =>
    refine ⟨⟨_, rfl⟩, fun o ho => ?_⟩
    by_cases e : o = o'
    · subst e; exact .inr ⟨pre, post, b, outstanding, bound, ordered, free⟩
    · left; rw [outstanding] at ho; simp at ho ⊢; tauto

/-- Every continuation only appends to the history. -/
theorem Run.history_ext {l : Launch P} {s u : Config P} {cs} (r : Run l s cs u) :
    ∃ ext, u.history = s.history ++ ext := by
  induction r with
  | nil => exact ⟨[], by simp⟩
  | cons first _ ih =>
    obtain ⟨e1, h1⟩ := first.keeps.1
    obtain ⟨e2, h2⟩ := ih
    exact ⟨e1 ++ e2, by rw [h2, h1]; simp⟩

/-- An unbound transfer is never delivered (W5). -/
theorem Run.unbound_stays {l : Launch P} {s u : Config P} {cs} (r : Run l s cs u)
    {o : Outstanding} (ho : o ∈ s.pending) (unbound : o.transfer.completion = none) :
    o ∈ u.pending := by
  induction r with
  | nil => exact ho
  | cons first _ ih =>
    refine ih ?_
    rcases first.keeps.2 o ho with h | ⟨_, _, _, _, bound, _⟩
    · exact h
    · rw [unbound] at bound; cases bound

/-- A transfer whose completion accesses a cell in the destination of another pending
transfer stays pending as long as that other transfer does (`free`). -/
theorem step.free_blocked {l : Launch P} {s u : Config P} {c} (mv : step l s c u)
    {o w : Outstanding} (ho : o ∈ s.pending) (hw : w ∈ s.pending) (ne : w ≠ o)
    {k p m} (hp : (k,p,m) ∈ (Event.complete o.transfer).accesses) (hd : p ∈ w.transfer.dst) :
    o ∈ u.pending := by
  rcases mv.keeps.2 o ho with h | ⟨pre, post, _, e, _, _, free⟩
  · exact h
  · rw [e] at hw
    exact (free k p m hp w (by simp at hw ⊢; rcases hw with h | h | h <;> simp_all)) hd |>.elim

/-- `free` on an unbound transfer: a transfer whose completion accesses a cell in the
destination of a pending unbound transfer is never delivered. -/
theorem Run.free_blocked_by_unbound {l : Launch P} {s u : Config P} {cs} (r : Run l s cs u)
    {o w : Outstanding} (ho : o ∈ s.pending) (hw : w ∈ s.pending) (unbound : w.transfer.completion = none)
    {b} (bound : o.transfer.completion = some b)
    {k p m} (hp : (k,p,m) ∈ (Event.complete o.transfer).accesses) (hd : p ∈ w.transfer.dst) :
    o ∈ u.pending := by
  have ne : w ≠ o := fun e => by rw [e, bound] at unbound; cases unbound
  induction r with
  | nil => exact ho
  | cons first rest ih =>
    exact ih (first.free_blocked ho hw ne hp hd) (Run.unbound_stays (.cons first (.nil _)) hw unbound)

/-- Two transfers each of whose completion accesses a cell in the other's destination
block each other forever (`free`). -/
theorem Run.free_mutual {l : Launch P} {s u : Config P} {cs} (r : Run l s cs u)
    {o w : Outstanding} (ho : o ∈ s.pending) (hw : w ∈ s.pending) (ne : w ≠ o)
    {k p m} (hp : (k,p,m) ∈ (Event.complete o.transfer).accesses) (hd : p ∈ w.transfer.dst)
    {k' q m'} (hq : (k',q,m') ∈ (Event.complete w.transfer).accesses) (hd' : q ∈ o.transfer.dst) :
    o ∈ u.pending ∧ w ∈ u.pending := by
  induction r with
  | nil => exact ⟨ho, hw⟩
  | cons first rest ih =>
    exact ih (first.free_blocked ho hw ne hp hd) (first.free_blocked hw ho (Ne.symm ne) hq hd')

/-- `ordered` on an unbound earlier put: a transfer fenced after a pending unbound
blocking put is never delivered. -/
theorem Run.ordered_after_unbound {l : Launch P} {s u : Config P} {cs} (r : Run l s cs u)
    {o w : Outstanding} (ho : o ∈ s.pending) (hw : w ∈ s.pending) (unbound : w.transfer.completion = none)
    {b} (bound : o.transfer.completion = some b) (fenced : FencedBefore s.toMachine w o) :
    o ∈ u.pending := by
  have ne : w ≠ o := fun e => by rw [e, bound] at unbound; cases unbound
  induction r with
  | nil => exact ho
  | @cons s0 _ _ _ _ first rest ih =>
    refine ih ?_ (Run.unbound_stays (.cons first (.nil _)) hw unbound) ?_
    · rcases first.keeps.2 o ho with h | ⟨pre, post, _, e, _, ordered, _⟩
      · exact h
      · rw [e] at hw
        exact (ordered w (by simp at hw ⊢; rcases hw with h | h | h <;> simp_all) fenced).elim
    · obtain ⟨ext, he⟩ := first.keeps.1
      obtain ⟨n1, n2, ⟨caller, i, mode, c1, c2, lt1, lt2, at_⟩, dst⟩ := fenced
      have len : i < s0.history.length := by
        by_contra h; rw [List.getElem?_eq_none (by omega)] at at_; cases at_
      exact ⟨n1, n2, ⟨caller, i, mode, c1, c2, lt1, lt2, by
        rw [he, List.getElem?_append_left len]; exact at_⟩, dst⟩

/-- `CanCompleteFromEveryPrefix` excludes a reachable bound transfer that stays pending on
every continuation: a complete configuration has no bound pending transfer. -/
theorem CanCompleteFromEveryPrefix.not_stuck {l : Launch P} {σ} (live : CanCompleteFromEveryPrefix l σ)
    {sched f} (run : Run l (l.initial σ) sched f) {o : Outstanding} {b}
    (bound : o.transfer.completion = some b) (never : ∀ rest g, Run l f rest g → o ∈ g.pending) :
    False := by
  obtain ⟨rest, g, r, done⟩ := live sched f run
  have := done.2 o (never rest g r)
  rw [bound] at this; cases this

/-- `free` on an unbound transfer is caught by `CanCompleteFromEveryPrefix`. -/
theorem CanCompleteFromEveryPrefix.no_free_blocked_by_unbound {l : Launch P} {σ}
    (live : CanCompleteFromEveryPrefix l σ) {sched f} (run : Run l (l.initial σ) sched f)
    {o w : Outstanding} (ho : o ∈ f.pending) (hw : w ∈ f.pending) (unbound : w.transfer.completion = none)
    {b} (bound : o.transfer.completion = some b)
    {k p m} (hp : (k,p,m) ∈ (Event.complete o.transfer).accesses) (hd : p ∈ w.transfer.dst) : False :=
  live.not_stuck run bound fun _ _ r => r.free_blocked_by_unbound ho hw unbound bound hp hd

/-- Two bound transfers blocking each other through `free` are caught by `CanCompleteFromEveryPrefix`. -/
theorem CanCompleteFromEveryPrefix.no_free_mutual {l : Launch P} {σ}
    (live : CanCompleteFromEveryPrefix l σ) {sched f} (run : Run l (l.initial σ) sched f)
    {o w : Outstanding} (ho : o ∈ f.pending) (hw : w ∈ f.pending) (ne : w ≠ o)
    {b} (bound : o.transfer.completion = some b)
    {k p m} (hp : (k,p,m) ∈ (Event.complete o.transfer).accesses) (hd : p ∈ w.transfer.dst)
    {k' q m'} (hq : (k',q,m') ∈ (Event.complete w.transfer).accesses) (hd' : q ∈ o.transfer.dst) : False :=
  live.not_stuck run bound fun _ _ r => (r.free_mutual ho hw ne hp hd hq hd').1

/-- `ordered` on an unbound earlier put is caught by `CanCompleteFromEveryPrefix`. -/
theorem CanCompleteFromEveryPrefix.no_ordered_after_unbound {l : Launch P} {σ}
    (live : CanCompleteFromEveryPrefix l σ) {sched f} (run : Run l (l.initial σ) sched f)
    {o w : Outstanding} (ho : o ∈ f.pending) (hw : w ∈ f.pending) (unbound : w.transfer.completion = none)
    {b} (bound : o.transfer.completion = some b) (fenced : FencedBefore f.toMachine w o) : False :=
  live.not_stuck run bound fun _ _ r => r.ordered_after_unbound ho hw unbound bound fenced

#axiomsClean Config.live_of_accessible
#axiomsClean CanCompleteFromEveryPrefix.no_free_blocked_by_unbound
#axiomsClean CanCompleteFromEveryPrefix.no_free_mutual
#axiomsClean CanCompleteFromEveryPrefix.no_ordered_after_unbound

open VeriTile.Triton (MemCell)
open VeriTile.Triton.Concurrent (EventProgramIO Backend State Program TapeSafe)

/-- A mapped coordinate is decoded from one physical cell. An unmapped coordinate
retains its initial value, including arbitrary exterior memory. A failed typed
read cannot satisfy the observation. -/
abbrev CellObservation (V : Type) := Option (Addr × (MemCell → Option V))

def CellObservation.read (port : CellObservation V) (mem : DistState) (original : V) : Option V :=
  match port with
  | none => some original
  | some (p, decode) => decode (mem.cell p)

/-- The source layout maps immutable inputs, scalar memory and word memory.
Register files and returned CAS values belong to the upstream execution. -/
structure MemoryObservation (V : Type) where
  input : Nat → Int → CellObservation V := fun _ _ => none
  mem : Nat → Int → CellObservation V := fun _ _ => none
  words : Nat → Int → CellObservation (BitVec 32) := fun _ _ => none

/-- A physical state and the initial exterior determine the three observable memory
projections. `Program.Runs` accounts for the internal register and CAS return values. -/
def MemoryObservation.Observes (v : MemoryObservation V) (initial : State V)
    (s : DistState) (out : State V) : Prop :=
  (∀ i j, (v.input i j).read s (initial.input i j) = some (out.input i j)) ∧
  (∀ i j, (v.mem i j).read s (initial.mem i j) = some (out.mem i j)) ∧
  (∀ i j, (v.words i j).read s (initial.words i j) = some (out.words i j))

theorem MemoryObservation.unique {v : MemoryObservation V} {i a b : State V} {s : DistState}
    (ha : v.Observes i s a) (hb : v.Observes i s b) :
    a.input = b.input ∧ a.mem = b.mem ∧ a.words = b.words := by
  have eqv {α β γ : Type} {f g : α → β → γ} {read : α → β → Option γ}
      (h : ∀ i j, read i j = some (f i j)) (k : ∀ i j, read i j = some (g i j)) : f = g :=
    funext fun i => funext fun j => Option.some.inj ((h i j).symm.trans (k i j))
  exact ⟨eqv ha.1 hb.1, eqv ha.2.1 hb.2.1, eqv ha.2.2 hb.2.2⟩

/-- Fixed source decoding of individual occurrences. A failed decode rejects the
whole history. In particular the empty history always translates to the empty tape. -/
structure SourceObservation (S V : Type) where
  decode : S → Occurrence → Option (List VeriTile.Triton.Concurrent.Event)
  memory : S → MemoryObservation V

def SourceObservation.events (obs : SourceObservation S V) (source : S) (h : List Occurrence) :
    Option (List VeriTile.Triton.Concurrent.Event) := (h.mapM (obs.decode source)).map List.flatten

@[simp] theorem SourceObservation.events_nil (obs : SourceObservation S V) (source : S) :
    obs.events source [] = some [] := rfl

/-- Signed (decision list bw, #820; recorded by #1211). Input and output refer
to the same physical layout. The source simulation is needed only on a
completing run with no data race; the `Completes` witness supplies precisely
that run and its race-freedom evidence. -/
structure SourceRefinement {P : Type} (io : EventProgramIO S I O V) (backend : Backend V)
    (obs : SourceObservation S V) (initial : State V) (l : Launch P) (s : DistState) : Prop where
  input : (obs.memory io.source).Observes initial s initial
  completed : ∀ sched f, Run l (l.initial s) sched f → Complete f → ¬ DataRace l f.history →
    ∃ program tape final, io.decoded = some program ∧ obs.events io.source f.history = some tape ∧
      (obs.memory io.source).Observes initial f.mem final ∧ program.Runs backend initial tape final ∧
      ∀ bounds, io.InBounds bounds → TapeSafe bounds tape

/-- Signed (decision list bw, #820; recorded by #1211). A fixed history
translation and a fixed view of physical memory connect the same distributed
execution to `ImplementsOn`. -/
theorem implementsAll_completes_implementsOn
    {S I O V P : Type} (io : EventProgramIO S I O V) (backend : Backend V)
    (obs : SourceObservation S V) (domain : io.Inputs → Prop) (formula : io.Inputs → io.Outputs)
    (launch : io.Inputs → Launch P) (embed : State V → DistState)
    (implements : ∀ v, domain v → ∀ initial, io.InputBinding v initial →
      ImplementsAll (launch v) (embed initial) (fun f => ∀ out,
        (obs.memory io.source).Observes initial f.mem out → io.OutputBinding (formula v) out ∧ io.Frame initial out))
    (live : ∀ v, domain v → ∀ initial, io.InputBinding v initial → Completes (launch v) (embed initial))
    (refines : ∀ v, domain v → ∀ initial, io.InputBinding v initial →
      SourceRefinement io backend obs initial (launch v) (embed initial)) :
    io.ImplementsOn backend domain formula := by
  intro v hv initial binding
  obtain ⟨sched,f,run,done_,drf⟩ := live v hv initial binding
  obtain ⟨pg,tape,out,decoded,_translated,observed,simulation,safe⟩ :=
    (refines v hv initial binding).completed sched f run done_ drf
  exact ⟨pg,decoded,tape,out,simulation,safe,(implements v hv initial binding).2 sched f run done_ out observed⟩

#axiomsClean MemoryObservation.unique
#axiomsClean implementsAll_completes_implementsOn

end VeriTile.Dist
