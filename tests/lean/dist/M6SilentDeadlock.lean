import VeriTile.Dist.Judgment
import tests.lean.dist.M6Carryover
import tests.lean.dist.FetchAddObservation

/-! M6 (#1091) turns some `Fault`s into silent deadlocks (owner's decision of 2026-12-06,
item (a)). A deadlock is not a `Fault`; only `CanCompleteFromEveryPrefix` detects it.

A CTA `me` on rank 0 issues an unbound NBI put `t0` to `out` on rank 1 (W5: no
completion, so the engine never delivers it), then a bound NBI put `t1` from its own shared
memory to the same `out`, then calls `barrier_all_block`; `peer` on rank 1 only calls the
barrier. `t1` can never be delivered: its completion writes `out`, which lies in the
destination of the pending `t0` (`step.deliver`'s `free` premise).

- Before M6 (`M6Carryover.Old`) the barrier does not wait for `t1`: `me` arrives, passes
  the barrier and returns with `t1` pending, and `t1` reads `me`'s shared memory, which is
  then dead. That configuration is a `Fault` (`PendingFault` case 2): `old_fault`.
- After M6, `me`'s arrival is held back while `t1` is pending (`PendingArrival`), and `t1`
  stays pending on every continuation (`t1_stays`). So on every continuation `me`'s
  arrival cannot fire and is a `BlockedMember` (`arrival_held`). The configuration where
  `me` waits at its arrival and `peer` at its wait is not a `Fault` (`stuck_no_fault`):
  the program stops silently at the arrival.
- `CanCompleteFromEveryPrefix` fails (`not_live`): it is the judgment that catches this. -/

namespace VeriTile.Tests.M6SilentDeadlock
open VeriTile.Dist
open VeriTile.Tests.FetchAddObservation (emptySegment putCellWrites)
open VeriTile.Tests.M6Carryover (Old.Run Old.step Old.FireGroup Old.Fault Old.PendingFence)

def c0 : Cta := ⟨0, [0]⟩
def c1 : Cta := ⟨1, [0]⟩
def me : Agent := .cta c0
def peer : Agent := .cta c1
def buf : Addr := ⟨.shared c0, "buf", 0⟩
def w5 : Addr := ⟨.global 0, "w5", 0⟩
def out : Addr := ⟨.global 1, "out", 0⟩

/-- Unbound NBI put (W5). -/
def t0 : Transfer := ⟨[w5], [out], Bool.true, none⟩
/-- `putmem_nbi_block(out, buf, 1, 1)`: bound to `me`'s delivery count (M1). -/
def t1 : Transfer := ⟨[buf], [out], Bool.true, some ⟨.delivered me, .add, 1, .shmem .release⟩⟩
def B : Bump := ⟨.rendezvous 1, .add, 1, .shmem .release⟩
def R : Counter := .rendezvous 1
def acq : Mode := .shmem .acquire

def evs : Agent → List Event
  | .cta ⟨0, [0]⟩ => [.initiate t0, .initiate t1, .bump B, .wait R .ge 2 acq]
  | _ => [.bump B, .wait R .ge 2 acq]

def launch : Launch Nat where
  program a := ⟨fun _ => emptySegment a, fun pc _ => match (evs a)[pc]? with
    | some e => .emitGroup ⟨a, e, .noValue⟩ [] (fun _ => pc + 1)
    | none => .finish⟩
  start a := if a = me ∨ a = peer then some 0 else none
  symm _ := Bool.true
  reach := .global
  gridRank _ := 1
  abstractInitial _ := 0
  roster c := if c = .rendezvous 1 then some [me, peer] else none
  cells := putCellWrites

theorem evs_me : evs me = [.initiate t0, .initiate t1, .bump B, .wait R .ge 2 acq] := rfl
theorem evs_peer : evs peer = [.bump B, .wait R .ge 2 acq] := rfl
theorem me_ne_peer : me ≠ peer := by decide
theorem peer_ne_me : peer ≠ me := by decide

def o0 : Outstanding := ⟨me, t0, 1, none⟩
def o1 : Outstanding := ⟨me, t1, 3, none⟩

/-! ### After M6 -/

set_option maxHeartbeats 4000000 in
/-- `me` issues both puts. -/
theorem issued (σ : DistState) : ∃ f, Run launch (launch.initial σ)
    [.agent me, .agent me, .agent me, .agent me] f ∧ o0 ∈ f.pending ∧ o1 ∈ f.pending := by
  refine ⟨_, .cons (.segment (a := me) (pc := 0) ?_ rfl rfl ?_ rfl)
    (.cons (.fire (a := me) (h := ⟨me, .initiate t0, .noValue⟩) (t := []) (k := fun _ => 0 + 1) ?_ ?_
      (.cons ?_ ?_ ?_ (.initiate me t0 rfl) (.nil _)))
    (.cons (.segment (a := me) (pc := 0 + 1) ?_ rfl rfl ?_ rfl)
    (.cons (.fire (a := me) (h := ⟨me, .initiate t1, .noValue⟩) (t := []) (k := fun _ => 0 + 1 + 1) ?_ ?_
      (.cons ?_ ?_ ?_ (.initiate me t1 rfl) (.nil _))) (.nil _)))), ?_, ?_⟩
  all_goals
    simp [Launch.initial, launch, evs_me, emptySegment, Next.cursor, Function.update,
      Machine.trace, InFlight, Transfer.pending, PendingFence, Occurrence.event?, Event.accesses,
      Event.AccessibleBy, t0, t1, o0, o1]
  all_goals decide

/-- `t1` stays pending on every continuation: `t0` is never delivered and blocks `free`. -/
theorem t1_stays {s u : Config Nat} {cs} (r : Run launch s cs u) (h0 : o0 ∈ s.pending)
    (h1 : o1 ∈ s.pending) : o1 ∈ u.pending :=
  r.free_blocked_by_unbound h1 h0 rfl rfl (k := .store) (p := out) (m := .plain)
    (by simp [Event.accesses, o1, t1]) (by simp [o0, t0])

/-- Wherever `t1` is pending, `me`'s arrival cannot fire, and it is blocked, not a fault. -/
theorem arrival_blocked (s : Machine) (pend : o1 ∈ s.pending) :
    (¬ ∃ m vs, FireGroup launch me s [⟨me, .bump B, .noValue⟩] m vs) ∧
      BlockedMember launch s ⟨me, .bump B, .noValue⟩ := by
  have held : PendingFence s ⟨me, .bump B, .noValue⟩ :=
    .inr ⟨⟨1, .release, rfl⟩, _, pend, rfl, by simp [o1, t1]⟩
  refine ⟨?_, ?_, ?_, .inl held⟩
  · rintro ⟨m, vs, g⟩
    cases g with
    | cons _ _ ordered _ _ => exact ordered held
  · intro k p m h; simp [Event.accesses, Bump.accesses, B] at h
  · intro k p m h; simp [Event.accesses, Bump.accesses, B] at h

/-- After `me` issued both puts, on every continuation its barrier arrival is held back
and blocked: the program stops at the arrival, silently. -/
theorem arrival_held (σ : DistState) : ∃ f, Run launch (launch.initial σ)
    [.agent me, .agent me, .agent me, .agent me] f ∧ ∀ rest g, Run launch f rest g →
      (¬ ∃ m vs, FireGroup launch me g.toMachine [⟨me, .bump B, .noValue⟩] m vs) ∧
        BlockedMember launch g.toMachine ⟨me, .bump B, .noValue⟩ := by
  obtain ⟨f, r, h0, h1⟩ := issued σ
  exact ⟨f, r, fun _ g r' => arrival_blocked g.toMachine (t1_stays r' h0 h1)⟩

/-- `CanCompleteFromEveryPrefix` detects the deadlock. -/
theorem not_live (σ : DistState) : ¬ CanCompleteFromEveryPrefix launch σ := by
  intro live
  obtain ⟨f, r, h0, h1⟩ := issued σ
  exact live.no_free_blocked_by_unbound r h1 h0 rfl rfl (k := .store) (p := out) (m := .plain)
    (by simp [Event.accesses, o1, t1]) (by simp [o0, t0])

/-- `me` issues both puts and reaches its arrival; `peer` arrives and reaches its wait. -/
def stuckSchedule : Schedule :=
  [.agent me, .agent me, .agent me, .agent me, .agent me, .agent peer, .agent peer, .agent peer]

set_option maxHeartbeats 4000000 in
/-- After `stuckSchedule`, `me` waits at its arrival with both puts pending, `peer` waits for
the second arrival (the rendezvous count is 1), and no other agent has a cursor. -/
theorem stuckRun (σ : DistState) : ∃ f, Run launch (launch.initial σ) stuckSchedule f ∧
    (∃ k, f.pc me = some (.waiting ⟨me, .bump B, .noValue⟩ [] k)) ∧
    (∃ k, f.pc peer = some (.waiting ⟨peer, .wait R .ge 2 acq, .noValue⟩ [] k)) ∧
    (∀ a, a ≠ me → a ≠ peer → f.pc a = none) ∧ f.pending = [o1, o0] ∧
    f.toMachine.count? launch.initialCount R = some 1 := by
  refine ⟨_, .cons (.segment (a := me) (pc := 0) ?_ rfl rfl ?_ rfl)
    (.cons (.fire (a := me) (h := ⟨me, .initiate t0, .noValue⟩) (t := []) (k := fun _ => 0 + 1) ?_ ?_
      (.cons ?_ ?_ ?_ (.initiate me t0 rfl) (.nil _)))
    (.cons (.segment (a := me) (pc := 0 + 1) ?_ rfl rfl ?_ rfl)
    (.cons (.fire (a := me) (h := ⟨me, .initiate t1, .noValue⟩) (t := []) (k := fun _ => 0 + 1 + 1) ?_ ?_
      (.cons ?_ ?_ ?_ (.initiate me t1 rfl) (.nil _)))
    (.cons (.segment (a := me) (pc := 0 + 1 + 1) ?_ rfl rfl ?_ rfl)
    (.cons (.segment (a := peer) (pc := 0) ?_ rfl rfl ?_ rfl)
    (.cons (.fire (a := peer) (h := ⟨peer, .bump B, .noValue⟩) (t := []) (k := fun _ => 0 + 1) ?_ ?_
      (.cons ?_ ?_ ?_ (.bump peer B 0 ?_) (.nil _)))
    (.cons (.segment (a := peer) (pc := 0 + 1) ?_ rfl rfl ?_ rfl)
      (.nil _)))))))), ?_, ?_, ?_, ?_, ?_⟩
  all_goals
    simp [Launch.initial, launch, evs_me, evs_peer, emptySegment, Next.cursor, Function.update,
      me_ne_peer, peer_ne_me, Machine.trace, InFlight, Transfer.pending, PendingFence, Machine.count?,
      Counter.value, Occurrence.event?, Event.bump?, Launch.initialCount, B, R, acq, Event.accesses,
      Bump.accesses, Event.AccessibleBy, t0, t1, o0, o1, buf, out]
  all_goals first
    | decide
    | rfl
    | (intro a h1 h2; simp [h1, h2])


/-- The silent part: the configuration where the program stops is not a `Fault`. `me`'s
arrival is a `BlockedMember` (`arrival_blocked`), `peer`'s wait is unsatisfied, and neither
pending put is a `PendingFault` (`me` still runs, so `buf` is live). -/
theorem stuck_no_fault (σ : DistState) : ∃ f, Run launch (launch.initial σ) stuckSchedule f ∧
    ¬ Fault launch f := by
  obtain ⟨f, r, ⟨k, hme⟩, ⟨k', hpeer⟩, idle, pend, cnt⟩ := stuckRun σ
  refine ⟨f, r, ?_⟩
  have running : f.pc me ≠ none := by simp [hme]
  have liveBuf : buf.space.live f.Running := by
    show ∃ t, f.Running c0 t
    exact ⟨0, me, 0, running, by simp [Agent.within, me, Agent.cta?]⟩
  rintro (⟨a, cursor, hpc, -, blk⟩ | ⟨o, ho, pf⟩)
  · by_cases e1 : a = me
    · subst e1; rw [hme] at hpc; cases hpc
      exact blk ⟨by simp [Agent.within, me, Agent.cta?], [], _, [], _, [], rfl, .nil _,
        (arrival_blocked _ (by simp [pend])).2⟩
    · by_cases e2 : a = peer
      · subst e2; rw [hpeer] at hpc; cases hpc
        refine blk ⟨by simp [Agent.within, peer, Agent.cta?], [], _, [], _, [], rfl, .nil _, ?_, ?_,
          .inr ⟨R, .ge, 2, acq, 1, rfl, rfl, cnt, by simp [Cmp.holds]⟩⟩
        · intro k p m h; simp [Event.accesses, R] at h
        · intro k p m h; simp [Event.accesses, R] at h
      · rw [idle a e1 e2] at hpc; cases hpc
  · rw [pend] at ho
    simp only [List.mem_cons, List.not_mem_nil, or_false] at ho
    rcases ho with rfl | rfl <;>
      rcases pf with acc | ⟨k, p, m, mem, dead⟩ | ⟨b, hb, -, cnt'⟩ | ⟨b, p, hb, hc, -⟩
    all_goals first
      | (simp [o0, o1, t0, t1] at hb; subst hb; simp at hc)
      | (simp [o0, t0] at hb)
      | (simp [o1, t1] at hb; subst hb; simp [Machine.count?] at cnt')
      | (simp [Event.accesses, Bump.accesses, o0, o1, t0, t1] at mem
         rcases mem with ⟨-, hp, -⟩ | ⟨-, hp, -⟩ <;> subst hp <;>
           first | exact dead liveBuf | exact dead trivial)
      | (apply acc; intro kind p mode h
         simp [Event.accesses, Bump.accesses, o0, o1, t0, t1] at h
         rcases h with ⟨-, rfl, -⟩ | ⟨-, rfl, -⟩ <;> decide)

/-! ### Before M6 -/

/-- The schedule on which `me` returns with `t1` pending. Its sixth step fires `me`'s
arrival with `t1` pending, which `arrival_blocked` excludes after M6. -/
def oldSchedule : Schedule :=
  [.agent me, .agent me, .agent me, .agent me, .agent me, .agent me, .agent peer,
   .agent peer, .agent me, .agent me, .agent me]

set_option maxHeartbeats 4000000 in
/-- Before M6, `me` passes the barrier and returns with `t1` pending. -/
theorem oldRun (σ : DistState) : ∃ f, Old.Run launch (launch.initial σ) oldSchedule f ∧
    (∀ a, a ≠ peer → f.pc a = none) ∧ o1 ∈ f.pending := by
  have notFire : ∀ (s : Config Nat) (pc : Nat) a, s.pc a = some (.ready pc) →
      ∀ b, Choice.agent a = .agent b → ∀ h t k, s.pc b ≠ some (.waiting h t k) := by
    intro s pc a at_ b hb h t k hw
    cases hb; rw [at_] at hw; cases hw
  refine ⟨_, .cons (.other (.segment (a := me) (pc := 0) ?_ rfl rfl ?_ rfl) (notFire _ 0 me ?_))
    (.cons (.fire (a := me) (h := ⟨me, .initiate t0, .noValue⟩) (t := []) (k := fun _ => 0 + 1) ?_ ?_
      (.cons ?_ ?_ ?_ (.initiate me t0 rfl) (.nil _)))
    (.cons (.other (.segment (a := me) (pc := 0 + 1) ?_ rfl rfl ?_ rfl) (notFire _ (0 + 1) me ?_))
    (.cons (.fire (a := me) (h := ⟨me, .initiate t1, .noValue⟩) (t := []) (k := fun _ => 0 + 1 + 1) ?_ ?_
      (.cons ?_ ?_ ?_ (.initiate me t1 rfl) (.nil _)))
    (.cons (.other (.segment (a := me) (pc := 0 + 1 + 1) ?_ rfl rfl ?_ rfl) (notFire _ (0 + 1 + 1) me ?_))
    (.cons (.fire (a := me) (h := ⟨me, .bump B, .noValue⟩) (t := []) (k := fun _ => 0 + 1 + 1 + 1) ?_ ?_
      (.cons ?_ ?_ ?_ (.bump me B 0 ?_) (.nil _)))
    (.cons (.other (.segment (a := peer) (pc := 0) ?_ rfl rfl ?_ rfl) (notFire _ 0 peer ?_))
    (.cons (.fire (a := peer) (h := ⟨peer, .bump B, .noValue⟩) (t := []) (k := fun _ => 0 + 1) ?_ ?_
      (.cons ?_ ?_ ?_ (.bump peer B 1 ?_) (.nil _)))
    (.cons (.other (.segment (a := me) (pc := 0 + 1 + 1 + 1) ?_ rfl rfl ?_ rfl) (notFire _ (0 + 1 + 1 + 1) me ?_))
    (.cons (.fire (a := me) (h := ⟨me, .wait R .ge 2 acq, .noValue⟩) (t := []) (k := fun _ => 0 + 1 + 1 + 1 + 1) ?_ ?_
      (.cons ?_ ?_ ?_ (.wait me R .ge 2 acq 2 ?_ ?_) (.nil _)))
    (.cons (.other (.segment (a := me) (pc := 0 + 1 + 1 + 1 + 1) ?_ rfl rfl ?_ rfl) (notFire _ (0 + 1 + 1 + 1 + 1) me ?_))
      (.nil _))))))))))), ?_, ?_⟩
  all_goals
    simp [Launch.initial, launch, evs_me, evs_peer, emptySegment, Next.cursor, Function.update,
      me_ne_peer, peer_ne_me, Machine.trace, InFlight, Transfer.pending, Old.PendingFence, Machine.count?,
      Counter.value, Occurrence.event?, Event.bump?, Launch.initialCount, B, R, acq, Event.accesses,
      Bump.accesses, Event.AccessibleBy, Cmp.holds, t0, t1, o1, buf, out]
  all_goals first
    | decide
    | rfl
    | (intro a h1 h2; simp [h1, h2])

/-- Before M6 that configuration is a `Fault`: `t1` reads `me`'s shared memory, which is
dead once `me` has returned (`PendingFault` case 2). -/
theorem old_fault (σ : DistState) : ∃ f, Old.Run launch (launch.initial σ) oldSchedule f ∧
    Old.Fault launch f := by
  obtain ⟨f, r, idle, pend⟩ := oldRun σ
  refine ⟨f, r, .inr ⟨_, pend, .inr (.inl ⟨.load, buf, .plain, by simp [Event.accesses, o1, t1], ?_⟩)⟩⟩
  simp only [buf, Space.live]
  rintro ⟨t, a, g, ha, w⟩
  by_cases e : a = peer
  · subst e; simp [peer, c0, c1, Agent.within, Agent.cta?] at w
  · exact ha (idle a e)

#axiomsClean issued
#axiomsClean t1_stays
#axiomsClean arrival_held
#axiomsClean stuck_no_fault
#axiomsClean not_live
#axiomsClean old_fault

end VeriTile.Tests.M6SilentDeadlock
