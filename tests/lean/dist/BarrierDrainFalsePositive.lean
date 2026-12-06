import VeriTile.Dist.Judgment
import VeriTile.Dist.Frontend.TritonDist.Shmem
import tests.lean.dist.FetchAddObservation

/-! The false positive of decision cp, option (a′), is removed by M6 (#1091, design
prototype). The file keeps its name for the gate's module list; it no longer proves the
false positive.

A CTA issues `putmem_nbi_block` from its own shared memory, calls `barrier_all_block` and
returns. NVSHMEM documents that the barrier completes the put (E-NV13, M6 in
`documents/dist/TritonDistSubset.md`). Before M6 the model's barrier did not wait for the
put: the 9-step schedule `oldSchedule` reached a configuration where the CTA had returned
with the put pending, a `Fault` through `PendingFault` case 2 (`fault_after_return`).

With M6, `PendingArrival` holds the CTA's barrier arrival back while its bound put is
pending:
- `arrival_blocked`: on every machine where the put is pending, the arrival cannot fire,
  and it is a `BlockedMember` (blocked, not a fault);
- `oldSchedule_not_run`: the schedule of `fault_after_return` is no longer a run, so that
  theorem fails;
- `drained`: the schedule that delivers the put first completes with nothing pending, so
  no `PendingFault`, and its history has the M6 edge from the delivery to the other
  member's return (`edge_to_peer_return`). -/

namespace VeriTile.Tests.BarrierDrainFalsePositive
open VeriTile.Dist
open VeriTile.Dist.Frontend.TritonDist
open VeriTile.Tests.FetchAddObservation (emptySegment putCellWrites)

def c0 : Cta := ⟨0, [0]⟩
def me : Agent := .cta c0
def buf : Addr := ⟨.shared c0, "buf", 0⟩
def outLocal : Addr := ⟨.global 0, "out", 0⟩
def out : Addr := ⟨.global 1, "out", 0⟩

/-! ### Frontend reachability: the TritonDist lowering produces exactly these events. -/

def ctx : Shmem.Context where
  issuer := me
  peCount := 2
  symmetric _ := Bool.true
  evalNat _ := some 1
  evalByteRange stx _ := match stx with
    | .atom _ "dst" => some [outLocal]
    | .atom _ "src" => some [buf]
    | _ => none
  evalSignalWord _ := none
  collectiveReady _ := Bool.true
  teamRound := some ⟨0, 1⟩

def putT : Transfer := ⟨[buf], [out], Bool.true, some ⟨.delivered me, .add, 1, .shmem .release⟩⟩
def bar : Shmem.Barrier := ⟨me, ⟨0, 1⟩, 2⟩

theorem lower_put :
    Shmem.Call.lower ctx (.copy (.put Bool.true) (.atom .none "dst") (.atom .none "src") .missing .missing) =
      some (.transfer ⟨me, putT, Bool.false⟩) := by
  rfl

theorem lower_barrier : Shmem.Call.lower ctx .barrier = some (.barrier bar) := by
  rfl

/-! ### The launch: rank 0 and rank 1 each run one CTA; rank 0's CTA puts from its
shared memory and both call `barrier_all_block`. -/

def c1 : Cta := ⟨1, [0]⟩
def peer : Agent := .cta c1
def bar1 : Shmem.Barrier := ⟨peer, ⟨0, 1⟩, 2⟩

def evs : Agent → List Event
  | .cta ⟨0, [0]⟩ => .initiate putT :: bar.events
  | _ => bar1.events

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

theorem evs_me : evs me = [.initiate putT, .bump ⟨.rendezvous 1, .add, 1, .shmem .release⟩,
    .wait (.rendezvous 1) .ge 2 (.shmem .acquire)] := rfl
theorem evs_peer : evs peer = [.bump ⟨.rendezvous 1, .add, 1, .shmem .release⟩,
    .wait (.rendezvous 1) .ge 2 (.shmem .acquire)] := rfl

def B : Bump := ⟨.rendezvous 1, .add, 1, .shmem .release⟩
def R : Counter := .rendezvous 1
def acq : Mode := .shmem .acquire

theorem me_ne_peer : me ≠ peer := by decide
theorem peer_ne_me : peer ≠ me := by decide

/-! ### M6 holds the arrival back. -/

/-- While the put is pending, `me`'s arrival cannot fire, and it is blocked, not a fault. -/
theorem arrival_blocked (s : Machine) (start : Nat) (vals : Option (List VeriTile.Triton.MemCell))
    (pend : (⟨me, putT, start, vals⟩ : Outstanding) ∈ s.pending) :
    (¬ ∃ m vs, FireGroup launch me s [⟨me, .bump B, .noValue⟩] m vs) ∧
      BlockedMember launch s ⟨me, .bump B, .noValue⟩ := by
  have held : PendingFence s ⟨me, .bump B, .noValue⟩ :=
    .inr ⟨⟨1, .release, rfl⟩, _, pend, rfl, by simp [putT]⟩
  refine ⟨?_, ?_, ?_, .inl held⟩
  · rintro ⟨m, vs, g⟩
    cases g with
    | cons _ _ ordered _ _ => exact ordered held
  · intro k p m h; simp [Event.accesses, Bump.accesses, B] at h
  · intro k p m h; simp [Event.accesses, Bump.accesses, B] at h

/-- The schedule of the former `fault_after_return`. -/
def oldSchedule : Schedule :=
  [.agent me, .agent me, .agent me, .agent me, .agent peer, .agent peer,
   .agent me, .agent me, .agent me]

set_option maxHeartbeats 1000000 in
/-- The former `fault_after_return` fails: its schedule is no longer a run, since its
fourth step fires `me`'s arrival while the put is pending. -/
theorem oldSchedule_not_run (σ : DistState) (f : Config Nat) :
    ¬ Run launch (launch.initial σ) oldSchedule f := by
  intro run
  simp only [oldSchedule] at run
  rcases run with _ | ⟨s1, _ | ⟨s2, _ | ⟨s3, _ | ⟨s4, -⟩⟩⟩⟩
  cases s1 with
  | fire atPC => simp [Launch.initial, launch] at atPC
  | segment atPC code _ _ _ =>
  simp [Launch.initial, launch] at atPC
  subst atPC code
  cases s2 with
  | segment atPC => simp [Launch.initial, launch, evs_me, Next.cursor, Function.update] at atPC
  | fire atPC _ g2 =>
  simp [Launch.initial, launch, evs_me, Next.cursor, Function.update] at atPC
  obtain ⟨rfl, rfl, rfl⟩ := atPC
  rcases g2 with _ | ⟨_, _, _, fire2, rest2⟩
  cases rest2
  cases fire2
  cases s3 with
  | fire atPC => simp [Function.update] at atPC
  | segment atPC code _ _ _ =>
  simp [Function.update] at atPC
  subst atPC code
  cases s4 with
  | segment atPC => simp [launch, evs_me, Next.cursor, Function.update] at atPC
  | fire atPC _ g4 =>
  simp [launch, evs_me, Next.cursor, Function.update] at atPC
  obtain ⟨rfl, rfl, rfl⟩ := atPC
  refine (arrival_blocked _ 1 none ?_).1 ⟨_, _, g4⟩
  first | exact List.mem_cons_self | simp [Launch.initial, putT]

/-- The run that delivers the put before `me` arrives. -/
def drainedSchedule : Schedule :=
  [.agent me, .agent me, .delivery 1, .agent me, .agent me, .agent peer, .agent peer,
   .agent me, .agent me, .agent me, .agent peer, .agent peer, .agent peer]

/-- The history of the drained run. -/
def H : History :=
  [.segment me ∅ ∅, .issued me ⟨me, .initiate putT, .noValue⟩, .delivered me putT 1,
   .segment me ∅ ∅, .issued me ⟨me, .bump B, .noValue⟩, .segment peer ∅ ∅,
   .issued peer ⟨peer, .bump B, .noValue⟩, .segment me ∅ ∅, .issued me ⟨me, .wait R .ge 2 acq, .noValue⟩,
   .segment me ∅ ∅, .segment peer ∅ ∅, .issued peer ⟨peer, .wait R .ge 2 acq, .noValue⟩,
   .segment peer ∅ ∅]

set_option maxHeartbeats 4000000 in
theorem drained (σ : DistState) : ∃ f, Run launch (launch.initial σ) drainedSchedule f ∧
    Complete f ∧ f.pending = [] ∧ f.history = H := by
  refine ⟨_, .cons (.segment (a := me) (pc := 0) ?_ rfl rfl ?_ rfl)
    (.cons (.fire (a := me) (h := ⟨me, .initiate putT, .noValue⟩) (t := []) (k := fun _ => 0 + 1) ?_ ?_
      (.cons ?_ ?_ ?_ (.initiate me putT rfl) (.nil _)))
    (.cons (.deliver (pre := []) (post := []) (o := ⟨me, putT, 1, none⟩)
      (b := ⟨.delivered me, .add, 1, .shmem .release⟩) (old := 0) ?_ rfl ?_ ?_ ?_ ?_ ?_)
    (.cons (.segment (a := me) (pc := 0 + 1) ?_ rfl rfl ?_ rfl)
    (.cons (.fire (a := me) (h := ⟨me, .bump B, .noValue⟩) (t := []) (k := fun _ => 0 + 1 + 1) ?_ ?_
      (.cons ?_ ?_ ?_ (.bump me B 0 ?_) (.nil _)))
    (.cons (.segment (a := peer) (pc := 0) ?_ rfl rfl ?_ rfl)
    (.cons (.fire (a := peer) (h := ⟨peer, .bump B, .noValue⟩) (t := []) (k := fun _ => 0 + 1) ?_ ?_
      (.cons ?_ ?_ ?_ (.bump peer B 1 ?_) (.nil _)))
    (.cons (.segment (a := me) (pc := 0 + 1 + 1) ?_ rfl rfl ?_ rfl)
    (.cons (.fire (a := me) (h := ⟨me, .wait R .ge 2 acq, .noValue⟩) (t := []) (k := fun _ => 0 + 1 + 1 + 1) ?_ ?_
      (.cons ?_ ?_ ?_ (.wait me R .ge 2 acq 2 ?_ ?_) (.nil _)))
    (.cons (.segment (a := me) (pc := 0 + 1 + 1 + 1) ?_ rfl rfl ?_ rfl)
    (.cons (.segment (a := peer) (pc := 0 + 1) ?_ rfl rfl ?_ rfl)
    (.cons (.fire (a := peer) (h := ⟨peer, .wait R .ge 2 acq, .noValue⟩) (t := []) (k := fun _ => 0 + 1 + 1) ?_ ?_
      (.cons ?_ ?_ ?_ (.wait peer R .ge 2 acq 2 ?_ ?_) (.nil _)))
    (.cons (.segment (a := peer) (pc := 0 + 1 + 1) ?_ rfl rfl ?_ rfl) (.nil _))))))))))))),
    ?_, ?_, ?_⟩
  all_goals
    simp [Launch.initial, launch, evs_me, evs_peer, emptySegment, Next.cursor, Function.update,
      me_ne_peer, peer_ne_me, Machine.trace, InFlight, Transfer.pending, PendingFence, Machine.count?,
      Counter.value, Occurrence.event?, Event.bump?, Launch.initialCount, B, R, acq, Event.accesses,
      Bump.accesses, Event.AccessibleBy, Cmp.holds, putT, buf, out, Complete, FencedBefore]
  all_goals first
    | decide
    | rfl
    | (intro a h1 h2; simp [h1, h2])
    | (intro (x : Agent); by_cases h1 : x = me <;> by_cases h2 : x = peer <;> simp_all)
    | (intro k p m h; rcases h with ⟨-, rfl, -⟩ | ⟨-, rfl, -⟩ <;> decide)

set_option maxHeartbeats 4000000 in
/-- The M6 edge: the delivery of `me`'s put happens before `peer`'s return from the
barrier, at `out` on rank 1, on the drained run's history. -/
theorem edge_to_peer_return (σ : DistState) : ∃ f, Run launch (launch.initial σ) drainedSchedule f ∧
    BarrierCompletionEdge launch f.history out 2 11 ∧ HB launch f.history out 2 11 := by
  obtain ⟨f, run, -, -, hist⟩ := drained σ
  have edge : BarrierCompletionEdge launch H out 2 11 := by
    refine ⟨me, putT, 1, 4, 1, .release, rfl, by decide, rfl, ?_⟩
    refine ⟨R, me, peer, B.mode, acq, [me, peer], 1, trivial, rfl, by decide, by simp, by simp,
      rfl, by decide, by decide, rfl, rfl, ?_, ?_, ?_⟩
    · simp [H, Occurrence.event?, Event.bump?, B, R, acq, putT]
    · simp [H, Occurrence.event?, Event.bump?, B, R, acq, putT, me_ne_peer, peer_ne_me]
    · simp [Mode.Pairs, launch, B, acq]
      exact ⟨rfl, rfl⟩
  refine ⟨f, run, ?_⟩
  rw [hist]
  exact ⟨edge, .single ⟨_, _, rfl, rfl, by decide, .inr (.inr (.inr (.inr (.inr edge))))⟩⟩

#axiomsClean lower_put
#axiomsClean lower_barrier
#axiomsClean arrival_blocked
#axiomsClean oldSchedule_not_run
#axiomsClean drained
#axiomsClean edge_to_peer_return

end VeriTile.Tests.BarrierDrainFalsePositive
