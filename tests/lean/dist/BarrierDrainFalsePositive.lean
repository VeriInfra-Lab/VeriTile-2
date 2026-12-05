import VeriTile.Dist.Judgment
import VeriTile.Dist.Frontend.TritonDist.Shmem
import tests.lean.dist.FetchAddObservation

/-! Known false positive (decision cp, option (a′)): this theorem must FAIL once M6 (#1091)
makes the PE barrier complete the caller's transfers; the M6 PR must delete or invert it.

A CTA issues `putmem_nbi_block` from its own shared memory, calls `barrier_all_block` and
returns. NVSHMEM documents that the barrier completes the put (E-NV13, M6 in
`documents/dist/TritonDistSubset.md`), so on hardware the source is read before the CTA
returns. The model's barrier does not wait for the put until M6, so the CTA can return
with the NBI put pending, and `PendingFault` case 2 (dead source space) makes the launch
not `Safe` (`documents/dist/DeliveryPremises.md`, "Liveness is not a premise").
`lower_put` and `lower_barrier` show that the TritonDist lowering `Shmem.Call.lower`
emits exactly the events of the launch. "This theorem" is `not_safe`; it comes from the
third bv refutation, probe `BarrierDrain`. -/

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
  roster _ := none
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

set_option maxHeartbeats 1000000 in
/-- Rank 0's CTA initiates the put, arrives, passes the barrier once rank 1 arrived,
and returns, while the put is still pending. -/
theorem run (σ : DistState) : ∃ f, Run launch (launch.initial σ)
      [.agent me, .agent me, .agent me, .agent me, .agent peer, .agent peer,
       .agent me, .agent me, .agent me] f ∧
      (∀ a, a ≠ peer → f.pc a = none) ∧ (⟨me, putT, 1, none⟩ : Outstanding) ∈ f.pending := by
  refine ⟨_, .cons (.segment (a := me) (pc := 0) ?_ rfl rfl ?_ rfl)
    (.cons (.fire (a := me) (h := ⟨me, .initiate putT, .noValue⟩) (t := []) (k := fun _ => 0 + 1) ?_ ?_
      (.cons ?_ ?_ ?_ (.initiate me putT rfl) (.nil _)))
    (.cons (.segment (a := me) (pc := 0 + 1) ?_ rfl rfl ?_ rfl)
    (.cons (.fire (a := me) (h := ⟨me, .bump B, .noValue⟩) (t := []) (k := fun _ => 0 + 1 + 1) ?_ ?_
      (.cons ?_ ?_ ?_ (.bump me B 0 ?_) (.nil _)))
    (.cons (.segment (a := peer) (pc := 0) ?_ rfl rfl ?_ rfl)
    (.cons (.fire (a := peer) (h := ⟨peer, .bump B, .noValue⟩) (t := []) (k := fun _ => 0 + 1) ?_ ?_
      (.cons ?_ ?_ ?_ (.bump peer B 1 ?_) (.nil _)))
    (.cons (.segment (a := me) (pc := 0 + 1 + 1) ?_ rfl rfl ?_ rfl)
    (.cons (.fire (a := me) (h := ⟨me, .wait R .ge 2 acq, .noValue⟩) (t := []) (k := fun _ => 0 + 1 + 1 + 1) ?_ ?_
      (.cons ?_ ?_ ?_ (.wait me R .ge 2 acq 2 ?_ ?_) (.nil _)))
    (.cons (.segment (a := me) (pc := 0 + 1 + 1 + 1) ?_ rfl rfl ?_ rfl) (.nil _))))))))), ?_, ?_⟩
  all_goals
    simp [Launch.initial, launch, evs_me, evs_peer, emptySegment, Next.cursor, Function.update,
      me_ne_peer, peer_ne_me, Machine.trace, InFlight, Transfer.pending, PendingFence, Machine.count?,
      Counter.value, Occurrence.event?, Event.bump?, Launch.initialCount, B, R, acq, Event.accesses,
      Bump.accesses, Event.AccessibleBy, Cmp.holds, putT, buf, out]
  all_goals first
    | decide
    | rfl
    | (intro a h1 h2; simp [h1, h2])

/-- The configuration after the return is a `Fault`: the pending NBI put reads its
source in CTA `c0`'s shared memory, which is not live since no agent of `c0` runs. -/
theorem fault_after_return (σ : DistState) : ∃ f, Run launch (launch.initial σ)
      [.agent me, .agent me, .agent me, .agent me, .agent peer, .agent peer,
       .agent me, .agent me, .agent me] f ∧ Fault launch f := by
  obtain ⟨f, r, idle, pend⟩ := run σ
  refine ⟨f, r, .inr ⟨_, pend, .inr (.inl ⟨.load, buf, .plain, by simp [Event.accesses, putT], ?_⟩)⟩⟩
  simp only [buf, Space.live]
  rintro ⟨t, a, g, ha, w⟩
  by_cases e : a = peer
  · subst e; simp [peer, c0, c1, Agent.within, Agent.cta?] at w
  · exact ha (idle a e)

/-- Hence the launch is not `Safe`, so not `ImplementsAll` for any spec, although the
same program is correct on hardware by E-NV13 (the barrier completes the put). -/
theorem not_safe (σ : DistState) : ¬ Safe launch σ ∧ ∀ spec, ¬ ImplementsAll launch σ spec := by
  have h : ¬ Safe launch σ := fun ⟨_, _, ok⟩ => by
    obtain ⟨f, r, bad⟩ := fault_after_return σ
    exact ok _ _ r bad
  exact ⟨h, fun _ i => h i.1⟩

#axiomsClean lower_put
#axiomsClean lower_barrier
#axiomsClean not_safe

end VeriTile.Tests.BarrierDrainFalsePositive
