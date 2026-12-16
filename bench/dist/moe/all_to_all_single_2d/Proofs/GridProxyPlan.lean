import bench.dist.moe.all_to_all_single_2d.Proofs.GridSentStable
import bench.dist.moe.all_to_all_single_2d.Proofs.GridProxyAdvance

/-! #1472. Factor each D1 barrier plan at the rendezvous arrival.
Both calls count the physical senders of D1:180, not the destinations. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Grid
open VeriTile.Dist VeriTile.Triton Layout SingleCall
open VeriTile.Dist.HostBarrier (agentEvents)
open HostBarrier (sendAgent midCall midTeam midRound trailCall trailTeam trailRound)
open private chain from bench.dist.moe.all_to_all_single_2d.Proofs.GridSendDrain
open private stays_finished from bench.dist.moe.all_to_all_single_2d.Proofs.GridIssue

variable {p : Params} {sms : Nat} {w : CellWrites} {init : DistState} {cs : Schedule} {f : Config PC}

open VeriTile.Dist.HostBarrier (Call)
open VeriTile.Dist.Frontend.TritonDist.Shmem (Barrier)

def observer {W : Nat} (trail : Bool) (r : Fin W) := if trail then trailProxyOf r else midProxyOf r
def meeting (trail : Bool) := if trail then trailCounter else midCounter
def roster (trail : Bool) (r : Nat) := if trail then trailCall r 0 else midCall r 0
def obligations (trail : Bool) (W sms : Nat) :=
  ((List.range W).map (roster trail)).flatMap (·.waits (issued W sms))
def arrival (trail : Bool) := Event.bump ⟨meeting trail, .add, 1, .shmem .release⟩
def throughArrival (trail : Bool) (W sms : Nat) :=
  obligations trail W sms ++ [arrival trail]
def eventsOf (trail : Bool) (W sms r : Nat) :=
  throughArrival trail W sms ++
    (.wait (meeting trail) .ge W (.shmem .acquire) ::
      if trail then [] else [(HostBarrier.midBook r).release])

theorem obligation_issuer {trail : Bool} {W : Nat} {e : Event}
    (mem : e ∈ obligations trail W sms) :
    ∃ s pid : Fin W, e = .wait (.delivered (sendAgent s pid)) .ge
      (targets W sms pid).length (.shmem .acquire) := by
  obtain ⟨c, hc, he⟩ := List.mem_flatMap.mp mem
  obtain ⟨s, hs, rfl⟩ := List.mem_map.mp hc
  obtain ⟨a, ha, eq⟩ := List.mem_filterMap.mp he
  have ids : (roster trail s).issuers (issued W sms) =
      ((List.range (min W sms)).map (sendAgent s)).dedup := by
    unfold Call.issuers
    cases trail <;> simp [roster, (HostBarrier.midCall_covered_and_no_joins s).1,
      (HostBarrier.trailCall_covered_and_no_joins s).1, issued, HostBarrier.action,
      HostBarrier.copyAgent, Agent.rankOf, Function.comp_def]
  rw [ids, List.mem_dedup] at ha
  obtain ⟨i, hi, rfl⟩ := List.mem_map.mp ha
  have active := List.mem_range.mp hi
  obtain ⟨mid, last⟩ := threshold W sms s i
  rw [if_pos active] at mid last
  have count : (roster trail s).count (issued W sms) (sendAgent s i) =
      (targets W sms i).length := by cases trail; exact mid; exact last
  refine ⟨⟨s, List.mem_range.mp hs⟩, ⟨i, lt_of_lt_of_le active (Nat.min_le_left _ _)⟩, ?_⟩
  rw [count] at eq
  split at eq <;> cases eq
  rfl

theorem observer_plan (p : Params) (sms : Nat) (w : CellWrites) (trail : Bool) (r : Fin p.W) :
    let a := observer trail r
    let es := eventsOf trail p.W sms r
    (launch p sms w).start a = some (.proxy 0) ∧
    (launch p sms w).program a = proxyProgram a es ∧
    ∀ t, Event.initiate t ∉ es := by
  refine ⟨?_, ?_, ?_⟩
  · cases trail <;> simp [launch, withRoutes, observer, start, roleOf_mid, roleOf_trail,
      launch_start_mid, launch_start_trail]
  · cases trail <;> simp [launch, withRoutes, observer, program, roleOf_mid, roleOf_trail,
      eventsOf, throughArrival, arrival, obligations, meeting, show roster false = (fun r => midCall r 0) from rfl,
      show roster true = (fun r => trailCall r 0) from rfl, midTeam, trailTeam,
      Call.plan, Barrier.events, Barrier.counter, midCounter, trailCounter, midRound,
      trailRound, VeriTile.Dist.HostBarrier.counter]
  · intro t ht
    rcases List.mem_append.mp ht with early | late
    · rcases List.mem_append.mp early with wait | hit
      · obtain ⟨_, _, h⟩ := obligation_issuer wait
        contradiction
      · simp [arrival] at hit
    · cases trail <;> simp [HostBarrier.midBook, CurrentStreamOrder.Bookkeeping.release] at late

#axiomsClean obligation_issuer
/--
info: Trust assumptions used by obligation_issuer:
  none
-/
#guard_msgs in
#print_trust_assumptions obligation_issuer

#axiomsClean observer_plan
/--
info: Trust assumptions used by observer_plan:
  none
-/
#guard_msgs in
#print_trust_assumptions observer_plan

end VeriTile.Bench.MoeAllToAllSingle2D.Grid
