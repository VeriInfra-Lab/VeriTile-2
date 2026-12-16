import bench.dist.moe.all_to_all_single_2d.Proofs.GridDelivery
import tests.lean.dist.D1Narrow

/-! #1472. Reuse the completed reverse-delivery schedule. The earlier
completion counts towards GE 2 but a second SHMEM add intervenes, so the
earlier completion does not head a release sequence reaching this wait. -/

namespace VeriTile.Tests.D1CountedDelivery
open VeriTile.Dist VeriTile.Triton
open VeriTile.Bench.MoeAllToAllSingle2D
open VeriTile.Bench.MoeAllToAllSingle2D.Layout
open VeriTile.Tests.FetchAddObservation (putCellWrites)
open HostBarrier (sendAgent midProxy)
open Sender (two)
open scoped VeriTile.Bench.MoeAllToAllSingle2D.CopyGrid
open private explorer replay replay_sound success result observed finished from tests.lean.dist.D1Narrow

set_option maxHeartbeats 1600000
set_option maxRecDepth 12000

private abbrev src : Fin two.W := ⟨0, by decide⟩
private abbrev dst : Fin two.W := ⟨1, by decide⟩

/-- Both tickets from sender 0 are counted at rank 1's mid-call wait.
Indices 4 and 5 are delivery positions, while 3 and 1 are initiation
positions. The latter two are retained in delivery order. -/
theorem reverse_delivery (m : DistState) :
    let l := Sender.launch two 1 putCellWrites Sender.ready_shared
    let a := sendAgent 0 0
    let b := midProxy 1
    ∃ f, Run l (l.initial (D1Narrow.initial m)) D1Narrow.schedule f ∧ Complete f ∧
      D1Narrow.fired l f ∧ f.history.length = 60 ∧
      f.history[4]? = some (.delivered a (Grid.transfer two src 0 dst) 3) ∧
      f.history[5]? = some (.delivered a (Grid.transfer two src 0 src) 1) ∧
      f.history[21]? = some (.issued b ⟨b, .wait (.delivered a) .ge 2 (.shmem .acquire), .noValue⟩) ∧
      2 ≤ (Grid.tickets a (f.history.take 21)).length ∧
      Grid.tickets a (f.history.take 21) = [3, 1] ∧
      (∀ o ∈ f.history, o.onlyAddsTo (.delivered a)) ∧
      ¬ ReadsFrom f.history 4 21 (.delivered a) := by
  rw [Sender.launch_shared]
  let a := sendAgent 0 0
  let b := midProxy 1
  have replayed : replay explorer D1Narrow.schedule
      ((Grid.launch two 1 putCellWrites).initial (D1Narrow.initial m)) = some (result m) :=
    (Option.some_get (success m)).symm
  obtain ⟨run, inside⟩ := replay_sound explorer (explorer.within_initial _) replayed
  have second : (result m).history[5]? =
      some (.delivered a (Grid.transfer two src 0 src) 1) := by copy_kernel_rfl
  have waited : (result m).history[21]? =
      some (.issued b ⟨b, .wait (.delivered a) .ge 2 (.shmem .acquire), .noValue⟩) := by
    copy_kernel_rfl
  refine ⟨result m, run, (explorer.done_iff inside).mp (finished m), observed m,
    by copy_kernel_rfl, by copy_kernel_rfl, second, waited,
    Grid.wait_requires_deliveries run waited, by copy_kernel_rfl,
    Grid.delivery_only_adds run a, ?_⟩
  intro rf
  have ht := rf.2.1 5 _ (by decide) (by decide) second
  have bad := ht (a, .complete (Grid.transfer two src 0 src)) rfl
    ⟨.delivered a, .add, 1, .shmem .release⟩ rfl rfl
  obtain ⟨s, o, e⟩ := bad.2
  cases e

/-- On an all-empty split matrix the descriptors for different destinations
can coincide. Distinguishing deliveries by transfer equality would lose a ticket. -/
theorem zero_split :
    let p : Params := ⟨2, 2, 2, fun _ _ => 0⟩
    let a := sendAgent 0 0
    let u := Grid.transfer p src 0 src
    let v := Grid.transfer p src 0 dst
    u = v ∧ Grid.planned p src 1 0 = [u, v] ∧
      Grid.tickets a [.delivered a v 3, .delivered a u 1] = [3, 1] := by
  exact ⟨rfl, rfl, rfl⟩

#axiomsClean reverse_delivery
/--
info: Trust assumptions used by reverse_delivery:
  none
-/
#guard_msgs in
#print_trust_assumptions reverse_delivery

#axiomsClean zero_split
/--
info: Trust assumptions used by zero_split:
  none
-/
#guard_msgs in
#print_trust_assumptions zero_split

/-- The first of two completions happens before the fired GE 2 wait at
rank 1 even though the intervening SHMEM add rules out reads-from. -/
theorem counted_pair (m : DistState) :
    let l := Sender.launch two 1 putCellWrites Sender.ready_shared
    let a := sendAgent 0 0
    ∃ f, Run l (l.initial (D1Narrow.initial m)) D1Narrow.schedule f ∧ Complete f ∧
      D1Narrow.fired l f ∧ Grid.tickets a (f.history.take 21) = [3, 1] ∧
      ¬ ReadsFrom f.history 4 21 (.delivered a) ∧
      HB l f.history (recvAddr dst 0) 4 21 := by
  have witness := reverse_delivery m
  rw [Sender.launch_shared] at witness ⊢
  obtain ⟨f, run, done, fired, _, first, _, obs, _, ts, _, nrf⟩ := witness
  obtain ⟨_, _, _, _, edge⟩ := Grid.delivery_counted run src dst 0 4 21 3
    (recvAddr dst 0) rfl first obs (by decide)
  exact ⟨f, run, done, fired, ts, nrf, edge⟩

#axiomsClean counted_pair
/--
info: Trust assumptions used by counted_pair:
  same_rank_stream_join_order (semantic source)
-/
#guard_msgs in
#print_trust_assumptions counted_pair

end VeriTile.Tests.D1CountedDelivery
