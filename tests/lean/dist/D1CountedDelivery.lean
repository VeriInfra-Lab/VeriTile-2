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

open VeriTile.Dist.Explore SingleCall
open private times from tests.lean.dist.D1Narrow

/-- Each of the three destinations gets one cell from every source. -/
def three : Params := ⟨3, 1, 1, fun _ _ => 1⟩

private abbrev rank0 : Fin three.W := ⟨0, by decide⟩
private abbrev rank1 : Fin three.W := ⟨1, by decide⟩

private noncomputable def threeExplorer : Explorable (Grid.launch three 1 putCellWrites) where
  agents := (List.finRange three.W).flatMap fun r =>
    [midProxyOf r, copyAgentOf r, trailProxyOf r] ++ (List.finRange three.W).map (sendAgentOf r)
  starts := by
    intro a h
    rcases roleOf_cases (W := three.W) a with ⟨s,d,rfl⟩ | ⟨r,rfl⟩ | ⟨r,rfl⟩ | ⟨r,rfl⟩ | hn
    · exact List.mem_flatMap.mpr ⟨s, List.mem_finRange s, List.mem_append_right _
        (List.mem_map.mpr ⟨d,List.mem_finRange d,rfl⟩)⟩
    · exact List.mem_flatMap.mpr ⟨r, List.mem_finRange r, by simp⟩
    · exact List.mem_flatMap.mpr ⟨r, List.mem_finRange r, by simp⟩
    · exact List.mem_flatMap.mpr ⟨r, List.mem_finRange r, by simp⟩
    · simp only [Grid.launch, Grid.withRoutes, Grid.start, hn,
        launch_start_none_of_role three putCellWrites hn] at h
      cases h
  footprint a pc _ :=
    match roleOf three.W a, pc with
    | some (.copy d), .copyAll =>
      (List.finRange three.W).map (fun s => recvAddr d s.val) ++
      (List.finRange three.W).map (fun s => regAddr d "output" (three.recvOffset d s))
    | _, _ => []
  footprint_iff := by
    intro a pc σ p
    simp only [Grid.launch, Grid.withRoutes, Grid.program]
    rcases roleOf_cases (W := three.W) a with ⟨s,d,rfl⟩ | ⟨r,rfl⟩ | ⟨r,rfl⟩ | ⟨r,rfl⟩ | hn
    · simp only [roleOf_send]
      unfold Grid.sender
      split <;> cases pc <;> simp [dummyProgram, proxyProgram, idleSeg]
    · cases pc <;> simp [roleOf_mid, proxyProgram, idleSeg]
    · cases pc <;> simp [roleOf_copy, launch_program_copy, copyProgram, idleSeg,
        Params.copyAllSeg, Params.copyAllReads, Params.copyAllWrites, three, eq_comm]
    · cases pc <;> simp [roleOf_trail, proxyProgram, idleSeg]
    · cases pc <;> simp [hn, launch_program_dummy_of_role three putCellWrites hn,
        dummyProgram, idleSeg]

private def puts (r ticket : Nat) : Schedule :=
  times (sendAgent r 0) 6 ++
    [.delivery (ticket + 4), .delivery (ticket + 2), .delivery ticket, .agent (sendAgent r 0)]

def threeSchedule : Schedule :=
  puts 0 1 ++ puts 1 11 ++ puts 2 21 ++ times (midProxy 1) 2

noncomputable def threeInitial : DistState :=
  let m := D1Narrow.cleared { D1Narrow.tagged with numRanks := 3 }
  Staging.ready three (m.putCell (HostBarrier.midMarker 2) (.of .nat 0))

private noncomputable def threeReplay :=
  replay threeExplorer threeSchedule ((Grid.launch three 1 putCellWrites).initial threeInitial)

private theorem three_success : threeReplay.isSome = true := by copy_kernel_rfl

private noncomputable def threeResult := threeReplay.get three_success

/-- A 32-step prefix of the abstract three-rank grid with one sender CTA
per rank. Ticket 3 is the middle delivery by sender 0. Its payload reaches
rank 1's first slot, and rank 1's proxy fires GE 3 on this issuer. -/
theorem counted_triple :
    let l := Grid.launch three 1 putCellWrites
    let a := sendAgent 0 0
    let b := midProxy 1
    ∃ f, Run l (l.initial threeInitial) threeSchedule f ∧
      f.history.length = 32 ∧ f.count? l.initialCount (.delivered a) = some 3 ∧
      f.history[7]? = some (.delivered a (Grid.transfer three rank0 0 rank1) 3) ∧
      f.history[31]? = some (.issued b ⟨b, .wait (.delivered a) .ge 3 (.shmem .acquire), .noValue⟩) ∧
      Grid.tickets a (f.history.take 31) = [5, 3, 1] ∧
      (Grid.tickets a (f.history.take 31)).Nodup ∧
      threeInitial.cell (recvAddr rank1 0) = .of .bf16 (some 77) ∧
      f.mem.cell (recvAddr rank1 0) = .of .bf16 (some ((2 : Nat) : ℝ)) ∧
      HB l f.history (recvAddr rank1 0) 7 31 := by
  let l := Grid.launch three 1 putCellWrites
  let f := threeResult
  have replayed : replay threeExplorer threeSchedule (l.initial threeInitial) = some f :=
    (Option.some_get three_success).symm
  obtain ⟨run, _⟩ := replay_sound threeExplorer (threeExplorer.within_initial _) replayed
  have delivery : f.history[7]? = some
      (.delivered (sendAgent 0 0) (Grid.transfer three rank0 0 rank1) 3) := by copy_kernel_rfl
  have wait : f.history[31]? = some (.issued (midProxyOf rank1) ⟨midProxyOf rank1,
      .wait (.delivered (sendAgent 0 0)) .ge (Grid.targets three.W 1 0).length
        (.shmem .acquire), .noValue⟩) := by copy_kernel_rfl
  have tickets : Grid.tickets (sendAgent 0 0) (f.history.take 31) = [5, 3, 1] := by copy_kernel_rfl
  have edge := Grid.delivery_counted run rank0 rank1 0 7 31 3 (recvAddr rank1 0)
    rfl delivery wait (by decide)
  exact ⟨f, run, by copy_kernel_rfl, by copy_kernel_rfl, delivery, wait, tickets, by rw [tickets]; decide,
    by copy_kernel_rfl, by copy_kernel_rfl, edge.2.2.2.2⟩

#axiomsClean three_success
/--
info: Trust assumptions used by three_success:
  none
-/
#guard_msgs in
#print_trust_assumptions three_success

#axiomsClean counted_triple
/--
info: Trust assumptions used by counted_triple:
  same_rank_stream_join_order (semantic source)
-/
#guard_msgs in
#print_trust_assumptions counted_triple

end VeriTile.Tests.D1CountedDelivery
