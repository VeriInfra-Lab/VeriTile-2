import bench.dist.moe.all_to_all_single_2d.Proofs.GridDeliveryCover
import tests.lean.dist.D1CountedDelivery

/-! #1472. The same GE 2 threshold covers a reversed pair of distinct
transfers and a pair of equal empty transfers. Both waits actually fire. -/

namespace VeriTile.Tests.D1DeliveryCover
open VeriTile.Dist VeriTile.Dist.Explore VeriTile.Triton
open VeriTile.Bench.MoeAllToAllSingle2D
open VeriTile.Bench.MoeAllToAllSingle2D.Layout
open VeriTile.Bench.MoeAllToAllSingle2D.SingleCall
open VeriTile.Tests.FetchAddObservation (putCellWrites)
open Sender (two)
open HostBarrier (sendAgent midProxy)
open scoped VeriTile.Bench.MoeAllToAllSingle2D.CopyGrid
open private actors replay replay_sound from tests.lean.dist.D1Narrow

set_option maxHeartbeats 1600000
set_option maxRecDepth 12000

private abbrev src : Fin two.W := ⟨0, by decide⟩
private abbrev dst : Fin two.W := ⟨1, by decide⟩

/-- The completed compiled-sender fixture has both destinations covered
before the observed mid-call wait. No pending put from this sender remains. -/
theorem reversed (m : DistState) :
    let l := Sender.launch two 1 putCellWrites Sender.ready_shared
    let a := sendAgent 0 0
    ∃ f, Run l (l.initial (D1Narrow.initial m)) D1Narrow.schedule f ∧ Complete f ∧
      D1Narrow.fired l f ∧ Grid.tickets a (f.history.take 21) = [3,1] ∧
      List.Perm (Grid.deliveries a (f.history.take 21)) (Grid.planned two src 1 0) ∧
      Grid.pendingFor a f.pending = [] ∧ Grid.deliveries a (f.history.drop 21) = [] ∧
      ∀ d : Fin two.W, ∃ i start, i < 21 ∧ f.history[i]? =
        some (.delivered a (Grid.transfer two src 0 d) start) := by
  have h := D1CountedDelivery.reverse_delivery m
  rw [Sender.launch_shared] at h ⊢
  obtain ⟨f, run, done, fired, _, _, _, wait, _, ts, _, _⟩ := h
  obtain ⟨plan, pending, later⟩ := Grid.wait_covers_plan run src src wait
  refine ⟨f, run, done, fired, ts, plan, pending, later, fun d => ?_⟩
  exact Grid.route_before_wait run src src d (by fin_cases d <;> decide) wait

/-- Two real ranks with zero payload on every route. -/
abbrev empty : Params := ⟨2, 2, 2, fun _ _ => 0⟩
private noncomputable abbrev model := Grid.launch empty 1 putCellWrites

private noncomputable def probe : Explorable model where
  agents := actors
  starts := by
    intro a h
    rcases roleOf_cases (W := empty.W) a with ⟨s,d,rfl⟩ | ⟨r,rfl⟩ | ⟨r,rfl⟩ | ⟨r,rfl⟩ | hn
    · exact List.mem_flatMap.mpr ⟨s, List.mem_finRange s, List.mem_append_right _
        (List.mem_map.mpr ⟨d,List.mem_finRange d,rfl⟩)⟩
    · exact List.mem_flatMap.mpr ⟨r, List.mem_finRange r, by simp⟩
    · exact List.mem_flatMap.mpr ⟨r, List.mem_finRange r, by simp⟩
    · exact List.mem_flatMap.mpr ⟨r, List.mem_finRange r, by simp⟩
    · simp only [model, Grid.launch, Grid.withRoutes, Grid.start, hn,
        launch_start_none_of_role empty putCellWrites hn] at h
      cases h
  footprint := fun _ _ _ => []
  footprint_iff := by
    intro a pc σ p
    simp only [model, Grid.launch, Grid.withRoutes, Grid.program]
    rcases roleOf_cases (W := empty.W) a with ⟨s,d,rfl⟩ | ⟨r,rfl⟩ | ⟨r,rfl⟩ | ⟨r,rfl⟩ | hn
    · simp only [roleOf_send]
      unfold Grid.sender
      split <;> cases pc <;> simp [dummyProgram, proxyProgram, idleSeg]
    · cases pc <;> simp [roleOf_mid, proxyProgram, idleSeg]
    · cases pc <;> simp [roleOf_copy, launch_program_copy, copyProgram, idleSeg,
        Params.copyAllSeg, Params.copyAllReads, Params.copyAllWrites, empty]
    · cases pc <;> simp [roleOf_trail, proxyProgram, idleSeg]
    · cases pc <;> simp [hn, launch_program_dummy_of_role empty putCellWrites hn,
        dummyProgram, idleSeg]

/-- An all-zero split matrix still initiates and delivers two identical
descriptors on distinct tickets in one real run. -/
theorem empty_pair (m : DistState) :
    let l := Grid.launch empty 1 putCellWrites
    let a := sendAgent 0 0
    let t := Grid.transfer empty src 0 dst
    let b := midProxy 1
    ∃ f, Run l (l.initial (D1Narrow.cleared m)) D1Narrow.schedule f ∧ Complete f ∧
      f.history[21]? = some (.issued b ⟨b, .wait (.delivered a) .ge 2 (.shmem .acquire), .noValue⟩) ∧
      Grid.tickets a (f.history.take 21) = [3,1] ∧
      Grid.deliveries a (f.history.take 21) = [t,t] ∧
      List.Perm (Grid.deliveries a (f.history.take 21)) (Grid.planned empty src 1 0) := by
  have ok : (replay probe D1Narrow.schedule (model.initial (D1Narrow.cleared m))).isSome =
      true := by copy_kernel_rfl
  let f := (replay probe D1Narrow.schedule (model.initial (D1Narrow.cleared m))).get ok
  have eq : replay probe D1Narrow.schedule (model.initial (D1Narrow.cleared m)) =
      some f := (Option.some_get ok).symm
  obtain ⟨run, inside⟩ := replay_sound probe (probe.within_initial _) eq
  let b := midProxy 1
  have wait : f.history[21]? = some (.issued b ⟨b,
      .wait (.delivered (sendAgent 0 0)) .ge 2 (.shmem .acquire), .noValue⟩) := by copy_kernel_rfl
  exact ⟨f, run, (probe.done_iff inside).mp (by copy_kernel_rfl), wait, by copy_kernel_rfl,
    by copy_kernel_rfl, (Grid.wait_covers_plan run src src wait).1⟩

#axiomsClean reversed
/--
info: Trust assumptions used by reversed:
  none
-/
#guard_msgs in
#print_trust_assumptions reversed

#axiomsClean empty_pair
/--
info: Trust assumptions used by empty_pair:
  none
-/
#guard_msgs in
#print_trust_assumptions empty_pair

end VeriTile.Tests.D1DeliveryCover
