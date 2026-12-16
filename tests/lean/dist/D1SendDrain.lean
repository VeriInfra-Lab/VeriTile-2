import bench.dist.moe.all_to_all_single_2d.Proofs.GridSendDrain
import tests.lean.dist.D1Narrow

/-! #1472. Stop a one-CTA-per-rank run with two transfers pending
on rank 0 and none issued on rank 1. Extend that exact prefix. -/
namespace VeriTile.Tests.D1SendDrain
open VeriTile.Dist VeriTile.Triton VeriTile.Dist.Explore
open VeriTile.Bench.MoeAllToAllSingle2D
open VeriTile.Bench.MoeAllToAllSingle2D.SingleCall
open VeriTile.Tests.FetchAddObservation (putCellWrites)
open Sender (two)
open HostBarrier (sendAgent)
open scoped VeriTile.Bench.MoeAllToAllSingle2D.CopyGrid
open private explorer replay replay_sound from tests.lean.dist.D1Narrow

set_option maxHeartbeats 1600000
set_option maxRecDepth 12000

private abbrev zero : Fin two.W := ⟨0, by decide⟩
private abbrev one : Fin two.W := ⟨1, by decide⟩
private noncomputable abbrev model := Grid.launch two 1 putCellWrites
private def prefix4 : Schedule := List.replicate 4 (.agent (sendAgent 0 0))

private theorem fits : two.FitsCapacity := by
  intro s d
  fin_cases s <;> fin_cases d <;> decide

/-- Both active senders meet GE 2 and the idle PID contributes zero.
Both directions of the exchange occur in the resulting history. -/
theorem pending_pair (m : DistState) :
    ∃ f rest g,
      Run model (model.initial (D1Narrow.initial m)) prefix4 f ∧
      f.pending.length = 2 ∧ Grid.tickets (sendAgent 0 0) f.history = [] ∧
      VeriTile.Dist.HostBarrier.agentEvents (sendAgent 1 0) f.history = [] ∧
      Run model f rest g ∧ Grid.Sent two 1 putCellWrites g ∧
      (∀ r : Fin two.W,
        g.count? model.initialCount (.delivered (sendAgent r 0)) = some 2 ∧
        g.count? model.initialCount (.delivered (sendAgent r 1)) = some 0) ∧
      (∀ s d : Fin two.W, ∃ i start : Nat, g.history[i]? =
        some (.delivered (sendAgent s 0) (Grid.transfer two s 0 d) start)) := by
  have ok : (replay explorer prefix4 (model.initial (D1Narrow.initial m))).isSome = Bool.true := by
    copy_kernel_rfl
  let f := (replay explorer prefix4 (model.initial (D1Narrow.initial m))).get ok
  have run : Run model (model.initial (D1Narrow.initial m)) prefix4 f :=
    (replay_sound explorer (explorer.within_initial _) (cs := prefix4) (Option.some_get ok).symm).1
  obtain ⟨rest,g,ext,sent⟩ := Grid.send_and_drain fits run
  refine ⟨f,rest,g,run,by copy_kernel_rfl,by copy_kernel_rfl,by copy_kernel_rfl,ext,sent,?_,?_⟩
  · intro r
    exact ⟨(sent.2 r zero).2.2.2, (sent.2 r one).2.2.2⟩
  · intro s d
    obtain ⟨pid,lt,_,hit⟩ := sent.route (by decide) s d
    have eq : pid.val = 0 := by omega
    rw [eq] at hit
    exact hit

#axiomsClean fits
/--
info: Trust assumptions used by fits:
  none
-/
#guard_msgs in
#print_trust_assumptions fits

#axiomsClean pending_pair
/--
info: Trust assumptions used by pending_pair:
  none
-/
#guard_msgs in
#print_trust_assumptions pending_pair

end VeriTile.Tests.D1SendDrain
