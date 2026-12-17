import bench.dist.moe.all_to_all_single_2d.Proofs.GridProgress
import bench.dist.moe.all_to_all_single_2d.Proofs.GridCompleted
import tests.lean.dist.D1SendDrain

/-! #1472. Continue the four actual sender choices in D1SendDrain
to completion and locate both physical senders' GE 2 waits on each
rank at each barrier. The initial payloads remain arbitrary. -/
namespace VeriTile.Tests.D1ProxyProgress
open VeriTile.Dist VeriTile.Triton
open VeriTile.Bench.MoeAllToAllSingle2D
open VeriTile.Bench.MoeAllToAllSingle2D.SingleCall
open VeriTile.Tests.FetchAddObservation (putCellWrites)
open Sender (two)
open HostBarrier (sendAgent)
open scoped VeriTile.Bench.MoeAllToAllSingle2D.CopyGrid
open private fits from tests.lean.dist.D1SendDrain
open private chain from bench.dist.moe.all_to_all_single_2d.Proofs.GridSendDrain

set_option maxHeartbeats 1600000
set_option maxRecDepth 12000

private abbrev zero : Fin two.W := ⟨0, by decide⟩
private noncomputable abbrev model := Grid.launch two 1 putCellWrites
private def prefix4 : Schedule := List.replicate 4 (.agent (sendAgent 0 0))

private theorem cleared (m : DistState) : FreshMidMarkers two.W (D1Narrow.initial m) := by
  intro r
  fin_cases r <;> copy_kernel_rfl

theorem finish_pair (m : DistState) :
    ∃ f rest g,
      Run model (model.initial (D1Narrow.initial m)) prefix4 f ∧ f.pending.length = 2 ∧
      Run model f rest g ∧ Complete g ∧
      (∀ s r : Fin two.W, Grid.Covered two 1 s zero g.history (midProxyOf r) ∧
        Grid.Covered two 1 s zero g.history (trailProxyOf r)) ∧
      (∀ r : Fin two.W, (g.mem.cell (HostBarrier.midMarker r)).readAs .nat = some 1) := by
  obtain ⟨f, _, _, run, pending, _⟩ := D1SendDrain.pending_pair m
  obtain ⟨rest,g,ext,done⟩ :=
    Grid.can_complete (sms := 1) (w := putCellWrites) fits (cleared m) prefix4 f run
  have reached := chain run ext
  refine ⟨f,rest,g,run,pending,ext,done,
    fun s r => Grid.completed_waits reached done s zero r (by decide), ?_⟩
  intro r
  apply Grid.marker_released reached (cleared m)
  obtain ⟨start,prog,noPut⟩ := Grid.observer_plan two 1 putCellWrites false r
  change _ ∈ VeriTile.Dist.HostBarrier.agentEvents (Grid.observer false r) _
  rw [(Grid.proxy_state reached start prog noPut).finish (done.1 _)]
  simp [Grid.eventsOf]

#axiomsClean cleared
/--
info: Trust assumptions used by cleared:
  none
-/
#guard_msgs in
#print_trust_assumptions cleared

#axiomsClean finish_pair
/--
info: Trust assumptions used by finish_pair:
  none
-/
#guard_msgs in
#print_trust_assumptions finish_pair

end VeriTile.Tests.D1ProxyProgress
