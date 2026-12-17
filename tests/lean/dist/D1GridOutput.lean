import bench.dist.moe.all_to_all_single_2d.Proofs.GridPost
import tests.lean.dist.D1GridFault

/-! #1472. One physical issuer on each of two ranks, two routes per
issuer. The staged input is a state supplied to this launch. -/
namespace VeriTile.Tests.D1GridOutput
open VeriTile.Dist VeriTile.Triton
open VeriTile.Bench.MoeAllToAllSingle2D
open VeriTile.Bench.MoeAllToAllSingle2D.SingleCall
open VeriTile.Tests.FetchAddObservation (putCellWrites)
open VeriTile.Bench.MoeAllToAllSingle2D.Layout
open Sender (two)
open HostBarrier (sendAgent)
open private fits from tests.lean.dist.D1SendDrain
open private cleared from tests.lean.dist.D1ProxyProgress
open private chain from bench.dist.moe.all_to_all_single_2d.Proofs.GridSendDrain

private abbrev zero : Fin two.W := ⟨0, by decide⟩
private def prefix4 : Schedule := List.replicate 4 (.agent (sendAgent 0 0))

/-- Every completed run with the compiled two-rank sender has the
slotted and compact values of the staged input, including both
directions of the exchange. -/
theorem staged_outputs (m : DistState) :
    let l := Sender.launch two 1 putCellWrites Sender.ready_shared
    ∀ cs g, Run l (l.initial (D1Narrow.initial m)) cs g → Complete g →
      AllToAllV two.compactLayout (tensor (H := two.H) (D1Narrow.cleared m) "input_tensor")
        (tensor g.mem "output") ∧
      AllToAllV two.slottedLayout (tensor (H := two.H) (D1Narrow.cleared m) "input_tensor")
        (tensor g.mem "recv_buf") := by
  rw [Sender.launch_shared]
  intro l cs g run done
  exact Staging.post two (D1Narrow.cleared m) g
    (Grid.post fits (by decide) (by decide) run (cleared m) done)

theorem fired_and_correct (m : DistState) :
    let l := Sender.launch two 1 putCellWrites Sender.ready_shared
    ∃ f rest g, Run l (l.initial (D1Narrow.initial m)) prefix4 f ∧ f.pending.length = 2 ∧
      Run l f rest g ∧ Complete g ∧ Post two (D1Narrow.initial m) g ∧
      ∀ s r : Fin two.W, Grid.Covered two 1 s zero g.history (midProxyOf r) ∧
        Grid.Covered two 1 s zero g.history (trailProxyOf r) := by
  rw [Sender.launch_shared]
  obtain ⟨f,_,_,run,pending,_⟩ := D1SendDrain.pending_pair m
  obtain ⟨rest,g,ext,done,correct⟩ :=
    Grid.extend_to_post fits (by decide) (by decide) run (cleared m)
  exact ⟨f,rest,g,run,pending,ext,done,correct,
    fun s r => Grid.completed_waits (chain run ext) done s zero r (by decide)⟩

#axiomsClean staged_outputs
/--
info: Trust assumptions used by staged_outputs:
  none
-/
#guard_msgs in
#print_trust_assumptions staged_outputs

#axiomsClean fired_and_correct
/--
info: Trust assumptions used by fired_and_correct:
  none
-/
#guard_msgs in
#print_trust_assumptions fired_and_correct

end VeriTile.Tests.D1GridOutput
