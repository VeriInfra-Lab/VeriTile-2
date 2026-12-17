import bench.dist.moe.all_to_all_single_2d.Proofs.GridJudgment
import tests.lean.dist.D1GridOutput
import tests.lean.dist.D1Grid

/-! #1472. The two-rank compiled sender has one physical issuer per
rank. Each sends to both ranks. Check the judgment and the actual
fired waits on the committed schedule, with distinct payloads. -/
namespace VeriTile.Tests.D1GridJudgment
open VeriTile.Dist VeriTile.Triton
open VeriTile.Bench.MoeAllToAllSingle2D
open VeriTile.Bench.MoeAllToAllSingle2D.Layout
open VeriTile.Bench.MoeAllToAllSingle2D.SingleCall
open VeriTile.Tests.FetchAddObservation (putCellWrites)
open Sender (two)
open private fits from tests.lean.dist.D1SendDrain
open private cleared from tests.lean.dist.D1ProxyProgress
open private init a b from tests.lean.dist.D1Grid

theorem shared_judgment (m : DistState)
    (order : ∀ r : Fin two.W, Assumption.same_rank_current_stream_order (HostBarrier.midStreamUse r.val)) :
    let l := Sender.launch two 1 putCellWrites Sender.ready_shared
    let s := D1Narrow.initial m
    l.reach = .ownRank ∧ DRF l s ∧ CanCompleteFromEveryPrefix l s ∧ Completes l s ∧
    ImplementsAll l s (Post two s) := by
  rw [Sender.launch_shared]
  obtain ⟨reach, _, safe, _, _, extend, live, all⟩ := Grid.grid_correct two 1
    (by decide) fits (by decide) putCellWrites _ (cleared m) order
  exact ⟨reach, safe, extend, live, all⟩

theorem observed_outputs
    (order : ∀ r : Fin two.W, Assumption.same_rank_current_stream_order (HostBarrier.midStreamUse r.val)) :
    let l := Sender.launch two 1 putCellWrites Sender.ready_shared
    ∃ f, Run l (l.initial (D1Narrow.initial init)) D1Narrow.schedule f ∧
      Complete f ∧ ¬ DataRace l f.history ∧ D1Narrow.fired l f ∧
      tensor (W := 2) (H := 2) f.mem "output" 1 (0, 0) = 17 ∧
      tensor (W := 2) (H := 2) f.mem "output" 1 (2, 0) = 43 := by
  obtain ⟨f,run,done,waits,_⟩ := D1Narrow.narrow_run init
  have safe := (shared_judgment init order).2.1 _ f run
  have compact := (D1GridOutput.staged_outputs init _ f run done).1
  refine ⟨f,run,done,safe,waits,?_,?_⟩
  · simpa [tensor, Params.compactLayout, Params.sendOffset, Params.recvOffset, prefixSum,
      two, a, b, init, D1Narrow.cleared, DistState.putCell, HostBarrier.midMarker] using
      compact a b 0 (by decide) ⟨0, by decide⟩
  · simpa [tensor, Params.compactLayout, Params.sendOffset, Params.recvOffset, prefixSum,
      two, a, b, init, D1Narrow.cleared, DistState.putCell, HostBarrier.midMarker] using
      compact b b 0 (by decide) ⟨0, by decide⟩

#axiomsClean shared_judgment
/--
info: Trust assumptions used by shared_judgment:
  same_rank_current_stream_order (semantic source)
  same_rank_stream_join_order (semantic source)
-/
#guard_msgs in
#print_trust_assumptions shared_judgment

#axiomsClean observed_outputs
/--
info: Trust assumptions used by observed_outputs:
  same_rank_current_stream_order (semantic source)
  same_rank_stream_join_order (semantic source)
-/
#guard_msgs in
#print_trust_assumptions observed_outputs

end VeriTile.Tests.D1GridJudgment
