import bench.dist.moe.all_to_all_single_2d.Proofs.StageAllDeliveries
import tests.lean.dist.D1StageExecution

/-! D1 #1472. Exercise the all-prefix theorem at a real delivery in
the five-rank run. The third destination has a nonempty payload. -/

namespace VeriTile.Tests.D1StageOverlap
open VeriTile.Dist VeriTile.Triton
open VeriTile.Bench.MoeAllToAllSingle2D
open Layout StagedPrefix SingleCall
open Staging (book handoff)
open VeriTile.Tests.FetchAddObservation (putCellWrites)
open private five from tests.lean.dist.D1SenderPrelude
open private a b first fits from tests.lean.dist.D1SenderRoutes
open private init base ranks from tests.lean.dist.D1StageGrid

set_option maxRecDepth 16000
set_option maxHeartbeats 1600000

theorem third_route (order : Assumption.same_rank_current_stream_order (handoff a first)) :
    let l := prepend five base
    let t := Grid.transfer five a first b
    t.src.length = 12 ∧ t.src.head? = some (sendAddr a 20) ∧
    ∃ ys f, Run l (l.initial init) (ranks.flatMap (rankChoices 2) ++ ys) f ∧ Complete f ∧
      tensor (W := 5) (H := 2) f.mem "output" b (6,0) = 90 ∧
      ∃ stage rel acq issue delivery,
        Cuts five a first t f.history stage rel acq issue delivery ∧
        HB l f.history (sendAddr a 20) stage delivery := by
  obtain ⟨_,ys,f,run,done,_,⟨_,_,_,_,cover⟩,_,_,_,out⟩ := D1StageExecution.stage_to_output
  obtain ⟨delivery,issue,_,seen⟩ := cover b (by decide)
  obtain ⟨stage,rel,acq,cuts,hb⟩ := compiled_delivery_order
    (p := five) (sms := 2) (w := putCellWrites) (s := a) (pid := first)
    (by decide) (by decide) fits (Sender.ready_all five 2 (by decide) fits)
    run seen rfl order
  exact ⟨rfl,rfl,ys,f,run,done,out,stage,rel,acq,issue,delivery,cuts,hb _⟩

#axiomsClean third_route
/--
info: Trust assumptions used by third_route:
  same_rank_current_stream_order (semantic source)
-/
#guard_msgs in
#print_trust_assumptions third_route

end VeriTile.Tests.D1StageOverlap
