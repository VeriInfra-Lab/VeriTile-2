import bench.dist.moe.all_to_all_single_2d.Proofs.StageExecution
import tests.lean.dist.D1StageGrid

/-! D1 #1472. In one execution, a three-route sender waits for its
rank's copy, then both barrier proxies observe all three deliveries.
The last route's first word reaches both output layouts. -/

namespace VeriTile.Tests.D1StageExecution
open VeriTile.Dist VeriTile.Triton
open VeriTile.Bench.MoeAllToAllSingle2D
open Layout StagedPrefix SingleCall
open Staging (book)
open VeriTile.Tests.FetchAddObservation (putCellWrites)
open private five from tests.lean.dist.D1SenderPrelude
open private a b first cap fits initial from tests.lean.dist.D1SenderRoutes
open private init base ranks from tests.lean.dist.D1StageGrid

set_option maxRecDepth 16000
set_option maxHeartbeats 1600000

theorem stage_to_output :
    let l := prepend five base
    init.cell (sendAddr a 20) = .of .bf16 (some 7) ∧
    ∃ ys f, Run l (l.initial init) (ranks.flatMap (rankChoices 2) ++ ys) f ∧ Complete f ∧
      f.history[21]? = some (.issued (sendAgentOf a first)
        ⟨sendAgentOf a first,(book a).acquire,.noValue⟩) ∧
      Grid.Covered five 2 a first f.history (midProxyOf b) ∧
      Grid.Covered five 2 a first f.history (trailProxyOf b) ∧
      (Grid.targets five.W 2 first).length = 3 ∧
      tensor (W := 5) (H := 2) f.mem "recv_buf" b (7,0) = 90 ∧
      tensor (W := 5) (H := 2) f.mem "output" b (6,0) = 90 := by
  have fresh (r : Fin five.W) : (init.cell (book r).word).readAs .nat = some 0 := rfl
  have mid : FreshMidMarkers five.W init := by
    intro r
    change Fin 5 at r
    fin_cases r <;> rfl
  obtain ⟨ys,f,run,done,⟨tail,hist⟩,out,slot,waits⟩ :=
    staged_execution five 2 putCellWrites (by decide) (by decide) fits cap (by decide)
      init fresh mid ranks (by simp [ranks,List.nodup_finRange]) (by simp [ranks])
  obtain ⟨one,two⟩ := waits a first b (by decide)
  refine ⟨rfl,ys,f,run,done,?_,one,two,rfl,?_,?_⟩
  · rw [← hist,List.getElem?_append_left (by decide)]
    rfl
  · simpa [tensor,Params.slottedLayout,Params.sendOffset,prefixSum,five,a,b,init,initial] using
      slot a b 0 (by decide) ⟨0, by decide⟩
  · simpa [tensor,Params.compactLayout,Params.recvOffset,Params.sendOffset,prefixSum,
      five,a,b,init,initial] using out a b 0 (by decide) ⟨0, by decide⟩

#axiomsClean stage_to_output
/--
info: Trust assumptions used by stage_to_output:
  none
-/
#guard_msgs in
#print_trust_assumptions stage_to_output

end VeriTile.Tests.D1StageExecution
