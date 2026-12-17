import bench.dist.moe.all_to_all_single_2d.Proofs.StageSuffix
import tests.lean.dist.D1StageGrid

/-! D1 #1472. Run through the rank-ordered cut, rule out stale
delivery choices and extend to an actual completed continuation. -/

namespace VeriTile.Tests.D1StageSuffix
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

theorem all_after_thirty :
    let l := prepend five base
    ∃ cut, Run l (l.initial init) (ranks.flatMap (rankChoices 2)) cut ∧
      cut.history.length = 30 ∧
      (∀ cs f, Run l cut cs f → Choice.delivery 29 ∉ cs ∧
        ∃ ys g, Run l f ys g ∧ Complete g) ∧
      ∃ cs f, Run l cut cs f ∧ Complete f ∧
        Grid.Covered five 2 a first f.history (midProxyOf b) ∧
        Grid.Covered five 2 a first f.history (trailProxyOf b) ∧
        tensor (W := 5) (H := 2) f.mem "recv_buf" b (7,0) = 90 ∧
        tensor (W := 5) (H := 2) f.mem "output" b (6,0) = 90 := by
  have fresh (r : Fin five.W) : (init.cell (book r).word).readAs .nat = some 0 := rfl
  have mid : FreshMidMarkers five.W init := by
    intro r
    change Fin 5 at r
    fin_cases r <;> rfl
  obtain ⟨cut,run,hist,any⟩ :=
    all_suffixes five 2 putCellWrites (by decide) (by decide) fits cap (by decide)
      init fresh mid ranks (by simp [ranks,List.nodup_finRange]) (by simp [ranks])
  have n : cut.history.length = 30 := by rw [hist]; rfl
  refine ⟨cut,run,n,?_,?_⟩
  · intro cs f suffix
    obtain ⟨tickets,more,_⟩ := any cs f suffix
    exact ⟨fun h => (by omega : ¬ cut.history.length ≤ 29) (tickets 29 h),more⟩
  · obtain ⟨cs,f,suffix,done⟩ := (any [] cut (.nil _)).2.1
    obtain ⟨out,slot,waits⟩ := (any cs f suffix).2.2 done
    obtain ⟨one,two⟩ := waits a first b (by decide)
    refine ⟨cs,f,suffix,done,one,two,?_,?_⟩
    · simpa [tensor,Params.slottedLayout,Params.sendOffset,prefixSum,five,a,b,init,initial] using
        slot a b 0 (by decide) ⟨0, by decide⟩
    · simpa [tensor,Params.compactLayout,Params.recvOffset,Params.sendOffset,prefixSum,
        five,a,b,init,initial] using out a b 0 (by decide) ⟨0, by decide⟩

#axiomsClean all_after_thirty
/--
info: Trust assumptions used by all_after_thirty:
  none
-/
#guard_msgs in
#print_trust_assumptions all_after_thirty

end VeriTile.Tests.D1StageSuffix
