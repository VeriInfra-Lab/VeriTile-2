import bench.dist.moe.all_to_all_single_2d.Proofs.StageReceive
import tests.lean.dist.D1StageExecution

/-! D1 #1472. In a real five-rank history, identify the third target
from a fired wait and read back both ends of the twelve-word route. -/

namespace VeriTile.Tests.D1StagePayload
open VeriTile.Dist VeriTile.Triton
open VeriTile.Bench.MoeAllToAllSingle2D
open Layout StagedPrefix SingleCall
open VeriTile.Tests.FetchAddObservation (putCellWrites)
open private five from tests.lean.dist.D1SenderPrelude
open private a b first fits cap from tests.lean.dist.D1SenderRoutes
open private init base ranks from tests.lean.dist.D1StageGrid

set_option maxRecDepth 16000
set_option maxHeartbeats 1600000

theorem packet :
    let l := prepend five base
    init.cell (recvAddr b 14) = .of .bf16 (some 7) ∧
    ∃ ys f, Run l (l.initial init) (ranks.flatMap (rankChoices 2) ++ ys) f ∧
      Grid.Covered five 2 a first f.history (midProxyOf b) ∧
      f.mem.cell (recvAddr b 14) = .of .bf16 (some 90) ∧
      f.mem.cell (recvAddr b 25) = .of .bf16 (some 7) ∧
      ∀ k < 12, f.mem.cell (recvAddr b (14 + k)) =
        init.cell (regAddr a "input_tensor" (20 + k)) := by
  obtain ⟨_,ys,f,run,_,_,mid,_⟩ := D1StageExecution.stage_to_output
  refine ⟨rfl,ys,f,run,mid,?_⟩
  obtain ⟨_,_,_,_,cover⟩ := mid
  obtain ⟨delivery,issue,_,seen⟩ := cover b (by decide)
  have all := compiled_recv_value (p := five) (sms := 2) (w := putCellWrites)
    (by decide) (by decide) fits (Sender.ready_all five 2 (by decide) fits)
    cap (by decide) run a b first rfl seen
  exact ⟨all 0 (by decide),all 11 (by decide),all⟩

#axiomsClean packet
/--
info: Trust assumptions used by packet:
  none
-/
#guard_msgs in
#print_trust_assumptions packet

end VeriTile.Tests.D1StagePayload
