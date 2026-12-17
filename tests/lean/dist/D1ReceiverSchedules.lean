import bench.dist.moe.all_to_all_single_2d.Proofs.ReceiveShadowPost
import tests.lean.dist.D1ReceiverAgents

/-! #1472. The reverse-order witness is one run. The same answers
are required on *every* completed schedule of this five-rank launch. -/

namespace VeriTile.Tests.D1ReceiverSchedules
open VeriTile.Dist VeriTile.Triton
open VeriTile.Bench.MoeAllToAllSingle2D
open Layout SingleCall Receive.Distributed
open VeriTile.Tests.FetchAddObservation (putCellWrites)
open private five from tests.lean.dist.D1SenderPrelude
open private a b fits cap initial fresh from tests.lean.dist.D1SenderRoutes

set_option maxRecDepth 16000
set_option maxHeartbeats 1600000

private noncomputable def launch5 :=
  plug five 1024 2 (Sender.launch five 2 putCellWrites (Sender.ready_all five 2 (by decide) fits))

theorem any_complete :
    (∃ cs g, Run launch5 (launch5.initial (Staging.ready five initial)) cs g ∧ Complete g ∧
      Occurrence.issued (worker b a) ⟨worker b a,(HostBarrier.midBook b).acquire,.noValue⟩ ∈ g.history) ∧
    ∀ cs g, Run launch5 (launch5.initial (Staging.ready five initial)) cs g → Complete g →
      Event.wait (Grid.meeting false) .ge 5 (.shmem .acquire) ∈
        VeriTile.Dist.HostBarrier.agentEvents (midProxyOf b) g.history ∧
      g.mem.cell (recvAddr b 14) = .of .bf16 (some 90) ∧
      ((g.mem.cell (outAddr b 12)).readAs .bf16).join.getD 0 = 90 ∧
      g.mem.cell (outAddr b 60) = .of .bf16 (some 7) := by
  obtain ⟨_,cs,g,run,done,_,_,acq,_⟩ := D1ReceiverAgents.receivers
  refine ⟨⟨cs,g,run,done,acq⟩,?_⟩
  intro xs f reach complete
  have out := (Shadow.compiled five 2 1024 2 (by decide) (by decide) fits cap (by decide)
    (by decide) (by decide) (by decide) putCellWrites initial fresh).2.2 xs f reach complete
  refine ⟨?_,?_,?_,out.frame b 60 (by decide)⟩
  · unfold launch5 at reach
    rw [Sender.launch_all five 2 putCellWrites (by decide) (by decide) fits] at reach
    have safe := Receive.shapes (p := five) (rows := 1024) (cols := 2) (by decide)
      (by decide) (by decide) (by decide) cap (by decide)
    rw [Shadow.completed safe reach complete b]
    simp [Grid.eventsOf,five]
  · have h := out.slot a b 0 (by decide) ⟨0,by decide⟩
    simpa [Params.sendOffset,prefixSum,regAddr,recvAddr,five,a,b,initial] using h
  · have h := out.compact a b 0 (by decide) ⟨0,by decide⟩
    simpa [tensor,Params.compactLayout,Params.recvOffset,Params.sendOffset,prefixSum,
      outAddr,five,a,b,initial] using h


#axiomsClean any_complete
/--
info: Trust assumptions used by any_complete:
  none
-/
#guard_msgs in
#print_trust_assumptions any_complete

end VeriTile.Tests.D1ReceiverSchedules
