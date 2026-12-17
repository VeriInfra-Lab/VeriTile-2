import bench.dist.moe.all_to_all_single_2d.Proofs.ReceiveExecution
import tests.lean.dist.D1SenderRoutes

/-! #1472. Reverse all 25 receive CTAs, including the empty splits on
rank 2. Rank 1's third route transfers 90 to rank 4, whose output started
at 7. Check the committed middle wait, the worker's acquire and copy,
the slotted word, the compact word and the first untouched output word. -/

namespace VeriTile.Tests.D1ReceiverAgents
open VeriTile.Dist VeriTile.Triton
open VeriTile.Bench.MoeAllToAllSingle2D
open Layout SingleCall Receive.Distributed
open VeriTile.Tests.FetchAddObservation (putCellWrites)
open private five from tests.lean.dist.D1SenderPrelude
open private a b fits cap initial fresh from tests.lean.dist.D1SenderRoutes

set_option maxRecDepth 16000
set_option maxHeartbeats 1600000

private def order := ((List.finRange five.W).product (List.finRange five.W)).reverse

theorem receivers :
    let l := plug five 1024 2 (Sender.launch five 2 putCellWrites (Sender.ready_all five 2 (by decide) fits))
    SoundLaunch l ∧ ∃ cs g, Run l (l.initial (Staging.ready five initial)) cs g ∧
      Complete g ∧ g.pending = [] ∧
      (∃ pre post, g.history = pre ++ order.flatMap (workerHistory five) ++ post ∧
        Event.wait (Grid.meeting false) .ge 5 (.shmem .acquire) ∈
          VeriTile.Dist.HostBarrier.agentEvents (midProxyOf b) pre) ∧
      Occurrence.issued (worker b a) ⟨worker b a,(HostBarrier.midBook b).acquire,.noValue⟩ ∈ g.history ∧
      Occurrence.segment (worker b a) (reads five b a) (writes five b a) ∈ g.history ∧
      g.mem.cell (recvAddr b 14) = .of .bf16 (some 90) ∧
      ((g.mem.cell (outAddr b 12)).readAs .bf16).join.getD 0 = 90 ∧
      g.mem.cell (outAddr b 60) = .of .bf16 (some 7) := by
  obtain ⟨sound,pre,post,g,run,complete,empty,⟨left,right,eq,mid⟩,out⟩ :=
    execute five 2 1024 2 (by decide) (by decide) fits cap (by decide) (by decide)
      (by decide) (by decide) putCellWrites initial fresh order (by decide)
      (by rintro ⟨d,s⟩; simp [order,List.product])
  have hit (e : Occurrence) (he : e ∈ workerHistory five (b,a)) : e ∈ g.history := by
    rw [eq]
    exact List.mem_append_left _ (List.mem_append_right _
      (List.mem_flatMap.mpr ⟨(b,a),by simp [order,List.product],he⟩))
  refine ⟨sound,_,g,run,complete,empty,⟨left,right,eq,?_⟩,hit _ (by simp [workerHistory]),
    hit _ (by simp [workerHistory]),?_,?_,
    out.frame b 60 (by decide)⟩
  · rw [mid]
    simp [Grid.eventsOf,five]
  · have h := out.slot a b 0 (by decide) ⟨0,by decide⟩
    simpa [Params.sendOffset,prefixSum,regAddr,recvAddr,five,a,b,initial] using h
  · have h := out.compact a b 0 (by decide) ⟨0,by decide⟩
    simpa [tensor,Params.compactLayout,Params.recvOffset,Params.sendOffset,prefixSum,
      outAddr,five,a,b,initial] using h


#axiomsClean receivers
/--
info: Trust assumptions used by receivers:
  none
-/
#guard_msgs in
#print_trust_assumptions receivers

end VeriTile.Tests.D1ReceiverAgents
