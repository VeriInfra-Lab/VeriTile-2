import bench.dist.moe.all_to_all_single_2d.Proofs.ReceiveJudgment
import bench.dist.moe.all_to_all_single_2d.Proofs.ReceiveReceipt
import tests.lean.dist.D1ReceiverProgress

/-! #1472. Rank one sends to rank four via physical sender zero.
Its threshold of three counts a zero-length route. Check the concrete
delivery, proxy wait, worker acquire, copy, ordering and output together. -/

namespace VeriTile.Tests.D1ReceiverRace
open VeriTile.Dist VeriTile.Triton
open VeriTile.Bench.MoeAllToAllSingle2D
open Layout SingleCall Receive.Distributed
open VeriTile.Tests.FetchAddObservation (putCellWrites)
open private five from tests.lean.dist.D1SenderPrelude
open private a b first fits cap initial fresh from tests.lean.dist.D1SenderRoutes
open private launch5 from tests.lean.dist.D1ReceiverSchedules

set_option maxRecDepth 16000
set_option maxHeartbeats 1600000

theorem counted (order : ∀ d s : Fin five.W,
    Assumption.same_rank_current_stream_order (Shadow.midUse d s)) :
    Completes launch5 (Staging.ready five initial) ∧
    ImplementsAll launch5 (Staging.ready five initial) (fun z => Output five initial z.mem) ∧
    ∃ cs g, Run launch5 (launch5.initial (Staging.ready five initial)) cs g ∧
      Complete g ∧ ¬ DataRace launch5 g.history ∧
      Occurrence.issued (worker b a) ⟨worker b a,(HostBarrier.midBook b).acquire,.noValue⟩ ∈ g.history ∧
      ((g.mem.cell (outAddr b 12)).readAs .bf16).join.getD 0 = 90 ∧
      ∃ i iw j ticket, i < iw ∧ iw < j ∧
        g.history[i]? = some (.delivered (sendAgentOf a first) (Grid.transfer five a 0 b) ticket) ∧
        g.history[iw]? = some (.issued (midProxyOf b) ⟨midProxyOf b,
          .wait (.delivered (sendAgentOf a first)) .ge 3 (.shmem .acquire),.noValue⟩) ∧
        g.history[j]? = some (.segment (worker b a) (reads five b a) (writes five b a)) ∧
        CountingEdge launch5 g.history (recvAddr b 14) i iw ∧
        HB launch5 g.history (recvAddr b 14) i j := by
  obtain ⟨_,_,done,impl⟩ := Shadow.correct five 2 1024 2 (by decide) (by decide)
    fits cap (by decide) (by decide) (by decide) (by decide) putCellWrites initial fresh order
  obtain ⟨_,cs,g,run,endRun,_,_,acq,copy,_,value,_⟩ := D1ReceiverAgents.receivers
  refine ⟨done,impl,cs,g,run,endRun,impl.1.2.1 cs g run,acq,value,?_⟩
  unfold launch5
  rw [Sender.launch_all five 2 putCellWrites (by decide) (by decide) fits] at run ⊢
  obtain ⟨j,hj⟩ := List.mem_iff_getElem?.mp copy
  have hf : FreshMidMarkers five.W (Staging.ready five initial) := by
    intro r
    unfold Staging.ready
    rw [Staging.frame]
    · exact fresh r
    · rintro i _ ⟨k,_,he⟩
      have := congrArg Addr.region he
      simp [HostBarrier.midMarker,sendAddr] at this
  have safe := Receive.shapes (p := five) (rows := 1024) (cols := 2)
    (by decide) (by decide) (by decide) (by decide) cap (by decide)
  obtain ⟨i,iw,ticket,lt,lt',del,wait,edge,hb⟩ :=
    Shadow.receipt safe (by decide) hf order run (pid := first) (q := recvAddr b 14)
      (by decide) ⟨0,0,by decide,by decide,rfl⟩ hj
  exact ⟨i,iw,j,ticket,lt,lt',del,wait,hj,edge,hb⟩

#axiomsClean counted
/--
info: Trust assumptions used by counted:
  same_rank_current_stream_order (semantic source)
-/
#guard_msgs in
#print_trust_assumptions counted

end VeriTile.Tests.D1ReceiverRace
