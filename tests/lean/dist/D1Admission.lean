import bench.dist.moe.all_to_all_single_2d.Proofs.MixedAdmittedCall
import tests.lean.dist.D1MixedRace
import tests.lean.dist.D1ReceiverRace

/-! #1472. Both host calls are admitted in the five-rank client.
The threshold-three physical sender wait fires on both proxies. -/

namespace VeriTile.Tests.D1Admission
open VeriTile.Dist VeriTile.Triton
open VeriTile.Bench.MoeAllToAllSingle2D
open Layout StagedPrefix SingleCall Receive.Distributed Combined.Mixed
open Staging (book)
open VeriTile.Dist.HostBarrier (agentEvents)
open VeriTile.Tests.FetchAddObservation (putCellWrites)
open private five from tests.lean.dist.D1SenderPrelude
open private a b first cap fits initial fresh from tests.lean.dist.D1SenderRoutes
open private init base from tests.lean.dist.D1StageGrid
open private waitB from tests.lean.dist.D1ReceiverProgress
open private launch5 from tests.lean.dist.D1ReceiverSchedules

set_option maxRecDepth 16000
set_option maxHeartbeats 1600000

private abbrev threshold := Event.wait (.delivered (sendAgentOf a first)) .ge 3 (.shmem .acquire)

theorem received (order : ∀ d s : Fin five.W,
    Assumption.same_rank_current_stream_order (Shadow.midUse d s)) :
    AdmittedCall five 2 launch5 (Staging.ready five initial) initial ∧
    ∃ cs g, Run launch5 (launch5.initial (Staging.ready five initial)) cs g ∧
      Complete g ∧ Both five.W 2 launch5 g.history b ∧
      Occurrence.issued (midProxyOf b) ⟨midProxyOf b,threshold,.noValue⟩ ∈ g.history ∧
      ((g.mem.cell (outAddr b 12)).readAs .bf16).join.getD 0 = 90 := by
  have all := receiver_correct five 2 1024 2 putCellWrites (by decide) (by decide)
    fits cap (by decide) (by decide) (by decide) (by decide) initial fresh order
  obtain ⟨_,_,cs,g,run,done,_,_,value,_,_,_,_,_,_,_,wait,_⟩ := D1ReceiverRace.counted order
  exact ⟨all,cs,g,run,done,all.2.2.2.2 cs g run b,List.mem_of_getElem? wait,value⟩

theorem combined
    (stage : ∀ r i : Fin five.W, i.val < 2 →
      Assumption.same_rank_current_stream_order (Staging.handoff r i))
    (order : ∀ d s : Fin five.W, Assumption.same_rank_current_stream_order (Shadow.midUse d s)) :
    let l := Combined.launch five 1024 2 base
    AdmittedCall five 2 l init init ∧
    ∃ cs g, Run l (l.initial init) cs g ∧ Complete g ∧ Both five.W 2 l g.history b ∧
      threshold ∈ agentEvents (midProxyOf b) g.history ∧
      threshold ∈ agentEvents (trailProxyOf b) g.history ∧
      Occurrence.issued (worker b a) waitB ∈ g.history ∧
      g.mem.cell (recvAddr b 14) = .of .bf16 (some 90) := by
  intro l
  have zero (r : Fin five.W) : (init.cell (book r).word).readAs .nat = some 0 := rfl
  have mid : FreshMidMarkers five.W init := by
    intro r
    change Fin 5 at r
    fin_cases r <;> rfl
  have all := combined_correct five 2 1024 2 putCellWrites (by decide) (by decide)
    fits cap (by decide) (by decide) (by decide) (by decide) init zero mid stage order
  obtain ⟨_,z,ys,g,start,_,_,_,tail,done,_,_,workerWait,slot,_⟩ := D1MixedRace.both_first stage order
  have run := run_then start tail
  refine ⟨all,_,g,run,done,all.2.2.2.2 _ g run b,?_,?_,workerWait,slot⟩
  all_goals
    unfold base at run
    rw [Sender.launch_all five 2 putCellWrites (by decide) (by decide) fits] at run
    obtain ⟨m,t⟩ := plans (Receive.shapes (by decide) (by decide) (by decide) (by decide)
      cap (by decide)) (fun r => zero r) run done b
    first | rw [m] | rw [t]
    exact List.mem_of_getElem? (i := 2) rfl

#axiomsClean received
/--
info: Trust assumptions used by received:
  same_rank_current_stream_order (semantic source)
  same_rank_stream_join_order (semantic source)
-/
#guard_msgs in
#print_trust_assumptions received

#axiomsClean combined
/--
info: Trust assumptions used by combined:
  same_rank_current_stream_order (semantic source)
  same_rank_stream_join_order (semantic source)
-/
#guard_msgs in
#print_trust_assumptions combined

end VeriTile.Tests.D1Admission
