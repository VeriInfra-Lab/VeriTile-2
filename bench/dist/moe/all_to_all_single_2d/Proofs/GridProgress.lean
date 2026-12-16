import bench.dist.moe.all_to_all_single_2d.Proofs.GridProxyReady
import bench.dist.moe.all_to_all_single_2d.Proofs.GridProxySweep
import bench.dist.moe.all_to_all_single_2d.Proofs.GridCopyFinish

/-! #1472. Construct a completing continuation of an arbitrary reachable
D1 grid state. No fairness premise or guarantee about physical scheduling. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Grid
open VeriTile.Dist VeriTile.Triton Layout SingleCall
open VeriTile.Dist.HostBarrier (agentEvents)
open HostBarrier (sendAgent midCall midTeam midRound trailCall trailTeam trailRound)
open private chain from bench.dist.moe.all_to_all_single_2d.Proofs.GridSendDrain
open private stays_finished from bench.dist.moe.all_to_all_single_2d.Proofs.GridIssue

variable {p : Params} {sms : Nat} {w : CellWrites} {init : DistState} {cs : Schedule} {f : Config PC}

private theorem finish_roster
    (run : Run (launch p sms w) ((launch p sms w).initial init) cs f)
    (sent : Sent p sms w f) (fresh : FreshMidMarkers p.W init) (trail : Bool) :
    ∃ ys g, Run (launch p sms w) f ys g ∧ ∀ r : Fin p.W, g.pc (observer trail r) = none := by
  apply sweep run trail
  intro us z ext
  exact observer_ready (chain run ext) (sent.stable run ext) fresh trail

/-- Finish sends, deliveries, the middle proxies, copies, and trailing
proxies, retaining any partial work of those agents from the prefix.
This is progress for the model. Interpreting the routes as a physical
launch separately requires a positive SM count. -/
theorem can_complete (cap : p.FitsCapacity) (fresh : FreshMidMarkers p.W init) :
    CanCompleteFromEveryPrefix (launch p sms w) init := by
  intro cs f run
  obtain ⟨xs, s, drain, sent⟩ := send_and_drain cap run
  have atS := chain run drain
  obtain ⟨ys, m, mid, halted⟩ := finish_roster atS sent fresh false
  have atM := chain atS mid
  have released : ∀ r : Fin p.W,
      (HostBarrier.midBook r).release ∈ agentEvents (midProxyOf r) m.history := by
    intro r
    obtain ⟨start, prog, noPut⟩ := observer_plan p sms w false r
    change (HostBarrier.midBook r).release ∈ agentEvents (observer false r) m.history
    rw [(proxy_state atM start prog noPut).finish (halted r)]
    simp [eventsOf]
  obtain ⟨zs, c, copy, copied⟩ := finish_copies atM (sent.stable atS mid) fresh released
  have atC := chain atM copy
  obtain ⟨ts, g, trail, finished⟩ :=
    finish_roster atC (sent.stable atS (chain mid copy)) fresh true
  have afterMid := chain copy trail
  have afterSend := chain mid afterMid
  have last := sent.stable atS afterSend
  refine ⟨_, g, chain drain afterSend, ?_, by simp [last.1]⟩
  intro a
  rcases roleOf_cases (W := p.W) a with ⟨s,i,rfl⟩ | ⟨r,rfl⟩ | ⟨r,rfl⟩ | ⟨r,rfl⟩ | hn
  · exact (last.2 s i).1
  · exact stays_finished afterMid (halted r)
  · exact stays_finished trail (copied r)
  · exact finished r
  · apply stays_finished (chain atS afterSend)
    simp [Launch.initial, launch, withRoutes, start, hn, launch_start_none_of_role p w hn]

#axiomsClean finish_roster
/--
info: Trust assumptions used by finish_roster:
  none
-/
#guard_msgs in
#print_trust_assumptions finish_roster

#axiomsClean can_complete
/--
info: Trust assumptions used by can_complete:
  none
-/
#guard_msgs in
#print_trust_assumptions can_complete

end VeriTile.Bench.MoeAllToAllSingle2D.Grid
