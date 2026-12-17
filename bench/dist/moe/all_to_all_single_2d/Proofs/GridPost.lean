import bench.dist.moe.all_to_all_single_2d.Proofs.GridCompact

/-! #1472. Functional postcondition for every completed run of the
strided D1 launch. This concerns values, not race freedom. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Grid
open VeriTile.Dist VeriTile.Triton Layout SingleCall
open VeriTile.Dist.HostBarrier (agentEvents)
open HostBarrier (sendAgent midCall midTeam midRound trailCall trailTeam trailRound)
open private chain from bench.dist.moe.all_to_all_single_2d.Proofs.GridSendDrain
open private stays_finished from bench.dist.moe.all_to_all_single_2d.Proofs.GridIssue

variable {p : Params} {sms : Nat} {w : CellWrites} {init : DistState} {cs : Schedule} {f : Config PC}

open HostBarrier (midBook)

/-- Compact and slotted outputs, underlying cells, and the frame
condition for every completed schedule with positive SM count. -/
theorem post (cap : p.FitsCapacity) (width : 0 < p.H) (pos : 0 < sms)
    (run : Run (launch p sms w) ((launch p sms w).initial init) cs f)
    (fresh : FreshMidMarkers p.W init) (done : Complete f) : Post p init f := by
  have released (r : Fin p.W) :
      (midBook r).release ∈ agentEvents (midProxyOf r) f.history := by
    obtain ⟨start, prog, noPut⟩ := observer_plan p sms w false r
    change _ ∈ agentEvents (observer false r) f.history
    rw [(proxy_state run start prog noPut).finish (done.1 _)]
    simp [eventsOf]
  have compact := fun s d => compact_value cap width pos run fresh s d (done.1 _)
  have slotted := fun s d => recv_after_release cap width pos run d (released d) s d
  refine ⟨?_, ?_, compact, slotted, frame width run⟩
  · intro s d i hi j
    change ((f.mem.cell (outAddr d ((p.recvOffset d s + i) * p.H + j.val))).readAs .bf16).join.getD 0 =
      ((init.cell (sendAddr s ((p.sendOffset s d + i) * p.H + j.val))).readAs .bf16).join.getD 0
    rw [compact s d i hi j]
  · intro s d i hi j
    change ((f.mem.cell (recvAddr d ((s.val * p.M + i) * p.H + j.val))).readAs .bf16).join.getD 0 =
      ((init.cell (sendAddr s ((p.sendOffset s d + i) * p.H + j.val))).readAs .bf16).join.getD 0
    rw [slotted s d i hi j]

/-- Every reachable prefix can be extended to the specified outputs.
This does not state the DRF conjunct required for ImplementsAll. -/
theorem extend_to_post (cap : p.FitsCapacity) (width : 0 < p.H) (pos : 0 < sms)
    (run : Run (launch p sms w) ((launch p sms w).initial init) cs f)
    (fresh : FreshMidMarkers p.W init) :
    ∃ suffix g, Run (launch p sms w) f suffix g ∧ Complete g ∧ Post p init g := by
  obtain ⟨suffix, g, ext, done⟩ := can_complete cap fresh cs f run
  exact ⟨suffix, g, ext, done, post cap width pos (chain run ext) fresh done⟩

#axiomsClean post
/--
info: Trust assumptions used by post:
  none
-/
#guard_msgs in
#print_trust_assumptions post

#axiomsClean extend_to_post
/--
info: Trust assumptions used by extend_to_post:
  none
-/
#guard_msgs in
#print_trust_assumptions extend_to_post

end VeriTile.Bench.MoeAllToAllSingle2D.Grid
