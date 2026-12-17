import bench.dist.moe.all_to_all_single_2d.Proofs.ReceiveTransport

/-! #1472. Transfer the completed send phase and the actual middle
barrier history to the launch with distinct receive workers. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed
open VeriTile.Dist VeriTile.Triton Layout SingleCall
open HostBarrier (midBook midMarker)

variable {p : Params} {rows cols sms : Nat} {w : CellWrites} {d s : Fin p.W}

open Grid
open VeriTile.Dist.HostBarrier (agentEvents)
open private chain from bench.dist.moe.all_to_all_single_2d.Proofs.GridSendDrain
open private stays_finished from bench.dist.moe.all_to_all_single_2d.Proofs.GridIssue
variable {init : DistState} {cs : Schedule} {f : Config PC}


structure Ready (p : Params) (sms : Nat) (w : CellWrites) (init : DistState) (f : Config PC) : Prop where
  pending : f.pending = []
  clear : ∀ q, ¬ InFlight f.trace q
  count : ∀ s i : Fin p.W, f.count? (Grid.launch p sms w).initialCount
    (.delivered (sendAgentOf s i)) = some (targets p.W sms i).length
  one : ∀ d : Fin p.W, (f.mem.cell (midMarker d)).readAs .nat = some 1
  mid : ∀ d : Fin p.W, agentEvents (midProxyOf d) f.history = eventsOf false p.W sms d
  workerPC : ∀ d s : Fin p.W, f.pc (worker d s) = some (.ready .copyAcquire)
  trailPC : ∀ d : Fin p.W, f.pc (trailProxyOf d) = some (.ready (.proxy 0))
  other : ∀ a, (∀ d s : Fin p.W, a ≠ worker d s) →
    (∀ d : Fin p.W, a ≠ trailProxyOf d) → f.pc a = none
  slot : ∀ s d : Fin p.W, ∀ i < p.count s d, ∀ j : Fin p.H,
    f.mem.cell (recvAddr d ((s.val * p.M + i) * p.H + j.val)) =
      init.cell (sendAddr s ((p.sendOffset s d + i) * p.H + j.val))
  frame : ∀ q : Addr, (∀ s d : Fin p.W, ∀ k < p.count s d * p.H, q ≠ p.recvCell s d k) →
    (∀ d s : Fin p.W, ∀ i < p.count s d, ∀ j < p.H, q ≠ outAddr d ((p.recvOffset d s + i) * p.H + j)) →
    (∀ r : Fin p.W, q ≠ midMarker r) → f.mem.cell q = init.cell q

private theorem parked_other (last : Sent p sms w f)
    (halted : ∀ d : Fin p.W, f.pc (observer false d) = none)
    (a : Agent) (nw : ∀ d s : Fin p.W, a ≠ worker d s)
    (nt : ∀ d : Fin p.W, a ≠ trailProxyOf d) :
    (park p rows cols (Grid.launch p sms w) f).pc a = none := by
  have no : decode p.W a = none := by
    cases e : decode p.W a with
    | none => rfl
    | some pair => exact (nw pair.1 pair.2 (of_decode e)).elim
  rcases roleOf_cases (W := p.W) a with ⟨s,i,rfl⟩ | ⟨r,rfl⟩ | ⟨r,rfl⟩ | ⟨r,rfl⟩ | hn
  · simp only [park,net,roleOf_send,if_true]
    exact (last.2 s i).1
  · simp only [park,net,roleOf_mid,if_true]
    exact halted r
  · simp [park,net,plug,no,roleOf_copy]
  · exact (nt r rfl).elim
  · simp [park,net,plug,no,hn,Grid.launch,withRoutes,start,launch_start_none_of_role p w hn]

theorem network_ready (rows cols : Nat) (cap : p.FitsCapacity) (width : 0 < p.H)
    (pos : 0 < sms) (fresh : FreshMidMarkers p.W init) (w : CellWrites) :
    let l := plug p rows cols (Grid.launch p sms w)
    ∃ cs f, Run l (l.initial init) cs f ∧ Ready p sms w init f := by
  let l := Grid.launch p sms w
  have first : Run l (l.initial init) [] (l.initial init) := .nil _
  obtain ⟨xs,s,drain,ns,sent⟩ := issue_packets cap first
  obtain ⟨ys,m,mid,nm,halted⟩ := run_proxies drain sent fresh
  have reach := chain drain mid
  have last := sent.stable drain mid
  have seq (r : Fin p.W) :
      agentEvents (midProxyOf r) m.history = eventsOf false p.W sms r := by
    obtain ⟨start,prog,noPut⟩ := observer_plan p sms w false r
    exact (proxy_state reach start prog noPut).finish (halted r)
  have released (r : Fin p.W) : (midBook r).release ∈ agentEvents (midProxyOf r) m.history := by
    rw [seq]
    simp [eventsOf]
  refine ⟨_,_,network_run (rows := rows) (cols := cols) reach (ns.join nm),
    last.1,clear_of_empty (f := m) reach last.1,fun s i => (last.2 s i).2.2.2,
    fun d => marker_released (f := m) reach fresh d (released d),seq,fun _ _ => park_worker,?_,
    parked_other last halted,fun s d => recv_after_release cap width pos (f := m) reach d (released d) s d,
    Grid.frame (f := m) width reach⟩
  intro d
  have beginTrail : (Grid.launch p sms w).start (trailProxyOf d) = some (.proxy 0) := (observer_plan p sms w true d).1
  simp [park,net,plug,roleOf_trail,decode_none (roleOf_trail d),beginTrail]


#axiomsClean parked_other
/--
info: Trust assumptions used by parked_other:
  none
-/
#guard_msgs in
#print_trust_assumptions parked_other

#axiomsClean network_ready
/--
info: Trust assumptions used by network_ready:
  none
-/
#guard_msgs in
#print_trust_assumptions network_ready

end VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed
