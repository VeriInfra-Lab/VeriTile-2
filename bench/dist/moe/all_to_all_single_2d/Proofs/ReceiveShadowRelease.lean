import bench.dist.moe.all_to_all_single_2d.Proofs.ReceiveProjection

/-! #1472. A released middle marker in any concrete prefix witnesses
all routes in its projection. Transfer the original payload back to the
concrete receive slots, even when other receivers have already run. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Shadow
open VeriTile.Dist VeriTile.Triton Layout SingleCall
open HostBarrier (midBook midMarker)
open VeriTile.Dist.HostBarrier (agentEvents)
open private chain from bench.dist.moe.all_to_all_single_2d.Proofs.GridSendDrain

variable {p : Params} {rows cols sms : Nat} {w : CellWrites} {d s : Fin p.W}
variable {init : DistState} {cs : Schedule} {f g : Config PC}

theorem Match.events {h k : History} {W : Nat} (m : Match W h k) {a : Agent}
    (ctrl : control W a = true) : agentEvents a h = agentEvents a k := by
  have ne (d s : Fin W) : worker d s ≠ a := by
    rintro rfl
    simp [control,role_worker] at ctrl
  induction m with
  | nil => rfl
  | keep m x ih =>
    unfold agentEvents at *
    simp only [List.filterMap_append,ih]
  | deliver m x t i j ih =>
    unfold agentEvents at *
    simp [ih]
  | work m d s r v ih =>
    unfold agentEvents at *
    simp [ih]
  | wait m d s ih =>
    unfold agentEvents at *
    simp [ih,ne]

theorem marker (safe : ∀ d s, Shape p d s rows cols)
    (run : Run (plug p rows cols (Grid.launch p sms w))
      ((plug p rows cols (Grid.launch p sms w)).initial init) cs f)
    (fresh : FreshMidMarkers p.W init) (d : Fin p.W) {n : Nat}
    (value : (f.mem.cell (midMarker d)).readAs .nat = some n) (one : 1 ≤ n) :
    (midBook d).release ∈ agentEvents (midProxyOf d) f.history := by
  obtain ⟨ys,z,reach,rel⟩ := project safe run
  rw [rel.log.events (by simp [control,roleOf_mid])]
  by_contra none
  rw [rel.same _ (by simp [midMarker]), Grid.marker_fresh reach fresh d none] at value
  cases value
  omega

theorem released (cap : p.FitsCapacity) (width : 0 < p.H) (pos : 0 < sms)
    (safe : ∀ d s, Shape p d s rows cols)
    (run : Run (plug p rows cols (Grid.launch p sms w))
      ((plug p rows cols (Grid.launch p sms w)).initial init) cs f) (r : Fin p.W)
    (seen : (midBook r).release ∈ agentEvents (midProxyOf r) f.history)
    (s d : Fin p.W) (i : Nat) (hi : i < p.count s d) (j : Fin p.H) :
    f.mem.cell (recvAddr d ((s.val * p.M + i) * p.H + j.val)) =
      init.cell (sendAddr s ((p.sendOffset s d + i) * p.H + j.val)) := by
  obtain ⟨ys,z,reach,rel⟩ := project safe run
  rw [rel.log.events (by simp [control,roleOf_mid])] at seen
  rw [rel.same _ (by simp [recvAddr])]
  exact Grid.recv_after_release cap width pos reach r seen s d i hi j

theorem completed (safe : ∀ d s, Shape p d s rows cols)
    (run : Run (plug p rows cols (Grid.launch p sms w))
      ((plug p rows cols (Grid.launch p sms w)).initial init) cs f) (done : Complete f)
    (d : Fin p.W) :
    agentEvents (midProxyOf d) f.history = Grid.eventsOf false p.W sms d := by
  obtain ⟨ys,z,reach,rel⟩ := project safe run
  have ctrl : control p.W (midProxyOf d) = true := by simp [control,roleOf_mid]
  rw [rel.log.events ctrl]
  obtain ⟨start,prog,noPut⟩ := Grid.observer_plan p sms w false d
  exact (Grid.proxy_state reach start prog noPut).finish ((rel.pc _ ctrl).symm.trans (done.1 _))


#axiomsClean Match.events
/--
info: Trust assumptions used by Match.events:
  none
-/
#guard_msgs in
#print_trust_assumptions Match.events

#axiomsClean marker
/--
info: Trust assumptions used by marker:
  none
-/
#guard_msgs in
#print_trust_assumptions marker

#axiomsClean released
/--
info: Trust assumptions used by released:
  none
-/
#guard_msgs in
#print_trust_assumptions released

#axiomsClean completed
/--
info: Trust assumptions used by completed:
  none
-/
#guard_msgs in
#print_trust_assumptions completed

end VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Shadow
