import bench.dist.moe.all_to_all_single_2d.Proofs.GridFrame

/-! D1 (#1472). At every reachable prefix after a grid put has arrived,
its receiving cells contain the original source words. The physical
issuer changes the completion counter, not the copied addresses. -/
namespace VeriTile.Bench.MoeAllToAllSingle2D.Grid
open VeriTile.Dist Layout SingleCall
open HostBarrier (sendAgent)
open private deliverMemory from VeriTile.Dist.Exec
open private append_step from bench.dist.moe.all_to_all_single_2d.Proofs.GridMarkers

variable {p : Params} {sms : Nat} {w : CellWrites} {init : DistState}
  {cs : Schedule} {f : Config PC}

/-- A delivery counter has no word address. With no snapshot, the copy
therefore agrees with the single-route memory update. -/
private theorem delivery_copy {s d : Fin p.W} {i : Nat} {o : Outstanding} {b : Bump}
    (route : o.transfer = transfer p s i d) (live : o.values = none)
    (bound : o.transfer.completion = some b) (m : Machine) (old : Nat) :
    deliverMemory w m o b old =
    deliverMemory w m ⟨sendAgentOf s d, sendTransfer p s d, o.start, none⟩
      ⟨.delivered (sendAgentOf s d), .add, 1, .shmem .release⟩ old := by
  obtain ⟨owner,tr,ticket,values⟩ := o
  dsimp only at route live bound
  subst tr values
  cases bound
  rfl

private theorem receive_delivery (cap : p.FitsCapacity) (width : 0 < p.H)
    (run : Run (launch p sms w) ((launch p sms w).initial init) cs f)
    (s d i : Fin p.W) (k : Nat) (hk : k < p.count s d * p.H)
    (source : f.mem.cell (p.sendCell s d k) = init.cell (p.sendCell s d k))
    (prior : transfer p s i d ∈ deliveries (sendAgent s i) f.history →
      f.mem.cell (p.recvCell s d k) = init.cell (p.sendCell s d k))
    {o : Outstanding} {b : Bump} (ho : o ∈ f.pending) (bound : o.transfer.completion = some b)
    (old : Nat) (hit : transfer p s i d ∈ deliveries (sendAgent s i)
      (f.history ++ [.delivered o.owner o.transfer o.start])) :
    (deliverMemory w f.toMachine o b old).cell (p.recvCell s d k) = init.cell (p.sendCell s d k) := by
  obtain ⟨src,pid,dst,_,_,route⟩ := pending_route run o ho
  rw [delivery_copy route (pending_values run o ho) bound]
  have here : p.recvCell s d k ∈ (transfer p s i d).dst :=
    List.mem_map_of_mem (f := p.recvCell s d) (List.mem_range.mpr hk)
  by_cases touched : p.recvCell s d k ∈ (transfer p src pid dst).dst
  · obtain ⟨rfl,rfl⟩ := transfer_route_of_dst cap here touched
    rw [deliverMemory_sendTransfer_hit p cap width _ _ _ _ _ _ hk]
    exact source
  · have away : ∀ j < p.count src dst * p.H, p.recvCell s d k ≠ p.recvCell src dst j := by
      intro j hj eq
      apply touched
      rw [eq]
      exact List.mem_map_of_mem (f := p.recvCell src dst) (List.mem_range.mpr hj)
    rw [deliverMemory_sendTransfer_frame p _ _ _ _ _ _ away]
    apply prior
    simp only [deliveries, List.filterMap_append, List.mem_append] at hit
    rcases hit with earlier | last
    · exact earlier
    by_cases own : o.owner = sendAgent s i <;> simp [own] at last
    rw [last, route] at here
    exact (touched here).elim

private theorem agent_deliveries {l : Launch PC} {a : Agent} {g : Config PC}
    (mv : step l f (.agent a) g) (issuer : Agent) :
    deliveries issuer g.history = deliveries issuer f.history := by
  cases mv with
  | segment => simp [deliveries]
  | fire _ _ events =>
    have keep {m z xs vs} (grp : FireGroup l a m xs z vs) :
        deliveries issuer z.history = deliveries issuer m.history := by
      induction grp with
      | nil => rfl
      | cons _ _ _ _ _ ih => simpa [deliveries] using ih
    exact keep events

/-- A delivered cell holds its original source value at every later prefix,
without a prerequisite on the other issuers, barriers or copies.
The in-range cell distinguishes routes even if empty descriptors coincide. -/
theorem recv_value (cap : p.FitsCapacity) (width : 0 < p.H)
    (run : Run (launch p sms w) ((launch p sms w).initial init) cs f)
    (s d i : Fin p.W) (hit : transfer p s i d ∈ deliveries (sendAgent s i) f.history)
    (k : Nat) (hk : k < p.count s d * p.H) :
    f.mem.cell (p.recvCell s d k) = init.cell (p.sendCell s d k) := by
  let l := launch p sms w
  let correct (u : Config PC) := transfer p s i d ∈ deliveries (sendAgent s i) u.history →
    u.mem.cell (p.recvCell s d k) = init.cell (p.sendCell s d k)
  have one {u v c xs} (pre : Run l (l.initial init) xs u) (mv : step l u c v)
      (before : correct u) : correct v := by
    intro member
    cases c with
    | agent a =>
      rw [agent_deliveries mv] at member
      exact (agent_recv_frame width pre mv d (s.val * p.M * p.H + k)).trans (before member)
    | delivery tk =>
      cases mv with
      | @deliver front back o b old pending bound =>
        have src := send_value width pre s (p.sendOffset s d * p.H + k)
        exact receive_delivery cap width pre s d i k hk src before
          (o := o) (by simp [pending]) bound old member
  have go {u v xs ys} (tail : Run l u ys v) (pre : Run l (l.initial init) xs u) :
      correct u → correct v := by
    induction tail generalizing xs with
    | nil => exact id
    | cons st _ ih => exact fun before => ih (append_step pre st) (one pre st before)
  exact go run (.nil _) (by simp [correct, Launch.initial, deliveries]) hit

#axiomsClean delivery_copy
/--
info: Trust assumptions used by delivery_copy:
  none
-/
#guard_msgs in
#print_trust_assumptions delivery_copy

#axiomsClean receive_delivery
/--
info: Trust assumptions used by receive_delivery:
  none
-/
#guard_msgs in
#print_trust_assumptions receive_delivery

#axiomsClean agent_deliveries
/--
info: Trust assumptions used by agent_deliveries:
  none
-/
#guard_msgs in
#print_trust_assumptions agent_deliveries

#axiomsClean recv_value
/--
info: Trust assumptions used by recv_value:
  none
-/
#guard_msgs in
#print_trust_assumptions recv_value

end VeriTile.Bench.MoeAllToAllSingle2D.Grid
