import bench.dist.moe.all_to_all_single_2d.Proofs.MixedSync

/-! #1472. Lift a delivery by queue position. Both packets leave
the middle markers unchanged, regardless of the payload values. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Combined.Mixed
open VeriTile.Dist VeriTile.Triton Layout SingleCall
open Shadow (packet)
open private deliverMemory from VeriTile.Dist.Exec
open private Grid.delivery_copy from bench.dist.moe.all_to_all_single_2d.Proofs.GridReceive
open private routed from bench.dist.moe.all_to_all_single_2d.Proofs.MixedDelivery

variable {p : Params} {rows cols sms : Nat} {w : CellWrites}
  {init : DistState} {cs : Schedule} {f g : Config PC}

private theorem marker_after_delivery {x : Outstanding} {s pid d : Fin p.W} {b : Bump}
    (route : x.transfer = Grid.transfer p s pid d) (live : x.values = none)
    (bound : x.transfer.completion = some b) (m : Machine) (old : Nat) :
    Marked (deliverMemory w m x b old) m.mem := by
  rw [Grid.delivery_copy route live bound]
  intro q region
  apply deliverMemory_sendTransfer_frame
  rintro k _ rfl
  simp [Params.recvCell,recvAddr] at region

/-- Use the mixed launch's own initiation index. The existing source
step gives disjointness against all other outstanding destinations. -/
theorem lift_delivery {j : Nat} {z : Config PC}
    (safe : ∀ d s, Shape p d s rows cols)
    (reach : Run (plug p rows cols (Grid.launch p sms w))
      ((plug p rows cols (Grid.launch p sms w)).initial (Staging.ready p init)) cs g)
    (syn : Sync p.W f g)
    (st : step (plug p rows cols (Grid.launch p sms w)) g (.delivery j) z) :
    ∃ i u, step (Combined.launch p rows cols (Grid.launch p sms w)) f (.delivery i) u ∧
      Sync p.W u z := by
  cases st with
  | @deliver pre post o b old split bound read _ _ access free =>
    have packets := syn.pending
    rw [split,List.map_append,List.map_cons] at packets
    obtain ⟨left,tail,atLeft,before,after⟩ := List.map_eq_append_iff.mp packets
    obtain ⟨x,right,rfl,hit,rest⟩ := List.map_eq_cons_iff.mp after
    have remaining : (left ++ right).map packet = (pre ++ post).map packet := by
      rw [List.map_append,List.map_append,before,rest]
    obtain ⟨s,pid,d,_,route,live⟩ := routed safe reach o (by rw [split]; simp)
    simp only [packet,Prod.mk.injEq] at hit
    obtain ⟨owner,tr,payload⟩ := hit
    let signal : Bump := ⟨.delivered (sendAgentOf s pid), .add, 1, .shmem .release⟩
    have signalEq : b = signal := by
      apply Option.some.inj
      rw [← bound,route]
      rfl
    subst b
    have counter : f.count? (Grid.launch p sms w).initialCount signal.counter = some old := by
      have eq := Log.counter (x := f.toMachine) (y := g.toMachine) syn.log
        (Grid.launch p sms w).initialCount signal.counter (by intro q eq; cases eq)
      exact (congrArg some eq).trans (read rfl)
    have available : ∀ k q m, (k,q,m) ∈ (Event.complete x.transfer).accesses →
        ∀ other ∈ left ++ right, q ∉ other.transfer.dst := by
      intro k q m use other mem
      have inList := List.mem_map_of_mem (f := packet) mem
      rw [remaining] at inList
      obtain ⟨y,hy,eq⟩ := List.mem_map.mp inList
      have same : y.transfer = other.transfer := congrArg (fun a => a.2.1) eq
      rw [← same]
      exact free k q m (tr ▸ use) y hy
    have bound' : x.transfer.completion = some signal := by rw [tr,bound]
    refine ⟨x.start,_,step.deliver (pre := left) (post := right) (o := x)
      (b := signal) (old := old) atLeft bound' (fun _ => counter) ?_
      (fun _ h => by cases h) ?_ available, ?_,remaining,?_,syn.pc⟩
    · rintro prior _ ⟨_,blocking,_⟩
      rw [tr,route] at blocking
      cases blocking
    · rw [owner,tr]
      exact access
    · intro q region
      have leftEq := marker_after_delivery (w := w) (tr.trans route) (payload.trans live)
        bound' f.toMachine old q region
      have rightEq := marker_after_delivery (w := w) route live bound g.toMachine old q region
      exact leftEq.trans ((syn.same q region).trans rightEq.symm)
    · dsimp only
      rw [owner,tr]
      exact syn.log.deliver _ _ _ _

#axiomsClean marker_after_delivery
/--
info: Trust assumptions used by marker_after_delivery:
  none
-/
#guard_msgs in
#print_trust_assumptions marker_after_delivery

#axiomsClean lift_delivery
/--
info: Trust assumptions used by lift_delivery:
  none
-/
#guard_msgs in
#print_trust_assumptions lift_delivery

end VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Combined.Mixed
