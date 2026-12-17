import bench.dist.moe.all_to_all_single_2d.Proofs.ReceiveFinishTrail
import bench.dist.moe.all_to_all_single_2d.Proofs.ReceiveLiftNetwork
import bench.dist.moe.all_to_all_single_2d.Proofs.ReceiveLiftDelivery
import bench.dist.moe.all_to_all_single_2d.Proofs.ReceiveFinishOne

/-! #1472. Lift extensions to the distributed workers, preserving the
association with their projected state as each worker finishes. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Shadow
open VeriTile.Dist VeriTile.Triton Layout SingleCall
open HostBarrier (midBook midMarker)
open VeriTile.Dist.HostBarrier (agentEvents)
open private chain from bench.dist.moe.all_to_all_single_2d.Proofs.GridSendDrain

variable {p : Params} {rows cols sms : Nat} {w : CellWrites} {d s : Fin p.W}
variable {init : DistState} {cs : Schedule} {f g : Config PC}

open private stays_finished from bench.dist.moe.all_to_all_single_2d.Proofs.GridIssue

theorem lift_run {ys : Schedule} {z : Config PC}
    (reach : Run (Grid.launch p sms w) ((Grid.launch p sms w).initial init) cs g)
    (rel : Rel p.W f g) (path : Run (Grid.launch p sms w) g ys z)
    (ok : ∀ a, Choice.agent a ∈ ys → control p.W a = true) :
    ∃ xs u, Run (plug p rows cols (Grid.launch p sms w)) f xs u ∧ Rel p.W u z := by
  induction path generalizing cs f with
  | nil => exact ⟨[],f,.nil _,rel⟩
  | @cons x v y c xs mv tail ih =>
    have allowed := fun a h => ok a (List.mem_cons_of_mem _ (show Choice.agent a ∈ xs from h))
    have after := chain reach (.cons mv (.nil _))
    cases c with
    | agent a =>
      obtain ⟨u,st,next⟩ := lift_network (rows := rows) (cols := cols) reach rel
        (ok a List.mem_cons_self) mv
      obtain ⟨ts,z,rest,last⟩ := ih after next allowed
      exact ⟨_,z,.cons st rest,last⟩
    | delivery j =>
      obtain ⟨i,u,st,next⟩ := lift_delivery (rows := rows) (cols := cols) reach rel mv
      obtain ⟨ts,z,rest,last⟩ := ih after next allowed
      exact ⟨_,z,.cons st rest,last⟩

def IsWorker (W : Nat) (a : Agent) := ∃ d s : Fin W, a = worker d s

theorem unchanged {ys : Schedule} {z : Config PC}
    (run : Run (plug p rows cols (Grid.launch p sms w))
      ((plug p rows cols (Grid.launch p sms w)).initial init) cs f) (rel : Rel p.W f g)
    (safe : ∀ d s, Shape p d s rows cols)
    (path : Run (plug p rows cols (Grid.launch p sms w)) f ys z)
    (only : Only (IsWorker p.W) ys) : Rel p.W z g := by
  induction path generalizing cs with
  | nil => exact rel
  | cons st _ ih =>
    obtain ⟨a,rfl,d,s,rfl⟩ := only _ List.mem_cons_self
    exact ih (chain run (.cons st (.nil _))) (work run rel safe st)
      (fun c h => only c (List.mem_cons_of_mem _ h))

theorem finish_receivers {us : Schedule}
    (run : Run (plug p rows cols (Grid.launch p sms w))
      ((plug p rows cols (Grid.launch p sms w)).initial init) cs f) (safe : ∀ d s, Shape p d s rows cols)
    (reach : Run (Grid.launch p sms w) ((Grid.launch p sms w).initial init) us g)
    (rel : Rel p.W f g) (fresh : FreshMidMarkers p.W init)
    (empty : g.pending = []) (mid : ∀ d : Fin p.W, g.pc (midProxyOf d) = none) :
    ∃ ys z, Run (plug p rows cols (Grid.launch p sms w)) f ys z ∧ Rel p.W z g ∧
      ∀ d s : Fin p.W, z.pc (worker d s) = none := by
  let tasks := (List.finRange p.W).product (List.finRange p.W)
  have all : ∃ ys z, Run (plug p rows cols (Grid.launch p sms w)) f ys z ∧
      Only (IsWorker p.W) ys ∧ ∀ i ∈ tasks, z.pc (worker i.1 i.2) = none := by
    refine visit tasks (fun z i => z.pc (worker i.1 i.2) = none)
      (fun later _ done => stays_finished later done) ?_
    intro ys z steps only pair
    obtain ⟨d,s⟩ := pair
    have shadow := unchanged run rel safe steps only
    have release : (midBook d).release ∈ agentEvents (midProxyOf d) g.history := by
      obtain ⟨start,prog,noPut⟩ := Grid.observer_plan p sms w false d
      change _ ∈ agentEvents (Grid.observer false d) g.history
      rw [(Grid.proxy_state reach start prog noPut).finish (mid d)]
      simp [Grid.eventsOf]
    have one : (z.mem.cell (midMarker d)).readAs .nat = some 1 := by
      rw [shadow.same _ (by simp [midMarker])]
      exact Grid.marker_released reach fresh d release
    have clear (q : Addr) : ¬ InFlight z.trace q := fun h =>
      Grid.clear_of_empty reach empty q
        ((Match.flight (x := z.toMachine) (y := g.toMachine) shadow.log q).mp h)
    obtain ⟨cs,u,rest,atWorker,retired⟩ := finish_one (chain run steps) safe d s one clear
    exact ⟨cs,u,rest,⟨_,⟨d,s,rfl⟩,atWorker⟩,retired⟩
  obtain ⟨ys,z,path,only,done⟩ := all
  exact ⟨ys,z,path,unchanged run rel safe path only,fun d s => done (d,s) (by simp [tasks,List.product])⟩


#axiomsClean lift_run
/--
info: Trust assumptions used by lift_run:
  none
-/
#guard_msgs in
#print_trust_assumptions lift_run

#axiomsClean unchanged
/--
info: Trust assumptions used by unchanged:
  none
-/
#guard_msgs in
#print_trust_assumptions unchanged

#axiomsClean finish_receivers
/--
info: Trust assumptions used by finish_receivers:
  none
-/
#guard_msgs in
#print_trust_assumptions finish_receivers

end VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Shadow
