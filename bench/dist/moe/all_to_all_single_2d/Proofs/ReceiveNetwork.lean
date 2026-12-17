import bench.dist.moe.all_to_all_single_2d.Proofs.ReceiveWorker

/-! D1 #1472. Keep the exact schedule as the senders retire and
both halves of the middle barrier execute. No aggregate copy is scheduled. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed
open VeriTile.Dist VeriTile.Triton Layout SingleCall
open HostBarrier (midBook midMarker)

variable {p : Params} {rows cols sms : Nat} {w : CellWrites} {d s : Fin p.W}

open Grid
open VeriTile.Dist.HostBarrier (agentEvents)
open private chain from bench.dist.moe.all_to_all_single_2d.Proofs.GridSendDrain
open private stays_finished from bench.dist.moe.all_to_all_single_2d.Proofs.GridIssue
variable {init : DistState} {cs : Schedule} {f : Config PC}

open private issueBudget enabled_sender from bench.dist.moe.all_to_all_single_2d.Proofs.GridIssue

def net (W : Nat) (a : Agent) : Bool :=
  match roleOf W a with
  | some (.send ..) | some (.mid _) => true
  | _ => false

def Network (W : Nat) (xs : Schedule) : Prop :=
  ∀ a, Choice.agent a ∈ xs → net W a = true

theorem Network.join {W : Nat} {xs ys : Schedule} (a : Network W xs) (b : Network W ys) :
    Network W (xs ++ ys) := by
  intro i hi
  exact (List.mem_append.mp hi).elim (a i) (b i)

private theorem collect {I : Type} (xs : List I) (goal : Config PC → I → Prop)
    (stable : ∀ {z ys g}, Run (Grid.launch p sms w) z ys g → ∀ i, goal z i → goal g i)
    (each : ∀ {ys z}, Run (Grid.launch p sms w) f ys z → ∀ i, ∃ zs g,
      Run (Grid.launch p sms w) z zs g ∧ Network p.W zs ∧ goal g i) :
    ∃ ys g, Run (Grid.launch p sms w) f ys g ∧ Network p.W ys ∧ ∀ i ∈ xs, goal g i := by
  induction xs with
  | nil => exact ⟨[],f,.nil _,by simp [Network],by simp⟩
  | cons i xs ih =>
    obtain ⟨ys,z,left,nl,old⟩ := ih
    obtain ⟨zs,g,right,nr,done⟩ := each left i
    refine ⟨_,g,chain left right,nl.join nr,?_⟩
    intro j hj
    rcases List.mem_cons.mp hj with rfl | h
    · exact done
    · exact stable right _ (old _ h)

private theorem retire (run : Run (Grid.launch p sms w) ((Grid.launch p sms w).initial init) cs f)
    (s i : Fin p.W) :
    ∃ ys g, Run (Grid.launch p sms w) f ys g ∧ Network p.W ys ∧ g.pc (sendAgentOf s i) = none := by
  generalize eq : issueBudget (sendAgentOf s i) (planned p s sms i) f = n
  induction n using Nat.strong_induction_on generalizing cs f with
  | h n ih =>
    by_cases live : f.pc (sendAgentOf s i) = none
    · exact ⟨[], f, .nil _,by simp [Network],live⟩
    obtain ⟨u,st,lt⟩ := enabled_sender run s i live
    change _ < issueBudget (sendAgentOf s i) _ f at lt
    rw [eq] at lt
    obtain ⟨ys,g,tail,ok,done⟩ := ih _ lt (chain run (.cons st (.nil _))) rfl
    refine ⟨_,g,.cons st tail,?_,done⟩
    intro a ha
    rcases List.mem_cons.mp ha with h|h
    · rw [Choice.agent.inj h]
      exact show net p.W (sendAgentOf s i) = true by simp [net,roleOf_send]
    · exact ok _ h

theorem issue_packets (cap : p.FitsCapacity)
    (run : Run (Grid.launch p sms w) ((Grid.launch p sms w).initial init) cs f) :
    ∃ xs g, Run (Grid.launch p sms w) f xs g ∧ Network p.W xs ∧ Sent p sms w g := by
  let jobs := (List.finRange p.W).flatMap fun s => (List.finRange p.W).map (Prod.mk s)
  obtain ⟨xs,t,issue,only,allSent⟩ := collect (f := f) jobs
    (fun z i => z.pc (sendAgentOf i.1 i.2) = none)
    (fun rest _ done => stays_finished rest done)
    (fun prior i => retire (chain run prior) i.1 i.2)
  obtain ⟨g,drain,empty,pc,hist⟩ := drain_pending_exact cap (chain run issue)
  have done := chain issue drain
  have reached := chain run done
  refine ⟨_,g,done,only.join (by simp [Network]),empty,?_⟩
  intro s pid
  have halted := allSent (s,pid) (by simp [jobs])
  have seq := sender_finished (chain run issue) s pid halted
  have same : agentEvents (sendAgentOf s pid) g.history = agentEvents (sendAgentOf s pid) t.history := by
    rw [hist]; simp [agentEvents,List.filterMap_map]
  have seq := same.trans seq
  have perm := deliveries_of_issued reached s pid seq empty
  refine ⟨by rw [pc]; exact halted,seq,perm,?_⟩
  rw [counter_exact reached,perm.length_eq]
  simp [planned]

private theorem proxy_only {ys : Schedule} {r : Fin p.W}
    (only : ∀ c ∈ ys, c = .agent (observer false r)) : Network p.W ys := by
  intro a ha
  rw [Choice.agent.inj (only _ ha)]
  simp [net,observer,roleOf_mid]

theorem run_proxies (run : Run (Grid.launch p sms w) ((Grid.launch p sms w).initial init) cs f)
    (sent : Sent p sms w f) (fresh : FreshMidMarkers p.W init) :
    ∃ ys g, Run (Grid.launch p sms w) f ys g ∧ Network p.W ys ∧
      ∀ r : Fin p.W, g.pc (observer false r) = none := by
  let arrived := fun (z : Config PC) (r : Fin p.W) =>
    arrival false ∈ agentEvents (observer false r) z.history
  have ready {us z} (ext : Run (Grid.launch p sms w) f us z) :=
    observer_ready (chain run ext) (sent.stable run ext) fresh false
  have first : ∃ xs m, Run (Grid.launch p sms w) f xs m ∧ Network p.W xs ∧
      ∀ r ∈ List.finRange p.W, arrived m r := by
    refine collect _ arrived (fun rest _ hit => event_stays rest hit) ?_
    intro us z prior r
    obtain ⟨start,prog,noPut⟩ := observer_plan p sms w false r
    have reached := chain run prior
    obtain ⟨ys,g,steps,only,count,_⟩ :=
      proxy_advance reached start prog noPut (throughArrival false p.W sms).length
        (fun _ _ tail _ h t k pc lt => ready (chain prior tail) r h t k pc (.inl lt))
    have plan := proxy_state (chain reached steps) start prog noPut
    have part : throughArrival false p.W sms <+: eventsOf false p.W sms r := ⟨_,rfl⟩
    have cut : throughArrival false p.W sms <+: agentEvents (observer false r) g.history :=
      List.prefix_of_prefix_length_le part plan.pre (by
        rw [count, min_eq_left part.length_le]
        exact le_max_right _ _)
    exact ⟨ys,g,steps,proxy_only (p := p) (r := r) only,cut.mem (by simp [throughArrival])⟩
  obtain ⟨xs,m,mid,nm,all⟩ := first
  have last : ∃ ys g, Run (Grid.launch p sms w) m ys g ∧ Network p.W ys ∧
      ∀ r ∈ List.finRange p.W, g.pc (observer false r) = none := by
    refine collect _ (fun z (r : Fin p.W) => z.pc (observer false r) = none)
      (fun rest _ done => stays_finished rest done) ?_
    intro us z prior r
    obtain ⟨start,prog,noPut⟩ := observer_plan p sms w false r
    obtain ⟨ys,g,steps,only,_,retired⟩ :=
      proxy_advance (chain run (chain mid prior)) start prog noPut
        ((eventsOf false p.W sms r).length + 1)
        (fun _ _ tail _ h t k pc _ => ready (chain mid (chain prior tail)) r h t k pc
          (.inr fun j => event_stays (chain prior tail) (all j (List.mem_finRange j))))
    exact ⟨ys,g,steps,proxy_only (p := p) (r := r) only,retired (Nat.lt_succ_self _)⟩
  obtain ⟨ys,g,steps,ns,done⟩ := last
  exact ⟨_,g,chain mid steps,nm.join ns,fun r => done r (List.mem_finRange r)⟩

#axiomsClean Network.join
/--
info: Trust assumptions used by Network.join:
  none
-/
#guard_msgs in
#print_trust_assumptions Network.join

#axiomsClean collect
/--
info: Trust assumptions used by collect:
  none
-/
#guard_msgs in
#print_trust_assumptions collect

#axiomsClean retire
/--
info: Trust assumptions used by retire:
  none
-/
#guard_msgs in
#print_trust_assumptions retire

#axiomsClean issue_packets
/--
info: Trust assumptions used by issue_packets:
  none
-/
#guard_msgs in
#print_trust_assumptions issue_packets

#axiomsClean proxy_only
/--
info: Trust assumptions used by proxy_only:
  none
-/
#guard_msgs in
#print_trust_assumptions proxy_only

#axiomsClean run_proxies
/--
info: Trust assumptions used by run_proxies:
  none
-/
#guard_msgs in
#print_trust_assumptions run_proxies

end VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed
