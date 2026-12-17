import bench.dist.moe.all_to_all_single_2d.Proofs.StageExecution

/-! D1 #1472. Every staged-grid completion has a physical sender and a
matching earlier initiation. The initiation index distinguishes repeated
descriptors even when their source and destination lists are empty. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.StagedPrefix
open VeriTile.Dist VeriTile.Triton Layout SingleCall
open HostBarrier (midCall midTeam midRound trailCall trailTeam trailRound)
open private singleton plan_aux from bench.dist.moe.all_to_all_single_2d.Proofs.GridAdmission
open private no_proxy_put from bench.dist.moe.all_to_all_single_2d.Proofs.GridDrain

variable {p : Params} {sms : Nat} {w : CellWrites} {m : DistState} {cs : Schedule} {f : Config PC}

private theorem sent_from_list {a i : Nat} {ds : List Transfer} {pc : PC} {σ h t k tr}
    (eq : (Grid.sender a i ds).next pc σ = .emitGroup h t k)
    (ev : h.event = .initiate tr) : tr ∈ ds := by
  unfold Grid.sender at eq
  split at eq
  · cases eq
  · cases pc <;> cases eq
    cases ev
    exact List.mem_singleton_self _
  · cases pc <;> simp only [proxyProgram] at eq <;> try contradiction
    split at eq
    · rename_i hit
      cases eq
      have mem := List.mem_of_getElem? hit
      dsimp only at ev
      rw [ev] at mem
      obtain ⟨_,inside,same⟩ := List.mem_map.mp mem
      exact Event.initiate.inj same ▸ inside
    · contradiction

/-- Staging only adds a marker and its wait. All outstanding transfers
still belong to a sender's strided plan, even before other ranks stage. -/
theorem staged_pending_route
    (run : Run (prepend p (Grid.launch p sms w)) ((prepend p (Grid.launch p sms w)).initial m) cs f)
    (o : Outstanding) (ho : o ∈ f.pending) :
    ∃ s pid d : Fin p.W, o.owner = sendAgentOf s pid ∧ o.transfer = Grid.transfer p s pid d := by
  obtain ⟨a, pc, σ, h, t, k, eq, x, hx, own, ev⟩ := run.pending_within o ho
  simp only [prepend] at eq
  split at eq
  · cases eq
    obtain rfl := List.mem_singleton.mp hx
    cases ev
  · cases eq
    obtain rfl := List.mem_singleton.mp hx
    cases ev
  obtain ⟨actor,rfl⟩ := singleton eq
  obtain rfl := List.mem_singleton.mp hx
  have owner : o.owner = a := own.symm.trans actor
  simp only [Grid.launch, Grid.withRoutes, Grid.program] at eq
  rcases roleOf_cases (W := p.W) a with ⟨s,i,rfl⟩ | ⟨r,rfl⟩ | ⟨r,rfl⟩ | ⟨r,rfl⟩ | hn
  · simp only [roleOf_send] at eq
    obtain ⟨d,_,same⟩ := List.mem_map.mp (sent_from_list eq ev)
    exact ⟨s,i,d,owner,same.symm⟩
  · simp only [roleOf_mid] at eq
    exfalso
    apply no_proxy_put eq ev
    apply (plan_aux (midCall r 0) (midTeam p.W 0) (Grid.issued p.W sms) midRound
      [(HostBarrier.midBook r).release] ?_).1
    intro e he
    obtain rfl := List.mem_singleton.mp he
    exact ⟨(fun _ h => by cases h), rfl⟩
  · simp only [roleOf_copy, launch_program_copy, copyProgram] at eq
    split at eq <;> cases eq
    cases ev
  · simp only [roleOf_trail] at eq
    exfalso
    apply no_proxy_put eq ev
    simpa only [List.append_nil] using
      (plan_aux (trailCall r 0) (trailTeam p.W 0) (Grid.issued p.W sms) trailRound [] (by simp)).1
  · simp only [hn, launch_program_dummy_of_role p w hn] at eq
    cases eq

open private PendingInv PendingInv.step from VeriTile.Dist.Judgment
open private append_step from bench.dist.moe.all_to_all_single_2d.Proofs.GridMarkers
open private hist_getElem?_append_cases hist_getElem?_append_left
  from bench.dist.moe.all_to_all_single_2d.Proofs.SingleCall

/-- Both staging entries preserve the grid's single-emission discipline. -/
theorem staged_singleton {a : Agent} {pc : PC} {σ h t k}
    (eq : ((prepend p (Grid.launch p sms w)).program a).next pc σ = .emitGroup h t k) :
    h.actor = a ∧ t = [] := by
  simp only [prepend] at eq
  split at eq
  · cases eq
    exact ⟨rfl,rfl⟩
  · cases eq
    exact ⟨rfl,rfl⟩
  · exact singleton eq

private def PendingTickets (hist : History) (os : List Outstanding) : Prop :=
  ∀ o ∈ os, hist[o.start]? = some (.issued o.owner ⟨o.owner,.initiate o.transfer,.noValue⟩)

private def DeliveredTickets (W : Nat) (hist : History) : Prop :=
  ∀ (a : Agent) (t : Transfer) (issue delivery : Nat), hist[delivery]? = some (.delivered a t issue) →
    ∃ s pid : Fin W, a = sendAgentOf s pid ∧ issue < delivery ∧
      hist[issue]? = some (.issued a ⟨a,.initiate t,.noValue⟩)

private theorem delivered_append {W : Nat} {hist : History} {x : Occurrence}
    (old : DeliveredTickets W hist)
    (last : ∀ a t i, Occurrence.delivered a t i = x →
      ∃ s pid : Fin W, a = sendAgentOf s pid ∧
        hist[i]? = some (.issued a ⟨a,.initiate t,.noValue⟩)) :
    DeliveredTickets W (hist ++ [x]) := by
  intro a t issue delivery seen
  rcases hist_getElem?_append_cases seen with ⟨_,prior⟩ | ⟨rfl,eq⟩
  · obtain ⟨s,pid,who,lt,emitted⟩ := old a t issue delivery prior
    exact ⟨s,pid,who,lt,hist_getElem?_append_left emitted⟩
  · obtain ⟨s,pid,who,emitted⟩ := last a t issue eq
    exact ⟨s,pid,who,(List.getElem?_eq_some_iff.mp emitted).1,hist_getElem?_append_left emitted⟩

private theorem fire_ticket {l : Launch PC} {s : Machine} {x : Emission} {mem os v}
    (prior : PendingTickets s.history s.pending)
    (event : Fire l s x mem os v) :
    PendingTickets (s.history ++ [.issued x.actor x]) os := by
  intro o ho
  cases event with
  | initiate a t _ =>
    rcases List.mem_cons.mp ho with rfl | keep
    · simp
    · exact hist_getElem?_append_left (prior o keep)
  | _ => exact hist_getElem?_append_left (prior o ho)

private theorem staged_tickets
    (run : Run (prepend p (Grid.launch p sms w)) ((prepend p (Grid.launch p sms w)).initial m) cs f) :
    DeliveredTickets p.W f.history := by
  let l := prepend p (Grid.launch p sms w)
  have go {s u ys} (more : Run l s ys u) {xs} (pre : Run l (l.initial m) xs s)
      (valid : PendingInv l s) (pend : PendingTickets s.history s.pending)
      (prior : DeliveredTickets p.W s.history) : DeliveredTickets p.W u.history := by
    induction more generalizing xs with
    | nil => exact prior
    | cons mv _ ih =>
      refine ih (append_step pre mv) (PendingInv.step valid mv) ?_ ?_
      · cases mv with
        | segment => exact fun o ho => hist_getElem?_append_left (pend o ho)
        | @fire a h t k _ _ atPC _ events =>
          obtain ⟨pc,σ,eq⟩ := valid.2 a h t k atPC
          obtain ⟨actor,rfl⟩ := staged_singleton eq
          cases events with
          | cons _ _ _ event rest =>
            cases rest
            simpa only [actor] using fire_ticket pend event
        | @deliver pre post o _ _ split =>
          intro x hx
          apply hist_getElem?_append_left
          apply pend
          rw [split]
          simp only [List.mem_append,List.mem_cons] at hx ⊢
          exact hx.imp_right Or.inr
      · cases mv with
        | segment => exact delivered_append prior (fun _ _ _ h => by cases h)
        | @fire a h t k _ _ atPC _ events =>
          obtain ⟨pc,σ,eq⟩ := valid.2 a h t k atPC
          obtain ⟨_,rfl⟩ := staged_singleton eq
          cases events with
          | cons _ _ _ _ rest =>
            cases rest
            exact delivered_append prior (fun _ _ _ h => by cases h)
        | @deliver left right o _ _ split =>
          apply delivered_append prior
          intro a t i eq
          cases eq
          have inside : o ∈ left ++ o :: right := List.mem_append_right _ (List.mem_cons_self ..)
          rw [← split] at inside
          obtain ⟨s,pid,_,who,_⟩ := staged_pending_route pre o inside
          exact ⟨s,pid,who,pend o inside⟩
  exact go run (.nil _) ⟨by simp [Launch.initial], by intro a; simp [Launch.initial]⟩
    (by simp [PendingTickets,Launch.initial]) (by simp [DeliveredTickets,Launch.initial])

/-- The ticket in each delivery indexes that sender's real initiation
in the same history, including when ranks stage at different times. -/
theorem staged_delivery_origin
    (run : Run (prepend p (Grid.launch p sms w)) ((prepend p (Grid.launch p sms w)).initial m) cs f)
    {a : Agent} {t : Transfer} {issue delivery : Nat}
    (seen : f.history[delivery]? = some (.delivered a t issue)) :
    ∃ s pid : Fin p.W, a = sendAgentOf s pid ∧ issue < delivery ∧
      f.history[issue]? = some (.issued a ⟨a,.initiate t,.noValue⟩) :=
  staged_tickets run a t issue delivery seen

#axiomsClean sent_from_list
/--
info: Trust assumptions used by sent_from_list:
  none
-/
#guard_msgs in
#print_trust_assumptions sent_from_list

#axiomsClean staged_pending_route
/--
info: Trust assumptions used by staged_pending_route:
  none
-/
#guard_msgs in
#print_trust_assumptions staged_pending_route

#axiomsClean staged_singleton
/--
info: Trust assumptions used by staged_singleton:
  none
-/
#guard_msgs in
#print_trust_assumptions staged_singleton

#axiomsClean delivered_append
/--
info: Trust assumptions used by delivered_append:
  none
-/
#guard_msgs in
#print_trust_assumptions delivered_append

#axiomsClean fire_ticket
/--
info: Trust assumptions used by fire_ticket:
  none
-/
#guard_msgs in
#print_trust_assumptions fire_ticket

#axiomsClean staged_tickets
/--
info: Trust assumptions used by staged_tickets:
  none
-/
#guard_msgs in
#print_trust_assumptions staged_tickets

#axiomsClean staged_delivery_origin
/--
info: Trust assumptions used by staged_delivery_origin:
  none
-/
#guard_msgs in
#print_trust_assumptions staged_delivery_origin

end VeriTile.Bench.MoeAllToAllSingle2D.StagedPrefix
