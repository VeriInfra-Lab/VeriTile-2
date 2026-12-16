import bench.dist.moe.all_to_all_single_2d.Proofs.GridSenderPrefix

/-! D1 (#1472). Extend any reachable prefix by scheduling senders only.
The NBI puts do not snapshot their sources at issue. Delivery and the
post-send barrier are separate obligations. -/
namespace VeriTile.Bench.MoeAllToAllSingle2D.Grid
open VeriTile.Dist Layout SingleCall
open VeriTile.Dist.HostBarrier (agentEvents)
open HostBarrier (sendAgent)
open private Sending Sending.mk Sending.pre Sending.ready Sending.waiting Sending.advance atIssue
  from bench.dist.moe.all_to_all_single_2d.Proofs.GridSenderPrefix

variable {p : Params} {sms : Nat} {w : CellWrites} {init : DistState} {cs : Schedule} {f : Config PC}

private theorem next_issue (s pid n : Nat) (ds : List Transfer) (m : DistState) :
    ((sender s pid ds).next (atIssue ds n) m).cursor =
      ds[n]?.map (fun d => Cursor.waiting ⟨sendAgent s pid, .initiate d, .noValue⟩ []
        (fun _ => atIssue ds (n+1))) := by
  match ds with
  | [] => rfl
  | [_] => cases n <;> simp [sender, atIssue, Next.cursor]
  | d :: e :: rest =>
    change ((proxyProgram _ ((d :: e :: rest).map Event.initiate)).next (.proxy n) m).cursor = _
    simp only [proxyProgram, List.getElem?_map]
    cases (d :: e :: rest)[n]? <;> rfl

/-- The event projection alone does not fix the actor or payload, and an
empty PC must mean all puts have fired, even for a plan with repeats. -/
private structure Issuing (a : Agent) (ds : List Transfer) (s : Config PC) : Prop where
  plan : Sending a ds s
  finish : s.pc a = none → agentEvents a s.history = ds.map Event.initiate
  queued : ∀ h t k, s.pc a = some (.waiting h t k) → h.actor = a ∧ h.data = .noValue

private theorem issue_advance {s pid : Nat} {ds : List Transfer} {g : Config PC} {c : Choice}
    (prog : (launch p sms w).program (sendAgent s pid) = sender s pid ds)
    (inv : Issuing (sendAgent s pid) ds f)
    (st : step (launch p sms w) f c g) : Issuing (sendAgent s pid) ds g := by
  have nextPlan := Sending.advance prog inv.plan st
  cases st with
  | @segment b pc seg mem atPC _ _ _ _ =>
    have ev : agentEvents (sendAgent s pid)
        (f.history ++ [.segment b (seg.reads f.mem) (seg.writes f.mem)]) =
        agentEvents (sendAgent s pid) f.history := by simp [agentEvents]
    refine ⟨nextPlan, ?_, ?_⟩
    · intro done
      dsimp only at done ⊢
      rw [ev]
      by_cases eq : sendAgent s pid = b
      · rw [← eq] at atPC
        rw [← eq, Function.update_self, prog, Sending.ready inv.plan _ atPC, next_issue,
          Option.map_eq_none_iff, List.getElem?_eq_none_iff] at done
        obtain ⟨tail, he⟩ := Sending.pre inv.plan
        have len := congrArg List.length he
        rw [List.length_append, List.length_map] at len
        have nil : tail = [] := List.length_eq_zero_iff.mp (by omega)
        rw [← he, nil, List.append_nil]
      · rw [Function.update_of_ne eq] at done
        exact inv.finish done
    · intro h t k hw
      dsimp only at hw
      by_cases eq : sendAgent s pid = b
      · rw [← eq] at atPC
        rw [← eq, Function.update_self, prog, Sending.ready inv.plan _ atPC, next_issue] at hw
        obtain ⟨_, _, eq⟩ := Option.map_eq_some_iff.mp hw
        cases eq
        exact ⟨rfl,rfl⟩
      · rw [Function.update_of_ne eq] at hw
        exact inv.queued _ _ _ hw
  | @fire b h t k final values atPC _ events =>
    obtain ⟨rfl, _⟩ := Sending.waiting inv.plan _ _ _ _ atPC
    cases events with
    | cons _ _ _ _ rest =>
      cases rest
      refine ⟨nextPlan, ?_, ?_⟩
      · intro done
        dsimp only at done ⊢
        by_cases eq : sendAgent s pid = b
        · rw [eq, Function.update_self] at done
          cases done
        rw [Function.update_of_ne eq] at done
        simpa [agentEvents, Ne.symm eq] using inv.finish done
      · intro x xs cont hw
        dsimp only at hw
        by_cases eq : sendAgent s pid = b
        · rw [eq, Function.update_self] at hw
          cases hw
        rw [Function.update_of_ne eq] at hw
        exact inv.queued _ _ _ hw
  | @deliver _ _ o _ _ _ _ _ _ _ _ _ =>
    refine ⟨nextPlan, ?_, inv.queued⟩
    intro done
    simpa [agentEvents] using inv.finish done

private theorem issuing (run : Run (launch p sms w) ((launch p sms w).initial init) cs f)
    (s pid : Fin p.W) : Issuing (sendAgent s pid) (planned p s sms pid) f := by
  let ds := planned p s sms pid
  have prog : (launch p sms w).program (sendAgent s pid) = sender s pid ds := by
    simp only [launch, withRoutes, program, roleOf_send, routes, ds]
  have startAt : (launch p sms w).start (sendAgent s pid) = first ds := by
    simp only [launch, withRoutes, start, roleOf_send, routes, ds]
  have go : ∀ {u v sched}, Run (launch p sms w) u sched v →
      Issuing (sendAgent s pid) ds u → Issuing (sendAgent s pid) ds v := by
    intro u v sched r
    induction r with
    | nil => exact id
    | cons step _ ih => exact fun inv => ih (issue_advance prog inv step)
  refine go run ⟨Sending.mk (by simp [Launch.initial, agentEvents]) ?_ ?_, ?_, ?_⟩
  · intro pc h
    simp only [Launch.initial, startAt, agentEvents, List.filterMap_nil, List.length_nil] at h ⊢
    generalize ds = xs at h ⊢
    match xs with
    | [] => cases h
    | [_] | _ :: _ :: _ => cases h; rfl
  · intro b
    cases hb : (launch p sms w).start b <;> simp [Launch.initial, hb]
  · simp only [Launch.initial, startAt, agentEvents, List.filterMap_nil]
    generalize ds = xs
    match xs with
    | [] => exact fun _ => rfl
    | [_] | _ :: _ :: _ => intro h; cases h
  · simp [Launch.initial]

/-- A retired D1 sender has issued its exact planned sequence. -/
theorem sender_finished (run : Run (launch p sms w) ((launch p sms w).initial init) cs f)
    (s pid : Fin p.W) (halted : f.pc (sendAgent s pid) = none) :
    agentEvents (sendAgent s pid) f.history = (planned p s sms pid).map Event.initiate :=
  (issuing run s pid).finish halted

/-- Count two choices for every put still to issue and one closing
segment. A waiting sender has already run its current segment. -/
private def issueBudget (a : Agent) (ds : List Transfer) (s : Config PC) : Nat :=
  2 * (ds.length - (agentEvents a s.history).length) +
    match s.pc a with
    | none => 0
    | some (.ready _) => 1
    | some (.waiting _ _ _) => 0

private theorem enabled_sender (run : Run (launch p sms w) ((launch p sms w).initial init) cs f)
    (s pid : Fin p.W) (live : f.pc (sendAgent s pid) ≠ none) :
    ∃ g, step (launch p sms w) f (.agent (sendAgent s pid)) g ∧
      issueBudget (sendAgent s pid) (planned p s sms pid) g <
        issueBudget (sendAgent s pid) (planned p s sms pid) f := by
  obtain ⟨cur,hpc⟩ := Option.ne_none_iff_exists'.mp live
  cases cur with
  | ready pc =>
    have code : idleSeg (sendAgent s pid) =
        ((launch p sms w).program (sendAgent s pid)).segment pc := by
      simp only [launch, withRoutes, program, roleOf_send]
      unfold sender
      split <;> rfl
    refine ⟨_, step.segment (mem := f.mem) hpc code rfl
      (fun _ h => by simp [idleSeg] at h) rfl, ?_⟩
    simp only [issueBudget, Function.update_self, hpc]
    cases ((launch p sms w).program (sendAgent s pid)).next pc f.mem <;>
      simp [Next.cursor, agentEvents]
  | waiting h t k =>
    have inv := issuing run s pid
    obtain ⟨actor, data⟩ := inv.queued _ _ _ hpc
    obtain ⟨rfl, matchPlan⟩ := Sending.waiting inv.plan _ _ _ _ hpc
    have hit := (matchPlan rfl).1
    have lim := (List.getElem?_eq_some_iff.mp hit).choose
    rw [List.length_map] at lim
    obtain ⟨d, mem, ev⟩ := List.mem_map.mp (List.mem_of_getElem? hit)
    obtain ⟨r, _, rfl⟩ := List.mem_map.mp mem
    have he : h = ⟨sendAgent s pid, .initiate (transfer p s pid r), .noValue⟩ := by
      rw [← actor, ev, ← data]
    rw [he] at hpc
    refine ⟨_, step.fire hpc (fun x hx => by simp at hx; subst x; rfl)
      (.cons (fun _ _ _ h => by simp [Event.accesses, transfer, sendTransfer] at h)
        (fun _ _ _ h => by simp [Event.accesses, transfer, sendTransfer] at h)
        (by simp [PendingFence])
        (.initiate _ _ (sendTransfer_lengths p s r)) (.nil _)), ?_⟩
    simp only [issueBudget, Function.update_self, hpc]
    simp [agentEvents] at lim ⊢
    omega

private theorem issue_cat {l : Launch PC} {s u : Config PC} {ys : Schedule}
    (pre : Run l s cs f) (post : Run l f ys u) : Run l s (cs ++ ys) u := by
  induction pre with
  | nil => exact post
  | cons first _ ih => exact .cons first (ih post)

private theorem issue_one (run : Run (launch p sms w) ((launch p sms w).initial init) cs f)
    (s pid : Fin p.W) :
    ∃ ys g, Run (launch p sms w) f ys g ∧ g.pc (sendAgent s pid) = none := by
  generalize eq : issueBudget (sendAgent s pid) (planned p s sms pid) f = n
  induction n using Nat.strong_induction_on generalizing cs f with
  | h n ih =>
    by_cases live : f.pc (sendAgent s pid) = none
    · exact ⟨[], f, .nil _, live⟩
    obtain ⟨u,st,lt⟩ := enabled_sender run s pid live
    rw [eq] at lt
    obtain ⟨ys,g,tail,done⟩ := ih _ lt (issue_cat run (.cons st (.nil _))) rfl
    exact ⟨_,g,.cons st tail,done⟩

private theorem stays_finished {l : Launch PC} {g : Config PC} {a : Agent}
    (run : Run l f cs g) (halted : f.pc a = none) : g.pc a = none := by
  induction run with
  | nil => exact halted
  | cons st _ ih =>
    apply ih
    cases st with
    | @segment b _ _ _ pc | @fire b _ _ _ _ _ pc =>
      by_cases eq : a = b
      · rw [← eq, halted] at pc
        contradiction
      · exact (Function.update_of_ne eq _ _).trans halted
    | deliver => exact halted

/-- From any prefix the physical senders can all retire after issuing
their exact plans. This does not require delivery, capacity, a positive
row width, or distinct descriptors for distinct target ranks. -/
theorem issue_all (run : Run (launch p sms w) ((launch p sms w).initial init) cs f) :
    ∃ ys g, Run (launch p sms w) f ys g ∧ ∀ s pid : Fin p.W,
      g.pc (sendAgent s pid) = none ∧
      agentEvents (sendAgent s pid) g.history = (planned p s sms pid).map Event.initiate := by
  have go (xs : List (Fin p.W × Fin p.W)) :
      ∃ ys g, Run (launch p sms w) f ys g ∧
        ∀ i ∈ xs, g.pc (sendAgent i.1 i.2) = none := by
    induction xs generalizing cs f with
    | nil => exact ⟨[],f,.nil _,by simp⟩
    | cons x xs ih =>
      obtain ⟨us,u,first,halted⟩ := issue_one run x.1 x.2
      obtain ⟨vs,g,rest,others⟩ := ih (issue_cat run first)
      refine ⟨_,g,issue_cat first rest,?_⟩
      intro i hi
      rcases List.mem_cons.mp hi with rfl | mem
      · exact stays_finished rest halted
      · exact others i mem
  let all := (List.finRange p.W).flatMap fun s => (List.finRange p.W).map (Prod.mk s)
  obtain ⟨ys,g,steps,retired⟩ := go all
  refine ⟨ys,g,steps,?_⟩
  intro s pid
  have done := retired (s,pid) (by simp [all])
  exact ⟨done,sender_finished (issue_cat run steps) s pid done⟩

#axiomsClean next_issue
/--
info: Trust assumptions used by next_issue:
  none
-/
#guard_msgs in
#print_trust_assumptions next_issue

#axiomsClean issue_advance
/--
info: Trust assumptions used by issue_advance:
  none
-/
#guard_msgs in
#print_trust_assumptions issue_advance

#axiomsClean issuing
/--
info: Trust assumptions used by issuing:
  none
-/
#guard_msgs in
#print_trust_assumptions issuing

#axiomsClean sender_finished
/--
info: Trust assumptions used by sender_finished:
  none
-/
#guard_msgs in
#print_trust_assumptions sender_finished

#axiomsClean enabled_sender
/--
info: Trust assumptions used by enabled_sender:
  none
-/
#guard_msgs in
#print_trust_assumptions enabled_sender

#axiomsClean issue_cat
/--
info: Trust assumptions used by issue_cat:
  none
-/
#guard_msgs in
#print_trust_assumptions issue_cat

#axiomsClean issue_one
/--
info: Trust assumptions used by issue_one:
  none
-/
#guard_msgs in
#print_trust_assumptions issue_one

#axiomsClean stays_finished
/--
info: Trust assumptions used by stays_finished:
  none
-/
#guard_msgs in
#print_trust_assumptions stays_finished

#axiomsClean issue_all
/--
info: Trust assumptions used by issue_all:
  none
-/
#guard_msgs in
#print_trust_assumptions issue_all

end VeriTile.Bench.MoeAllToAllSingle2D.Grid
