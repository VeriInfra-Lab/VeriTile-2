import bench.dist.moe.all_to_all_single_2d.Proofs.GridProxyPlan

/-! D1 (#1472). The proxies of both rendezvous counters satisfy the
single-round roster discipline on every reachable prefix. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Grid
open VeriTile.Dist Layout SingleCall
open VeriTile.Dist.HostBarrier (agentEvents)
open private rosterDiscipline_append trace_arrivals_append_single
  from bench.dist.moe.all_to_all_single_2d.Proofs.SingleCall
open private Clean AtPlan AtPlan.mk AtPlan.pre AtPlan.hist AtPlan.advance singleton
  from bench.dist.moe.all_to_all_single_2d.Proofs.GridAdmission
open private emits from bench.dist.moe.all_to_all_single_2d.Proofs.GridDelivery

variable {p : Params} {sms : Nat} {w : CellWrites} {init : DistState} {cs : Schedule} {f : Config PC}

/-- No other program issues an event as this observer, and no delivery is
attributed to it. Its trace therefore follows its own proxy script. -/
theorem observer_trace_prefix
    (run : Run (launch p sms w) ((launch p sms w).initial init) cs f)
    (trail : Bool) (r : Fin p.W) :
    let a := observer trail r
    f.trace.filter (fun x => decide (x.1 = a)) <+: (eventsOf trail p.W sms r).map (Prod.mk a) := by
  let a := observer trail r
  let es := eventsOf trail p.W sms r
  obtain ⟨startAt, prog, noPut⟩ := observer_plan p sms w trail r
  have go {s u ys} (path : Run (launch p sms w) s ys u) : AtPlan a es s → AtPlan a es u := by
    induction path with
    | nil => exact id
    | cons first _ ih => exact fun inv => ih (AtPlan.advance prog noPut inv first)
  have inv := go run (AtPlan.mk (by simp [Launch.initial]) (by simp [Launch.initial])
    (by simp [Launch.initial, agentEvents])
    (by simp [Launch.initial, a, startAt, agentEvents])
    (by intro b; cases hb : (launch p sms w).start b <;> simp [Launch.initial, hb]))
  have projection (h : History) (ok : ∀ o ∈ h, Clean a o) :
      (h.filterMap Occurrence.event?).filter (fun x => decide (x.1 = a)) =
        (agentEvents a h).map (Prod.mk a) := by
    induction h with
    | nil => rfl
    | cons o rest ih =>
      have tail := ih (fun x hx => ok x (List.mem_cons_of_mem _ hx))
      have head := ok o List.mem_cons_self
      cases o with
      | segment => exact tail
      | delivered b t i =>
        change b ≠ a at head
        simpa [Occurrence.event?, head] using tail
      | issued b e =>
        change e.actor = b at head
        by_cases same : b = a <;> simp [agentEvents, Occurrence.event?, head, same] at tail ⊢ <;>
          exact tail
  change (f.history.filterMap Occurrence.event?).filter (fun x => decide (x.1 = a)) <+: es.map (Prod.mk a)
  rw [projection _ (AtPlan.hist inv)]
  exact (AtPlan.pre inv).map _

private theorem observer_roster (p : Params) (w : CellWrites) (trail : Bool) (r : Fin p.W) :
    ∃ members, (SingleCall.launch p w).roster (meeting trail) = some members ∧
      members.Nodup ∧ members.length = p.W ∧ observer trail r ∈ members ∧
      (SingleCall.launch p w).initialCount (meeting trail) = 0 := by
  cases trail
  · exact ⟨midRoster p.W, by simp [meeting, SingleCall.launch],
      midRoster_nodup _, midRoster_length _, mem_midRoster_iff.mpr ⟨r,rfl⟩, rfl⟩
  · exact ⟨trailRoster p.W, by simp [meeting, SingleCall.launch, Ne.symm midCounter_ne_trailCounter],
      trailRoster_nodup _, trailRoster_length _, mem_trailRoster_iff.mpr ⟨r,rfl⟩, rfl⟩

/-- A proxy's full script has only delivery waits before the arrival.
Its rendezvous wait sees one local arrival and uses the roster length.
The mid proxy's final marker release touches a word. -/
private theorem observer_script_ok (p : Params) (sms : Nat) (w : CellWrites)
    (trail : Bool) (r : Fin p.W) :
    RosterDiscipline (launch p sms w) ((eventsOf trail p.W sms r).map (Prod.mk (observer trail r))) := by
  let a := observer trail r
  let c := meeting trail
  let pre := (obligations trail p.W sms).map (Prod.mk a)
  let arrive := (a, arrival trail)
  let wait := (a, Event.wait c .ge p.W (.shmem .acquire))
  let after := (if trail then [] else [(HostBarrier.midBook r).release]).map (Prod.mk a)
  obtain ⟨ms, rosterEq, nd, size, member, zero⟩ := observer_roster p w trail r
  have onlyWait : ∀ x ∈ pre, ∃ b n, x.2 = Event.wait (.delivered b) .ge n (.shmem .acquire) := by
    intro x hx
    obtain ⟨e, he, rfl⟩ := List.mem_map.mp hx
    obtain ⟨s, pid, he⟩ := obligation_issuer he
    exact ⟨_, _, he⟩
  have prior : RosterDiscipline (SingleCall.launch p w) pre := by
    apply RosterDiscipline.of_quiet
    intro x hx
    obtain ⟨b, n, he⟩ := onlyWait x hx
    rw [he]
    constructor
    · intro y hy; cases hy
    · intro d cmp k m eq; cases eq; simp [Counter.IsBarrier]
  have noneBefore : Trace.arrivals pre a c = 0 := by
    apply List.countP_eq_zero.mpr
    intro x hx
    obtain ⟨b, n, he⟩ := onlyWait x hx
    simp [he, Event.bump?]
  have arrived : RosterDiscipline (SingleCall.launch p w) (pre ++ [arrive]) := by
    apply rosterDiscipline_append prior
    intro d hd
    refine ⟨?_, fun _ _ _ _ hw _ => by cases hw⟩
    intro b hb eq
    change some (⟨c, .add, 1, .shmem .release⟩ : Bump) = some b at hb
    cases hb
    subst d
    exact ⟨ms, .shmem .release, rosterEq, nd, zero, member, rfl, .inl noneBefore⟩
  have one : Trace.arrivals (pre ++ [arrive]) a c = 1 := by
    rw [trace_arrivals_append_single, noneBefore]
    simp [arrive, arrival, c, Event.bump?]
  have waited : RosterDiscipline (SingleCall.launch p w) ((pre ++ [arrive]) ++ [wait]) := by
    apply rosterDiscipline_append arrived
    intro d hd
    refine ⟨(fun _ hb _ => by cases hb), ?_⟩
    intro cmp n m members eq hr
    change Event.wait c .ge p.W (.shmem .acquire) = _ at eq
    cases eq
    have same := Option.some.inj (hr.symm.trans rosterEq)
    subst members
    exact ⟨member, rfl, by rw [one]; decide, by rw [one, size, Nat.one_mul]⟩
  have validated : RosterDiscipline (SingleCall.launch p w) (((pre ++ [arrive]) ++ [wait]) ++ after) := by
    apply waited.append_quiet
    intro x hx
    obtain ⟨e, he, rfl⟩ := List.mem_map.mp hx
    split at he
    · contradiction
    obtain rfl := List.mem_singleton.mp he
    simp [HostBarrier.midBook, CurrentStreamOrder.Bookkeeping.release, Event.bump?, Counter.IsBarrier]
  have splitPlan : (eventsOf trail p.W sms r).map (Prod.mk a) =
      ((pre ++ [arrive]) ++ [wait]) ++ after := by
    simp [eventsOf, throughArrival, pre, arrive, wait, after, c]
  change RosterDiscipline (launch p sms w) ((eventsOf trail p.W sms r).map (Prod.mk a))
  rw [splitPlan]
  exact validated

private theorem other_roster (run : Run (launch p sms w) ((launch p sms w).initial init) cs f)
    (a : Agent) (other : ∀ trail, ∀ r : Fin p.W, a ≠ observer trail r) :
    RosterDiscipline (launch p sms w) (f.trace.filter fun x => decide (x.1 = a)) := by
  have closed : (launch p sms w).Closed (fun _ _ => True) :=
    ⟨fun _ _ _ => trivial, fun _ _ _ _ _ _ _ _ _ => trivial⟩
  apply RosterDiscipline.of_quiet
  intro x hx
  obtain ⟨mem, same⟩ := List.mem_filter.mp hx
  have actor : x.1 = a := of_decide_eq_true same
  rcases Run.sources_within closed run x mem with
    ⟨e, ⟨b, pc, m, h, t, k, _, eq, hit⟩, rfl⟩ |
    ⟨e, tr, ⟨b, pc, m, h, t, k, _, eq, hit⟩, initiated, rfl⟩
  · obtain ⟨own, rfl⟩ := singleton eq
    obtain rfl := List.mem_singleton.mp hit
    have who : a = b := actor.symm.trans own
    simp only [launch, withRoutes, program] at eq
    rcases roleOf_cases (W := p.W) b with ⟨s,i,rfl⟩ | ⟨r,rfl⟩ | ⟨r,rfl⟩ | ⟨r,rfl⟩ | hn
    · simp only [roleOf_send] at eq
      unfold sender at eq
      split at eq
      · cases eq
      · cases pc <;> cases eq
        simp [Event.bump?]
      · cases pc <;> simp only [proxyProgram] at eq <;> try contradiction
        split at eq
        · rename_i atIdx
          cases eq
          obtain ⟨d, _, ev⟩ := List.mem_map.mp (List.mem_of_getElem? atIdx)
          rw [← ev]
          simp [Event.bump?]
        · contradiction
    · exact (other Bool.false r who).elim
    · simp only [roleOf_copy, launch_program_copy] at eq
      cases pc <;> cases eq
      constructor
      · intro y hy; cases hy
      · intro d cmp n m ev; cases ev; simp [Counter.IsBarrier]
    · exact (other Bool.true r who).elim
    · simp only [hn, launch_program_dummy_of_role p w hn] at eq
      cases eq
  · obtain ⟨_, rfl⟩ := singleton eq
    obtain rfl := List.mem_singleton.mp hit
    have completed : tr.completion = _ := (emits eq).2 tr initiated
    simp [Event.bump?, completed, Counter.IsBarrier]

/-- The two proxy rosters satisfy the M2 discipline on every reachable
trace. Senders, copies and deliveries never access a barrier counter. -/
theorem roster_ok (run : Run (launch p sms w) ((launch p sms w).initial init) cs f) :
    RosterDiscipline (launch p sms w) f.trace := by
  apply RosterDiscipline.of_actors
  intro a
  by_cases obs : ∃ trail, ∃ r : Fin p.W, a = observer trail r
  · obtain ⟨trail, r, rfl⟩ := obs
    exact (observer_script_ok p sms w trail r).of_prefix (observer_trace_prefix run trail r)
  · exact other_roster run a (fun trail r h => obs ⟨trail,r,h⟩)

#axiomsClean observer_trace_prefix
/--
info: Trust assumptions used by observer_trace_prefix:
  none
-/
#guard_msgs in
#print_trust_assumptions observer_trace_prefix

#axiomsClean observer_roster
/--
info: Trust assumptions used by observer_roster:
  none
-/
#guard_msgs in
#print_trust_assumptions observer_roster

#axiomsClean observer_script_ok
/--
info: Trust assumptions used by observer_script_ok:
  none
-/
#guard_msgs in
#print_trust_assumptions observer_script_ok

#axiomsClean other_roster
/--
info: Trust assumptions used by other_roster:
  none
-/
#guard_msgs in
#print_trust_assumptions other_roster

#axiomsClean roster_ok
/--
info: Trust assumptions used by roster_ok:
  none
-/
#guard_msgs in
#print_trust_assumptions roster_ok

end VeriTile.Bench.MoeAllToAllSingle2D.Grid
