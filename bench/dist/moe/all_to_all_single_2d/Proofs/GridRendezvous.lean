import bench.dist.moe.all_to_all_single_2d.Proofs.GridDelivery

/-! D1 (#1472). In any reachable prefix, the mid and trailing rendezvous
counters count their own arrivals. Once every proxy of one roster has
issued its arrival, that roster's GE threshold has been reached. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Grid
open VeriTile.Dist Layout SingleCall
open VeriTile.Dist.HostBarrier (Call Issued agentEvents)
open HostBarrier (midCall midTeam midRound trailCall trailTeam trailRound)
open private counterValue_append_single from bench.dist.moe.all_to_all_single_2d.Proofs.SingleCall
open private singleton from bench.dist.moe.all_to_all_single_2d.Proofs.GridAdmission
open private accounting Accounting.history Completion emits
  from bench.dist.moe.all_to_all_single_2d.Proofs.GridDelivery

variable {p : Params} {sms : Nat} {w : CellWrites} {init : DistState} {cs : Schedule} {f : Config PC}

private def UnitBump (e : Event) : Prop :=
  ∀ b, e.bump? = some b → b.op = .add ∧ b.amount = 1

private theorem plan_unit (c : Call) (team : List Call) (iss : Issued)
    (round : VeriTile.Dist.Frontend.TritonDist.Shmem.TeamRound) :
    ∀ e ∈ c.plan team iss round, UnitBump e := by
  intro e he
  rcases List.mem_append.mp he with wait | barrier
  · obtain ⟨d, _, hd⟩ := List.mem_flatMap.mp wait
    obtain ⟨x, _, hx⟩ := List.mem_filterMap.mp hd
    split at hx <;> cases hx
    simp [UnitBump, Event.bump?]
  · rcases List.mem_cons.mp barrier with rfl | rest
    · simp [UnitBump, Event.bump?]
    · obtain rfl := List.mem_singleton.mp rest
      simp [UnitBump, Event.bump?]

private theorem proxy_unit {a : Agent} {es : List Event} {pc : PC} {m h t k}
    (eq : (proxyProgram a es).next pc m = .emitGroup h t k)
    (ok : ∀ e ∈ es, UnitBump e) : UnitBump h.event := by
  cases pc <;> simp only [proxyProgram] at eq <;> try contradiction
  split at eq
  · rename_i atIdx
    cases eq
    exact ok _ (List.mem_of_getElem? atIdx)
  · contradiction

private theorem program_unit {a : Agent} {pc : PC} {m h t k}
    (eq : ((launch p sms w).program a).next pc m = .emitGroup h t k) :
    UnitBump h.event := by
  simp only [launch, withRoutes, program] at eq
  rcases roleOf_cases (W := p.W) a with ⟨s,i,rfl⟩ | ⟨r,rfl⟩ | ⟨r,rfl⟩ | ⟨r,rfl⟩ | hn
  · simp only [roleOf_send] at eq
    unfold sender at eq
    split at eq
    · cases eq
    · cases pc <;> cases eq
      simp [UnitBump, Event.bump?]
    · apply proxy_unit eq
      intro e he
      obtain ⟨d, _, rfl⟩ := List.mem_map.mp he
      simp [UnitBump, Event.bump?]
  · simp only [roleOf_mid] at eq
    apply proxy_unit eq
    intro e he
    rcases List.mem_append.mp he with plan | rel
    · exact plan_unit _ _ _ _ _ plan
    · obtain rfl := List.mem_singleton.mp rel
      simp [UnitBump, Event.bump?, HostBarrier.midBook, CurrentStreamOrder.Bookkeeping.release]
  · simp only [roleOf_copy, launch_program_copy] at eq
    cases pc <;> cases eq
    simp [UnitBump, Event.bump?, HostBarrier.midBook, CurrentStreamOrder.Bookkeeping.acquire]
  · simp only [roleOf_trail] at eq
    exact proxy_unit eq (plan_unit _ _ _ _)
  · simp only [hn, launch_program_dummy_of_role p w hn] at eq
    cases eq

/-- Neither the agents nor the transfer engine can reset a counter in
this launch. Every bump in the trace adds exactly one. -/
theorem grid_unit_bumps
    (run : Run (launch p sms w) ((launch p sms w).initial init) cs f) :
    ∀ x ∈ f.trace, ∀ b, x.2.bump? = some b → b.op = .add ∧ b.amount = 1 := by
  have closed : (launch p sms w).Closed (fun _ _ => True) :=
    ⟨fun _ _ _ => trivial, fun _ _ _ _ _ _ _ _ _ => trivial⟩
  intro x hx b hb
  rcases Run.sources_within closed run x hx with
    ⟨e, ⟨a, pc, m, h, t, k, _, eq, mem⟩, rfl⟩ |
    ⟨e, tr, ⟨a, pc, m, h, t, k, _, eq, mem⟩, initiated, rfl⟩
  · obtain ⟨_, rfl⟩ := singleton eq
    obtain rfl := List.mem_singleton.mp mem
    exact program_unit eq b hb
  · obtain ⟨_, rfl⟩ := singleton eq
    obtain rfl := List.mem_singleton.mp mem
    have completed : tr.completion = _ := (emits eq).2 tr initiated
    change tr.completion = some b at hb
    rw [completed] at hb
    cases hb
    exact ⟨rfl, rfl⟩

/-- Program identities of the issued bumps to one rendezvous, in history
order. Multiple occurrences of the same program are retained. -/
def arrivalPrograms (key : Nat) (h : History) : List Agent :=
  h.filterMap fun
    | .issued a e => if e.event.bump?.map Bump.counter = some (.rendezvous key) then some a else none
    | _ => none

/-- A delivery increments an issuer counter, never a rendezvous.
The latter counts exactly the issued bumps to that key. -/
theorem rendezvous_count_exact
    (run : Run (launch p sms w) ((launch p sms w).initial init) cs f) (key : Nat) :
    f.count? (launch p sms w).initialCount (.rendezvous key) =
      some (arrivalPrograms key f.history).length := by
  have count (h : History) (sub : h ⊆ f.history) :
      Counter.value (fun _ => 0) (h.filterMap Occurrence.event?) (.rendezvous key) =
        (arrivalPrograms key h).length := by
    induction h using List.reverseRecOn with
    | nil => rfl
    | append_singleton xs x ih =>
      have prior := ih (fun _ hx => sub (List.mem_append_left _ hx))
      have last := sub (List.mem_append_right _ List.mem_cons_self)
      rw [List.filterMap_append]
      unfold arrivalPrograms at prior ⊢
      rw [List.filterMap_append, List.length_append]
      cases x with
      | segment => simpa [Occurrence.event?] using prior
      | issued a e =>
        simp only [List.filterMap_cons, Occurrence.event?, List.filterMap_nil]
        rw [counterValue_append_single]
        cases eq : e.event.bump? with
        | none => simpa using prior
        | some b =>
          have mem : (e.actor, e.event) ∈ f.trace := List.mem_filterMap.mpr ⟨_, last, rfl⟩
          obtain ⟨op, amt⟩ := grid_unit_bumps run _ mem b eq
          by_cases same : b.counter = .rendezvous key <;>
            simpa [same, op, amt, SignalOp.apply] using prior
      | delivered a t start =>
        have done : Completion a t := Accounting.history (accounting run) _ last
        simp only [List.filterMap_cons, Occurrence.event?, List.filterMap_nil]
        rw [counterValue_append_single]
        simpa [Event.bump?, show t.completion = _ from done] using prior
  exact congrArg some (count f.history (fun _ h => h))

private theorem roster_threshold
    (run : Run (launch p sms w) ((launch p sms w).initial init) cs f)
    (key : Nat) (members : List Agent) (nd : members.Nodup) (size : members.length = p.W)
    (arrived : ∀ a ∈ members, Event.bump ⟨.rendezvous key, .add, 1, .shmem .release⟩ ∈
      agentEvents a f.history) :
    ∃ n, f.count? (launch p sms w).initialCount (.rendezvous key) = some n ∧ p.W ≤ n := by
  refine ⟨_, rendezvous_count_exact run key, ?_⟩
  rw [← size]
  refine List.Subperm.length_le (List.subperm_of_subset nd ?_)
  intro a ha
  obtain ⟨o, ho, hit⟩ := List.mem_filterMap.mp (arrived a ha)
  cases o with
  | segment | delivered => cases hit
  | issued b e =>
    simp only [Option.ite_none_right_eq_some, Option.some.injEq] at hit
    obtain ⟨rfl, ev⟩ := hit
    exact List.mem_filterMap.mpr ⟨_, ho, by simp [ev, Event.bump?]⟩

/-- Every mid proxy has issued its arrival, so the mid GE wait can
observe at least the team size. -/
theorem mid_arrivals_count
    (run : Run (launch p sms w) ((launch p sms w).initial init) cs f)
    (arrived : ∀ r : Fin p.W, Event.bump ⟨midCounter, .add, 1, .shmem .release⟩ ∈
      agentEvents (midProxyOf r) f.history) :
    ∃ n, f.count? (launch p sms w).initialCount midCounter = some n ∧ p.W ≤ n := by
  apply roster_threshold run 1 (midRoster p.W) (midRoster_nodup _) (midRoster_length _)
  intro a ha
  obtain ⟨r, rfl⟩ := mem_midRoster_iff.mp ha
  exact arrived r

/-- Every trailing proxy has issued its arrival, so the trailing GE
wait can observe at least the team size. -/
theorem trail_arrivals_count
    (run : Run (launch p sms w) ((launch p sms w).initial init) cs f)
    (arrived : ∀ r : Fin p.W, Event.bump ⟨trailCounter, .add, 1, .shmem .release⟩ ∈
      agentEvents (trailProxyOf r) f.history) :
    ∃ n, f.count? (launch p sms w).initialCount trailCounter = some n ∧ p.W ≤ n := by
  apply roster_threshold run 3 (trailRoster p.W) (trailRoster_nodup _) (trailRoster_length _)
  intro a ha
  obtain ⟨r, rfl⟩ := mem_trailRoster_iff.mp ha
  exact arrived r

#axiomsClean plan_unit
/--
info: Trust assumptions used by plan_unit:
  none
-/
#guard_msgs in
#print_trust_assumptions plan_unit

#axiomsClean proxy_unit
/--
info: Trust assumptions used by proxy_unit:
  none
-/
#guard_msgs in
#print_trust_assumptions proxy_unit

#axiomsClean program_unit
/--
info: Trust assumptions used by program_unit:
  none
-/
#guard_msgs in
#print_trust_assumptions program_unit

#axiomsClean grid_unit_bumps
/--
info: Trust assumptions used by grid_unit_bumps:
  none
-/
#guard_msgs in
#print_trust_assumptions grid_unit_bumps

#axiomsClean rendezvous_count_exact
/--
info: Trust assumptions used by rendezvous_count_exact:
  none
-/
#guard_msgs in
#print_trust_assumptions rendezvous_count_exact

#axiomsClean roster_threshold
/--
info: Trust assumptions used by roster_threshold:
  none
-/
#guard_msgs in
#print_trust_assumptions roster_threshold

#axiomsClean mid_arrivals_count
/--
info: Trust assumptions used by mid_arrivals_count:
  none
-/
#guard_msgs in
#print_trust_assumptions mid_arrivals_count

#axiomsClean trail_arrivals_count
/--
info: Trust assumptions used by trail_arrivals_count:
  none
-/
#guard_msgs in
#print_trust_assumptions trail_arrivals_count

end VeriTile.Bench.MoeAllToAllSingle2D.Grid
