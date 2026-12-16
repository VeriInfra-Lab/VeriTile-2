import bench.dist.moe.all_to_all_single_2d.Proofs.GridAdmission
import VeriTile.Dist.Roster

/-! D1 (#1472). A shared issuer's delivery counter counts actual delivery
occurrences. This counts two completions even if their transfers have
identical empty payloads. The delivery-to-wait result uses receiver-local reach. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Grid
open VeriTile.Dist VeriTile.Triton Layout SingleCall
open VeriTile.Dist.HostBarrier (Call Issued)
open private singleton from bench.dist.moe.all_to_all_single_2d.Proofs.GridAdmission
open private counterValue_append_single from bench.dist.moe.all_to_all_single_2d.Proofs.SingleCall

/-- One entry per delivery, retaining its initiation ticket. -/
def tickets (a : Agent) (h : History) : List Nat :=
  h.filterMap fun
    | .delivered b _ start => if b = a then some start else none
    | _ => none

private def Completion (a : Agent) (t : Transfer) : Prop :=
  t.completion = some ⟨.delivered a, .add, 1, .shmem .release⟩

private def Proper (a : Agent) (e : Event) : Prop :=
  (∀ b, e.bump? = some b → ∀ x, b.counter ≠ .delivered x) ∧
  ∀ t, e = .initiate t → Completion a t

private theorem proxy {a : Agent} {es : List Event} {pc : PC} {m h t k}
    (eq : (proxyProgram a es).next pc m = .emitGroup h t k)
    (plan : ∀ e ∈ es, Proper a e) : Proper h.actor h.event := by
  cases pc <;> simp only [proxyProgram] at eq <;> try contradiction
  split at eq
  · rename_i he
    cases eq
    exact plan _ (List.mem_of_getElem? he)
  · contradiction

private theorem waits (a : Agent) (team : List Call) (iss : Issued)
    {e : Event} (mem : e ∈ team.flatMap (·.waits iss)) : Proper a e := by
  obtain ⟨d, _, hd⟩ := List.mem_flatMap.mp mem
  obtain ⟨x, _, hx⟩ := List.mem_filterMap.mp hd
  split at hx <;> cases hx
  simp [Proper, Event.bump?]

private theorem sends {s i : Nat} {ds : List Transfer} {pc : PC} {m h t k}
    (eq : (sender s i ds).next pc m = .emitGroup h t k)
    (ok : ∀ d ∈ ds, Completion (HostBarrier.sendAgent s i) d) : Proper h.actor h.event := by
  unfold sender at eq
  split at eq
  · cases eq
  · cases pc <;> cases eq
    refine ⟨by simp [Event.bump?], ?_⟩
    intro d hd
    cases hd
    exact ok _ List.mem_cons_self
  · apply proxy eq
    intro e he
    obtain ⟨d, hd, rfl⟩ := List.mem_map.mp he
    exact ⟨by simp [Event.bump?], fun u hu => by cases hu; exact ok d hd⟩

private theorem emits {p : Params} {sms : Nat} {w : CellWrites}
    {a : Agent} {pc : PC} {m h t k}
    (eq : ((launch p sms w).program a).next pc m = .emitGroup h t k) :
    Proper h.actor h.event := by
  simp only [launch, withRoutes, program] at eq
  rcases roleOf_cases (W := p.W) a with ⟨s,i,rfl⟩ | ⟨r,rfl⟩ | ⟨r,rfl⟩ | ⟨r,rfl⟩ | hn
  · simp only [roleOf_send] at eq
    apply sends eq
    intro d hd
    obtain ⟨_, _, rfl⟩ := List.mem_map.mp hd
    rfl
  · simp only [roleOf_mid] at eq
    apply proxy eq
    intro e he
    rcases List.mem_append.mp he with plan | rel
    · rcases List.mem_append.mp plan with wait | barrier
      · exact waits _ _ _ wait
      · rcases List.mem_cons.mp barrier with rfl | rest
        · simp [Proper, Event.bump?]; intro x h; cases h
        · obtain rfl := List.mem_singleton.mp rest
          simp [Proper, Event.bump?]
    · obtain rfl := List.mem_singleton.mp rel
      simp [Proper, Event.bump?, HostBarrier.midBook, CurrentStreamOrder.Bookkeeping.release]
  · simp only [roleOf_copy, launch_program_copy] at eq
    cases pc <;> cases eq
    simp [Proper, Event.bump?, HostBarrier.midBook, CurrentStreamOrder.Bookkeeping.acquire]
  · simp only [roleOf_trail] at eq
    apply proxy eq
    intro e he
    rcases List.mem_append.mp he with wait | barrier
    · exact waits _ _ _ wait
    · rcases List.mem_cons.mp barrier with rfl | rest
      · simp [Proper, Event.bump?]; intro x h; cases h
      · obtain rfl := List.mem_singleton.mp rest
        simp [Proper, Event.bump?]
  · simp only [hn, launch_program_dummy_of_role p w hn] at eq
    cases eq

private def Valid : Occurrence → Prop
  | .segment .. => True
  | .issued _ x => Proper x.actor x.event
  | .delivered a t _ => Completion a t

private structure Accounting (s : Config PC) : Prop where
  history : ∀ o ∈ s.history, Valid o
  pending : ∀ o ∈ s.pending, Completion o.owner o.transfer
  waiting : ∀ a h t k, s.pc a = some (.waiting h t k) → Proper h.actor h.event ∧ t = []

private theorem Accounting.advance {p : Params} {sms : Nat} {w : CellWrites}
    {s u : Config PC} {c : Choice} (inv : Accounting s)
    (move : step (launch p sms w) s c u) : Accounting u := by
  cases move with
  | @segment a pc seg mem atPC code _ _ _ =>
    refine ⟨?_, inv.pending, ?_⟩
    · intro o ho
      rcases List.mem_append.mp ho with old | last
      · exact inv.history o old
      · obtain rfl := List.mem_singleton.mp last
        trivial
    · intro b h t k hw
      dsimp only at hw
      by_cases hab : b = a
      · subst b
        rw [Function.update_self] at hw
        cases hn : ((launch p sms w).program a).next pc s.mem with
        | finish => simp [hn, Next.cursor] at hw
        | emitGroup x xs cont =>
          simp only [hn, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hw
          obtain ⟨rfl,rfl,rfl⟩ := hw
          exact ⟨emits hn, (singleton hn).2⟩
      · rw [Function.update_of_ne hab] at hw
        exact inv.waiting _ _ _ _ hw
  | @fire a h t k final values atPC _ events =>
    obtain ⟨ok, rfl⟩ := inv.waiting _ _ _ _ atPC
    cases events with
    | cons _ _ _ fire rest =>
      cases rest
      refine ⟨?_, ?_, ?_⟩
      · intro o ho
        rcases List.mem_append.mp ho with old | last
        · exact inv.history o old
        · obtain rfl := List.mem_singleton.mp last
          exact ok
      · cases fire with
        | initiate b d _ =>
          intro o ho
          rcases List.mem_cons.mp ho with rfl | old
          · exact ok.2 d rfl
          · exact inv.pending o old
        | _ => exact inv.pending
      · intro b x xs cont hw
        dsimp only at hw
        by_cases hab : b = a
        · rw [hab, Function.update_self] at hw
          cases hw
        · rw [Function.update_of_ne hab] at hw
          exact inv.waiting _ _ _ _ hw
  | @deliver pre post o _ _ pend _ _ _ _ _ _ =>
    refine ⟨?_, ?_, inv.waiting⟩
    · intro x hx
      rcases List.mem_append.mp hx with old | last
      · exact inv.history x old
      · obtain rfl := List.mem_singleton.mp last
        exact inv.pending o (by simp [pend])
    · intro x hx
      exact inv.pending x (by
        simp only [pend, List.mem_append, List.mem_cons]
        exact (List.mem_append.mp hx).imp_right Or.inr)

variable {p : Params} {sms : Nat} {w : CellWrites} {init : DistState} {cs : Schedule} {f : Config PC}

private theorem accounting (run : Run (launch p sms w) ((launch p sms w).initial init) cs f) :
    Accounting f := by
  have go : ∀ {s u ds}, Run (launch p sms w) s ds u → Accounting s → Accounting u := by
    intro s u ds r
    induction r with
    | nil => exact id
    | cons first _ ih => exact fun inv => ih (inv.advance first)
  exact go run ⟨by simp [Launch.initial], by simp [Launch.initial],
    by intro b; cases hb : (launch p sms w).start b <;> simp [Launch.initial, hb]⟩

/-- For any issuer, a reachable history only changes its delivery count
by non-plain adds. In particular this holds between an earlier delivery
and a wait that also counts a later one. -/
theorem delivery_only_adds (run : Run (launch p sms w) ((launch p sms w).initial init) cs f)
    (a : Agent) : ∀ o ∈ f.history, o.onlyAddsTo (.delivered a) := by
  intro o ho
  have ok := (accounting run).history o ho
  cases o with
  | segment => simp [Occurrence.onlyAddsTo]
  | delivered b t n =>
    change Completion b t at ok
    simp [Occurrence.onlyAddsTo, Event.onlyAddsTo, show t.completion = _ from ok]
  | issued b e =>
    obtain ⟨actor, event, data⟩ := e
    change Proper actor event at ok
    cases event <;> simp [Occurrence.onlyAddsTo, Event.onlyAddsTo]
    · rename_i bump
      exact fun h => (ok.1 bump rfl a h).elim
    · rename_i t
      intro bump hb h
      exact (ok.1 bump hb a h).elim

private theorem count_eq (a : Agent) (h : History) (ok : ∀ o ∈ h, Valid o) :
    Counter.value (fun _ => 0) (h.filterMap Occurrence.event?) (.delivered a) =
      (tickets a h).length := by
  induction h using List.reverseRecOn with
  | nil => rfl
  | append_singleton xs x ih =>
    have prior := ih fun o ho => ok o (List.mem_append_left _ ho)
    have last := ok x (List.mem_append_right _ List.mem_cons_self)
    rw [List.filterMap_append]
    unfold tickets at prior ⊢
    rw [List.filterMap_append, List.length_append]
    cases x with
    | segment => simpa [Occurrence.event?] using prior
    | issued b e =>
      simp only [List.filterMap_cons, Occurrence.event?, List.filterMap_nil,
        List.length_nil, Nat.add_zero]
      rw [counterValue_append_single]
      cases eq : e.event.bump? with
      | none => exact prior
      | some bump =>
        simp only [if_neg (last.1 bump eq a)]
        exact prior
    | delivered b t start =>
      change Completion b t at last
      simp only [List.filterMap_cons, Occurrence.event?, List.filterMap_nil]
      rw [counterValue_append_single]
      by_cases he : b = a <;>
        simp [Event.bump?, show t.completion = _ from last, he, SignalOp.apply] <;> exact prior

/-- A fired GE wait requires at least its threshold in actual deliveries
by the named issuer in the strict prefix. Tickets count occurrences, with
no injectivity requirement on transfer descriptors or nonempty splits. -/
theorem wait_requires_deliveries
    (run : Run (launch p sms w) ((launch p sms w).initial init) cs f)
    {i n : Nat} {a b : Agent}
    (wait : f.history[i]? = some (.issued b ⟨b, .wait (.delivered a) .ge n (.shmem .acquire), .noValue⟩)) :
    n ≤ (tickets a (f.history.take i)).length := by
  have tr : f.trace = (f.history.take i).filterMap Occurrence.event? ++
      (b, Event.wait (.delivered a) .ge n (.shmem .acquire)) ::
      (f.history.drop (i+1)).filterMap Occurrence.event? := by
    unfold Machine.trace
    obtain ⟨lt, atWait⟩ := List.getElem?_eq_some_iff.mp wait
    conv => lhs; rw [← List.take_append_drop i f.history, List.drop_eq_getElem_cons lt, atWait]
    rw [List.filterMap_append]
    rfl
  have held := run.waits_held tr (fun _ h => by cases h)
  have count := count_eq a (f.history.take i)
    (fun o ho => (accounting run).history o (List.mem_of_mem_take ho))
  rw [← count]
  exact held

#axiomsClean delivery_only_adds
/--
info: Trust assumptions used by delivery_only_adds:
  none
-/
#guard_msgs in
#print_trust_assumptions delivery_only_adds

#axiomsClean wait_requires_deliveries
/--
info: Trust assumptions used by wait_requires_deliveries:
  none
-/
#guard_msgs in
#print_trust_assumptions wait_requires_deliveries

open HostBarrier (midCall midTeam midRound trailCall trailTeam trailRound sendAgent)

/-- For a delivery preceding the mid-call GE wait on its physical issuer,
retain both §5.9 admissions and its initiation ticket. The completion is
ordered before that wait on the observing rank's global addresses. This
statement is local to one launch and does not order distinct calls. -/
theorem delivery_counted
    (run : Run (launch p sms w) ((launch p sms w).initial init) cs f)
    (s d : Fin p.W) (pid i j start : Nat) (q : Addr) (hq : q.space = .global d.val)
    (delivery : f.history[i]? = some (.delivered (sendAgent s pid) (transfer p s pid d) start))
    (obs : f.history[j]? = some (.issued (midProxyOf d) ⟨midProxyOf d,
      .wait (.delivered (sendAgent s pid)) .ge (targets p.W sms pid).length
        (.shmem .acquire), .noValue⟩))
    (lt : i < j) :
    (midCall d 0).RunAdmitted (midTeam p.W 0) (issued p.W sms) midRound
      (launch p sms w) f.history ∧
    (trailCall d 0).RunAdmitted (trailTeam p.W 0) (issued p.W sms) trailRound
      (launch p sms w) f.history ∧
    (targets p.W sms pid).length ≤ (tickets (sendAgent s pid) (f.history.take j)).length ∧
    start ∈ tickets (sendAgent s pid) (f.history.take j) ∧
    HB (launch p sms w) f.history q i j := by
  obtain ⟨mid, trail⟩ := barriers_admitted p sms w init run d
  refine ⟨mid, trail, wait_requires_deliveries run obs, ?_, ?_⟩
  · refine List.mem_filterMap.mpr ⟨_, List.mem_of_getElem? (l := f.history.take j)
      (i := i) (by rw [List.getElem?_take_of_lt lt]; exact delivery), ?_⟩
    simp
  · refine CountingEdge.hb ⟨sendAgent s pid, .complete (transfer p s pid d), midProxyOf d,
      .delivered (sendAgent s pid), 1, .shmem .release, .ge, (targets p.W sms pid).length,
      .shmem .acquire, lt, ?_, rfl, ?_, Or.inl rfl, ?_, ?_, ⟨rfl, rfl, Or.inr hq⟩⟩
    · rw [delivery]; rfl
    · rw [obs]; rfl
    · intro h; exact h
    · intro k x _ _ hx
      exact delivery_only_adds run _ x (List.mem_of_getElem? hx)

#axiomsClean delivery_counted
/--
info: Trust assumptions used by delivery_counted:
  same_rank_stream_join_order (semantic source)
-/
#guard_msgs in
#print_trust_assumptions delivery_counted

end VeriTile.Bench.MoeAllToAllSingle2D.Grid
