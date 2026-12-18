import VeriTile.Dist.HostBarrier
import VeriTile.Dist.Meta.PrintTrustAssumptions
import VeriTile.Meta.StatementAudit

/-! Witness for `VeriTile.Dist.HostBarrier.Call.singleton_iff` (#2057, owner list 51 item 9 (b)).

A concrete two-PE, single-call counted run at phase 1 from `l.initial σ` in the
style of `VeriTile.Tests.T08PlanSequence.Counted.two_calls_counted`. PE 0
submits one unsignalled one-cell put before the barrier on the same stream; both
proxies wait for the delivery, arrive on `.rendezvous 1`, and depart at count 2.
`singleton_call_counted` proves both sides of `Call.singleton_iff` on this run,
and `duplicate_submission_rejected` shows a concrete negative control where
repeating a transfer-carrying submission still satisfies `Call.RunAdmitted` but
fails `Call.DistinctActions` and therefore fails `Call.RunAdmittedSeq` via
`Call.singleton_iff`. -/

namespace VeriTile.Tests.HostBarrierSingletonWitness
open VeriTile.Dist VeriTile.Dist.HostBarrier
open VeriTile.Dist.CurrentStreamOrder (Action)
open VeriTile.Dist.StreamJoinOrder (HostStep)

def writer : Agent := .cta ⟨0, [0]⟩
def proxy (r : Nat) : Agent := .cta ⟨r, [1]⟩
def src : Addr := ⟨.global 0, "send", 0⟩
def dst : Addr := ⟨.global 1, "receive", 0⟩
def put : Transfer :=
  ⟨[src], [dst], Bool.true, some ⟨.delivered writer, .add, 1, .shmem .release⟩⟩

private def submit (r : Nat) (a : Agent) (site : String) (n : Nat) : HostStep :=
  ⟨[(⟨r, 0⟩, ⟨a, site, n⟩)], none⟩

def localCall : Call :=
  ⟨0, ⟨0, 0⟩, "barrier",
   [submit 0 writer "put" 1, submit 0 (proxy 0) "barrier" 1], 1, proxy 0⟩

def peerCall : Call :=
  ⟨1, ⟨1, 0⟩, "barrier",
   [submit 1 (proxy 1) "barrier" 1], 0, proxy 1⟩

def team : List Call := [localCall, peerCall]
def sends : Issued := fun a => if a.site = "put" then [(writer, 1)] else []
def delivered1 : Event := .wait (.delivered writer) .ge 1 (.shmem .acquire)
def arrival : Event := .bump ⟨.rendezvous 1, .add, 1, .shmem .release⟩
def depart2 : Event := .wait (.rendezvous 1) .ge 2 (.shmem .acquire)

private def code (a : Agent) : List Event :=
  if a = writer then [.initiate put]
  else
    let b := if a = proxy 0 then localCall else peerCall
    b.plan team sends ⟨0, 1⟩

def launch (w : CellWrites) : Launch Nat where
  program a := ⟨fun _ => ⟨a, some, fun _ => ∅, fun _ => ∅⟩,
    fun pc _ => match (code a)[pc]? with
      | some e => .emitGroup ⟨a, e, .noValue⟩ [] (fun _ => pc+1)
      | none => .finish⟩
  start a := if a = writer ∨ a = proxy 0 ∨ a = proxy 1 then some 0 else none
  symm := fun r => r == "receive"
  reach := .ownRank
  gridRank := fun _ => 2
  abstractInitial := fun _ => 0
  roster c := if c = .rendezvous 1 then some [proxy 0, proxy 1] else none
  cells := w

private def pair (a : Agent) (e : Event) : List Occurrence :=
  [.segment a ∅ ∅, .issued a ⟨a, e, .noValue⟩]

def history : List Occurrence :=
  pair writer (.initiate put) ++ [.delivered writer put 1] ++
  pair (proxy 0) delivered1 ++ pair (proxy 1) delivered1 ++
  pair (proxy 0) arrival ++ pair (proxy 1) arrival ++
  pair (proxy 0) depart2 ++ pair (proxy 1) depart2 ++
  [.segment writer ∅ ∅, .segment (proxy 0) ∅ ∅, .segment (proxy 1) ∅ ∅]

private def Proper : Occurrence → Prop
  | .segment _ r w => r = ∅ ∧ w = ∅
  | .issued a e => e.actor = a
  | .delivered .. => True

private theorem proper : ∀ x ∈ history, Proper x := by
  simp [history, pair, Proper]

private theorem owner {h : List Occurrence} (hp : ∀ x ∈ h, Proper x) (p : Agent)
    (i : Nat) (a : Agent) (e : Emission) (eq : h[i]? = some (.issued a e))
    (act : e.actor = p) : a = p :=
  (show e.actor = a from hp _ (List.mem_of_getElem? eq)).symm.trans act

private theorem first_events (b : Call) (h : List Occurrence) (plan : List Event)
    (hp : ∀ x ∈ h, Proper x) (pre : plan <+: agentEvents b.proxy h) :
    b.RunsPlanFirst plan h := by
  refine ⟨owner hp _, ?_⟩
  intro i x hx prog lt
  have good := hp x (List.mem_of_getElem? hx)
  cases x with
  | delivered => trivial
  | segment => exact good
  | issued a e =>
    have eq : a = b.proxy := Option.some.inj prog
    subst eq
    refine ⟨good, ?_⟩
    let n := (agentEvents b.proxy (h.take i)).length
    have bound : n < plan.length := by unfold n; omega
    calc
      plan[n]? = (agentEvents b.proxy h)[n]? := by
        obtain ⟨tail, ht⟩ := pre
        rw [← ht, List.getElem?_append_left bound]
      _ = some e.event := by
        have split : h = h.take i ++ .issued b.proxy e :: h.drop (i+1) := by
          obtain ⟨lt, hi⟩ := List.getElem?_eq_some_iff.mp hx
          simpa only [List.drop_eq_getElem_cons lt, hi] using (List.take_append_drop i h).symm
        rw [split, agentEvents, List.filterMap_append, ← agentEvents,
          List.getElem?_append_right (le_refl _)]
        simp

private def parked (s : Config Nat) (a : Agent) (pc : Nat) (e : Event) : Config Nat :=
  { s with history := s.history ++ [.segment a ∅ ∅],
           pc := Function.update s.pc a (some (.waiting ⟨a, e, .noValue⟩ [] (fun _ => pc+1))) }

private def advanced (s : Config Nat) (a : Agent) (pc : Nat) (e : Event) : Config Nat :=
  { s with history := s.history ++ pair a e,
           pc := Function.update s.pc a (some (.ready (pc+1))) }

private theorem park {w : CellWrites} {s : Config Nat} {a : Agent} {pc : Nat} {e : Event}
    (ready : s.pc a = some (.ready pc)) (atPC : (code a)[pc]? = some e) :
    step (launch w) s (.agent a) (parked s a pc e) := by
  convert step.segment (l := launch w) ready rfl rfl (by simp [launch]) rfl using 1
  simp [launch, parked, atPC, Next.cursor]

private def queued (s : Config Nat) (pc : Nat) : Config Nat :=
  { advanced s writer pc (.initiate put) with
    pending := [⟨writer, put, s.history.length+1, none⟩] }

private def copied (w : CellWrites) (s : Config Nat) (pc : Nat) : Config Nat :=
  { advanced s writer pc (.initiate put) with
    mem := w.put s.mem dst (s.mem.cell src)
    history := s.history ++ pair writer (.initiate put) ++
      [.delivered writer put (s.history.length+1)] }

private theorem send {w : CellWrites} {s : Config Nat} (pc : Nat)
    (ready : s.pc writer = some (.ready pc)) (atPC : (code writer)[pc]? = some (.initiate put))
    (empty : s.pending = []) :
    Run (launch w) s [.agent writer, .agent writer] (queued s pc) := by
  refine .cons (park ready atPC) (.cons ?_ (.nil _))
  convert step.fire (l := launch w) (s := parked s writer pc (.initiate put)) (a := writer)
    (h := ⟨writer, .initiate put, .noValue⟩) (t := []) (k := fun _ => pc+1)
    (by simp [parked]) (by simp [writer, Agent.within, Agent.cta?])
    (.cons (by simp [Event.AccessibleBy, Event.accesses, put]) (by simp [Event.accesses, put])
      (by simp [PendingFence, parked, empty]) (.initiate _ _ rfl) (.nil _)) using 1
  simp [parked, queued, advanced, pair, Function.update_idem, List.append_assoc, empty, put]

private theorem deliver {w : CellWrites} {s : Config Nat} (pc : Nat)
    (empty : s.pending = [])
    (count : (queued s pc).count? (launch w).initialCount (.delivered writer) = some pc) :
    step (launch w) (queued s pc) (.delivery (s.history.length+1)) (copied w s pc) := by
  have acc : (Event.complete put).AccessibleBy (launch w).symm writer := by
    intro k p m h
    change (k, p, m) ∈ [(.store, dst, .plain), (.load, src, .plain)] at h
    simp at h
    rcases h with ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩
    · exact ⟨trivial, Or.inr rfl⟩
    · exact ⟨trivial, Or.inl rfl⟩
  convert step.deliver (l := launch w) (s := queued s pc) (pre := []) (post := [])
    (o := ⟨writer, put, s.history.length+1, none⟩)
    (b := ⟨.delivered writer, .add, 1, .shmem .release⟩) (old := pc)
    rfl rfl (fun _ => count) (by simp) (fun _ h => by cases h) acc (by simp) using 1
  simp only [copied, advanced, empty]
  rfl

private theorem advance {w : CellWrites} {s : Config Nat} {f : Config Nat} {cs : Schedule}
    (r pc : Nat) (e : Event) (ready : s.pc (proxy r) = some (.ready pc))
    (atPC : (code (proxy r))[pc]? = some e) (empty : s.pending = [])
    (noAccess : e.accesses = [])
    (ok : Fire (launch w) (parked s (proxy r) pc e).toMachine
      ⟨proxy r, e, .noValue⟩ s.mem s.pending none)
    (rest : Run (launch w) (advanced s (proxy r) pc e) cs f) :
    Run (launch w) s (.agent (proxy r) :: .agent (proxy r) :: cs) f := by
  refine .cons (park ready atPC) (.cons ?_ rest)
  convert step.fire (l := launch w) (s := parked s (proxy r) pc e) (a := proxy r)
    (h := ⟨proxy r, e, .noValue⟩) (t := []) (k := fun _ => pc+1)
    (by simp [parked]) (by simp [proxy, Agent.within, Agent.cta?])
    (.cons (by simp [Event.AccessibleBy, noAccess]) (by simp [noAccess])
      (by simp [PendingFence, parked, empty]) ok (.nil _)) using 1
  simp [parked, advanced, pair, Function.update_idem, List.append_assoc]

private theorem thenRun {l : Launch Nat} {s t u} {cs ds}
    (p : Run l s cs t) (q : Run l t ds u) : Run l s (cs ++ ds) u := by
  induction p with
  | nil => exact q
  | cons h _ ih => exact .cons h (ih q)

private def phaseSteps : Schedule :=
  [.agent writer, .agent writer, .delivery 1,
   .agent (proxy 0), .agent (proxy 0), .agent (proxy 1), .agent (proxy 1),
   .agent (proxy 0), .agent (proxy 0), .agent (proxy 1), .agent (proxy 1),
   .agent (proxy 0), .agent (proxy 0), .agent (proxy 1), .agent (proxy 1)]

private def phase1 (w : CellWrites) (s : Config Nat) : Config Nat :=
  let z := copied w s 0
  let x := advanced (advanced z (proxy 0) 0 delivered1) (proxy 1) 0 delivered1
  let y := advanced (advanced x (proxy 0) 1 arrival) (proxy 1) 1 arrival
  advanced (advanced y (proxy 0) 2 depart2) (proxy 1) 2 depart2

private def stopped (s : Config Nat) (a : Agent) : Config Nat :=
  { s with pc := Function.update s.pc a none, history := s.history ++ [.segment a ∅ ∅] }

private theorem stop {w : CellWrites} {s : Config Nat} {f : Config Nat} {cs : Schedule}
    (a : Agent) (pc : Nat) (ready : s.pc a = some (.ready pc)) (last : (code a)[pc]? = none)
    (rest : Run (launch w) (stopped s a) cs f) :
    Run (launch w) s (.agent a :: cs) f := by
  refine .cons ?_ rest
  convert step.segment (l := launch w) ready rfl rfl (by simp [launch]) rfl using 1
  simp [launch, stopped, last, Next.cursor]

private def initial (w : CellWrites) (σ : DistState) := (launch w).initial σ
private def finished (s : Config Nat) :=
  stopped (stopped (stopped s writer) (proxy 0)) (proxy 1)

def schedule : Schedule :=
  phaseSteps ++ [.agent writer, .agent (proxy 0), .agent (proxy 1)]

set_option maxRecDepth 4000 in
set_option maxHeartbeats 1200000 in
private theorem run_phase1 (w : CellWrites) (σ : DistState) :
    Run (launch w) (initial w σ) phaseSteps (phase1 w (initial w σ)) := by
  refine thenRun (send 0 rfl rfl rfl) (.cons (deliver 0 rfl rfl) ?_)
  refine advance 0 0 delivered1 rfl rfl rfl rfl (.wait _ _ _ _ _ 1 rfl (le_refl _)) ?_
  refine advance 1 0 delivered1 rfl rfl rfl rfl (.wait _ _ _ _ _ 1 rfl (le_refl _)) ?_
  refine advance 0 1 arrival rfl rfl rfl rfl (.bump _ _ 0 (fun _ => rfl)) ?_
  refine advance 1 1 arrival rfl rfl rfl rfl (.bump _ _ 1 (fun _ => rfl)) ?_
  refine advance 0 2 depart2 rfl rfl rfl rfl (.wait _ _ _ _ _ 2 rfl (le_refl _)) ?_
  exact advance 1 2 depart2 rfl rfl rfl rfl (.wait _ _ _ _ _ 2 rfl (le_refl _)) (.nil _)

private theorem final_history (w : CellWrites) (σ : DistState) :
    (finished (phase1 w (initial w σ))).history = history := by
  simp only [finished, stopped, phase1, copied, advanced, initial, Launch.initial,
    history, pair, List.length_nil, List.nil_append, List.append_assoc]
  rfl

private theorem final_complete (w : CellWrites) (σ : DistState) :
    Complete (finished (phase1 w (initial w σ))) := by
  refine ⟨?_, ?_⟩
  · intro a
    by_cases hw : a = writer
    · subst a; rfl
    by_cases h0 : a = proxy 0
    · subst a; rfl
    by_cases h1 : a = proxy 1
    · subst a; rfl
    simp only [finished, stopped, phase1, copied, advanced, Function.update_of_ne hw,
      Function.update_of_ne h0, Function.update_of_ne h1]
    simp [initial, Launch.initial, launch, hw, h0, h1]
  · simp [finished, stopped, phase1, copied, advanced, initial, Launch.initial]

set_option maxRecDepth 4000 in
set_option maxHeartbeats 1200000 in
private theorem run_complete (w : CellWrites) (σ : DistState) :
    Run (launch w) ((launch w).initial σ) schedule (finished (phase1 w (initial w σ))) :=
  thenRun (run_phase1 w σ)
    (stop writer 1 rfl rfl (stop (proxy 0) 3 rfl rfl (stop (proxy 1) 3 rfl rfl (.nil _))))

private theorem rhs_admitted (w : CellWrites) :
    localCall.RunAdmitted team sends ⟨0, 1⟩ (launch w) history ∧
      ∀ b ∈ team, b.DistinctActions sends := by
  refine ⟨⟨?_, ?_, rfl, rfl, ?_⟩, ?_⟩
  · refine ⟨List.mem_cons_self .., ?_, ?_⟩
    · change [0, 1].Nodup; decide
    · simp only [team, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true]
      constructor
      · exact ⟨rfl, ⟨[1], rfl⟩, ⟨⟨proxy 0, "barrier", 1⟩, by decide⟩,
          (fun _ h => by cases h), by decide, by decide⟩
      · exact ⟨rfl, ⟨[1], rfl⟩, ⟨⟨proxy 1, "barrier", 1⟩, by decide⟩,
          (fun _ h => by cases h), by decide, by decide⟩
  · simp only [Call.TeamRunsPlanFirst, team, List.forall_mem_cons, List.not_mem_nil,
      false_implies, implies_true, and_true]
    constructor <;> exact first_events _ _ _ proper ⟨[], rfl⟩
  · simp only [team, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true]
    constructor <;> decide
  · simp only [team, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true]
    constructor <;> (unfold Call.DistinctActions; decide)

/-- Witness for `Call.singleton_iff`: a concrete phase-1 counted run from
`l.initial σ` with one real delivery, two fired delivery waits, and both proxies
departing at count 2. Proves both sides of `Call.singleton_iff` via the iff
itself (`.mpr` and `.mp`). -/
theorem singleton_call_counted (w : CellWrites) (σ : DistState) :
    let l := launch w
    ∃ f, Run l (l.initial σ) schedule f ∧ Complete f ∧ f.history = history ∧
      f.mem.cell dst = σ.cell src ∧
      f.count? l.initialCount (.delivered writer) = some 1 ∧
      f.count? l.initialCount (.rendezvous 1) = some 2 ∧
      (∀ r < 2, agentEvents (proxy r) f.history = [delivered1, arrival, depart2]) ∧
      localCall.RunAdmittedSeq team [] sends 0 l f.history ∧
      (localCall.RunAdmitted team sends ⟨0, 1⟩ l f.history ∧
        ∀ b ∈ team, b.DistinctActions sends) := by
  intro l
  have run : Run l (l.initial σ) schedule (finished (phase1 w (initial w σ))) := run_complete w σ
  have hist : (finished (phase1 w (initial w σ))).history = history := final_history w σ
  have hiff := Call.singleton_iff run localCall team sends 0
  have hRhs : localCall.RunAdmitted team sends ⟨0, 1⟩ l (finished (phase1 w (initial w σ))).history ∧
      ∀ b ∈ team, b.DistinctActions sends := by
    rw [hist]; exact rhs_admitted w
  have hSeq : localCall.RunAdmittedSeq team [] sends 0 l
      (finished (phase1 w (initial w σ))).history := hiff.mpr hRhs
  have hRhsViaIff : localCall.RunAdmitted team sends ⟨0, 1⟩ l
      (finished (phase1 w (initial w σ))).history ∧
      ∀ b ∈ team, b.DistinctActions sends := hiff.mp hSeq
  refine ⟨finished (phase1 w (initial w σ)), run, final_complete w σ, hist, ?_, ?_, ?_, ?_,
    hSeq, hRhsViaIff⟩
  · change (w.put σ dst (σ.cell src)).cell dst = σ.cell src
    exact w.read_same σ dst (σ.cell src)
  · simp only [Machine.count?, Machine.trace, hist]; rfl
  · simp only [Machine.count?, Machine.trace, hist]; rfl
  · rw [hist]
    intro r hr
    match r with
    | 0 => rfl
    | 1 => rfl
    | _ + 2 => omega

/-- Negative control: PE 0 submits the same transfer-carrying action twice
before its phase-1 barrier. `Call.covered` deduplicates the action so the plan
and legacy `Call.RunAdmitted` still hold on the same completed run, but
`Call.DistinctActions` fails and `Call.singleton_iff` therefore rejects
`Call.RunAdmittedSeq`. -/
def dupLocalCall : Call :=
  ⟨0, ⟨0, 0⟩, "barrier",
   [submit 0 writer "put" 1, submit 0 writer "put" 1, submit 0 (proxy 0) "barrier" 1], 2, proxy 0⟩

def dupTeam : List Call := [dupLocalCall, peerCall]

theorem duplicate_submission_rejected (w : CellWrites) (σ : DistState) :
    let l := launch w
    ∃ f, Run l (l.initial σ) schedule f ∧ Complete f ∧ f.history = history ∧
      dupLocalCall.RunAdmitted dupTeam sends ⟨0, 1⟩ l f.history ∧
      ¬ dupLocalCall.DistinctActions sends ∧
      ¬ dupLocalCall.RunAdmittedSeq dupTeam [] sends 0 l f.history := by
  intro l
  have run : Run l (l.initial σ) schedule (finished (phase1 w (initial w σ))) := run_complete w σ
  have hist : (finished (phase1 w (initial w σ))).history = history := final_history w σ
  have hAdm : dupLocalCall.RunAdmitted dupTeam sends ⟨0, 1⟩ l history := by
    refine ⟨?_, ?_, rfl, rfl, ?_⟩
    · refine ⟨List.mem_cons_self .., ?_, ?_⟩
      · change [0, 1].Nodup; decide
      · simp only [dupTeam, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true,
          and_true]
        constructor
        · exact ⟨rfl, ⟨[1], rfl⟩, ⟨⟨proxy 0, "barrier", 1⟩, by decide⟩,
            (fun _ h => by cases h), by decide, by decide⟩
        · exact ⟨rfl, ⟨[1], rfl⟩, ⟨⟨proxy 1, "barrier", 1⟩, by decide⟩,
            (fun _ h => by cases h), by decide, by decide⟩
    · simp only [Call.TeamRunsPlanFirst, dupTeam, List.forall_mem_cons, List.not_mem_nil,
        false_implies, implies_true, and_true]
      constructor <;> exact first_events _ _ _ proper ⟨[], rfl⟩
    · simp only [dupTeam, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true,
        and_true]
      constructor <;> decide
  have hNotDist : ¬ dupLocalCall.DistinctActions sends := by
    unfold Call.DistinctActions; decide
  have hNotSeq : ¬ dupLocalCall.RunAdmittedSeq dupTeam [] sends 0 l
      (finished (phase1 w (initial w σ))).history := by
    intro hSeq
    exact hNotDist (((Call.singleton_iff run dupLocalCall dupTeam sends 0).mp hSeq).2
      dupLocalCall (List.mem_cons_self ..))
  exact ⟨finished (phase1 w (initial w σ)), run, final_complete w σ, hist,
    hist ▸ hAdm, hNotDist, hNotSeq⟩

def concreteWrites : CellWrites where
  put := DistState.putCell
  read_same := DistState.cell_putCell
  read_other := fun s p q v h => s.cell_putCell_ne h v
  local_frame := by intro s p v a; cases a <;> rfl
  commute := fun s p q u v h => s.putCell_commute h u v

def concreteState : DistState where
  numRanks := 2
  cell p := if p = src then .of .nat 42 else .of .nat 0
  context _ := ⟨fun _ _ _ => none, fun _ _ => 0, fun _ => 1⟩

/-- Closed concrete instance of `singleton_call_counted` (zero binders),
demonstrating inhabitedness of `CellWrites` and `DistState` with a non-zero
transferred payload (`42`). -/
theorem singleton_call_counted_closed :
    let l := launch concreteWrites
    ∃ f, Run l (l.initial concreteState) schedule f ∧ Complete f ∧ f.history = history ∧
      f.mem.cell dst = .of .nat 42 ∧
      f.count? l.initialCount (.delivered writer) = some 1 ∧
      f.count? l.initialCount (.rendezvous 1) = some 2 ∧
      (∀ r < 2, agentEvents (proxy r) f.history = [delivered1, arrival, depart2]) ∧
      localCall.RunAdmittedSeq team [] sends 0 l f.history ∧
      (localCall.RunAdmitted team sends ⟨0, 1⟩ l f.history ∧
        ∀ b ∈ team, b.DistinctActions sends) := by
  simpa [concreteState] using singleton_call_counted concreteWrites concreteState

#axiomsClean singleton_call_counted
/--
info: Trust assumptions used by singleton_call_counted:
  same_rank_stream_join_order (semantic source)
-/
#guard_msgs in
#print_trust_assumptions singleton_call_counted

#axiomsClean singleton_call_counted_closed
/--
info: Trust assumptions used by singleton_call_counted_closed:
  same_rank_stream_join_order (semantic source)
-/
#guard_msgs in
#print_trust_assumptions singleton_call_counted_closed

#axiomsClean duplicate_submission_rejected
/--
info: Trust assumptions used by duplicate_submission_rejected:
  same_rank_stream_join_order (semantic source)
-/
#guard_msgs in
#print_trust_assumptions duplicate_submission_rejected

end VeriTile.Tests.HostBarrierSingletonWitness
