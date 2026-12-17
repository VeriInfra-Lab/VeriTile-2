import bench.dist.tutorials.T08.Proofs.RingReuseN
import VeriTile.Dist.Judgment
import VeriTile.Meta.StatementAudit
import Mathlib.Algebra.BigOperators.Group.Finset.Basic

/-! #1274. Unsigned §5.9 repeated-call checks. The T08 client isolates
two RS:828 calls on a fresh host counter. It does not model context setup,
the data path, peer flag reuse, or an entire benchmark loop. -/

namespace VeriTile.Tests.T08PlanSequence
open VeriTile.Dist VeriTile.Dist.HostBarrier
open Frontend.TritonDist.Shmem (TeamRound)

/-- The counter does not depend on the phase: every call of one key uses it. -/
private theorem counter_phase (key i j : Nat) : counter ⟨key, i⟩ = counter ⟨key, j⟩ := rfl

/-- The plan's shape: delivery waits, then M2's arrive and departure wait for
`phase * team.length` on the host counter. -/
private theorem plan_eq (d : Call) (team : List Call) (issued : Issued) (r : TeamRound) :
    d.plan team issued r = team.flatMap (·.waits issued) ++
      [.bump ⟨counter r, .add, 1, .shmem .release⟩,
       .wait (counter r) .ge (r.phase * team.length) (.shmem .acquire)] := rfl

private theorem waits_no_bump (k : Call) (issued : Issued) : ∀ e ∈ k.waits issued, e.bump? = none := by
  intro e he
  simp only [Call.waits, List.mem_filterMap] at he
  obtain ⟨a, -, h⟩ := he
  split at h <;> cases h; rfl

private theorem waits_arrivals (team : List Call) (issued : Issued) (a : Agent) (c : Counter) :
    Trace.arrivals ((team.flatMap (·.waits issued)).map (a, ·)) a c = 0 := by
  simp only [Trace.arrivals, List.countP_eq_zero, List.mem_map, List.mem_flatMap]
  rintro _ ⟨e, ⟨k, -, he⟩, rfl⟩
  simp [waits_no_bump k issued e he]

/-- One call contributes exactly one arrival of its agent on the host counter. -/
private theorem plan_arrivals (d : Call) (team : List Call) (issued : Issued) (r : TeamRound) (a : Agent) :
    Trace.arrivals ((d.plan team issued r).map (a, ·)) a (counter r) = 1 := by
  rw [plan_eq, List.map_append, Trace.arrivals, List.countP_append, ← Trace.arrivals, waits_arrivals]
  simp [Event.bump?]

/-- Agent `a` runs the plans of calls 1..n of key `key` in order; call `i` has
member list `teams i` and is run by `a` as `self i`. -/
def seqTrace (a : Agent) (key : Nat) (self : Nat → Call) (teams : Nat → List Call)
    (issued : Issued) (n : Nat) : Trace :=
  (List.range n).flatMap fun i => ((self (i+1)).plan (teams (i+1)) issued ⟨key, i+1⟩).map (a, ·)

private theorem seqTrace_arrivals (a : Agent) (key : Nat) (self : Nat → Call) (teams : Nat → List Call)
    (issued : Issued) (n p : Nat) :
    Trace.arrivals (seqTrace a key self teams issued n) a (counter ⟨key, p⟩) = n := by
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [seqTrace, List.range_succ, List.flatMap_append, ← seqTrace, Trace.arrivals,
      List.countP_append, ← Trace.arrivals, ih, List.flatMap_singleton, ← Trace.arrivals,
      counter_phase key p (n+1), plan_arrivals]

/-- When agent `a` issues the departure wait of its (n+1)-th
call, it has arrived n+1 times on the host counter, and that wait is for
`(n+1) * team.length`. This is `RosterDiscipline`'s phase rule (R-c,
`n = arrivals pre * members.length`) with the roster equal to the team's
agents: the phase must be the index of the call among the agent's calls on
this counter, counted from the start of the trace. -/
theorem departure_wait (a : Agent) (key : Nat) (self : Nat → Call) (teams : Nat → List Call)
    (issued : Issued) (n : Nat) :
    let r : TeamRound := ⟨key, n+1⟩
    let plan := (self (n+1)).plan (teams (n+1)) issued r
    let pre := seqTrace a key self teams issued n ++ (plan.dropLast).map (a, ·)
    seqTrace a key self teams issued (n+1) = pre ++ [(a, .wait (counter r) .ge ((n+1) * (teams (n+1)).length) (.shmem .acquire))] ∧
    Trace.arrivals pre a (counter r) = n + 1 := by
  intro r plan pre
  have hplan : plan = plan.dropLast ++ [.wait (counter r) .ge ((n+1) * (teams (n+1)).length) (.shmem .acquire)] := by
    simp only [plan, plan_eq, r]; simp
  refine ⟨?_, ?_⟩
  · rw [seqTrace, List.range_succ, List.flatMap_append, ← seqTrace, List.flatMap_singleton]
    show _ ++ plan.map (a, ·) = _
    conv_lhs => rw [hplan]
    simp [pre]
  · have hd : plan.dropLast = (teams (n+1)).flatMap (·.waits issued) ++ [.bump ⟨counter r, .add, 1, .shmem .release⟩] := by
      simp only [plan, plan_eq]
      rw [List.dropLast_append_of_ne_nil (by simp)]; rfl
    simp only [pre, Trace.arrivals, List.countP_append] at ⊢
    rw [← Trace.arrivals, show counter r = counter ⟨key, 0⟩ from rfl, seqTrace_arrivals, hd,
      List.map_append, List.countP_append, ← Trace.arrivals, waits_arrivals]
    simp [Event.bump?, counter]; rfl

/-- With add-1 writes only, a counter's value is its initial value plus the
number of writes to it. -/
private theorem value_add_only (init : Counter → Nat) (tr : Trace) (c : Counter)
    (h : ∀ x ∈ tr, ∀ b, x.2.bump? = some b → b.counter = c → b.op = .add ∧ b.amount = 1) :
    Counter.value init tr c = init c + tr.countP (fun x => x.2.bump?.map Bump.counter = some c) := by
  unfold Counter.value
  generalize init c = v
  induction tr generalizing v with
  | nil => simp
  | cons x tr ih =>
    have ih' := ih (fun y hy => h y (List.mem_cons_of_mem _ hy))
    rw [List.foldl_cons, ih', List.countP_cons]
    cases hb : x.2.bump? with
    | none => simp
    | some b =>
      by_cases hc : b.counter = c
      · obtain ⟨hop, ham⟩ := h x (List.mem_cons_self ..) b hb hc
        simp [hc, hop, ham, SignalOp.apply]
        exact (Nat.add_right_comm _ _ _).trans (Nat.add_assoc _ _ _)
      · simp [hc]

/-- All team members' events of calls 1..n, in some order. -/
def roundsTrace (key : Nat) (teams : Nat → List Call) (issued : Issued) (n : Nat) : Trace :=
  (List.range n).flatMap fun i =>
    (teams (i+1)).flatMap fun k => (k.plan (teams (i+1)) issued ⟨key, i+1⟩).map (k.proxy, ·)

private theorem plan_bumps (d : Call) (team : List Call) (issued : Issued) (r : TeamRound) :
    ∀ e ∈ d.plan team issued r, ∀ b, e.bump? = some b → b = ⟨counter r, .add, 1, .shmem .release⟩ := by
  intro e he b hb
  rw [plan_eq, List.mem_append] at he
  rcases he with he | he
  · obtain ⟨k, -, hk⟩ := List.mem_flatMap.mp he
    rw [waits_no_bump k issued e hk] at hb; cases hb
  · simp at he; rcases he with rfl | rfl <;> simp_all [Event.bump?]

private theorem rounds_count (key p : Nat) (teams : Nat → List Call) (issued : Issued) (n N : Nat)
    (len : ∀ i, (teams (i+1)).length = N) :
    (roundsTrace key teams issued n).countP (fun x => x.2.bump?.map Bump.counter = some (counter ⟨key, p⟩)) = n * N := by
  induction n with
  | zero => simp [roundsTrace]
  | succ n ih =>
    rw [roundsTrace, List.range_succ, List.flatMap_append, ← roundsTrace, List.countP_append, ih,
      List.flatMap_singleton, List.countP_flatMap]
    have one : ∀ k ∈ teams (n+1), ((k.plan (teams (n+1)) issued ⟨key, n+1⟩).map (k.proxy, ·)).countP
        (fun x => x.2.bump?.map Bump.counter = some (counter ⟨key, p⟩)) = 1 := by
      intro k _
      have := plan_arrivals k (teams (n+1)) issued ⟨key, n+1⟩ k.proxy
      rw [counter_phase key p (n+1)]
      simpa [Trace.arrivals, List.countP_map, Function.comp_def] using this
    simp only [Function.comp_def]
    rw [List.map_congr_left one]
    simp [len n, Nat.succ_mul]

/-- Cumulative count on one counter: after every member of calls 1..n has run
its plan, in any interleaving `tr`, the host counter (initial count 0) holds
`n * N` when every call has `N` members, which is the n-th departure wait. -/
theorem value_after_rounds (key p : Nat) (teams : Nat → List Call) (issued : Issued) (n N : Nat)
    (len : ∀ i, (teams (i+1)).length = N) (tr : Trace) (perm : tr.Perm (roundsTrace key teams issued n)) :
    Counter.value (fun _ => 0) tr (counter ⟨key, p⟩) = n * N := by
  have bumps : ∀ x ∈ roundsTrace key teams issued n, ∀ b, x.2.bump? = some b →
      b = ⟨counter ⟨key, p⟩, .add, 1, .shmem .release⟩ := by
    intro x hx b hb
    simp only [roundsTrace, List.mem_flatMap, List.mem_map, List.mem_range] at hx
    obtain ⟨i, -, k, -, e, he, rfl⟩ := hx
    rw [plan_bumps k _ issued _ e he b hb, counter_phase key (i+1) p]
  rw [value_add_only _ _ _ (fun x hx b hb _ => by rw [bumps x (perm.mem_iff.mp hx) b hb]; exact ⟨rfl, rfl⟩),
    perm.countP_eq, rounds_count key p teams issued n N len]
  simp

/-- Cumulative count with no distinctness hypothesis: the later `c_a` is the
earlier one plus the transfers of `a` in the newly covered (distinct) actions. -/
theorem count_cumulative (b : Call) (issued : Issued) (a : Agent) (m : Nat) :
    let f := fun x => (((issued x).filter (·.1 = a)).map (·.2)).sum
    ({b with callAt := b.callAt + m} : Call).count issued a =
      b.count issued a +
        ∑ x ∈ (coveredAt b.history b.stream (b.callAt + m)).toFinset \
              (coveredAt b.history b.stream b.callAt).toFinset, f x := by
  intro f
  have key : ∀ c : Call, c.count issued a = ∑ x ∈ (coveredAt c.history c.stream c.callAt).toFinset, f x := by
    intro c
    have : c.count issued a = (c.covered.map f).sum := by
      unfold Call.count
      induction c.covered with
      | nil => rfl
      | cons x l ih => simp [List.flatMap_cons, List.filter_append, ih, f]
    rw [this, Call.covered, ← List.sum_toFinset _ (List.nodup_dedup _)]
    congr 1; ext; simp
  rw [key, key]
  have sub : (coveredAt b.history b.stream b.callAt).toFinset ⊆
      (coveredAt b.history b.stream (b.callAt + m)).toFinset := by
    intro x hx
    simp only [List.mem_toFinset] at hx ⊢
    obtain ⟨t, ht⟩ : coveredAt b.history b.stream b.callAt <+: coveredAt b.history b.stream (b.callAt + m) := by
      induction m with
      | zero => exact List.prefix_refl _
      | succ m ih => exact ih.trans (List.prefix_append _ _)
    rw [← ht]; exact List.mem_append_left _ hx
  rw [← Finset.sum_sdiff sub, Nat.add_comm]

/-! ## Two RS:828 calls on a four-PE ring

The first call uses the *same* host submission history as the second,
at cut zero. The R-stream actions in between include the RS:106 reset.
None issues a device transfer in this projection. We run the original
RingReuseN scheduler and check its full occurrence list, including empty
segments. The program-start barriers RS:167 and T08:505 are outside the
model. This instance requires its own counter starting at zero. -/

open VeriTile.Bench.T08.RingReuse (proxy arrival depart)
open VeriTile.Bench.T08.RingReuseN
open private record runPhase runPhase_arrival runPhase_depart run_append isProxyBelow
  from bench.dist.tutorials.T08.Proofs.RingReuseN

def first (r : Nat) : Call := { callN 4 r Bool.true with callAt := 0 }
def startTeam : List Call := (List.range 4).map first
def nextTeam : List (Call × List Call) := [(callN 4 0 Bool.true, teamN 4 Bool.true)]
def issued : Issued := fun _ => []

def sweep (e : Event) : List Occurrence :=
  (List.range 4).flatMap fun r =>
    [.segment (proxy r) ∅ ∅, .issued (proxy r) ⟨proxy r, e, .noValue⟩]

def log : List Occurrence := sweep arrival ++ sweep (depart 4) ++ sweep arrival ++ sweep (depart 8)

private theorem start_ok : (first 0).TeamAdmitted startTeam issued where
  member := List.mem_map.mpr ⟨0, by decide, rfl⟩
  distinct := by change [0,1,2,3].Nodup; decide
  admitted := by
    intro b hb
    obtain ⟨r, hr, rfl⟩ := List.mem_map.mp hb
    refine ⟨rfl, ⟨[1], rfl⟩, ⟨action r "RS:828" 1, ?_⟩, ?_, ?_, ?_⟩
    · exact List.mem_singleton_self _
    · intro _ h; cases h
    · intro _ _ _ h; cases h
    · intro _ _ _ h; cases h

private theorem earlier : Call.Earlier startTeam (teamN 4 Bool.true) := by
  intro a ha b hb eq
  obtain ⟨r, _, rfl⟩ := List.mem_map.mp ha
  obtain ⟨s, _, rfl⟩ := List.mem_map.mp hb
  change r = s at eq
  subst s
  exact ⟨rfl, rfl, Nat.succ_pos _⟩

private def Plain : Occurrence → Prop
  | .segment _ r w => r = ∅ ∧ w = ∅
  | .issued a e => e.actor = a
  | .delivered .. => False

private theorem plain : ∀ x ∈ log, Plain x := by
  have ok (e) : ∀ x ∈ sweep e, Plain x := by
    intro x hx
    obtain ⟨r, _, hx⟩ := List.mem_flatMap.mp hx
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hx
    rcases hx with rfl | rfl
    · exact ⟨rfl, rfl⟩
    · rfl
  simp only [log, List.forall_mem_append]
  exact ⟨⟨⟨ok _, ok _⟩, ok _⟩, ok _⟩

private theorem actor {h : List Occurrence} (good : ∀ x ∈ h, Plain x) (p : Agent)
    (i : Nat) (a : Agent) (e : Emission) (eq : h[i]? = some (.issued a e))
    (act : e.actor = p) : a = p :=
  (show e.actor = a from good _ (List.mem_of_getElem? eq)).symm.trans act

private theorem starts (b : Call) (h : List Occurrence) (n : Nat)
    (good : ∀ x ∈ h, Plain x) (hd : (agentEvents b.proxy h).head? = some arrival) :
    b.RunsPlanFirst [arrival, depart n] h := by
  refine ⟨actor good b.proxy, ?_⟩
  intro i x atI own bound
  have valid := good x (List.mem_of_getElem? atI)
  cases x with
  | delivered => trivial
  | segment => exact valid
  | issued a e =>
    have eq : a = b.proxy := Option.some.inj own
    subst eq
    refine ⟨valid, ?_⟩
    have empty : agentEvents b.proxy (h.take i) = [] := List.eq_nil_of_length_eq_zero (by
      simp only [List.length_cons, List.length_nil] at bound; omega)
    rw [empty]
    have split : h = h.take i ++ .issued b.proxy e :: h.drop (i+1) := by
      obtain ⟨lt, atI⟩ := List.getElem?_eq_some_iff.mp atI
      simpa only [List.drop_eq_getElem_cons lt, atI] using (List.take_append_drop i h).symm
    rw [split, agentEvents, List.filterMap_append, ← agentEvents, empty] at hd
    simpa using hd.symm

private theorem at_phase (b : Call) (team : List Call) (j : Nat)
    (plan : b.plan team issued ⟨0, j+1⟩ = [arrival, depart ((j+1)*4)])
    (hd : (agentEvents b.proxy (b.afterCalls 0 team.length j log)).head? = some arrival) :
    b.RunsPlanAt team issued 0 j log := by
  refine ⟨actor plain _, ?_⟩
  rw [plan]
  refine starts _ _ _ ?_ hd
  intro x hx
  apply plain
  clear plan hd
  induction j with
  | zero => exact hx
  | succ j ih => exact ih (List.mem_of_mem_drop hx)

private theorem on_plan (r : Nat) (hr : r < 4) :
    (first r).RunsPlanAt startTeam issued 0 0 log ∧
    (first r).ArrivalWindow 0 4 0 Bool.false log ∧
    (callN 4 r Bool.true).RunsPlanAt (teamN 4 Bool.true) issued 0 1 log ∧
    (callN 4 r Bool.true).ArrivalWindow 0 4 1 Bool.true log := by
  refine ⟨at_phase _ _ _ rfl ?_, ?_, at_phase _ _ _ rfl ?_, ?_⟩
  all_goals interval_cases r <;> first | rfl | exact ⟨by decide, .inr (by decide)⟩

private theorem admitted (w : CellWrites) :
    (first 0).RunAdmittedSeq startTeam nextTeam issued 0 (launchN 4 w) log := by
  simp only [Call.RunAdmittedSeq, nextTeam, List.map_cons, List.map_nil,
    List.pairwise_cons, List.Pairwise.nil, List.zipIdx_cons, List.zipIdx_nil,
    List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true]
  refine ⟨rfl, earlier, ⟨start_ok, rfl, ?_⟩,
    teamN_admitted 4 0 (by decide) Bool.true, rfl, ?_⟩
  · intro b hb
    obtain ⟨r, hr, rfl⟩ := List.mem_map.mp hb
    have ok := on_plan r (List.mem_range.mp hr)
    exact ⟨by simp [Call.DistinctActions, issued], ok.1, ok.2.1⟩
  · intro b hb
    obtain ⟨r, hr, rfl⟩ := List.mem_map.mp hb
    exact ⟨by simp [Call.DistinctActions, issued], (on_plan r (List.mem_range.mp hr)).2.2⟩

private theorem sweep_history (pc : Nat) (e : Event) (s : Config Nat) :
    (runPhase pc e (List.range 4) s).history = s.history ++ sweep e := by
  simp [runPhase, record, sweep, show List.range 4 = [0,1,2,3] by rfl, List.append_assoc]

private theorem path_ok (w : CellWrites) (σ : DistState) :
    let l := launchN 4 w
    let s := l.initial σ
    let rs := List.range 4
    let f := runPhase 3 (depart 8) rs
      (runPhase 2 arrival rs (runPhase 1 (depart 4) rs (runPhase 0 arrival rs s)))
    Run l s (prefixScheduleN 4 0 ++ suffixScheduleN 4 0) f ∧
      f.count? l.initialCount (.rendezvous 1) = some 8 := by
  intro l s rs f
  have ready : ∀ r ∈ rs, s.pc (proxy r) = some (.ready 0) := by
    intro r hr
    simp [s, l, Launch.initial, launchN, isProxyBelow, proxy, List.mem_range.mp hr]
  obtain ⟨a, qa, _, ca, _, pa⟩ := runPhase_arrival 4 w 0 rfl rs List.nodup_range s 0 rfl rfl ready
  obtain ⟨b, qb, _, cb, _, pb⟩ := runPhase_depart 4 w 1 4 rfl rs List.nodup_range _ 4 qa ca
    (le_refl _) (fun r hr => by rw [pa r, if_pos hr])
  obtain ⟨c, qc, _, cc, _, pc⟩ := runPhase_arrival 4 w 2 rfl rs List.nodup_range _ 4 qb cb
    (fun r hr => by rw [pb r, if_pos hr])
  obtain ⟨d, _, _, cd, _, _⟩ := runPhase_depart 4 w 3 8 rfl rs List.nodup_range _ 8 qc cc
    (le_refl _) (fun r hr => by rw [pc r, if_pos hr])
  have path := run_append (run_append a b) (run_append c d)
  exact ⟨path, cd⟩

/-- A reachable two-call history, including the four departures at 4 and
the four at 8. The old root rejects these same proxies arriving twice. -/
theorem two_calls (w : CellWrites) (σ : DistState) :
    let l := launchN 4 w
    ∃ f, Run l (l.initial σ) (prefixScheduleN 4 0 ++ suffixScheduleN 4 0) f ∧
      f.history = log ∧ f.count? l.initialCount (.rendezvous 1) = some 8 ∧
      (first 0).RunAdmittedSeq startTeam nextTeam issued 0 l f.history ∧
      ¬ (first 0).RunAdmitted startTeam issued ⟨0, 1⟩ l f.history := by
  intro l
  obtain ⟨path, count⟩ := path_ok w σ
  refine ⟨_, path, ?_, count, ?_⟩
  · simp only [sweep_history, log, Launch.initial, List.nil_append]
  · simp only [sweep_history, Launch.initial, List.nil_append]
    refine ⟨admitted w, ?_⟩
    intro old
    have bad : 2 ≤ 1 := old.2.2.2.2 _ start_ok.member
    omega

private def issue (e : Event) : Occurrence := .issued (proxy 0) ⟨proxy 0, e, .noValue⟩

/-- The second invocation need not have arrived yet. -/
theorem empty_prefix (w : CellWrites) :
    (first 0).RunAdmittedSeq startTeam nextTeam issued 0 (launchN 4 w) [] := by
  have old := admitted w
  refine ⟨old.1, old.2.1, fun p hp => ?_⟩
  obtain ⟨ok, roster, each⟩ := old.2.2 p hp
  refine ⟨ok, roster, fun b hb => ?_⟩
  have rest : b.afterCalls 0 p.1.2.length p.2 [] = [] := by
    generalize p.2 = n
    induction n with
    | zero => rfl
    | succ _ ih => simp [Call.afterCalls, ih]
  exact ⟨(each b hb).1, by simp [Call.RunsPlanAt, Call.RunsPlanFirst, rest],
    by simp [Call.ArrivalWindow, rest, barrierArrivals]⟩

/-- A word release between a non-final departure and the next arrival
violates the new call's prefix guard, even though the first plan allows it. -/
theorem between_calls_rejected (w : CellWrites) (q : Addr) :
    let mark := Event.bump ⟨.word q, .add, 1, .shmem .release⟩
    let h := [issue arrival, issue (depart 4), issue mark]
    ¬ (first 0).RunAdmittedSeq startTeam nextTeam issued 0 (launchN 4 w) h := by
  intro mark h bad
  have second := bad.2.2 ((callN 4 0 Bool.true, teamN 4 Bool.true), 1)
    (List.mem_cons_of_mem _ (List.mem_singleton_self _))
  have g := (second.2.2 _ second.1.member).2.1.2
  change (callN 4 0 Bool.true).RunsPlanFirst [arrival, depart 8] [issue mark] at g
  have impossible : some arrival = some mark := (g.2 0 _ rfl rfl (by simp [agentEvents])).2
  simp [arrival, mark] at impossible

/-- No third arrival, even after the second departure. -/
theorem late_arrival_rejected (w : CellWrites) :
    ¬ (first 0).RunAdmittedSeq startTeam nextTeam issued 0 (launchN 4 w)
      (log ++ [issue arrival]) := by
  intro bad
  have second := bad.2.2 ((callN 4 0 Bool.true, teamN 4 Bool.true), 1)
    (List.mem_cons_of_mem _ (List.mem_singleton_self _))
  have impossible : 2 ≤ 1 := (second.2.2 _ second.1.member).2.2.1
  omega

/-- A forged delivery alone can satisfy the old numeric bound on an
arbitrary list. It cannot substitute for the plan's program arrival. -/
theorem foreign_counter_rejected (w : CellWrites) :
    let t : Transfer := ⟨[], [], Bool.true, some ⟨.rendezvous 3, .add, 1, .shmem .release⟩⟩
    ¬ (first 0).RunAdmittedSeq startTeam nextTeam issued 0 (launchN 4 w)
      [.delivered (proxy 0) t 0] := by
  intro t bad
  have one := bad.2.2 ((first 0, startTeam), 0) (List.mem_cons_self ..)
  have impossible : 1 = 0 ∨ arrival ∈ ([] : List Event) := (one.2.2 _ one.1.member).2.2.2
  simp at impossible

/-- Two arrivals before the first departure violate its window even when
the total matches the number of calls. -/
theorem doubled_rejected (w : CellWrites) :
    ¬ (first 0).RunAdmittedSeq startTeam nextTeam issued 0 (launchN 4 w)
      [issue arrival, issue arrival] := by
  intro bad
  have one := bad.2.2 ((first 0, startTeam), 0) (List.mem_cons_self ..)
  have impossible : 2 ≤ 1 := (one.2.2 _ one.1.member).2.2.1
  omega

/-- Reusing the same submission cut instead of advancing the host history
is invalid even on an empty execution prefix. -/
theorem repeated_cut_rejected (w : CellWrites) :
    ¬ (first 0).RunAdmittedSeq startTeam [(first 0, startTeam)] issued 0 (launchN 4 w) [] := by
  intro bad
  have pair : Call.Earlier startTeam startTeam :=
    (List.pairwise_cons.mp bad.2.1).1 startTeam (List.mem_singleton_self _)
  exact Nat.lt_irrefl _ (pair _ start_ok.member _ start_ok.member rfl).2.2

/-- The same put submitted twice under one occurrence number is counted
once. Joining one submission twice is legal and also counts it once. -/
theorem distinct_submissions :
    let x := action 0 "put" 1
    let a : CurrentStreamOrder.StreamId := ⟨0, 0⟩
    let b : CurrentStreamOrder.StreamId := ⟨0, 1⟩
    let j : StreamJoinOrder.JoinCall := ⟨0, a, b, "join"⟩
    let bad := {first 0 with history := [⟨[(a, x)], none⟩, ⟨[(a, x)], none⟩], callAt := 2}
    let good := {first 0 with history := [⟨[(b, x)], none⟩, ⟨[], some j⟩, ⟨[], some j⟩], callAt := 3}
    let sends : Issued := fun _ => [(.rank 0, 1)]
    ¬ bad.DistinctActions sends ∧ bad.count sends (.rank 0) = 1 ∧
    good.DistinctActions sends ∧ coveredAt good.history a 3 = [x, x] ∧
    good.count sends (.rank 0) = 1 := by
  unfold Call.DistinctActions
  decide

#axiomsClean Call.singleton_iff
/--
info: Trust assumptions used by Call.singleton_iff:
  same_rank_stream_join_order (semantic source)
-/
#guard_msgs in
#print_trust_assumptions Call.singleton_iff

#axiomsClean departure_wait
/--
info: Trust assumptions used by departure_wait:
  none
-/
#guard_msgs in
#print_trust_assumptions departure_wait

#axiomsClean value_after_rounds
/--
info: Trust assumptions used by value_after_rounds:
  none
-/
#guard_msgs in
#print_trust_assumptions value_after_rounds

#axiomsClean count_cumulative
/--
info: Trust assumptions used by count_cumulative:
  none
-/
#guard_msgs in
#print_trust_assumptions count_cumulative

#axiomsClean two_calls
/--
info: Trust assumptions used by two_calls:
  same_rank_stream_join_order (semantic source)
-/
#guard_msgs in
#print_trust_assumptions two_calls

#axiomsClean empty_prefix
/--
info: Trust assumptions used by empty_prefix:
  same_rank_stream_join_order (semantic source)
-/
#guard_msgs in
#print_trust_assumptions empty_prefix

#axiomsClean between_calls_rejected
/--
info: Trust assumptions used by between_calls_rejected:
  same_rank_stream_join_order (semantic source)
-/
#guard_msgs in
#print_trust_assumptions between_calls_rejected

#axiomsClean late_arrival_rejected
/--
info: Trust assumptions used by late_arrival_rejected:
  same_rank_stream_join_order (semantic source)
-/
#guard_msgs in
#print_trust_assumptions late_arrival_rejected

#axiomsClean foreign_counter_rejected
/--
info: Trust assumptions used by foreign_counter_rejected:
  same_rank_stream_join_order (semantic source)
-/
#guard_msgs in
#print_trust_assumptions foreign_counter_rejected

#axiomsClean doubled_rejected
/--
info: Trust assumptions used by doubled_rejected:
  same_rank_stream_join_order (semantic source)
-/
#guard_msgs in
#print_trust_assumptions doubled_rejected

#axiomsClean repeated_cut_rejected
/--
info: Trust assumptions used by repeated_cut_rejected:
  same_rank_stream_join_order (semantic source)
-/
#guard_msgs in
#print_trust_assumptions repeated_cut_rejected

#axiomsClean distinct_submissions
/--
info: Trust assumptions used by distinct_submissions:
  none
-/
#guard_msgs in
#print_trust_assumptions distinct_submissions

end VeriTile.Tests.T08PlanSequence

/-! ## Counted transfers at two consecutive host barriers (#2057)

A separate two-PE fixture exercises the delivery part of §5.9. PE 0
submits one unsignalled one-cell put before each barrier on the same
stream. Both proxies execute both plans. The launch starts with zero
abstract counters. This is a model client, with no T08 data-path claim. -/

namespace VeriTile.Tests.T08PlanSequence.Counted
open VeriTile.Dist VeriTile.Dist.HostBarrier
open VeriTile.Dist.CurrentStreamOrder (Action)
open VeriTile.Dist.StreamJoinOrder (HostStep)
open VeriTile.Bench.T08.RingReuse (proxy arrival depart)

def writer : Agent := .cta ⟨0, [0]⟩
def src : Addr := ⟨.global 0, "send", 0⟩
def dst : Addr := ⟨.global 1, "receive", 0⟩
def put : Transfer :=
  ⟨[src], [dst], Bool.true, some ⟨.delivered writer, .add, 1, .shmem .release⟩⟩

private def submit (r : Nat) (a : Agent) (site : String) (n : Nat) : HostStep :=
  ⟨[(⟨r, 0⟩, ⟨a, site, n⟩)], none⟩

def localCall (n : Nat) : Call :=
  ⟨0, ⟨0, 0⟩, "barrier",
   [submit 0 writer "put" 1, submit 0 (proxy 0) "barrier" 1,
    submit 0 writer "put" 2, submit 0 (proxy 0) "barrier" 2], 2 * n - 1, proxy 0⟩

def peerCall (n : Nat) : Call :=
  ⟨1, ⟨1, 0⟩, "barrier",
   [submit 1 (proxy 1) "barrier" 1, submit 1 (proxy 1) "barrier" 2], n - 1, proxy 1⟩

def team (n : Nat) := [localCall n, peerCall n]
def sends : Issued := fun a => if a.site = "put" then [(writer, 1)] else []
def delivered (n : Nat) : Event := .wait (.delivered writer) .ge n (.shmem .acquire)

private def code (a : Agent) : List Event :=
  if a = writer then [.initiate put, .initiate put]
  else
    let b := if a = proxy 0 then localCall else peerCall
    (b 1).plan (team 1) sends ⟨0, 1⟩ ++ (b 2).plan (team 2) sends ⟨0, 2⟩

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

private def pair (a : Agent) (e : Event) : History :=
  [.segment a ∅ ∅, .issued a ⟨a, e, .noValue⟩]

private def phaseLog (ticket n : Nat) : History :=
  pair writer (.initiate put) ++ [.delivered writer put ticket] ++
  pair (proxy 0) (delivered n) ++ pair (proxy 1) (delivered n) ++
  pair (proxy 0) arrival ++ pair (proxy 1) arrival ++
  pair (proxy 0) (depart (2*n)) ++ pair (proxy 1) (depart (2*n))

def history : History := phaseLog 1 1 ++ phaseLog 16 2 ++
  [.segment writer ∅ ∅, .segment (proxy 0) ∅ ∅, .segment (proxy 1) ∅ ∅]

private def Proper : Occurrence → Prop
  | .segment _ r w => r = ∅ ∧ w = ∅
  | .issued a e => e.actor = a
  | .delivered .. => True

private theorem proper : ∀ x ∈ history, Proper x := by
  simp [history, phaseLog, pair, Proper]

private theorem owner {h : History} (hp : ∀ x ∈ h, Proper x) (p : Agent)
    (i : Nat) (a : Agent) (e : Emission) (eq : h[i]? = some (.issued a e))
    (act : e.actor = p) : a = p :=
  (show e.actor = a from hp _ (List.mem_of_getElem? eq)).symm.trans act

private theorem first_events (b : Call) (h : History) (plan : List Event)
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

private theorem part (b : Call) (ms : List Call) (j : Nat)
    (pre : b.plan ms sends ⟨0, j+1⟩ <+: agentEvents b.proxy (b.afterCalls 0 ms.length j history)) :
    b.RunsPlanAt ms sends 0 j history := by
  refine ⟨owner proper _, first_events _ _ _ ?_ pre⟩
  intro x hx
  apply proper
  clear pre
  induction j with
  | zero => exact hx
  | succ j ih => exact ih (List.mem_of_mem_drop hx)

private theorem admitted (w : CellWrites) :
    (localCall 1).RunAdmittedSeq (team 1) [(localCall 2, team 2)] sends 0 (launch w) history := by
  simp only [Call.RunAdmittedSeq, List.map_cons, List.map_nil, List.pairwise_cons,
    List.Pairwise.nil, List.zipIdx_cons, List.zipIdx_nil, List.forall_mem_cons,
    List.not_mem_nil, false_implies, implies_true, and_true]
  refine ⟨rfl, ?_, ⟨?_, rfl, ?_⟩, ?_, rfl, ?_⟩
  · simp [Call.Earlier, team, localCall, peerCall]
  · refine ⟨List.mem_cons_self .., ?_, ?_⟩
    · change [0,1].Nodup; decide
    · simp only [team, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true]
      constructor
      · exact ⟨rfl, ⟨[1], rfl⟩, ⟨⟨proxy 0, "barrier", 1⟩, by decide⟩,
          (fun _ h => by cases h), by decide, by decide⟩
      · exact ⟨rfl, ⟨[1], rfl⟩, ⟨⟨proxy 1, "barrier", 1⟩, by decide⟩,
          (fun _ h => by cases h), by decide, by decide⟩
  · simp only [team, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true]
    constructor <;> exact ⟨by unfold Call.DistinctActions; decide,
      part _ _ _ ⟨[delivered 2, arrival, depart 4], rfl⟩, by unfold Call.ArrivalWindow; decide⟩
  · refine ⟨List.mem_cons_self .., ?_, ?_⟩
    · change [0,1].Nodup; decide
    · simp only [team, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true]
      constructor
      · exact ⟨rfl, ⟨[1], rfl⟩, ⟨⟨proxy 0, "barrier", 2⟩, by decide⟩,
          (fun _ h => by cases h), by decide, by decide⟩
      · exact ⟨rfl, ⟨[1], rfl⟩, ⟨⟨proxy 1, "barrier", 2⟩, by decide⟩,
          (fun _ h => by cases h), by decide, by decide⟩
  · simp only [team, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true]
    constructor <;> exact ⟨by unfold Call.DistinctActions; decide,
      part _ _ _ ⟨[], rfl⟩, by unfold Call.ArrivalWindow; decide⟩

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
    change (k,p,m) ∈ [(.store,dst,.plain), (.load,src,.plain)] at h
    simp at h
    rcases h with ⟨_,rfl,_⟩ | ⟨_,rfl,_⟩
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

private def phaseSteps (ticket : Nat) : Schedule :=
  [.agent writer, .agent writer, .delivery ticket,
   .agent (proxy 0), .agent (proxy 0), .agent (proxy 1), .agent (proxy 1),
   .agent (proxy 0), .agent (proxy 0), .agent (proxy 1), .agent (proxy 1),
   .agent (proxy 0), .agent (proxy 0), .agent (proxy 1), .agent (proxy 1)]

private def phase (w : CellWrites) (s : Config Nat) (pc : Nat) : Config Nat :=
  let z := copied w s pc
  let wait := delivered (pc + 1)
  let dep := depart (2 * (pc + 1))
  let x := advanced (advanced z (proxy 0) (pc*3) wait) (proxy 1) (pc*3) wait
  let y := advanced (advanced x (proxy 0) (pc*3+1) arrival) (proxy 1) (pc*3+1) arrival
  advanced (advanced y (proxy 0) (pc*3+2) dep) (proxy 1) (pc*3+2) dep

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
  phaseSteps 1 ++ phaseSteps 16 ++ [.agent writer, .agent (proxy 0), .agent (proxy 1)]

set_option maxRecDepth 4000 in
set_option maxHeartbeats 1200000 in
private theorem run_first (w : CellWrites) (σ : DistState) :
    Run (launch w) (initial w σ) (phaseSteps 1) (phase w (initial w σ) 0) := by
  refine thenRun (send 0 rfl rfl rfl) (.cons (deliver 0 rfl rfl) ?_)
  refine advance 0 0 (delivered 1) rfl rfl rfl rfl (.wait _ _ _ _ _ 1 rfl (le_refl _)) ?_
  refine advance 1 0 (delivered 1) rfl rfl rfl rfl (.wait _ _ _ _ _ 1 rfl (le_refl _)) ?_
  refine advance 0 1 arrival rfl rfl rfl rfl (.bump _ _ 0 (fun _ => rfl)) ?_
  refine advance 1 1 arrival rfl rfl rfl rfl (.bump _ _ 1 (fun _ => rfl)) ?_
  refine advance 0 2 (depart 2) rfl rfl rfl rfl (.wait _ _ _ _ _ 2 rfl (le_refl _)) ?_
  exact advance 1 2 (depart 2) rfl rfl rfl rfl (.wait _ _ _ _ _ 2 rfl (le_refl _)) (.nil _)

set_option maxRecDepth 4000 in
set_option maxHeartbeats 1600000 in
private theorem run_second (w : CellWrites) (σ : DistState) :
    let s := phase w (initial w σ) 0
    Run (launch w) s (phaseSteps 16) (phase w s 1) := by
  intro s
  refine thenRun (send 1 rfl rfl rfl) (.cons (deliver 1 rfl rfl) ?_)
  refine advance 0 3 (delivered 2) rfl rfl rfl rfl (.wait _ _ _ _ _ 2 rfl (le_refl _)) ?_
  refine advance 1 3 (delivered 2) rfl rfl rfl rfl (.wait _ _ _ _ _ 2 rfl (le_refl _)) ?_
  refine advance 0 4 arrival rfl rfl rfl rfl (.bump _ _ 2 (fun _ => rfl)) ?_
  refine advance 1 4 arrival rfl rfl rfl rfl (.bump _ _ 3 (fun _ => rfl)) ?_
  refine advance 0 5 (depart 4) rfl rfl rfl rfl (.wait _ _ _ _ _ 4 rfl (le_refl _)) ?_
  exact advance 1 5 (depart 4) rfl rfl rfl rfl (.wait _ _ _ _ _ 4 rfl (le_refl _)) (.nil _)

set_option maxRecDepth 4000 in
set_option maxHeartbeats 1600000 in
/-- The second put is pending. The first completion is insufficient for
the second delivery wait, even on the receiving PE. -/
theorem second_wait_blocks (w : CellWrites) (σ : DistState) :
    ∃ mid, Run (launch w) ((launch w).initial σ)
        (phaseSteps 1 ++ [.agent writer, .agent writer, .agent (proxy 1)]) mid ∧
      mid.count? (launch w).initialCount (.delivered writer) = some 1 ∧
      (¬ ∃ z, step (launch w) mid (.agent (proxy 1)) z) := by
  refine ⟨_, thenRun (run_first w σ) (thenRun (send 1 rfl rfl rfl)
    (.cons (park (a := proxy 1) (pc := 3) (e := delivered 2) rfl rfl) (.nil _))), rfl, ?_⟩
  have empty : (delivered 2).accesses = [] := rfl
  exact step_not_enabled_of_blocked
    (h := ⟨proxy 1, delivered 2, .noValue⟩) (t := []) (k := fun _ => 3+1) rfl
    ⟨[], ⟨proxy 1, delivered 2, .noValue⟩, [], _, [], rfl, .nil _,
      by simp [Event.AccessibleBy, empty], by simp [empty],
      Or.inr ⟨_, _, _, _, 1, rfl, rfl, rfl, by simp [Cmp.holds]⟩⟩

set_option maxRecDepth 4000 in
set_option maxHeartbeats 1800000 in
/-- Two real deliveries and four fired delivery waits. The exact history
also records both proxy departures at 2 and both at 4. -/
theorem two_calls_counted (w : CellWrites) (σ : DistState) :
    let l := launch w
    ∃ f, Run l (l.initial σ) schedule f ∧ Complete f ∧ f.history = history ∧
      f.mem.cell dst = σ.cell src ∧
      f.count? l.initialCount (.delivered writer) = some 2 ∧
      f.count? l.initialCount (.rendezvous 1) = some 4 ∧
      (∀ r < 2, agentEvents (proxy r) f.history =
        [delivered 1, arrival, depart 2, delivered 2, arrival, depart 4]) ∧
      (localCall 1).RunAdmittedSeq (team 1) [(localCall 2, team 2)] sends 0 l f.history := by
  intro l
  let s := phase w (phase w (initial w σ) 0) 1
  have hist : (finished s).history = history := by
    simp only [finished, stopped, s, phase, copied, advanced, initial, Launch.initial,
      history, phaseLog, pair, List.length_append, List.length_cons, List.length_nil,
      List.nil_append, List.append_assoc]
    rfl
  have empty : (finished s).pending = [] := by
    simp only [finished, stopped, s, phase, copied, advanced, initial, Launch.initial]
  refine ⟨finished s, thenRun (thenRun (run_first w σ) (run_second w σ)) ?_,
    ⟨?_, by simp [empty]⟩, hist, ?_, ?_, ?_, ?_, ?_⟩
  · exact stop writer 2 rfl rfl (stop (proxy 0) 6 rfl rfl (stop (proxy 1) 6 rfl rfl (.nil _)))
  · intro a
    by_cases hw : a = writer
    · subst a; rfl
    by_cases h0 : a = proxy 0
    · subst a; rfl
    by_cases h1 : a = proxy 1
    · subst a; rfl
    simp only [finished, stopped, s, phase, copied, advanced, Function.update_of_ne hw,
      Function.update_of_ne h0, Function.update_of_ne h1]
    simp [initial, Launch.initial, launch, hw, h0, h1]
  · change (w.put _ dst ((w.put σ dst (σ.cell src)).cell src)).cell dst = _
    rw [w.read_same, w.read_other _ _ _ _ (by decide : src ≠ dst)]
  · simp only [Machine.count?, Machine.trace, hist]; rfl
  · simp only [Machine.count?, Machine.trace, hist]; rfl
  · rw [hist]
    intro r hr
    interval_cases r <;> rfl
  · rw [hist]; exact admitted w

#axiomsClean second_wait_blocks
/--
info: Trust assumptions used by second_wait_blocks:
  none
-/
#guard_msgs in
#print_trust_assumptions second_wait_blocks

#axiomsClean two_calls_counted
/--
info: Trust assumptions used by two_calls_counted:
  same_rank_stream_join_order (semantic source)
-/
#guard_msgs in
#print_trust_assumptions two_calls_counted

end VeriTile.Tests.T08PlanSequence.Counted
