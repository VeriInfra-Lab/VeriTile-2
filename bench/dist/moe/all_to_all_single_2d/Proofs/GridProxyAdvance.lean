import bench.dist.moe.all_to_all_single_2d.Proofs.GridProxyFinish

/-! #1472. Advance one D1 barrier proxy to an event count or retire
it. The caller discharges the enabledness of the queued events up to
the requested cut, including the actual waits. -/
namespace VeriTile.Bench.MoeAllToAllSingle2D.Grid
open VeriTile.Dist Layout SingleCall
open VeriTile.Dist.HostBarrier (agentEvents)
open private AtPlan AtPlan.mk AtPlan.pre AtPlan.ready AtPlan.waiting
  from bench.dist.moe.all_to_all_single_2d.Proofs.GridAdmission
open private Exhausts Exhausts.mk Exhausts.advance Exhausts.plan Exhausts.finish
  Exhausts.queued Exhausts.issued
  from bench.dist.moe.all_to_all_single_2d.Proofs.GridProxyFinish

variable {p : Params} {sms : Nat} {w : CellWrites} {init : DistState}
  {cs : Schedule} {f : Config PC} {a b : Agent} {es : List Event}

/-- Event projection and exact cursor of a D1 proxy in a reachable prefix. -/
structure ProxyState (a : Agent) (es : List Event) (f : Config PC) : Prop where
  pre : agentEvents a f.history <+: es
  ready : ∀ pc, f.pc a = some (.ready pc) → pc = .proxy (agentEvents a f.history).length
  finish : f.pc a = none → agentEvents a f.history = es
  waiting : ∀ h t k, f.pc a = some (.waiting h t k) →
    h.actor = a ∧ h.data = .noValue ∧ t = [] ∧
    es[(agentEvents a f.history).length]? = some h.event ∧
    ∀ vs, k vs = .proxy ((agentEvents a f.history).length + 1)
  issued : ∀ e ∈ agentEvents a f.history, Occurrence.issued a ⟨a,e,.noValue⟩ ∈ f.history

theorem proxy_state (run : Run (launch p sms w) ((launch p sms w).initial init) cs f)
    (start : (launch p sms w).start a = some (.proxy 0))
    (prog : (launch p sms w).program a = proxyProgram a es)
    (noPut : ∀ t, Event.initiate t ∉ es) : ProxyState a es f := by
  have go : ∀ {s u ds}, Run (launch p sms w) s ds u → Exhausts a es s → Exhausts a es u := by
    intro s u ds r
    induction r with
    | nil => exact id
    | cons first _ ih => exact fun inv => ih (Exhausts.advance prog noPut inv first)
  have plan : AtPlan a es ((launch p sms w).initial init) :=
    AtPlan.mk (by simp [Launch.initial]) (by simp [Launch.initial])
      (by simp [Launch.initial, agentEvents]) (by simp [Launch.initial, start, agentEvents])
      (by intro b; cases hb : (launch p sms w).start b <;> simp [Launch.initial, hb])
  have inv := go run (Exhausts.mk plan (by simp [Launch.initial, start])
    (by simp [Launch.initial, start]) (by simp [Launch.initial, agentEvents]))
  have st := Exhausts.plan inv
  refine ⟨AtPlan.pre st, AtPlan.ready st, Exhausts.finish inv, ?_, Exhausts.issued inv⟩
  intro h t k hw
  obtain ⟨own, nil, hit⟩ := AtPlan.waiting st _ _ _ _ hw
  exact ⟨own, Exhausts.queued inv h t k hw, nil, hit rfl⟩

private theorem other_events {P} {l : Launch P} {s u : Machine} {xs vs}
    (events : FireGroup l a s xs u vs) (ne : b ≠ a) :
    agentEvents b u.history = agentEvents b s.history := by
  induction events with
  | nil => rfl
  | cons _ _ _ _ _ ih => simpa [agentEvents, Ne.symm ne] using ih

/-- A suffix consisting entirely of choices of a single program
preserves every other program's PC and event projection. -/
theorem agent_only_frame {P} {l : Launch P} {s g : Config P} {ys : Schedule}
    (run : Run l s ys g) (onlyA : ∀ c ∈ ys, c = .agent a) (ne : b ≠ a) :
    g.pc b = s.pc b ∧ agentEvents b g.history = agentEvents b s.history := by
  induction run with
  | nil => exact ⟨rfl,rfl⟩
  | cons st _ ih =>
    have eq := onlyA _ List.mem_cons_self
    obtain ⟨pc, proj⟩ := ih fun c hc => onlyA c (List.mem_cons_of_mem _ hc)
    rw [pc, proj]
    cases eq
    cases st with
    | segment => exact ⟨Function.update_of_ne ne _ _, by simp [agentEvents]⟩
    | fire _ _ grp => exact ⟨Function.update_of_ne ne _ _, other_events grp ne⟩

private def proxyFuel (a : Agent) (es : List Event) (s : Config PC) : Nat :=
  2 * (es.length - (agentEvents a s.history).length) +
    match s.pc a with
    | some (.ready _) => 1
    | _ => 0

private theorem proxy_move {l : Launch PC}
    (st : ProxyState a es f) (prog : l.program a = proxyProgram a es)
    (live : f.pc a ≠ none)
    (ready : ∀ h t k, f.pc a = some (.waiting h t k) → ∃ u, step l f (.agent a) u) :
    ∃ u, step l f (.agent a) u ∧ proxyFuel a es u < proxyFuel a es f ∧
      (agentEvents a u.history).length ≤ (agentEvents a f.history).length + 1 := by
  obtain ⟨cur,pc⟩ := Option.ne_none_iff_exists'.mp live
  cases cur with
  | ready q =>
    have code : idleSeg a = (l.program a).segment q := by rw [prog]; rfl
    refine ⟨_, step.segment (mem := f.mem) pc code rfl
      (fun _ h => by simp [idleSeg] at h) rfl, ?_⟩
    simp only [proxyFuel, Function.update_self, pc]
    cases (l.program a).next q f.mem <;> simp [Next.cursor, agentEvents]
  | waiting h t k =>
    obtain ⟨u,mv⟩ := ready h t k pc
    refine ⟨u,mv,?_⟩
    cases mv with
    | segment pos =>
      rw [pc] at pos
      cases pos
    | fire pos _ group =>
      obtain ⟨_,_,rfl,hit,_⟩ := st.waiting _ _ _ pos
      have limit := (List.getElem?_eq_some_iff.mp hit).choose
      cases group with
      | cons _ _ _ _ rest =>
        cases rest
        simp only [proxyFuel, Function.update_self, pos]
        simp [agentEvents] at limit ⊢
        omega

/-- Run just this proxy to the requested number of events. If it already
issued more, retain that larger count. Requesting more than the list
length also executes the closing segment and retires the PC. -/
theorem proxy_advance (run : Run (launch p sms w) ((launch p sms w).initial init) cs f)
    (start : (launch p sms w).start a = some (.proxy 0))
    (prog : (launch p sms w).program a = proxyProgram a es)
    (noPut : ∀ t, Event.initiate t ∉ es) (n : Nat)
    (ready : ∀ ys z, Run (launch p sms w) f ys z → (∀ c ∈ ys, c = .agent a) →
      ∀ h t k, z.pc a = some (.waiting h t k) → (agentEvents a z.history).length < n →
      ∃ u, step (launch p sms w) z (.agent a) u) :
    ∃ ys g, Run (launch p sms w) f ys g ∧ (∀ c ∈ ys, c = .agent a) ∧
      (agentEvents a g.history).length = max (agentEvents a f.history).length (min n es.length) ∧
      (es.length < n → g.pc a = none) := by
  have cat {s t u : Config PC} {xs ys : Schedule}
      (one : Run (launch p sms w) s xs t) (two : Run (launch p sms w) t ys u) :
      Run (launch p sms w) s (xs ++ ys) u := by
    induction one with
    | nil => exact two
    | cons mv _ ih => exact .cons mv (ih two)
  have go {zs z} (tail : Run (launch p sms w) f zs z) (onlyA : ∀ c ∈ zs, c = .agent a) :
      ∃ ys g, Run (launch p sms w) z ys g ∧ (∀ c ∈ ys, c = .agent a) ∧
        (agentEvents a g.history).length = max (agentEvents a z.history).length (min n es.length) ∧
        (es.length < n → g.pc a = none) := by
    generalize eq : proxyFuel a es z = budget
    induction budget using Nat.strong_induction_on generalizing zs z with
    | h budget ih =>
      have inv := proxy_state (cat run tail) start prog noPut
      have limit := inv.pre.length_le
      by_cases done : z.pc a = none
      · refine ⟨[],z,.nil _,by simp,?_,fun _ => done⟩
        rw [inv.finish done]
        omega
      by_cases goal : n ≤ (agentEvents a z.history).length
      · exact ⟨[],z,.nil _,by simp,by omega,by intro; omega⟩
      obtain ⟨u,mv,smaller,stepLen⟩ := proxy_move inv prog done
        (fun h t k pc => ready _ _ tail onlyA h t k pc (by omega))
      have upper := (proxy_state (cat (cat run tail) (.cons mv (.nil _))) start prog noPut).pre.length_le
      have nextOnly : ∀ c ∈ zs ++ [.agent a], c = .agent a := by
        intro c hc
        exact (List.mem_append.mp hc).elim (onlyA c) List.mem_singleton.mp
      rw [eq] at smaller
      obtain ⟨ys,g,more,one,final,halt⟩ :=
        ih _ smaller (cat tail (.cons mv (.nil _))) nextOnly rfl
      refine ⟨_,g,.cons mv more,?_,by omega,halt⟩
      intro c hc
      exact (List.mem_cons.mp hc).elim id (one c)
  exact go (.nil _) (by simp)

#axiomsClean proxy_state
/--
info: Trust assumptions used by proxy_state:
  none
-/
#guard_msgs in
#print_trust_assumptions proxy_state

#axiomsClean other_events
/--
info: Trust assumptions used by other_events:
  none
-/
#guard_msgs in
#print_trust_assumptions other_events

#axiomsClean agent_only_frame
/--
info: Trust assumptions used by agent_only_frame:
  none
-/
#guard_msgs in
#print_trust_assumptions agent_only_frame

#axiomsClean proxy_move
/--
info: Trust assumptions used by proxy_move:
  none
-/
#guard_msgs in
#print_trust_assumptions proxy_move

#axiomsClean proxy_advance
/--
info: Trust assumptions used by proxy_advance:
  none
-/
#guard_msgs in
#print_trust_assumptions proxy_advance

end VeriTile.Bench.MoeAllToAllSingle2D.Grid
