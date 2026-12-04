import bench.dist.tutorials.T01.Proofs.Generations
import Mathlib.Tactic.FinCases

/-! Progress at the real first T01 source wait and at an already-parked generation frontier.
No terminal configuration, output judgment or global fairness is assumed. -/
namespace VeriTile.Bench.T01.Fixed.SourceProgress
open VeriTile.Dist VeriTile.Triton VeriTile.Dist.Frontend.TritonDist
open Generations Execution
def initialTurn (pe pid : Nat) : Fin 2 × Nat :=
  if pid<producers then (⟨(pe+1)%2,Nat.mod_lt _ (by decide)⟩,2*pid)
  else (⟨pe%2,Nat.mod_lt _ (by decide)⟩,2*(pid-producers)+1)

open private prologueStmt prologue_empty from bench.dist.tutorials.T01.Proofs.Execution

/-- Both the emissions and empty-memory-access certificate come from the
whole fixed source's first cursor cut on a genuine host invocation. -/
noncomputable def entryImage (r : DL.WaitReading) (pe pid : Nat) : Option (List Emission × Bool) := do
  let a := Agent.cta ⟨pe,[pid]⟩
  let cut ← (body 2 pe).start.prepare (launchArgs r 2 pe pid) (hostState.view a)
  let group ← cut.next
  return (group.1.head.emission a :: group.1.tail.map (·.emission a), cut.evaluated.code.all prologueStmt)

set_option maxRecDepth 100000 in
set_option maxHeartbeats 10000000 in
theorem entry_roster (r : DL.WaitReading) (pe : Fin 2) (pid : Fin 20) :
    entryImage r pe pid = some ([waitAt r (initialTurn pe pid).1 (initialTurn pe pid).2],Bool.true) := by
  fin_cases pe <;> fin_cases pid <;> cases r <;> rfl'

#axiomsClean entry_roster

open private prepareIn enterDist blockAgree_empty_of_sameLocal from VeriTile.Staging.Dist.TritonDistProgram

/-- In a signed scheduler configuration, a CTA still at the actual source
entry can reach its first wait irrespective of other agents' memory writes.
Its own initial registers, PID, undefined oracle and grid must agree, and the
two-rank launch geometry must still hold. -/
theorem park_entry (r : DL.WaitReading) (w : CellWrites) (s : Config Cursor)
    (pe : Fin 2) (pid : Fin 20) (geometry : s.mem.numRanks=2)
    (local_ : DistState.SameLocal (.cta ⟨pe,[pid.val]⟩) hostState s.mem)
    (entry : s.pc (.cta ⟨pe,[pid.val]⟩) = some (.ready (body 2 pe).start)) :
    let a := Agent.cta ⟨pe,[pid.val]⟩
    let e := waitAt r (initialTurn pe pid).1 (initialTurn pe pid).2
    ∃ f cont, step (hostLaunch r w) s (.agent a) f ∧
      f.pc a=some (.waiting e [] cont) ∧ f.history=s.history++[.segment a ∅ ∅] ∧
      f.pending=s.pending ∧ (∀ p, f.mem.cell p=s.mem.cell p) ∧
      (∀ other, other≠a → f.pc other=s.pc other) := by
  dsimp only
  let a := Agent.cta ⟨pe,[pid.val]⟩
  let b := body 2 pe
  let args := launchArgs r 2 pe pid
  let l := hostLaunch r w
  let e := waitAt r (initialTurn pe pid).1 (initialTurn pe pid).2
  have img := entry_roster r pe pid
  change (do let c ← b.start.prepare args (hostState.view a); let g ← c.next;
             return (g.1.head.emission a :: g.1.tail.map (·.emission a), c.evaluated.code.all prologueStmt)) =
       some ([e],Bool.true) at img
  obtain ⟨c,hc,rest⟩ := Option.bind_eq_some_iff.mp img
  obtain ⟨⟨g,k⟩,hn,eq⟩ := Option.bind_eq_some_iff.mp rest
  obtain ⟨es,pr⟩ := Prod.mk.inj (Option.some.inj eq)
  obtain ⟨head_,tail_⟩ := List.cons.inj es
  have empty := prologue_empty c.evaluated.code pr
  have resolver : args.ByteRangeRespects ∅ := by intro _ _ _ _ _ _; rfl
  obtain ⟨t,ht,hnext,hcode,_⟩ := Cursor.prepare_frame resolver hc (show b.start.enter _=some _ by rfl)
    (blockAgree_empty_of_sameLocal local_) (by rw [empty])
  have hprepared : prepareIn args b.start s.mem = some t := by
    simpa [prepareIn,geometry,args,launchArgs] using ht
  have started : enterDist args b.start s.mem=some s.mem := rfl
  have run := Cursor.prepare_code_runs ht (show b.start.enter _=some _ by rfl)
  let seg := (l.program a).segment b.start
  let projected := Segment.ofStmts a t.evaluated.code
  let image := s.mem.setView a t.evaluated.state
  have prog : l.program a = agentProgram args := rfl
  have eqrun : seg.run s.mem = projected.run s.mem := by
    change ((l.program a).segment b.start).run s.mem = _
    rw [prog]
    simp [agentProgram,hprepared,started,projected]
    rfl
  have erased : projected.run s.mem=some image := by
    change (stepStmts _ _).map _=_
    rw [run]; rfl
  have access : seg.reads s.mem=∅ ∧ seg.writes s.mem=∅ := by
    change ((l.program a).segment b.start).reads s.mem = _ ∧ ((l.program a).segment b.start).writes s.mem = _
    rw [prog]
    simp [agentProgram,hprepared,started,Segment.ofStmts,hcode,empty]
  have hnext' : (l.program a).next b.start s.mem=.emitGroup e [] ((k.resume g)) := by
    rw [prog]
    simp [agentProgram,hprepared,hnext,hn]
    exact ⟨head_,List.map_eq_nil_iff.mp tail_⟩
  let result : Config Cursor := { s with
    mem := image
    pc := Function.update s.pc a (((l.program a).next b.start s.mem).cursor)
    history := s.history++[.segment a (seg.reads s.mem) (seg.writes s.mem)] }
  have step_ : step l s (.agent a) result := by
    apply step.segment (pc:=b.start) (seg:=seg) entry rfl rfl _ (eqrun.trans erased)
    simp [access]
  refine ⟨result,k.resume g,step_,?_,?_,rfl,?_,?_⟩
  · change Function.update s.pc a _ a = _; rw [Function.update_self,hnext']; rfl
  · change s.history++[.segment a _ _] = _; rw [access.1,access.2]
  · intro p
    apply (Segment.ofStmts_footprintSound ⟨pe,[pid.val]⟩ t.evaluated.code).frame _ _ erased p
    simp [Segment.ofStmts,hcode,empty]
  · intro other neq; exact Function.update_of_ne neq _ _

#axiomsClean park_entry

open private bumpMem deliverMemory from VeriTile.Dist.Exec

private def Saved (a : Agent) (s t : DistState) :=
  s.numRanks = t.numRanks ∧ s.context a = t.context a

private theorem saved_trans {a s t u} (h : Saved a s t) (k : Saved a t u) : Saved a s u :=
  ⟨h.1.trans k.1,h.2.trans k.2⟩

private theorem saved_view {a other} (ne : a≠other) (s : DistState) (b : BlockState) :
    Saved a s (s.setView other b) := by
  constructor
  · cases other <;> rfl
  · rw [DistState.setView_eq_setSubView,DistState.context_setSubView_ne s ne b]

private theorem saved_bump (a : Agent) {w : CellWrites} (physical : w.put=DistState.putCell)
    (s : DistState) (b : Bump) (old : Nat) : Saved a s (bumpMem w s b old) := by
  unfold bumpMem
  cases b.counter <;> simp [physical,Saved,DistState.putCell]

private theorem saved_fire {P} {l : Launch P} (physical : l.cells.put=DistState.putCell)
    (a : Agent) {s e m os v} (event : Fire l s e m os v) : Saved a s.mem m := by
  cases event <;> first | exact saved_bump _ physical _ _ _ | simp [Saved,physical,DistState.putCell]

private theorem saved_group {P} {l : Launch P} (physical : l.cells.put=DistState.putCell)
    (a : Agent) {other s es t vs} (group : FireGroup l other s es t vs) : Saved a s.mem t.mem := by
  induction group with
  | nil => exact ⟨rfl,rfl⟩
  | cons _ _ _ fire _ ih => exact saved_trans (saved_fire physical a fire) ih

private theorem saved_delivery (a : Agent) {w : CellWrites} (physical : w.put=DistState.putCell)
    (s : Machine) (o : Outstanding) (b : Bump) (old : Nat) : Saved a s.mem (deliverMemory w s o b old) := by
  unfold deliverMemory
  apply saved_trans _ (saved_bump _ physical _ _ _)
  generalize o.transfer.dst.zip (o.values.getD (o.transfer.src.map s.mem.cell)) = pairs
  generalize s.mem = initial
  induction pairs generalizing initial with
  | nil => exact ⟨rfl,rfl⟩
  | cons item tail ih =>
    change Saved a initial (tail.foldl _ (w.put initial item.1 item.2))
    apply saved_trans _ (ih _)
    rw [physical]; exact ⟨rfl,rfl⟩

private theorem saved_segment (r : DL.WaitReading) (w : CellWrites) {a other : Agent}
    (ne : a≠other) (pc : Cursor) {s t} (ok : (((hostLaunch r w).program other).segment pc).run s=some t) :
    Saved a s t := by
  let args := { (launchArgs r 2 other.rankOf 0) with agent := other }
  change (((prepareIn args pc s).bind fun cut => (enterDist args pc s).bind fun start =>
    (Segment.ofStmts other cut.evaluated.code).run start)) = some t at ok
  obtain ⟨cut,_,rest⟩ := Option.bind_eq_some_iff.mp ok
  obtain ⟨start,entered,done_⟩ := Option.bind_eq_some_iff.mp rest
  have first : Saved a s start := by
    unfold enterDist at entered
    by_cases p : pc.returned.isNone
    · simp [p] at entered; subst start; exact ⟨rfl,rfl⟩
    · simp [p,args] at entered
      obtain ⟨v,_,eq⟩ := Option.bind_eq_some_iff.mp entered
      have se : s.setView other v=start := Option.some.inj eq
      subst start
      exact saved_view ne s v
  change (stepStmts cut.evaluated.code (start.view other)).map (start.setView other)=some t at done_
  obtain ⟨image,_,eq⟩ := Option.map_eq_some_iff.mp done_
  rw [←eq]
  exact saved_trans first (saved_view ne start image)

private theorem fresh_step (r : DL.WaitReading) {w : CellWrites} (physical : w.put=DistState.putCell)
    (a : Agent) {s c f} (actual : step (hostLaunch r w) s c f) (away : c≠.agent a) :
    s.pc a=f.pc a ∧ Saved a s.mem f.mem := by
  cases actual with
  | @segment other pc seg image at_ code _ _ done_ =>
    have ne : a≠other := fun eq => away (congrArg Choice.agent eq.symm)
    refine ⟨(Function.update_of_ne ne _ _).symm,?_⟩
    subst seg
    exact saved_segment r w ne _ done_
  | @fire other _ _ _ after_ _ _ _ group =>
    have ne : a≠other := fun eq => away (congrArg Choice.agent eq.symm)
    exact ⟨(Function.update_of_ne ne _ _).symm,saved_group (l:=hostLaunch r w) physical a group⟩
  | deliver => exact ⟨rfl,saved_delivery _ physical _ _ _ _⟩

/-- Every actual prefix which has not scheduled this agent preserves its
cursor and its local entry state, even when other CTAs overwrite memory.
The concrete physical writer also preserves the rank count. -/
theorem unscheduled {r : DL.WaitReading} {w : CellWrites} (physical : w.put=DistState.putCell)
    (a : Agent) {s choices f} (run : Run (hostLaunch r w) s choices f) (fresh : .agent a∉choices) :
    s.pc a=f.pc a ∧ s.mem.numRanks=f.mem.numRanks ∧ s.mem.context a=f.mem.context a := by
  induction run with
  | nil => exact ⟨rfl,rfl,rfl⟩
  | cons st _ ih =>
    obtain ⟨pc,mem⟩ := fresh_step r physical a st (fun hit => fresh (by simp [hit]))
    obtain ⟨tail,scope,left⟩ := ih (fun h => fresh (List.mem_cons_of_mem _ h))
    exact ⟨pc.trans tail,mem.1.trans scope,mem.2.trans left⟩

#axiomsClean unscheduled

/-- Regardless of which other agents and deliveries a prefix executed, every
still-unscheduled source CTA can issue its first real wait. The untouched
agent condition does not exclude changes to the global signal/queue words. -/
theorem fresh_can_park (r : DL.WaitReading) {w : CellWrites} (physical : w.put=DistState.putCell)
    {choices f} (run : Run (hostLaunch r w) ((hostLaunch r w).initial hostState) choices f)
    (pe : Fin 2) (pid : Fin 20) (fresh : .agent (.cta ⟨pe,[pid.val]⟩)∉choices) :
    let a := Agent.cta ⟨pe,[pid.val]⟩
    let e := waitAt r (initialTurn pe pid).1 (initialTurn pe pid).2
    ∃ next cont, step (hostLaunch r w) f (.agent a) next ∧
      next.pc a=some (.waiting e [] cont) ∧ next.history=f.history++[.segment a ∅ ∅] ∧
      next.pending=f.pending ∧ (∀ p, next.mem.cell p=f.mem.cell p) ∧
      (∀ other, other≠a → next.pc other=f.pc other) := by
  obtain ⟨pc,geometry,ctx⟩ := unscheduled physical _ run fresh
  apply park_entry r w
  · exact geometry.symm.trans rfl
  · change { hostState.block pe [pid.val] with mem := (f.mem.block pe [pid.val]).mem } = f.mem.block pe [pid.val]
    apply BlockState.ext <;> intros <;> first
      | rfl
      | exact congrFun (congrFun (congrFun (congrArg AgentContext.regs ctx) _) _) _
      | exact congrFun (congrFun (congrArg AgentContext.undef ctx) _) _
      | exact congrFun (congrArg AgentContext.numPids ctx) _
  · rw [←pc]
    change (if pe.val < 2 ∧ pid.val < producers+consumers then some _ else none).map _ = _
    rw [if_pos ⟨pe.isLt,pid.isLt⟩]; rfl

#axiomsClean fresh_can_park

abbrev CTA := Fin 2 × Fin 20
def ctaAgent (q : CTA) : Agent := .cta ⟨q.1,[q.2.val]⟩
def firstEmission (r : DL.WaitReading) (q : CTA) : Emission :=
  waitAt r (initialTurn q.1 q.2).1 (initialTurn q.1 q.2).2
def parkChoices (list : List CTA) := list.map (fun q => Choice.agent (ctaAgent q))

theorem cta_injective : Function.Injective ctaAgent := by
  rintro ⟨pe,pid⟩ ⟨other,id⟩ h
  have both := Agent.cta.inj h
  have rank := congrArg Cta.rank both
  have program := congrArg Cta.pid both
  obtain rfl := Fin.ext rank
  obtain rfl := Fin.ext (List.cons.inj program).1
  rfl

private theorem append_run {l : Launch P} {s t f x y}
    (first : Run l s x t) (next : Run l t y f) : Run l s (x++y) f := by
  induction first with
  | nil => exact next
  | cons step_ _ ih => exact .cons step_ (ih next)

/-- Any ordering of distinct, as-yet unscheduled real CTAs can perform all
its entry segments after any reachable prefix. The trace of synchronization
events and every memory cell are preserved; all selected CTAs end parked at
their own source-derived wait, irrespective of earlier traffic on the heap. -/
theorem park_many (r : DL.WaitReading) {w : CellWrites} (physical : w.put=DistState.putCell)
    {schedule state} (past : Run (hostLaunch r w) ((hostLaunch r w).initial hostState) schedule state)
    (ctas : List CTA) (unique : ctas.Nodup)
    (fresh : ∀ q ∈ ctas, .agent (ctaAgent q)∉schedule) :
    ∃ next, Run (hostLaunch r w) state (parkChoices ctas) next ∧
      next.trace=state.trace ∧ next.pending=state.pending ∧ (∀ p, next.mem.cell p=state.mem.cell p) ∧
      (∀ q∈ctas, ∃ cont, next.pc (ctaAgent q)=some (.waiting (firstEmission r q) [] cont)) ∧
      (∀ a, a∉ctas.map ctaAgent → next.pc a=state.pc a) := by
  induction ctas generalizing schedule state with
  | nil => exact ⟨state,.nil _,rfl,rfl,fun _ => rfl,by simp,by simp⟩
  | cons q rest ih =>
    obtain ⟨absent,distinct⟩ := List.nodup_cons.mp unique
    obtain ⟨mid,cont,st,pc,history,pend,cells,frame⟩ :=
      fresh_can_park r physical past q.1 q.2 (fresh q (by simp))
    have onward := append_run past (Run.cons st (.nil _))
    have untouched : ∀ t∈rest, Choice.agent (ctaAgent t)∉ schedule++[.agent (ctaAgent q)] := by
      intro t member h
      rcases List.mem_append.mp h with earlier|last
      · exact fresh t (by simp [member]) earlier
      · have same := Choice.agent.inj (List.mem_singleton.mp last)
        exact absent (cta_injective same ▸ member)
    obtain ⟨last,run,tr,pn,view,fires,keep⟩ := ih onward distinct untouched
    have away : ctaAgent q ∉ rest.map ctaAgent := by
      intro h
      obtain ⟨t,mem,same⟩ := List.mem_map.mp h
      exact absent (cta_injective same ▸ mem)
    refine ⟨last,.cons st run,?_,pn.trans pend,fun p => (view p).trans (cells p),?_,?_⟩
    · rw [tr]
      unfold Machine.trace
      rw [show mid.history=state.history++[.segment (ctaAgent q) ∅ ∅] from history]
      simp [Occurrence.event?]
    · intro t member
      rcases List.mem_cons.mp member with rfl|h
      · exact ⟨cont,(keep _ away).trans pc⟩
      · exact fires t h
    · intro a none
      simp only [List.map_cons,List.mem_cons,not_or] at none
      exact (keep _ none.2).trans (frame _ none.1)

#axiomsClean park_many

/-- The actual S4 state after a singleton source wait returns its word.
The scheduler records its event and resumes the parked continuation. -/
def resumed {P} (s : Config P) (a : Agent) (e : Emission) (cont : List (Option MemCell) → P) (v : Nat) : Config P :=
  {s with history := s.history ++ [.issued a e],
          pc := Function.update s.pc a (some (.ready (cont [some (.of .nat v)])))}

/-- The S4 step that returns the actual source signal count to the parked continuation. -/
theorem fire_word (r : DL.WaitReading) (w : CellWrites) (s : Config Cursor)
    (dst : Fin 2) (k : Nat)
    (word : (s.mem.cell (signal dst (position k))).readAs .nat = some (threshold k))
    (free : ¬ InFlight s.trace (signal dst (position k))) (cont : List (Option MemCell) → Cursor)
    (parked : s.pc (actor dst k) = some (.waiting (waitAt r dst k) [] cont)) :
    step (hostLaunch r w) s (.agent (actor dst k))
      (resumed s (actor dst k) (waitAt r dst k) cont (threshold k)) := by
  have fire : Fire (hostLaunch r w) s.toMachine (waitAt r dst k) s.mem s.pending (some (.of .nat (threshold k))) := by
    apply Fire.wait _ _ _ _ _ (threshold k)
    · exact word
    · cases r <;> simp [waitCmp,Cmp.holds]
  apply step.fire (k:=cont) parked
  · intro x mem; simp only [List.mem_singleton] at mem; subst x
    unfold waitAt
    unfold actor
    split <;> rfl
  · apply FireGroup.cons _ _ _ fire (.nil _)
    · intro kind p mode h
      simp [waitAt,firstWait,Event.accesses] at h
      obtain ⟨_,rfl,_⟩ := h
      change AccessibleAt (fun region => region = "signal" || region = "queue") _ _
      exact ⟨trivial, Or.inr rfl⟩
    · intro kind p mode h
      simp [waitAt,firstWait,Event.accesses] at h
      simpa only [h.2.1] using free
    · simp [PendingFence,waitAt,firstWait]

/-- At any already-parked cursor on the least unfinished source turn, an
admissible current signal value permits an actual scheduler step under EQ
and GE. Only the chosen agent's PC changes. A pending write to the signal
address must be ruled out by the caller's trace evidence. -/
theorem fire_frontier (r : DL.WaitReading) (w : CellWrites) (s : Config Cursor)
    (dst : Fin 2) (word : Nat → Nat) (k : Nat)
    (encoded : Represents dst s.toMachine word) (prefix_ : Prefix word k) (unfinished : ¬ Passed word k)
    (free : ¬ InFlight s.trace (signal dst (position k))) (cont : List (Option MemCell) → Cursor)
    (parked : s.pc (actor dst k) = some (.waiting (waitAt r dst k) [] cont)) :
    step (hostLaunch r w) s (.agent (actor dst k))
      (resumed s (actor dst k) (waitAt r dst k) cont (threshold k)) := by
  exact fire_word r w s dst k ((encoded _ (Nat.mod_lt _ (by decide : 0<slots))).trans
    (congrArg some (exact_at_frontier word k prefix_ unfinished))) free cont parked

#axiomsClean fire_frontier

#print_trust_assumptions park_many
#print_trust_assumptions fire_frontier
end VeriTile.Bench.T01.Fixed.SourceProgress
