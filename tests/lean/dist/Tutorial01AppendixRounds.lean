import bench.dist.tutorials.T01.Proofs.AppendixRounds
import bench.dist.tutorials.T01.Proofs.ConsumerOutput
import tests.lean.dist.Tutorial01AppendixScope

/-! Compare slot-zero phase thresholds against the hand model and run the source-derived
barrier events through the signed S4 scheduler. -/
namespace VeriTile.Bench.T01.Fixed.AppendixRounds
open VeriTile.Dist VeriTile.Triton VeriTile.Dist.Frontend.TritonDist VeriTile.Tests

/-- The third synchronization event of each hand actor's second round is the
GE2 wait. Numerical thresholds, actors, addresses, scopes and modes are retained. -/
theorem appendix_second (r : DL.WaitReading) :
    (AppendixScope.appendixSync r Tutorial01.producer)[8]? =
      some (Tutorial01.producer,(phaseVisit Tutorial01.prodCta 32 2).waitFor) ∧
    (AppendixScope.appendixSync r Tutorial01.consumer)[8]? =
      some (Tutorial01.consumer,(phaseVisit Tutorial01.consCta 32 2).waitFor) := by
  cases r <;> exact ⟨rfl,rfl⟩

/-- The next visit to physical word zero is item 32. Filtering away other slots
changes the phase numbers: producer GE3 and consumer GE9 versus hand GE2. -/
theorem second_word_zero (r : DL.WaitReading) :
    let producer := ((sourceVisits r 0 0 2).bind (·.getLast?)).map (·.waitFor)
    let consumer := ((sourceVisits r 1 16 8).bind (·.getLast?)).map (·.waitFor)
    slot 32 = slot 0 ∧ emptyWord 32 = 2 ∧ fullWord 32 = 3 ∧
      producer = some (phaseVisit Tutorial01.prodCta 32 3).waitFor ∧
      consumer = some (phaseVisit Tutorial01.consCta 32 9).waitFor ∧
      producer ≠ ((AppendixScope.appendixSync r Tutorial01.producer)[8]?).map Prod.snd ∧
      consumer ≠ ((AppendixScope.appendixSync r Tutorial01.consumer)[8]?).map Prod.snd := by
  dsimp only
  rw [producer_reuse,consumer_reuse,(appendix_second r).1,(appendix_second r).2]
  exact ⟨rfl,rfl,rfl,rfl,rfl,by decide,by decide⟩

private def phaseWait (c : Cta) (q : Nat) : Emission :=
  ⟨.cta c,(phaseVisit c 0 q).waitFor,.noValue⟩
private def phaseHistory (c : Cta) (q : Nat) (mem : DistState) : Machine :=
  ⟨mem,List.replicate q (.issued (.cta c) ⟨.cta c,(phaseVisit c 0 1).arrive,.noValue⟩),[]⟩

/-- S4 distinguishes a GE threshold strictly above its physical counter. -/
private theorem phase_refusal {P} (l : Launch P) (m : Machine) (c : Cta) (haveCount target : Nat)
    (observed : m.count? l.initialCount (.phase c 0) = some haveCount) (short : haveCount < target)
    (next : DistState) (xs : List Outstanding) (v : Option MemCell) :
    ¬ Fire l m (phaseWait c target) next xs v := by
  intro fires
  cases fires with
  | wait _ _ _ _ _ n read enabled =>
    rw [observed] at read
    cases read
    exact (Nat.not_le_of_lt short) enabled

/-- On the same physical counter history with two arrivals, the hand wait
fires, while neither actual second-slot-reuse target can fire. Each actual
target fires when its own preceding source-loop arrivals are retained.
These are phase-local signed Fire claims; reachability of every intervening
word wait and payload segment on the full host grid is a separate property. -/
theorem distinguish_firing (mem : DistState) :
    let l := Execution.hostLaunch .eq ConsumerOutput.physicalWriter
    let pc := Tutorial01.prodCta
    let cc := Tutorial01.consCta
    let p2 := phaseHistory pc 2 mem
    let c2 := phaseHistory cc 2 mem
    Fire l p2 (phaseWait pc 2) mem [] none ∧ Fire l c2 (phaseWait cc 2) mem [] none ∧
      (∀ s xs v, ¬ Fire l p2 (phaseWait pc 3) s xs v) ∧
      (∀ s xs v, ¬ Fire l c2 (phaseWait cc 9) s xs v) ∧
      Fire l (phaseHistory pc 3 mem) (phaseWait pc 3) mem [] none ∧
      Fire l (phaseHistory cc 9 mem) (phaseWait cc 9) mem [] none := by
  dsimp only
  refine ⟨Fire.wait _ _ _ _ _ 2 rfl (Nat.le_refl _),Fire.wait _ _ _ _ _ 2 rfl (Nat.le_refl _),?_,?_,
    Fire.wait _ _ _ _ _ 3 rfl (Nat.le_refl _),Fire.wait _ _ _ _ _ 9 rfl (Nat.le_refl _)⟩
  · exact phase_refusal _ _ _ 2 3 rfl (by decide)
  · exact phase_refusal _ _ _ 2 9 rfl (by decide)

#axiomsClean appendix_second
#axiomsClean second_word_zero
#axiomsClean distinguish_firing


/-- Execute just the phase projection in S4, with the host's physical writer
and a single source CTA. Sequential segments have empty footprints. -/
def phaseLaunch (actor : Agent) (events : List Event) : Launch (List Event) where
  program a := ⟨fun _ => Tutorial01.emptySegment a, fun pc _ => match pc with
    | [] => .finish | e::rest => .emitGroup ⟨a,e,.noValue⟩ [] (fun _ => rest)⟩
  start a := if a = actor then some events else none
  symm := fun _ => Bool.true
  reach := .global
  gridRank := fun _ => 1
  abstractInitial := fun _ => 0
  roster := fun _ => none
  cells := ConsumerOutput.physicalWriter

private def waitingFor (s : Config (List Event)) (a : Agent) (e : Event) (rest : List Event) : Config (List Event) :=
  {s with history := s.history ++ [.segment a ∅ ∅], pc := Function.update s.pc a (some (.waiting ⟨a,e,.noValue⟩ [] (fun _ => rest)))}
private def ranEvent (s : Config (List Event)) (a : Agent) (e : Event) (rest : List Event) : Config (List Event) :=
  {(waitingFor s a e rest) with
    history := (waitingFor s a e rest).history ++ [.issued a ⟨a,e,.noValue⟩]
    pc := Function.update (waitingFor s a e rest).pc a (some (.ready rest))}
private def doneEvents (a : Agent) (s : Config (List Event)) : List Event → Config (List Event)
  | [] => s
  | e::es => doneEvents a (ranEvent s a e es) es

private def enabled (l : Launch (List Event)) (a : Agent) (s : Config (List Event)) : List Event → Prop
  | [] => True
  | e::es => e.accesses = [] ∧ Fire l (waitingFor s a e es).toMachine ⟨a,e,.noValue⟩ s.mem s.pending none ∧
    enabled l a (ranEvent s a e es) es

private theorem replay (a : Agent) (initial : List Event) (s : Config (List Event)) (es : List Event)
    (here : s.pc a = some (.ready es)) (clear : s.pending = [])
    (ok : enabled (phaseLaunch a initial) a s es) :
    Run (phaseLaunch a initial) s (List.replicate (es.length*2) (.agent a)) (doneEvents a s es) ∧
    (doneEvents a s es).trace = s.trace ++ es.map (a,·) := by
  induction es generalizing s with
  | nil => exact ⟨.nil _,(List.append_nil _).symm⟩
  | cons e es ih =>
    obtain ⟨noCells,fire,rest⟩ := ok
    have more := ih (ranEvent s a e es) (by simp [ranEvent]) clear rest
    constructor
    · have n : (e::es).length*2 = es.length*2+1+1 := by simp; omega
      rw [n,List.replicate_succ,List.replicate_succ]
      refine .cons (t := waitingFor s a e es) (.segment here rfl rfl (by simp [phaseLaunch,Tutorial01.emptySegment]) rfl) ?_
      refine .cons (t := ranEvent s a e es)
        (.fire (s := waitingFor s a e es) (a := a) (h := ⟨a,e,.noValue⟩) (t := []) (k := fun _ => es)
        (values := [none]) (by simp [waitingFor]) ?_ ?_) more.1
      · intro x hx; obtain rfl := List.mem_singleton.mp hx; exact Tutorial01.own a
      · exact .cons (by intro _ _ _ hm; simp [noCells] at hm) (by intro _ _ _ hm; simp [noCells] at hm)
          (by simp [PendingFence,waitingFor,clear]) fire (.nil _)
    · change (doneEvents a (ranEvent s a e es) es).trace = _
      rw [more.2]
      simp [Machine.trace,ranEvent,waitingFor,Occurrence.event?,List.append_assoc]

def eventList (vs : List Visit) := vs.flatMap fun v => [v.arrive,v.waitFor]

private def visitsFrom (c : Cta) (base : Nat) : List Int → List Visit
  | [] => []
  | i::is => phaseVisit c i (base+1) :: visitsFrom c (base+1) is

private theorem phaseEnabled (l : Launch (List Event)) (c : Cta) (items : List Int) (base : Nat)
    (s : Config (List Event)) (h : Counter.value l.initialCount s.trace (.phase c 0) = base) :
    enabled l (.cta c) s (eventList (visitsFrom c base items)) := by
  induction items generalizing base s with
  | nil => trivial
  | cons i is ih =>
    let v := phaseVisit c i (base+1)
    let a := Agent.cta c
    let es := eventList (visitsFrom c (base+1) is)
    let post := ranEvent s a v.arrive (v.waitFor :: es)
    let afterWait := ranEvent post a v.waitFor es
    have tr {s : Config (List Event)} {e rest} :
        (ranEvent s a e rest).trace = s.trace ++ [(a,e)] := by
      simp [ranEvent,waitingFor,Machine.trace,Occurrence.event?,List.append_assoc]
    have parked {s : Config (List Event)} {e rest} : (waitingFor s a e rest).trace = s.trace := by
      simp [waitingFor,Machine.trace,Occurrence.event?]
    have inc : Counter.value l.initialCount post.trace (.phase c 0) = base+1 := by
      rw [show post.trace = s.trace ++ [(a,v.arrive)] from tr]
      simpa [Counter.value,List.foldl_append,v,phaseVisit,Event.bump?,SignalOp.apply] using h
    have same : Counter.value l.initialCount afterWait.trace (.phase c 0) = base+1 := by
      rw [show afterWait.trace = post.trace ++ [(a,v.waitFor)] from tr]
      simpa [Counter.value,List.foldl_append,v,phaseVisit,Event.bump?] using inc
    change v.arrive.accesses = [] ∧ Fire l (waitingFor s a v.arrive (v.waitFor::es)).toMachine
      ⟨a,v.arrive,.noValue⟩ s.mem s.pending none ∧ v.waitFor.accesses = [] ∧
      Fire l (waitingFor post a v.waitFor es).toMachine ⟨a,v.waitFor,.noValue⟩ post.mem post.pending none ∧
      enabled l a afterWait es
    refine ⟨rfl,Fire.bump _ _ base ?_,rfl,Fire.wait _ _ _ _ _ (base+1) ?_ (Nat.le_refl _),ih _ _ same⟩
    · intro _; change some (Counter.value _ _ _) = _; rw [parked,h]
    · change some (Counter.value _ _ _) = _; rw [parked,inc]


private theorem fromInit (a : Agent) (vs : List Visit) (mem : DistState)
    (ok : enabled (phaseLaunch a (eventList vs)) a ((phaseLaunch a (eventList vs)).initial mem) (eventList vs)) :
    ∃ visits f, some vs = some visits ∧
      let es := eventList visits
      let l := phaseLaunch a es
      Run l (l.initial mem) (List.replicate (es.length*2) (.agent a)) f ∧ f.trace = es.map (a,·) := by
  refine ⟨vs,_,rfl,replay a (eventList vs) _ (eventList vs) (by simp [Launch.initial,phaseLaunch]) rfl ok⟩

/-- Every source-extracted producer or consumer CTA wait through the first reuse
of slot zero fires in a single phase-only S4 run from counter zero. Its trace
contains the intermediate slots as well as both visits to slot zero. -/
theorem source_phase_runs (r : DL.WaitReading) (mem : DistState) :
    ∀ role ∈ [(0,0,2,Tutorial01.producer),(1,16,8,Tutorial01.consumer)],
    ∃ visits f, sourceVisits r role.1 role.2.1 role.2.2.1 = some visits ∧
      let a := role.2.2.2
      let es := eventList visits
      let l := phaseLaunch a es
      Run l (l.initial mem) (List.replicate (es.length*2) (.agent a)) f ∧ f.trace = es.map (a,·) := by
  intro role member
  simp only [List.mem_cons,List.not_mem_nil,or_false] at member
  rcases member with rfl | rfl
  all_goals
    first | rw [producer_reuse] | rw [consumer_reuse]
    apply fromInit
  all_goals
    first
    | exact phaseEnabled _ Tutorial01.prodCta [0,16,32] 0 _ rfl
    | exact phaseEnabled _ Tutorial01.consCta [0,4,8,12,16,20,24,28,32] 0 _ rfl

#axiomsClean source_phase_runs
#print_trust_assumptions source_phase_runs

end VeriTile.Bench.T01.Fixed.AppendixRounds
