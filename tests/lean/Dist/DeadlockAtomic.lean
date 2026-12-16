import VeriTile.Staging.Dist.StepCommSim
import VeriTile.Staging.Dist.DeadlockSpec
import tests.lean.dist.FetchAddObservation
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! A schedule-dependent deadlock (#275, #1786). Two CTAs each fetch-add 1 on
one word, initially zero. The first CTA waits for 2 plus its returned value,
the second waits for 2. Both waits fire if the first CTA adds first. Swapping
the two adds leaves the first CTA waiting for 3 after the second has returned.
The two schedules share the launch and initial state. -/

namespace VeriTile.Tests.DeadlockAtomic

open VeriTile.Dist
open VeriTile.Triton (MemCell)
open VeriTile.Tests.FetchAddObservation
  (first second PC counter addEvent afterAdd emptySegment emptySound own segOcc
   putCellWrites zeroState opened added fired closed appendRuns notInFlight)

noncomputable section

def target (a : Agent) (v : MemCell) : Nat :=
  if a = first then 2 + (v.readAs .nat).getD 0 else 2

def poll (a : Agent) (n : Nat) : Emission :=
  ⟨a, .wait (.word counter) .ge n (.atomic .sys .acquire), .noValue⟩

def next (a : Agent) : PC → Next PC
  | .start => .emitGroup (addEvent a) [] afterAdd
  | .got v => .emitGroup (poll a (target a v)) [] (fun _ => .done)
  | .done => .finish

def kernel : Launch PC :=
  { FetchAddObservation.launch putCellWrites with
    program a := ⟨fun _ => emptySegment a, fun pc _ => next a pc⟩ }

private def Legal (a : Agent) (x : Emission) : Prop :=
  x = addEvent a ∨ ∃ n, x = poll a n

private def Shape (o : Occurrence) : Prop :=
  (∃ a, o = segOcc a) ∨ ∃ a e, Legal a e ∧ o = .issued a e

private structure Inv (s : Config PC) : Prop where
  empty : s.pending = []
  waiting : ∀ a h t k, s.pc a = some (.waiting h t k) → t = [] ∧ Legal a h
  hist : ∀ o ∈ s.history, Shape o

private theorem advance {s f : Config PC} {c} (I : Inv s) (st : step kernel s c f) :
    Inv f ∧ ∀ n, s.count? kernel.initialCount (.word counter) = some n →
      ∃ m ≥ n, f.count? kernel.initialCount (.word counter) = some m := by
  cases st with
  | @segment a pc seg mem atPC code _ _ success =>
    subst seg
    change some s.mem = some mem at success
    cases success
    refine ⟨⟨I.empty, ?_, ?_⟩, fun n h => ⟨n, le_rfl, h⟩⟩
    · intro b h t k hb
      by_cases e : b = a
      · subst b
        cases pc <;> simp [Function.update, kernel, next, Next.cursor] at hb
        · obtain ⟨rfl,rfl,-⟩ := hb; exact ⟨rfl,Or.inl rfl⟩
        · obtain ⟨rfl,rfl,-⟩ := hb; exact ⟨rfl,Or.inr ⟨_,rfl⟩⟩
      · exact I.waiting b h t k (by simpa [Function.update, e] using hb)
    · intro o ho
      rcases List.mem_append.mp ho with old | last
      · exact I.hist _ old
      · exact Or.inl ⟨a,List.mem_singleton.mp last⟩
  | @fire a h t k final vs atPC _ events =>
    obtain ⟨rfl,legal⟩ := I.waiting _ _ _ _ atPC
    cases events with
    | cons _ _ _ fire rest =>
      cases rest
      refine ⟨⟨?_,?_,?_⟩,?_⟩
      · rcases legal with rfl | ⟨n,rfl⟩ <;> cases fire <;> exact I.empty
      · intro b x t k hb
        by_cases e : b = a
        · subst b; simp [Function.update] at hb
        · exact I.waiting b x t k (by simpa [Function.update,e] using hb)
      · intro o ho
        rcases List.mem_append.mp ho with old | last
        · exact I.hist _ old
        · exact Or.inr ⟨a,h,legal,List.mem_singleton.mp last⟩
      · intro n hn
        rcases legal with rfl | ⟨m,rfl⟩
        · cases fire with
          | bump _ _ old read =>
            have eq : old = n := Option.some.inj ((read rfl).symm.trans hn)
            subst old
            refine ⟨n+1,Nat.le_succ n,?_⟩
            change ((s.mem.putCell counter (.of .nat (n+1))).cell counter).readAs .nat = some (n+1)
            rw [DistState.cell_putCell]
            rfl
        · cases fire; exact ⟨n,le_rfl,hn⟩
  | deliver out => simp [I.empty] at out

private theorem invariant {s : DistState} {xs f} (r : Run kernel (kernel.initial s) xs f) : Inv f := by
  have go {u xs f} (run : Run kernel u xs f) (i : Inv u) : Inv f := by
    induction run with
    | nil => exact i
    | cons st _ ih => exact ih (advance i st).1
  refine go r ⟨rfl, ?_, by simp [Launch.initial]⟩
  intro a h t k ha
  cases e : kernel.start a <;> simp [Launch.initial,e] at ha

private theorem owner {x : Occurrence} (hx : Shape x) {a} (hp : x.program? = some a) :
    x.owner = a := by
  rcases hx with ⟨b,rfl⟩ | ⟨b,e, rfl | ⟨n,rfl⟩,rfl⟩ <;>
    (simp only [segOcc,Occurrence.program?,Option.some.injEq] at hp; subst a; rfl)

private theorem emitted {a pc s h t k} (eqn : (kernel.program a).next pc s = .emitGroup h t k) :
    t = [] ∧ Legal a h := by
  cases pc <;> simp [kernel,next] at eqn
  · obtain ⟨rfl,rfl,-⟩ := eqn; exact ⟨rfl,Or.inl rfl⟩
  · obtain ⟨rfl,rfl,-⟩ := eqn; exact ⟨rfl,Or.inr ⟨_,rfl⟩⟩

private theorem sound : SoundLaunch kernel where
  localNext := fun _ _ _ _ _ _ => rfl
  footprints := fun a _ => emptySound a
  pidLength := (FetchAddObservation.launchSound putCellWrites).pidLength
  groups := by
    intro a pc s h t k hx
    obtain ⟨rfl,legal⟩ := emitted hx
    refine ⟨Or.inl rfl,?_⟩
    rcases legal with rfl | ⟨n,rfl⟩ <;> simpa [addEvent,poll] using own a
  nestedPath := by
    intro s xs f r x hx y hy a px py
    rw [owner ((invariant r).hist _ hx) px,owner ((invariant r).hist _ hy) py]
    exact Or.inl (own a)
  uniqueThreadPath := by
    intro s xs f r x hx y hy c g t ox oy a b px py
    exact (owner ((invariant r).hist _ hx) px).symm.trans
      (ox.trans (oy.symm.trans (owner ((invariant r).hist _ hy) py)))
  rosters := Launch.BarrierFree.rosters fun x ⟨_,_,_,_,_,_,eqn,hx⟩ => by
    obtain ⟨rfl,legal⟩ := emitted eqn
    obtain rfl := List.mem_singleton.mp hx
    rcases legal with rfl | ⟨n,rfl⟩ <;>
      refine ⟨fun b hb => ?_, fun _ _ _ _ _ _ => rfl, fun _ _ h => ?_⟩ <;>
      simp only [addEvent,poll,Event.bump?,Option.some.injEq,reduceCtorEq] at *
    subst_vars
    simp [Counter.IsBarrier]

private theorem atomic {x : Occurrence} (hx : Shape x) {p k m} (ax : x.access p k m) :
    ∃ order, m = .atomic .sys order := by
  rcases hx with ⟨a,rfl⟩ | ⟨a,e,rfl | ⟨n,rfl⟩,rfl⟩
  · cases k <;> cases m <;> simp [segOcc,Occurrence.access] at ax
  all_goals
    simp [Occurrence.access,addEvent,poll,Event.accesses,Bump.accesses] at ax
    exact ⟨_,ax.2.2⟩

private theorem drf : DRF kernel zeroState := by
  intro xs f r
  rintro ⟨i,j,x,y,p,k,k',m,m',-,hx,hy,ax,ay,-,nonAtomic,-⟩
  obtain ⟨_,rfl⟩ := atomic ((invariant r).hist _ (List.mem_of_getElem? hx)) ax
  obtain ⟨_,rfl⟩ := atomic ((invariant r).hist _ (List.mem_of_getElem? hy)) ay
  exact nonAtomic ⟨trivial,trivial⟩

private theorem mono : CountMonotone kernel zeroState (.word counter) :=
  fun r st h => (advance (invariant r) st).2 _ h

private theorem available {s : Config PC} (i : Inv s) (p : Addr) : ¬ InFlight s.trace p := by
  apply notInFlight
  intro x hx t
  obtain ⟨o,ho,e⟩ := List.mem_filterMap.mp hx
  rcases i.hist _ ho with ⟨a,rfl⟩ | ⟨a,z,rfl | ⟨n,rfl⟩,rfl⟩ <;>
    simp [segOcc,Occurrence.event?] at e <;> subst x <;> simp [poll,addEvent]

private theorem accessible {a e} (h : Legal a e) : e.event.AccessibleBy kernel.symm e.actor := by
  intro k p m acc
  rcases h with rfl | ⟨n,rfl⟩ <;>
    simp [addEvent,poll,Event.accesses,Bump.accesses] at acc <;>
    (obtain ⟨_,rfl,_⟩ := acc; exact ⟨trivial,Or.inr rfl⟩)

private theorem fireOne {s : Config PC} {a e k mem v}
    (i : Inv s) (atPC : s.pc a = some (.waiting e [] k)) (ok : Legal a e)
    (fire : Fire kernel s.toMachine e mem s.pending v) :
    step kernel s (.agent a) (fired s a e mem (k [v])) := by
  refine .fire (final := ⟨mem,s.history ++ [.issued a e],s.pending⟩) (values := [v]) atPC ?_
    (.cons (accessible ok) (fun _ p _ _ => available i p) ?_ fire (.nil _))
  · rcases ok with rfl | ⟨n,rfl⟩ <;> simpa [poll,addEvent] using own a
  · simp [PendingFence,i.empty]

private theorem noFault {xs s} (r : Run kernel (kernel.initial zeroState) xs s) :
    ¬ Fault kernel s := by
  have i := invariant r
  obtain ⟨old,_,read⟩ := threshold_stays_enabled (n := 0) (old := 0) mono
    (.nil _) r (by simp [Machine.count?,Launch.initial,zeroState]) le_rfl
  rintro (⟨a,c,atPC,absent,fault⟩ | ⟨o,member,-⟩)
  · cases c with
    | ready pc =>
      exact absent ⟨_,.segment atPC rfl rfl (by simp [kernel,emptySegment]) rfl⟩
    | waiting h t k =>
      obtain ⟨rfl, legal⟩ := i.waiting _ _ _ _ atPC
      rcases legal with rfl | ⟨n,rfl⟩
      · exact absent ⟨_,fireOne i atPC (Or.inl rfl) (.bump _ _ old (fun _ => read))⟩
      · by_cases enabled : n ≤ old
        · exact absent ⟨_,fireOne i atPC (Or.inr ⟨_,rfl⟩) (.wait _ _ _ _ _ old read enabled)⟩
        · apply fault
          exact ⟨by simpa [poll] using own a, [],poll a n,[],_,_,rfl,.nil _,
            accessible (a := a) (Or.inr ⟨n,rfl⟩),fun _ p _ _ => available i p,
            Or.inr ⟨_,_,_,_,old,rfl,rfl,read,enabled⟩⟩
  · simp [i.empty] at member

def start : Config PC := kernel.initial zeroState

def park (s : Config PC) (a : Agent) (old : Nat) : Config PC :=
  let u := added putCellWrites s a old
  { u with
    history := u.history ++ [segOcc a]
    pc := Function.update u.pc a ((next a (.got (.of .nat old))).cursor) }

def finish (s : Config PC) (a : Agent) : Config PC :=
  closed (fired s a (poll a 2) s.mem .done) a

def takeTicket (a : Agent) : Schedule := [.agent a,.agent a,.agent a]
def retire (a : Agent) : Schedule := [.agent a,.agent a]

private theorem parkRun {xs s} (r : Run kernel start xs s) (a : Agent) (old : Nat)
    (atPC : s.pc a = some (.ready .start)) (read : (s.mem.cell counter).readAs .nat = some old) :
    Run kernel start (xs ++ takeTicket a) (park s a old) := by
  have firstStep : step kernel s (.agent a) (opened s a .start) :=
    .segment atPC rfl rfl (by simp [kernel,emptySegment]) rfl
  have i := (advance (invariant r) firstStep).1
  have waiting : (opened s a .start).pc a = some (.waiting (addEvent a) [] afterAdd) := by
    simp [opened,FetchAddObservation.nextOf,Next.cursor]
  have bump : step kernel (opened s a .start) (.agent a) (added putCellWrites s a old) :=
    fireOne i waiting (Or.inl rfl) (.bump _ _ old (fun _ => read))
  refine appendRuns r (.cons firstStep (.cons bump (.cons ?_ (.nil _))))
  exact .segment (l := kernel) (s := added putCellWrites s a old)
    (a := a) (pc := PC.got (.of .nat old)) (by simp [added,fired]) rfl rfl
    (by simp [kernel,emptySegment]) rfl

private theorem finishRun {xs s} (r : Run kernel start xs s) (a : Agent)
    (atPC : s.pc a = some (.waiting (poll a 2) [] (fun _ => .done)))
    (read : (s.mem.cell counter).readAs .nat = some 2) :
    Run kernel start (xs ++ retire a) (finish s a) := by
  have wait := fireOne (invariant r) atPC (Or.inr ⟨2,rfl⟩) (.wait _ _ _ _ _ 2 read (Nat.le_refl _))
  refine appendRuns r (.cons wait (.cons ?_ (.nil _)))
  exact .segment (l := kernel) (s := fired s a (poll a 2) s.mem .done)
    (a := a) (pc := PC.done) (by simp [fired]) rfl rfl (by simp [kernel,emptySegment]) rfl

def good := finish (finish (park (park start first 0) second 1) first) second
def bad := finish (park (park start second 0) first 1) second

private theorem runs :
    Run kernel start (takeTicket first ++ takeTicket second ++ retire first ++ retire second) good ∧
    Run kernel start (takeTicket second ++ takeTicket first ++ retire second) bad := by
  have init : (start.mem.cell counter).readAs .nat = some 0 := by
    simp [start,Launch.initial,zeroState]
  have one (a : Agent) : ((park start a 0).mem.cell counter).readAs .nat = some 1 := by
    simp [park,added,fired,putCellWrites]
  have two (a b : Agent) :
      ((park (park start a 0) b 1).mem.cell counter).readAs .nat = some 2 := by
    simp [park,added,fired,putCellWrites]
  have fs := parkRun (parkRun (.nil _) first 0 (by rfl) init) second 1
    (by simp [park,added,fired,opened,Function.update,start,Launch.initial,kernel,
      FetchAddObservation.launch,first,second]) (one _)
  have sf := parkRun (parkRun (.nil _) second 0 (by rfl) init) first 1
    (by simp [park,added,fired,opened,Function.update,start,Launch.initial,kernel,
      FetchAddObservation.launch,first,second]) (one _)
  have woke := finishRun fs first
    (by simp [park,added,fired,opened,Function.update,first,second,next,Next.cursor,target]) (two first second)
  exact ⟨finishRun woke second (by
    simp [finish,closed,park,fired,Function.update,first,second,next,Next.cursor,target]) (two first second),
    finishRun sf second (by
      simp [park,added,fired,opened,Function.update,first,second,next,Next.cursor,target]) (two second first)⟩

private theorem completed : Complete good := by
  refine ⟨fun a => ?_,by simp [good,finish,closed,fired,park,added,opened,start,Launch.initial]⟩
  by_cases h : a = second
  · subst a; simp [good,finish,closed]
  by_cases g : a = first
  · subst a; simp [good,finish,closed,fired,Function.update,h]
  simp [good,finish,closed,fired,park,added,opened,start,Launch.initial,kernel,
    FetchAddObservation.launch,Function.update,h,g]

private theorem blocked : Stuck kernel bad := by
  have here : bad.pc first = some (.waiting (poll first 3) [] (fun _ => .done)) := by
    simp [bad,finish,closed,fired,park,Function.update,first,second,next,Next.cursor,target]
  have only (a : Agent) (ne : a ≠ first) : bad.pc a = none := by
    by_cases e : a = second
    · subst a; simp [bad,finish,closed]
    simp [bad,finish,closed,fired,park,added,opened,start,Launch.initial,kernel,
      FetchAddObservation.launch,Function.update,ne,e]
  have count : bad.count? kernel.initialCount (.word counter) = some 2 := by
    simp [Machine.count?,bad,finish,closed,fired,park,added,putCellWrites]
  refine ⟨⟨first,by simp [here]⟩,?_⟩
  intro c g st
  cases st with
  | @segment a _ _ _ atPC =>
    by_cases e : a = first
    · rw [e,here] at atPC; cases atPC
    · rw [only a e] at atPC; cases atPC
  | @fire a h t k _ _ atPC _ events =>
    by_cases e : a = first
    · subst a; rw [here] at atPC; cases atPC
      cases events with
      | cons _ _ _ fire _ =>
        cases fire with
        | wait _ _ _ _ _ old read enabled =>
          have eq : old = 2 := Option.some.inj (read.symm.trans count)
          subst old
          exact (by decide : ¬ 3 ≤ 2) enabled
    · rw [only a e] at atPC; cases atPC
  | deliver out => simp [(invariant runs.2).empty] at out

/-- All waits emitted by this launch compare the monotone word with a lower
bound. The comparison is stable once true, but its target depends on order. -/
theorem thresholds (e : Emission) (em : kernel.Emits e) {c cmp n m}
    (wait : e.event = .wait c cmp n m) : cmp = .ge ∧ CountMonotone kernel zeroState c := by
  obtain ⟨a,pc,s,h,t,k,eqn,hx⟩ := em
  obtain ⟨rfl,legal⟩ := emitted eqn
  obtain rfl := List.mem_singleton.mp hx
  rcases legal with rfl | ⟨j,rfl⟩
  · cases wait
  · cases wait; exact ⟨rfl,mono⟩

/-- Every reachable prefix is race-free and fault-free. One schedule completes
after firing both waits. Another is stuck on the first CTA's wait for 3. -/
theorem safe_completes_stuck :
    Safe kernel zeroState ∧ Completes kernel zeroState ∧
    (∀ e, kernel.Emits e → ∀ c cmp n m, e.event = .wait c cmp n m →
      cmp = .ge ∧ CountMonotone kernel zeroState c) ∧
    Run kernel start (takeTicket first ++ takeTicket second ++ retire first ++ retire second) good ∧
    Complete good ∧ .issued first (poll first 2) ∈ good.history ∧
    .issued second (poll second 2) ∈ good.history ∧
    Run kernel start (takeTicket second ++ takeTicket first ++ retire second) bad ∧
    bad.count? kernel.initialCount (.word counter) = some 2 ∧
    bad.pc first = some (.waiting (poll first 3) [] (fun _ => .done)) ∧ Stuck kernel bad := by
  refine ⟨⟨sound,drf,fun _ _ => noFault⟩, ⟨_,_,runs.1,completed,drf _ _ runs.1⟩,
    fun e em _ _ _ _ => thresholds e em, runs.1, completed, ?_, ?_, runs.2, ?_, ?_, blocked⟩
  · simp [good,finish,closed,fired]
  · simp [good,finish,closed,fired]
  · simp [Machine.count?,bad,finish,closed,fired,park,added,putCellWrites]
  · simp [bad,finish,closed,fired,park,Function.update,first,second,next,Next.cursor,target]

/-- Test the candidate local join condition from #275. A fork may close
immediately up to delivery-ticket renaming, or after one more step on each
side. This test does not assert the proposed progress implication. -/
def ReachableJoin {P} (l : Launch P) (initial : DistState) : Prop :=
  ∀ {xs s c d u v}, Run l (l.initial initial) xs s → step l s c u → step l s d v →
    Sim u v ∨ ∃ c' d' u' v', step l u c' u' ∧ step l v d' v' ∧ Sim u' v'

/-- Only a step of the first CTA can change its cursor. -/
private theorem first_cursor {s t u : Config PC} {c}
    (move : step kernel s (.agent first) t) (other : step kernel s c u) :
    u.pc first = s.pc first ∨ u.pc first = t.pc first := by
  by_cases h : c = .agent first
  · subst c
    exact Or.inr (congrArg (fun x : Config PC => x.pc first) (StepComm.step_agent_det other move))
  left
  cases other with
  | @segment a _ _ _ _ _ _ _ _ =>
    exact Function.update_of_ne (show first ≠ a from fun e => h (congrArg Choice.agent e.symm)) ..
  | @fire a _ _ _ _ _ _ _ _ =>
    exact Function.update_of_ne (show first ≠ a from fun e => h (congrArg Choice.agent e.symm)) ..
  | deliver => rfl

/-- Fire the two outstanding fetch-adds in opposite orders. The first CTA
on the left either keeps ticket zero or parks at threshold two. On the
right it either still awaits the add or receives ticket one. No renaming
of delivery tickets can equate these cursors. -/
theorem fetchAdd_not_reachableJoin : ¬ ReachableJoin kernel zeroState := by
  let p := opened start first .start
  let s := opened p second .start
  have open₁ : step kernel start (.agent first) p :=
    .segment (a := first) (pc := PC.start) rfl rfl rfl (by simp [kernel,emptySegment]) rfl
  have open₂ : step kernel p (.agent second) s :=
    .segment (a := second) (pc := PC.start)
      (by simp [p,opened,Function.update,first,second,start,Launch.initial,kernel,
        FetchAddObservation.launch]) rfl rfl (by simp [kernel,emptySegment]) rfl
  have reach : Run kernel start [.agent first,.agent second] s :=
    .cons open₁ (.cons open₂ (.nil _))
  let bump (x : Config PC) (a : Agent) (old : Nat) :=
    fired x a (addEvent a) (putCellWrites.put x.mem counter (.of .nat (old + 1))) (.got (.of .nat old))
  have put {x : Config PC} (inv : Inv x) (a : Agent) (v : Nat)
      (hpc : x.pc a = some (.waiting (addEvent a) [] afterAdd))
      (hval : (x.mem.cell counter).readAs .nat = some v) :
      step kernel x (.agent a) (bump x a v) :=
    fireOne inv hpc (Or.inl rfl) (.bump _ _ v (fun _ => hval))
  have leftPC : s.pc first = some (.waiting (addEvent first) [] afterAdd) := by
    simp [s,p,opened,Function.update,first,second,FetchAddObservation.nextOf,Next.cursor]
  have rightPC : s.pc second = some (.waiting (addEvent second) [] afterAdd) := by
    simp [s,opened,FetchAddObservation.nextOf,Next.cursor]
  have zero : (s.mem.cell counter).readAs .nat = some 0 := by
    simp [s,p,opened,start,Launch.initial,zeroState]
  have l := put (invariant reach) first 0 leftPC zero
  have r := put (invariant reach) second 0 rightPC zero
  let u := bump s first 0
  let v := bump s second 0
  let z : Config PC := { u with
    history := u.history ++ [segOcc first]
    pc := Function.update u.pc first ((next first (.got (.of .nat 0))).cursor) }
  have park₁ : step kernel u (.agent first) z :=
    .segment (a := first) (pc := PC.got (.of .nat 0)) (by simp [u,bump,fired]) rfl rfl
      (by simp [kernel,emptySegment]) rfl
  have add₁ : step kernel v (.agent first) (bump v first 1) :=
    put (advance (invariant reach) r).1 first 1
      (by simpa [v,bump,fired,Function.update,first,second] using leftPC)
      (by simp [bump,fired,putCellWrites])
  have vu : v.pc first = some (.waiting (addEvent first) [] afterAdd) := by
    simpa [v,bump,fired,Function.update,first,second] using leftPC
  have uu : u.pc first = some (.ready (.got (.of .nat 0))) := by simp [u,bump,fired]
  have zz : z.pc first = some (.waiting (poll first 2) [] (fun _ => .done)) := by
    simp [z,next,Next.cursor,target]
  have vv : (bump v first 1).pc first = some (.ready (.got (.of .nat 1))) := by simp [bump,fired]
  intro join
  rcases join reach l r with ⟨_,eq,_⟩ | ⟨_,_,_,_,lu,rv,_,eq,_⟩
  · have e : u.pc first = v.pc first := congrFun eq first
    rw [uu,vu] at e
    cases e
  · have e := congrFun eq first
    rcases first_cursor park₁ lu with h|h <;> rcases first_cursor add₁ rv with k|k <;>
      rw [h,k] at e
    · rw [uu,vu] at e; cases e
    · rw [uu,vv] at e
      have clash := congrArg (fun cell : MemCell => cell.readAs .nat)
        (PC.got.inj (Cursor.ready.inj (Option.some.inj e)))
      simp at clash
    · rw [zz,vu] at e; cases e
    · rw [zz,vv] at e; cases e

#axiomsClean first_cursor
#print_trust_assumptions first_cursor
#axiomsClean fetchAdd_not_reachableJoin
#print_trust_assumptions fetchAdd_not_reachableJoin

#axiomsClean advance
#print_trust_assumptions advance
#axiomsClean invariant
#print_trust_assumptions invariant
#axiomsClean owner
#print_trust_assumptions owner
#axiomsClean emitted
#print_trust_assumptions emitted
#axiomsClean sound
#print_trust_assumptions sound
#axiomsClean atomic
#print_trust_assumptions atomic
#axiomsClean drf
#print_trust_assumptions drf
#axiomsClean mono
#print_trust_assumptions mono
#axiomsClean available
#print_trust_assumptions available
#axiomsClean accessible
#print_trust_assumptions accessible
#axiomsClean fireOne
#print_trust_assumptions fireOne
#axiomsClean noFault
#print_trust_assumptions noFault
#axiomsClean parkRun
#print_trust_assumptions parkRun
#axiomsClean finishRun
#print_trust_assumptions finishRun
#axiomsClean runs
#print_trust_assumptions runs
#axiomsClean completed
#print_trust_assumptions completed
#axiomsClean blocked
#print_trust_assumptions blocked
#axiomsClean thresholds
#print_trust_assumptions thresholds
#axiomsClean safe_completes_stuck
#print_trust_assumptions safe_completes_stuck

end
end VeriTile.Tests.DeadlockAtomic
