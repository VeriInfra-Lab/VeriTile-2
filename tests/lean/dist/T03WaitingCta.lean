import VeriTile.Dist.Meta.PrintTrustAssumptions
import bench.dist.tutorials.T03.Proofs.WaitingCta
import tests.lean.dist.E2ReadsFromDetermined

/-! Source-group S4 replay for the K3 PE0/PID0 waiting CTA. PE1, PE2 and PE3
already published their three input flag words in the fixture. The senders
and their payloads belong to separate launch obligations. -/
namespace VeriTile.Tests.T03WaitingCta
open VeriTile VeriTile.Dist VeriTile.Triton
open VeriTile.Tests.E2ReadsFromDetermined VeriTile.Bench.T03.WaitingCta
open Frontend.RegionHandoff
noncomputable section
set_option maxRecDepth 30000

inductive Turn where
  | publish | enter (i : Fin 128) | peer (i : Fin 3) | leave (i : Fin 128) | join
  deriving DecidableEq

def Turn.id : Turn → Nat
  | .publish | .join => 128
  | .enter i | .leave i => i
  | .peer i => i.val+1

def actor (i : Nat) := if i=128 then parent else lane i

def Turn.event : Turn → Event
  | .publish => ctaEntry perCta cta
  | .enter _ => threadEntry perCta cta 1
  | .peer i => poll (i.val+1)
  | .leave _ => threadExit perCta cta
  | .join => ctaExit perCta cta 1 128

def Turn.before : Turn → Nat
  | .publish | .enter _ => 0
  | .join | .peer _ => 1
  | .leave i => if 0 < i.val ∧ i.val < 4 then 2 else 1

def events (i : Nat) := if i=128 then [ctaEntry perCta cta,ctaExit perCta cta 1 128] else laneEvents i
def group (a : Agent) (e : Event) : Group := (⟨a,e,.noValue⟩,[])
def identity : Agent → Option Nat
  | .cta c => if c=cta then some 128 else none
  | .thread c 0 i => if c=cta ∧ i<128 then some i else none
  | _ => none
def program (a : Agent) : Option (List Group) := (identity a).map fun i => (events i).map (group a)

theorem inverse {i : Nat} (h : i ≤ 128) : identity (actor i) = some i := by
  by_cases eq : i=128
  · subst i; rfl
  · simp [actor,eq,lane,Bench.T03.Waiting.laneActor,identity,cta,show i<128 by omega]

private theorem bound (t : Turn) : t.id ≤ 128 := by
  cases t with
  | publish | join => exact le_rfl
  | enter i | leave i => exact Nat.le_of_lt i.isLt
  | peer i => change i.val+1 ≤ 128; omega
private theorem self (t : Turn) : (actor t.id).within (actor t.id) := by
  cases h : actor t.id <;> simp [Agent.within,Agent.cta?,Agent.rankOf]

theorem emission (t : Turn) : (program (actor t.id)).bind (·[t.before]?) =
    some (group (actor t.id) t.event) := by
  simp only [program,inverse (bound t),Option.map_some,Option.bind_some,List.getElem?_map]
  cases t with
  | publish | join => rfl
  | enter i => simp [Turn.id,Turn.before,events,show i.val ≠ 128 by omega,laneEvents,Turn.event]
  | leave i =>
    simp only [Turn.id,Turn.before,events,if_neg (show i.val ≠ 128 by omega),laneEvents]
    by_cases p : 0 < i.val ∧ i.val < 4
    · rw [if_pos p,if_pos p]; rfl
    · rw [if_neg p,if_neg p]; rfl
  | peer i =>
    have p : 0 < i.val+1 ∧ i.val+1 < 4 := by omega
    simp [Turn.id,Turn.before,events,show i.val+1 ≠ 128 by omega,laneEvents,p,Turn.event]

structure Clock where
  pc : Nat → Nat
  entry : Nat
  exit : Nat

def Clock.begin : Clock := ⟨fun _ => 0,0,0⟩
def Turn.advance (t : Turn) (m : Clock) : Clock :=
  ⟨Function.update m.pc t.id (t.before+1),
    match t with | .publish => m.entry+1 | _ => m.entry,
    match t with | .leave _ => m.exit+1 | _ => m.exit⟩
def Turn.enabled (t : Turn) (m : Clock) : Bool :=
  decide (m.pc t.id = t.before) && match t with
    | .enter _ => decide (1 ≤ m.entry)
    | .join => decide (128 ≤ m.exit)
    | _ => Bool.true

def Align (m : Clock) (s : Config Nat) : Prop :=
  (∀ i ≤ 128, s.pc (actor i) = some (.ready (m.pc i))) ∧
  (s.mem.cell (perCta.entry cta)).readAs .nat = some m.entry ∧
  (s.mem.cell (perCta.exit cta)).readAs .nat = some m.exit ∧
  (∀ i : Fin 3, (s.mem.cell (flag (i.val+1))).readAs .nat = some 11) ∧
  Quiet s.history ∧ s.pending = []

private def after (s : Config Nat) (t : Turn) (m : DistState) : Config Nat :=
  let a := actor t.id
  {s with
    mem := m
    history := s.history ++ [segOf a,.issued a (group a t.event).1]
    pc := Function.update s.pc a (some (.ready (t.before+1)))}

/-- Source groups here are singletons, including the shared-word accesses. -/
private theorem turn (w : CellWrites) {s : Config Nat} {t : Turn} {mem v}
    (ready : s.pc (actor t.id) = some (.ready t.before))
    (access : t.event.AccessibleBy (fun _ => Bool.true) (actor t.id))
    (quiet : Quiet s.history) (empty : s.pending = [])
    (fire : Fire (lineLaunch program w) ⟨s.mem,s.history++[segOf (actor t.id)],s.pending⟩
      (group (actor t.id) t.event).1 mem s.pending v) :
    Run (lineLaunch program w) s [.agent (actor t.id),.agent (actor t.id)] (after s t mem) := by
  let a := actor t.id
  let x := (group a t.event).1
  obtain ⟨gs,hs,hg⟩ := Option.bind_eq_some_iff.mp (emission t)
  have opened := line_seg_step (script := program) (w := w) ready
  have hp : (Function.update s.pc a ((lineNext ((program a).getD []) t.before).cursor)) a =
      some (.waiting x [] (fun _ => t.before+1)) := by simp [a,x,hs,lineNext,hg,Next.cursor,group]
  have q := quiet_snoc (y := segOf a) quiet (by simp [segOf,Occurrence.event?])
  have fired : FireGroup (lineLaunch program w) a ⟨s.mem,s.history++[segOf a],s.pending⟩ [x]
      ⟨mem,(s.history++[segOf a])++[.issued a x],s.pending⟩ [v] :=
    .cons access (fun _ p _ _ => quiet_free q p) (by simp [PendingFence,empty]) fire (.nil _)
  have st := line_fire_step (script := program) (w := w)
    (s := ⟨⟨s.mem,s.history++[segOf a],s.pending⟩,
      Function.update s.pc a ((lineNext ((program a).getD []) t.before).cursor)⟩) hp
    (by simpa [a,x,group] using self t) fired
  convert Run.cons opened (.cons st (.nil _)) using 1
  simp [after,x,a,Function.update_idem]
private theorem accessible (t : Turn) : t.event.AccessibleBy (fun _ => Bool.true) (actor t.id) := by
  have low (i : Fin 128) : i.val ≠ 128 := by omega
  have peer (i : Fin 3) : i.val+1 ≠ 128 := by omega
  cases t <;> intro k p mode mem <;>
    simp [Turn.event,poll,threadEntry,threadExit,ctaEntry,ctaExit,Event.accesses,Bump.accesses] at mem <;>
    rcases mem with ⟨rfl,rfl,rfl⟩ <;>
    simp [Turn.id,actor,low,peer,parent,lane,Bench.T03.Waiting.laneActor,cta,AccessibleAt,Accessible,
      perCta,Bench.T03.WaitingCta.flag,Agent.within,Agent.cta?,Agent.rankOf]

private def Turn.change (t : Turn) (w : CellWrites) (m : Clock) (s : DistState) :=
  match t with
  | .publish => w.put s (perCta.entry cta) (.of .nat (m.entry+1))
  | .leave _ => w.put s (perCta.exit cta) (.of .nat (m.exit+1))
  | _ => s

private theorem certified_turn (w : CellWrites) (m : Clock) (s : Config Nat) (t : Turn)
    (aligned : Align m s) (ok : t.enabled m = Bool.true) :
    ∃ u, Run (lineLaunch program w) s [.agent (actor t.id),.agent (actor t.id)] u ∧
      Align (t.advance m) u ∧ u.trace = s.trace ++ [(actor t.id,t.event)] := by
  obtain ⟨pos,entry,exit_,words,quiet,clear⟩ := aligned
  have ctl := (Bool.and_eq_true_iff.mp ok).1
  have ready : s.pc (actor t.id) = some (.ready t.before) := by
    rw [pos _ (bound t),of_decide_eq_true ctl]
  let m' := t.change w m s.mem
  have fired : ∃ ret, Fire (lineLaunch program w) ⟨s.mem,s.history++[segOf (actor t.id)],s.pending⟩
      (group (actor t.id) t.event).1 m' s.pending ret := by
    cases t with
    | publish => exact ⟨_,.bump _ _ m.entry (fun _ => entry)⟩
    | enter i => exact ⟨_,.wait _ _ _ _ _ m.entry entry (show 1 ≤ m.entry from of_decide_eq_true (Bool.and_eq_true_iff.mp ok).2)⟩
    | peer i => exact ⟨_,.wait _ _ _ _ _ 11 (words i) rfl⟩
    | leave i => exact ⟨_,.bump _ _ m.exit (fun _ => exit_)⟩
    | join => exact ⟨_,.wait _ _ _ _ _ m.exit exit_ (show 128 ≤ m.exit from of_decide_eq_true (Bool.and_eq_true_iff.mp ok).2)⟩
  obtain ⟨ret,fire⟩ := fired
  refine ⟨_,turn w ready (accessible t) quiet clear fire, ⟨?_,?_,?_,?_,?_,clear⟩,?_⟩
  · intro i hi
    by_cases eq : i=t.id
    · subst i; simp [after,Turn.advance]
    · have ne : actor i ≠ actor t.id := by
        intro he; have := (inverse hi).symm.trans ((congrArg identity he).trans (inverse (bound t)))
        exact eq (Option.some.inj this)
      simpa [after,Turn.advance,Function.update_of_ne eq,Function.update_of_ne ne] using pos i hi
  · cases t <;> simp only [after,m',Turn.change,Turn.advance]
    all_goals first | exact entry | simp [w.read_same] | rw [w.read_other _ _ _ _ (by decide)]; exact entry
  · cases t <;> simp only [after,m',Turn.change,Turn.advance]
    all_goals first | exact exit_ | simp [w.read_same] | rw [w.read_other _ _ _ _ (by decide)]; exact exit_
  · intro i
    cases t <;> simp only [after,m',Turn.change]
    all_goals first | exact words i | rw [w.read_other _ _ _ _ (by intro h; cases h)]; exact words i
  · apply quiet_append quiet
    simp [Quiet,segOf,Occurrence.event?,group]
    cases t <;> intro tr h <;> cases h
  · simp [after,Machine.trace,segOf,Occurrence.event?,group]

def turns (xs : List Turn) : Schedule :=
  xs.flatMap (fun t => [.agent (actor t.id),.agent (actor t.id)])
def actualEvents (xs : List Turn) : Trace := xs.map (fun t => (actor t.id,t.event))
def check : List Turn → Clock → Bool
  | [],_ => Bool.true
  | t::ts,m => t.enabled m && check ts (t.advance m)
def outcome (xs : List Turn) (m : Clock) := xs.foldl (fun a t => t.advance a) m

private theorem replay (w : CellWrites) (xs : List Turn) (m : Clock) (s : Config Nat)
    (aligned : Align m s) (ok : check xs m = Bool.true) :
    ∃ u, Run (lineLaunch program w) s (turns xs) u ∧ Align (outcome xs m) u ∧
      u.trace = s.trace ++ actualEvents xs := by
  induction xs generalizing m s with
  | nil => exact ⟨s,.nil _,aligned,by simp [actualEvents]⟩
  | cons x xs ih =>
    obtain ⟨t,st,a,events⟩ := certified_turn w m s x aligned (Bool.and_eq_true_iff.mp ok).1
    obtain ⟨u,rt,b,tr⟩ := ih _ _ a (Bool.and_eq_true_iff.mp ok).2
    exact ⟨u,appendRuns' st rt,b,by simpa [events,actualEvents] using tr⟩

def laneRun (i : Fin 128) : List Turn := [.enter i] ++
  (if h : 0 < i.val ∧ i.val < 4 then [.peer ⟨i.val-1, by omega⟩] else []) ++ [.leave i]
def beforeLast : List Turn := [.publish] ++ (List.finRange 127).flatMap fun i => laneRun ⟨i.val,by omega⟩
def endTurns : List Turn := laneRun 127 ++ [.join]

private theorem controls : check beforeLast Clock.begin = Bool.true ∧
    (outcome beforeLast Clock.begin).exit = 127 ∧
    check endTurns (outcome beforeLast Clock.begin) = Bool.true ∧
    (outcome endTurns (outcome beforeLast Clock.begin)).exit = 128 := by decide

def fixture : DistState where
  numRanks := 4
  cell p := .of .nat (if p.space = .global 0 ∧ p.region = "flag" ∧ 0 < p.offset ∧ p.offset < 4 then 11 else 0)
  context _ := ⟨(default : BlockState).regs,(default : BlockState).undef,(default : BlockState).numPids⟩

private theorem initial (w : CellWrites) : Align Clock.begin ((lineLaunch program w).initial fixture) := by
  refine ⟨?_,rfl,rfl,?_,by simp [Quiet,Launch.initial],rfl⟩
  · intro i hi; simp [Launch.initial,lineLaunch,program,inverse hi,Clock.begin]
  · intro i; fin_cases i <;> rfl

/-- On one PE0/PID0 source waiting CTA, 128 thread-exit increments and
all three actual peer EQ11 events precede the actual parent GE128. Each
peer input word already holds 11; this launch covers the waiting CTA. -/
theorem whole_cta_joins (w : CellWrites) :
    ∃ m f, Run (lineLaunch program w) ((lineLaunch program w).initial fixture) (turns beforeLast) m ∧
      (m.mem.cell (perCta.exit cta)).readAs .nat = some 127 ∧
      (¬∃ mem pending v, Fire (lineLaunch program w) m.toMachine
          (group parent (.wait (.word (perCta.exit cta)) .ge 128 (.atomic .gpu .acquire))).1 mem pending v) ∧
      Run (lineLaunch program w) m (turns endTurns) f ∧
      (f.mem.cell (perCta.exit cta)).readAs .nat = some 128 ∧
      f.trace = actualEvents (beforeLast ++ endTurns) := by
  obtain ⟨m,r,a,tr⟩ := replay w beforeLast _ _ (initial w) controls.1
  obtain ⟨f,r',b,tr'⟩ := replay w endTurns _ _ a controls.2.2.1
  have word := a.2.2.1.trans (congrArg some controls.2.1)
  refine ⟨m,f,r,word,?_,r',b.2.2.1.trans (congrArg some controls.2.2.2),?_⟩
  · rintro ⟨_,_,_,fire⟩
    cases fire with
    | wait _ _ _ _ _ old read enabled =>
      change (m.mem.cell (perCta.exit cta)).readAs .nat = some old at read
      have eq := Option.some.inj (word.symm.trans read)
      change 128 ≤ old at enabled
      omega
  · rw [tr',tr]; simp [actualEvents,Machine.trace,Launch.initial]

/-- At the very same reachable physical word, GE127 really can fire and
the source GE128 cannot. The cut uses the true parent actor. -/
theorem threshold_sensitive (w : CellWrites) :
    ∃ m, Run (lineLaunch program w) ((lineLaunch program w).initial fixture) (turns beforeLast) m ∧
      Fire (lineLaunch program w) m.toMachine
        (group parent (.wait (.word (perCta.exit cta)) .ge 127 (.atomic .gpu .acquire))).1
        m.mem m.pending (some (.of .nat 127)) ∧
      (¬∃ mem pending v, Fire (lineLaunch program w) m.toMachine
        (group parent (ctaExit perCta cta 1 128)).1 mem pending v) := by
  obtain ⟨m,_,rr,word,blocked,_,_,_⟩ := whole_cta_joins w
  exact ⟨m,rr,Fire.wait _ _ _ _ _ 127 word (by decide : 127 ≤ 127),blocked⟩

#axiomsClean threshold_sensitive
#axiomsClean whole_cta_joins
private theorem no_transfer : NoInit program := by
  intro a gs h g mem x hx tr
  obtain ⟨i,_,rfl⟩ := Option.map_eq_some_iff.mp h
  obtain ⟨e,he,rfl⟩ := List.mem_map.mp mem
  simp only [group,List.mem_singleton] at hx
  subst x
  by_cases ip : i = 128
  · simp [events,ip] at he
    rcases he with rfl|rfl <;> intro h <;> cases h
  · simp only [events,if_neg ip,laneEvents] at he
    split at he
    · simp at he; rcases he with rfl|rfl|rfl <;> intro impossible <;> cases impossible
    · simp at he; rcases he with rfl|rfl <;> intro impossible <;> cases impossible

/-- For every completed schedule of the waiting CTA, each program's history
contains all of its source-derived groups in program order, including every
entered lane, all three distinct peer waits, and the parent's GE128. -/
theorem each_completed (w : CellWrites) {s : DistState} {cs f}
    (run : Run (lineLaunch program w) ((lineLaunch program w).initial s) cs f) (done : Complete f)
    (i : Fin 129) :
    filterA (actor i) f.history = fullLog (actor i) ((events i).map (group (actor i))) := by
  have same := (lineComplete no_transfer run done).2 (actor i)
  simpa [program,inverse (show i.val ≤ 128 by omega)] using same

private theorem inactive {a : Agent} {w : CellWrites} {s : DistState} {cs f}
    (run : Run (lineLaunch program w) ((lineLaunch program w).initial s) cs f)
    (hn : identity a = none) : f.pc a = none := by
  have h := (lineRun no_transfer run (lineInitial program w s)).log a
  cases he : f.pc a with
  | none => rfl
  | some n => cases n <;> simp [he,program,hn,AgentLog] at h

private theorem inverse_some {a : Agent} {i : Nat} (h : identity a = some i) :
    i ≤ 128 ∧ a = actor i := by
  cases a with
  | rank _ | group _ _ => cases h
  | cta c =>
    simp only [identity] at h
    split at h
    · rename_i eq; subst c; cases h; exact ⟨by decide,rfl⟩
    · cases h
  | thread c g n =>
    cases g with
    | succ _ => cases h
    | zero =>
      simp only [identity] at h
      split at h
      · rename_i hy; obtain ⟨rfl,lt⟩ := hy; cases h
        exact ⟨by omega,by simp [actor,show i ≠ 128 by omega,lane,Bench.T03.Waiting.laneActor,cta]⟩
      · cases h

open scoped Classical in
private theorem retireList (w : CellWrites) (ids : List (Fin 129)) (s : Config Nat)
    (distinct : ids.Nodup)
    (ready : ∀ i ∈ ids, s.pc (actor i) = some (.ready (events i).length)) :
    ∃ f, Run (lineLaunch program w) s (ids.map (fun i => Choice.agent (actor i))) f ∧
      f.pending = s.pending ∧ f.trace = s.trace ∧ f.mem = s.mem ∧
      ∀ a, f.pc a = if ∃ i ∈ ids, a = actor i then none else s.pc a := by
  classical
  induction ids generalizing s with
  | nil => exact ⟨s,.nil _,rfl,rfl,rfl,by simp⟩
  | cons i ids ih =>
    obtain ⟨notMem,nodup⟩ := List.nodup_cons.mp distinct
    have gs : program (actor i) = some ((events i).map (group (actor i))) := by
      simp [program,inverse (show i.val ≤ 128 by omega)]
    obtain ⟨t,rr,b⟩ := finishE (w := w) (ready i (by simp)) gs (by simp)
    have notSame (j : Fin 129) (hj : j ∈ ids) : actor j ≠ actor i := by
      intro eq
      have ej := (inverse (show j.val ≤ 128 by omega)).symm.trans
        ((congrArg identity eq).trans (inverse (show i.val ≤128 by omega)))
      exact notMem (Fin.ext (Option.some.inj ej) ▸ hj)
    obtain ⟨f,rr',p,tr,m,pc⟩ := ih t nodup (fun j hj => by
      rw [b.pc,Function.update_of_ne (notSame j hj)]; exact ready j (by simp [hj]))
    refine ⟨f,appendRuns' rr rr',p.trans b.pending,?_,m.trans b.mem,?_⟩
    · rw [tr]; simp [Machine.trace,b.history,segOf,Occurrence.event?]
    · intro a; rw [pc,b.pc]
      by_cases eq : a=actor i
      · subst a; simp
      · simp [eq]

private theorem finalPC (i : Fin 129) :
    (outcome endTurns (outcome beforeLast Clock.begin)).pc i = (events i).length := by
  exact (by decide : ∀ j : Fin 129, (outcome endTurns (outcome beforeLast Clock.begin)).pc j = (events j).length) i

/-- The same projection can retire the CTA and all 128 real participating
lanes. The three peer flags are inputs supplied in `fixture`. -/
theorem completed (w : CellWrites) :
    ∃ cs f, Run (lineLaunch program w) ((lineLaunch program w).initial fixture) cs f ∧ Complete f ∧
      f.trace = actualEvents (beforeLast ++ endTurns) ∧
      (f.mem.cell (perCta.exit cta)).readAs .nat = some 128 := by
  classical
  obtain ⟨m,r,am,tr⟩ := replay w beforeLast _ _ (initial w) controls.1
  obtain ⟨f,r',af,tr'⟩ := replay w endTurns _ _ am controls.2.2.1
  obtain ⟨g,fin,pend,events_,gm,pc⟩ := retireList w (List.finRange 129) f
    (List.nodup_finRange 129) (fun i _ => by rw [af.1 _ (by omega),finalPC i])
  have chain := appendRuns' r r'
  refine ⟨_,g,appendRuns' chain fin,⟨?_,by rw [pend,af.2.2.2.2.2]; simp⟩,?_,?_⟩
  · intro a
    cases h : identity a with
    | none =>
      have np : ¬ ∃ i ∈ List.finRange 129, a = actor i := by
        rintro ⟨i,_,rfl⟩; rw [inverse (show i.val ≤128 by omega)] at h; cases h
      rw [pc,if_neg np]; exact inactive chain h
    | some n =>
      obtain ⟨le,eq⟩ := inverse_some h
      exact (pc a).trans (if_pos ⟨⟨n,by omega⟩,List.mem_finRange _,eq⟩)
  · rw [events_,tr',tr]; simp [actualEvents,Machine.trace,Launch.initial]
  · rw [gm,af.2.2.1,controls.2.2.2]

#axiomsClean each_completed
#axiomsClean completed
/-- The programs used by the schedule contain the events read from the
quoted body at the whole-CTA and per-thread public frontend entries. -/
theorem source_program :
    parentEvents 0 = some (events 128) ∧
    ∀ i : Fin 128, Bench.T03.Waiting.stream 0 i = some ((events i).map fun e => Frontend.TritonDist.SiteEvent.mk e none) := by
  refine ⟨source_parent 0,?_⟩
  intro i
  simpa [events,show i.val ≠ 128 by omega] using source_lanes i

/-- Count the actual issue events checked by the external replay. These are
the three different PE slots and the 128 different contributing actors. -/
theorem issue_counts :
    (actualEvents (beforeLast ++ endTurns)).length = 261 ∧
    (actualEvents (beforeLast ++ endTurns)).countP (fun p => p.2 = threadExit perCta cta) = 128 ∧
    ∀ i : Fin 3, (actualEvents (beforeLast ++ endTurns)).countP
      (fun p => p = (lane (i.val+1),poll (i.val+1))) = 1 := by decide

#axiomsClean source_program
#axiomsClean issue_counts
#print_trust_assumptions whole_cta_joins
#print_trust_assumptions completed

end
end VeriTile.Tests.T03WaitingCta
