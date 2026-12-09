/- S6.1 unsigned protocol interfaces (#60). The four theorem bodies are
reserved for #61–#64. The judgments and execution relation are those of S4.1. -/
import VeriTile.Staging.Dist.JudgmentSpec
import VeriTile.Dist.Roster
import VeriTile.Triton.Concurrency.Atomic

namespace VeriTile.Dist.Protocol
open VeriTile.Triton (MemCell)

/-- One local action. A copy exposes two scheduling points and carries the
actual value returned by the load into the subsequent store. -/
inductive Instr where
  | emit (event : Event) (data : AccessValue)
  | copy (src dst : Addr)

def store (p : Addr) (v : MemCell) : Instr := .emit (.access .store p .plain) (.store v)
def wait (c : Counter) (cmp : Cmp) (n : Nat) (m : Mode) : Instr :=
  .emit (.wait c cmp n m) .noValue
def signal (c : Counter) (op : SignalOp) (n : Nat) (m : Mode) : Instr :=
  .emit (.bump ⟨c, op, n, m⟩) .noValue

/-- Compile a participant's remaining actions at an arbitrary encoding of its
program counter. A singleton Fire.load returns exactly one present cell. -/
def nextAction (a : Agent) (encode : List Instr → P) : List Instr → Next P
  | [] => .finish
  | .emit e v :: rest => .emitGroup ⟨a, e, v⟩ [] (fun _ => encode rest)
  | .copy src dst :: rest =>
    .emitGroup ⟨a, .access .load src .plain, .noValue⟩ [] fun results =>
      match results with
      | [some v] => encode (store dst v :: rest)
      | _ => encode []

/-- Protocol action boundaries run an identity segment owned by the participant. -/
def idleSegment (a : Agent) : Segment := ⟨a, some, fun _ => ∅, fun _ => ∅⟩

/-- A copy's second instruction uses the value observed at its first, even
when another agent could write the source between these choices. -/
example (a : Agent) (src dst : Addr) (v : MemCell) :
    (match nextAction a id [.copy src dst] with
     | .emitGroup _ [] k => k [some v]
     | _ => []) = [store dst v] := rfl

/-- Local control flow, including every possible value returned by a load. -/
inductive Suffix (entry : List Instr) : List Instr → Prop where
  | start : Suffix entry entry
  | emit : Suffix entry (.emit e v :: rest) → Suffix entry rest
  | copy (v : MemCell) : Suffix entry (.copy src dst :: rest) →
      Suffix entry (store dst v :: rest)

/-- A local obligation, checked before choosing a schedule. It fixes active
participants, footprints, event actors, operands and continuations. It only
constrains local control states reachable from that participant’s entry. -/
def Realizes (l : Launch P) (body : Agent → Option (List Instr)) : Prop :=
  ∃ encode : Agent → List Instr → P,
    (∀ a, l.start a = (body a).map (encode a)) ∧
    ∀ a entry, body a = some entry → ∀ code, Suffix entry code →
      (l.program a).segment (encode a code) = idleSegment a ∧
      ∀ s, (l.program a).next (encode a code) s = nextAction a (encode a) code

/-- Each finite protocol body has a client launch, keeping the environment's
cell writer, roster, initial counters, and accessibility settings. -/
def launch (env : Launch P) (body : Agent → Option (List Instr)) : Launch (List Instr) where
  program a := ⟨fun _ => idleSegment a, fun code _ => nextAction a id code⟩
  start := body
  symm := env.symm
  reach := env.reach
  gridRank := env.gridRank
  abstractInitial := env.abstractInitial
  roster := env.roster
  cells := env.cells

theorem launch_realizes (env : Launch P) (body : Agent → Option (List Instr)) :
    Realizes (launch env body) body := by
  refine ⟨fun _ => id, ?_, fun _ _ _ _ _ => ⟨rfl, fun _ => rfl⟩⟩
  intro a
  cases h : body a <;> simp [launch, h]

/-- Realizes checks only the encoded source cursors. A fresh, unreachable
cursor can emit an event for a different rank and invalidate SoundLaunch.groups
without changing any protocol action or environmental obligation. Thus the
four protocol results need launch soundness as an input to establish Safe. -/
theorem realizes_without_sound (env : Launch (Option (List Instr))) (body : Agent → Option (List Instr))
    (s : DistState) : ∃ l : Launch (Option (List Instr)), Realizes l body ∧ ¬ SoundLaunch l := by
  let foreign : Emission := ⟨.rank 1, .fence .plain, .noValue⟩
  let l : Launch (Option (List Instr)) := { env with
    start := fun a => (body a).map some
    program := fun a => ⟨fun _ => idleSegment a, fun pc _ => match pc with
      | some code => nextAction a some code
      | none => .emitGroup foreign [] (fun _ => none)⟩ }
  refine ⟨l, ⟨fun _ => some, fun _ => rfl, fun _ _ _ _ _ => ⟨rfl, fun _ => rfl⟩⟩, ?_⟩
  intro sound
  have owner := (sound.groups (.rank 0) none s foreign [] (fun _ => none) rfl).2 foreign (by simp)
  exact (by decide : ¬ (Agent.rank 1).within (.rank 0)) owner

private theorem withinSelf (a : Agent) : a.within a := by
  cases a <;> simp [Agent.within, Agent.cta?, Agent.rankOf]

private theorem idle_sound (a : Agent) : (idleSegment a).FootprintSound := by
  constructor
  · intro s s' h p _
    cases h
    rfl
  · intro s s' h
    cases h
    exact ⟨⟨s.view a, (s.setView_view a).symm⟩, fun _ _ _ => rfl⟩
  · intro s t _ localEq
    refine ⟨rfl, rfl, ?_⟩
    intro u h
    cases h
    exact ⟨t, rfl, fun _ hp => False.elim hp, localEq⟩

private def LocalCursors (s : Config (List Instr)) : Prop :=
  ∀ a h t k, s.pc a = some (.waiting h t k) → h.actor = a ∧ t = []

private def LocalHistory (s : Machine) : Prop :=
  ∀ x ∈ s.history, ∀ a, x.program? = some a → x.owner = a

private theorem next_singleton (a : Agent) (pc : List Instr) (h : Emission) (t : List Emission)
    (k : List (Option MemCell) → List Instr)
    (eq : nextAction a id pc = .emitGroup h t k) : h.actor = a ∧ t = [] := by
  cases pc with
  | nil => cases eq
  | cons i rest => cases i <;> cases eq <;> exact ⟨rfl, rfl⟩

private theorem step_local {env : Launch P} {body} {s t : Config (List Instr)}
    (progress : step (launch env body) s choice t)
    (pcs : LocalCursors s) (hist : LocalHistory s.toMachine) :
    LocalCursors t ∧ LocalHistory t.toMachine := by
  cases progress with
  | @segment a pc seg mem atPC code owner access success =>
    constructor
    · intro b h es k cursor
      by_cases eq : b = a
      · subst b
        simp only [Function.update_self] at cursor
        change (nextAction a id pc).cursor = some (.waiting h es k) at cursor
        cases hn : nextAction a id pc with
        | finish => simp [hn, Next.cursor] at cursor
        | emitGroup head tail cont =>
          simp [hn, Next.cursor] at cursor
          obtain ⟨rfl, rfl, rfl⟩ := cursor
          exact next_singleton _ _ _ _ _ hn
      · exact pcs b h es k (by simpa [Function.update, eq] using cursor)
    · intro x hx b hb
      simp only [List.mem_append, List.mem_singleton] at hx
      rcases hx with hx | rfl
      · exact hist x hx b hb
      · exact Option.some.inj hb
  | @fire a h es k final vs atPC owned events =>
    obtain ⟨actor, rfl⟩ := pcs _ _ _ _ atPC
    cases events with
    | cons access free ordered fire rest =>
      cases rest
      constructor
      · intro b head tail cont cursor
        by_cases eq : b = a
        · subst b
          simp [Function.update] at cursor
        · exact pcs b head tail cont (by simpa [Function.update, eq] using cursor)
      · intro x hx b hb
        simp only [List.mem_append, List.mem_singleton] at hx
        rcases hx with hx | rfl
        · exact hist x hx b hb
        · exact actor.trans (Option.some.inj hb)
  | deliver =>
    refine ⟨pcs, ?_⟩
    intro x hx b hb
    simp only [List.mem_append, List.mem_singleton] at hx
    rcases hx with hx | rfl
    · exact hist x hx b hb
    · cases hb

/-- #818 B. A phase or rendezvous counter. -/
def barrierCounter : Counter → Bool
  | .phase .. | .rendezvous .. => true
  | _ => false

/-- #818 B. Whether an event writes, waits on, or completes onto a phase or
rendezvous counter. -/
def touchesBarrier : Event → Bool
  | .bump b => barrierCounter b.counter
  | .wait c .. => barrierCounter c
  | .initiate t | .complete t => t.completion.any fun b => barrierCounter b.counter
  | _ => false

/-- #818 B. No instruction of the code touches a phase or rendezvous counter. -/
def BarrierFreeCode (code : List Instr) : Prop :=
  code.all (fun | .emit e _ => !touchesBarrier e | .copy .. => true) = true

private theorem quiet_free {e : Event} (q : touchesBarrier e = false) :
    (∀ b, e.bump? = some b → ¬ b.counter.IsBarrier) ∧
    (∀ c cmp n m, e = .wait c cmp n m → ¬ c.IsBarrier) ∧
    (∀ t b, e = .initiate t → t.completion = some b → ¬ b.counter.IsBarrier) := by
  have nb : ∀ c, barrierCounter c = false → ¬ c.IsBarrier := by
    intro c; cases c <;> simp [barrierCounter, Counter.IsBarrier]
  refine ⟨fun b hb => ?_, fun c cmp n m hw => ?_, fun t b ht hb => ?_⟩
  · cases e <;> simp only [Event.bump?, reduceCtorEq, Option.some.injEq] at hb
    · subst hb; exact nb _ q
    · exact nb _ (by simpa [touchesBarrier, hb] using q)
  · subst hw; exact nb _ q
  · subst ht; exact nb _ (by simpa [touchesBarrier, hb] using q)

/-- #818 B. Bodies whose instructions never touch a phase or rendezvous counter
satisfy the `rosters` field of `SoundLaunch`. -/
theorem launch_rosters (env : Launch P) (body : Agent → Option (List Instr))
    (free : ∀ a entry, body a = some entry → BarrierFreeCode entry) :
    ∀ s sched f, Run (launch env body) ((launch env body).initial s) sched f →
      RosterDiscipline (launch env body) f.trace := by
  refine Launch.BarrierFreeWithin.rosters (R := fun _ code => BarrierFreeCode code) ⟨?_, ?_⟩ ?_
  · intro a pc start
    exact free a pc start
  · intro a code σ h t k good next vs
    cases code with
    | nil => cases next
    | cons i rest =>
      simp only [BarrierFreeCode, List.all_cons, Bool.and_eq_true] at good
      cases i with
      | emit e v => cases next; exact good.2
      | copy src dst =>
        cases next
        show BarrierFreeCode (match vs with | [some v] => store dst v :: rest | _ => [])
        split
        · rw [BarrierFreeCode, List.all_cons, Bool.and_eq_true]; exact ⟨rfl, good.2⟩
        · rfl
  · intro x ⟨a, code, σ, h, t, k, good, next, hx⟩
    cases code with
    | nil => cases next
    | cons i rest =>
      simp only [BarrierFreeCode, List.all_cons, Bool.and_eq_true] at good
      have quiet : touchesBarrier x.event = false := by
        cases i with
        | emit e v =>
          cases next; simp only [List.mem_singleton] at hx; subst hx
          simpa using good.1
        | copy src dst =>
          cases next; simp only [List.mem_singleton] at hx; subst hx; rfl
      obtain ⟨nb, nw, ni⟩ := quiet_free quiet
      exact ⟨nb, fun c cmp n m hw barrier => absurd barrier (nw c cmp n m hw), ni⟩

/-- Source event sequence of a finite protocol, counting both the load and
store of a copy. Its data operand is not part of the trace. -/
private def scriptTrace (a : Agent) : List Instr → Trace
  | [] => []
  | .emit e _ :: rest => (a, e) :: scriptTrace a rest
  | .copy src dst :: rest =>
    (a, .access .load src .plain) :: (a, .access .store dst .plain) :: scriptTrace a rest

/-- Remaining source code represented by a ready or waiting cursor. In a
waiting cursor, the emitted action has not fired yet. -/
private def ScriptAt (a : Agent) (code : List Instr) : Option (Cursor (List Instr)) → Prop
  | none => code = []
  | some (.ready pc) => code = pc
  | some (.waiting h t k) => nextAction a id code = .emitGroup h t k

/-- A straight-line launch without transfer initiation preserves the pending
queue, and one fire consumes exactly the next source event. In the copy case,
the actual Fire.load result determines the value of the residual store. -/
private theorem script_fire {env : Launch P} {body} {a : Agent} {s f : Machine}
    {code : List Instr} {h t k vs}
    (next : nextAction a id code = .emitGroup h t k)
    (events : FireGroup (launch env body) a s (h :: t) f vs)
    (noInit : ∀ transfer, (a, .initiate transfer) ∉ scriptTrace a code) :
    f.pending = s.pending ∧ f.trace = s.trace ++ [(a, h.event)] ∧
      scriptTrace a code = (a, h.event) :: scriptTrace a (k vs) := by
  cases code with
  | nil => cases next
  | cons i rest =>
    cases i with
    | emit e v =>
      cases next
      cases events with
      | cons _ _ _ fire tail =>
        cases tail
        refine ⟨?_, by simp [Machine.trace, Occurrence.event?], rfl⟩
        cases fire <;> try rfl
        exact False.elim (noInit _ (.head _))
    | copy src dst =>
      cases next
      cases events with
      | cons _ _ _ fire tail =>
        cases tail
        cases fire
        exact ⟨rfl, by simp [Machine.trace, Occurrence.event?], rfl⟩

private def ScriptInvariant (body : Agent → Option (List Instr))
    (c : Config (List Instr)) : Prop :=
  c.pending = [] ∧ ∀ a, ∃ code,
    ScriptAt a code (c.pc a) ∧
    c.trace.filter (fun y => decide (y.1 = a)) ++ scriptTrace a code =
      scriptTrace a ((body a).getD [])

private theorem script_initial (env : Launch P) (body : Agent → Option (List Instr))
    (s : DistState) : ScriptInvariant body ((launch env body).initial s) := by
  refine ⟨rfl, fun a => ⟨(body a).getD [], ?_, ?_⟩⟩
  · cases h : body a <;> simp [Launch.initial, launch, h, ScriptAt]
  · simp [Launch.initial, Machine.trace]

private theorem script_step {env : Launch P} {body : Agent → Option (List Instr)}
    {s f : Config (List Instr)} {choice : Choice}
    (noInit : ∀ a transfer, (a, .initiate transfer) ∉ scriptTrace a ((body a).getD []))
    (inv : ScriptInvariant body s) (move : step (launch env body) s choice f) :
    ScriptInvariant body f := by
  obtain ⟨pending, actors⟩ := inv
  cases move with
  | @segment a pc seg mem atPC _ _ _ _ =>
    refine ⟨pending, fun b => ?_⟩
    obtain ⟨remaining, hpc, htr⟩ := actors b
    refine ⟨remaining, ?_, ?_⟩
    · by_cases same : b = a
      · subst b
        rw [atPC] at hpc
        change remaining = pc at hpc
        subst remaining
        simp only [Function.update_self]
        change ScriptAt a pc (nextAction a id pc).cursor
        cases hn : nextAction a id pc with
        | finish =>
          cases pc with
          | nil => rfl
          | cons i rest => cases i <;> cases hn
        | emitGroup h t k =>
          exact hn
      · simpa [Function.update_of_ne same] using hpc
    · simpa [Machine.trace, Occurrence.event?] using htr
  | @fire a h t k final values atPC _ events =>
    obtain ⟨remaining, hpc, htr⟩ := actors a
    rw [atPC] at hpc
    have notInit : ∀ transfer, (a, .initiate transfer) ∉ scriptTrace a remaining := by
      intro transfer bad
      apply noInit a transfer
      rw [← htr]
      exact List.mem_append_right _ bad
    obtain ⟨pend, trace, consume⟩ := script_fire hpc events notInit
    refine ⟨pend.trans pending, fun b => ?_⟩
    by_cases same : b = a
    · subst b
      refine ⟨k values, by simp [Function.update_self, ScriptAt], ?_⟩
      change final.trace.filter _ ++ scriptTrace a (k values) = _
      rw [trace, List.filter_append]
      simpa [List.append_assoc] using (show
        s.trace.filter (fun y => decide (y.1 = a)) ++
          ((a, h.event) :: scriptTrace a (k values)) = _ by rw [← consume, htr])
    · obtain ⟨code', hc, ht⟩ := actors b
      refine ⟨code', by simpa [Function.update_of_ne same] using hc, ?_⟩
      change final.trace.filter _ ++ scriptTrace b code' = _
      rw [trace, List.filter_append]
      simpa [Ne.symm same] using ht
  | deliver outstanding => rw [pending] at outstanding; simp at outstanding

private theorem script_invariant_run {env : Launch P} {body : Agent → Option (List Instr)}
    (noInit : ∀ a transfer, (a, .initiate transfer) ∉ scriptTrace a ((body a).getD []))
    {s : DistState} {sched : Schedule} {f : Config (List Instr)}
    (run : Run (launch env body) ((launch env body).initial s) sched f) : ScriptInvariant body f := by
  have go : ∀ {u v : Config (List Instr)} {cs}, Run (launch env body) u cs v →
      ScriptInvariant body u → ScriptInvariant body v := by
    intro u v cs r
    induction r with
    | nil => exact id
    | cons first _ ih => exact fun inv => ih (script_step noInit inv first)
  exact go run (script_initial env body s)

/-- Every actor's reachable trace is a prefix of the actual finite source
script when none of its programs initiates an asynchronous transfer. This
uses all finite runs, not a selected schedule or completion assumption. -/
private theorem script_prefix {env : Launch P} {body : Agent → Option (List Instr)}
    (noInit : ∀ a transfer, (a, .initiate transfer) ∉ scriptTrace a ((body a).getD []))
    {s : DistState} {sched : Schedule} {f : Config (List Instr)}
    (run : Run (launch env body) ((launch env body).initial s) sched f) (a : Agent) :
    f.trace.filter (fun y => decide (y.1 = a)) <+: scriptTrace a ((body a).getD []) := by
  obtain ⟨_, actors⟩ := script_invariant_run noInit run
  obtain ⟨code, _, h⟩ := actors a
  exact ⟨scriptTrace a code, h⟩

/-- At completion there is no residual source code for any actor: the
prefix invariant specializes to equality with the whole local script. -/
private theorem script_complete {env : Launch P} {body : Agent → Option (List Instr)}
    (noInit : ∀ a transfer, (a, .initiate transfer) ∉ scriptTrace a ((body a).getD []))
    {s : DistState} {sched : Schedule} {f : Config (List Instr)}
    (run : Run (launch env body) ((launch env body).initial s) sched f)
    (complete : Complete f) (a : Agent) :
    f.trace.filter (fun y => decide (y.1 = a)) = scriptTrace a ((body a).getD []) := by
  obtain ⟨_, actors⟩ := script_invariant_run noInit run
  obtain ⟨code, pc, h⟩ := actors a
  rw [complete.1 a] at pc
  change code = [] at pc
  subst code
  simpa [scriptTrace] using h

/-- The compiler emits singleton groups owned by their program. Its only
environmental geometry requirement is the dimension of an active CTA's pid.
#818 B: the roster and phase discipline of the client is an input. -/
theorem launch_sound (env : Launch P) (body : Agent → Option (List Instr))
    (dims : ∀ a c, (body a).isSome → a.cta? = some c → c.pid.length = env.gridRank c.rank)
    (rosters : ∀ s sched f, Run (launch env body) ((launch env body).initial s) sched f →
      RosterDiscipline (launch env body) f.trace) :
    SoundLaunch (launch env body) := by
  have owns : ∀ {s cs f}, Run (launch env body) ((launch env body).initial s) cs f →
      LocalHistory f.toMachine := by
    intro s cs f run
    have preserve : ∀ {x cs z}, Run (launch env body) x cs z →
        LocalCursors x → LocalHistory x.toMachine → LocalHistory z.toMachine := by
      intro x cs z h
      induction h with
      | nil => exact fun _ h => h
      | cons step _ ih =>
        intro pcs hist
        obtain ⟨pcs', hist'⟩ := step_local step pcs hist
        exact ih pcs' hist'
    apply preserve run
    · intro a h t k eq
      change (body a).map Cursor.ready = some (.waiting h t k) at eq
      cases hbody : body a <;> simp [hbody] at eq
    · intro _ hx
      cases hx
  constructor
  · exact fun _ _ _ _ _ _ => rfl
  · exact fun a _ => idle_sound a
  · exact dims
  · intro a pc _ h es k hn
    obtain ⟨actor, rfl⟩ := next_singleton _ _ _ _ _ hn
    exact ⟨Or.inl rfl, by simpa [actor] using withinSelf a⟩
  · intro _ _ _ run x hx y hy a h₁ h₂
    rw [owns run x hx a h₁, owns run y hy a h₂]
    exact Or.inl (withinSelf a)
  · intro _ _ _ run x hx y hy c g t tx ty a b px py
    exact (owns run x hx a px).symm.trans (tx.trans (ty.symm.trans (owns run y hy b py)))
  · exact rosters

/-- A source step may be silent or expand to several protocol steps. The
relation and completed memory are the only observations required here.
This statement does not require preservation of individual events, physical
word addresses, enabled steps or faults. -/
structure Projection (source : Launch P) (target : Launch Q) where
  related : Config P → Config Q → Prop
  entry : ∀ s, related (source.initial s) (target.initial s)
  simulate : ∀ {s t u choice}, related s t → step source s choice u →
    ∃ choices v, Run target t choices v ∧ related u v
  observe : ∀ {s t}, related s t → Complete s → Complete t ∧ s.mem = t.mem

private theorem appendRun {l : Launch P} (h : Run l s xs t) (k : Run l t ys u) :
    Run l s (xs ++ ys) u := by
  induction h with
  | nil => exact k
  | cons first _ ih => exact .cons first (ih k)

/-- Transport a completed execution's memory observation across a projection.
Progress and fault freedom require separate reflection obligations. -/
theorem Projection.completed {source : Launch P} {target : Launch Q}
    (p : Projection source target) (run : Run source (source.initial s) choices f)
    (done : Complete f) :
    ∃ schedule g, Run target (target.initial s) schedule g ∧ Complete g ∧ f.mem = g.mem := by
  suffices lift : ∀ {x y cs z}, Run source x cs z → p.related x y →
      ∃ ds w, Run target y ds w ∧ p.related z w by
    obtain ⟨ds, w, hw, rel⟩ := lift run (p.entry s)
    exact ⟨ds, w, hw, p.observe rel done⟩
  intro x y cs z h
  induction h generalizing y with
  | nil => exact fun rel => ⟨[], y, .nil _, rel⟩
  | cons first _ ih =>
    intro rel
    obtain ⟨as, mid, ha, hm⟩ := p.simulate rel first
    obtain ⟨bs, dest, hb, hd⟩ := ih hm
    exact ⟨as ++ bs, dest, appendRun ha hb, hd⟩

/-- A sound launch, race and fault freedom on all prefixes, existence of a
completing schedule, and the specified memory observation on every completion. -/
def Outcome (l : Launch P) (s : DistState) (post : DistState → Prop) : Prop :=
  ImplementsAll l s (fun final => post final.mem) ∧ Completes l s

/-- The three safety obligations established by every protocol outcome. -/
theorem Outcome.safety (h : Outcome l s post) :
    SoundLaunch l ∧ DRF l s ∧ ∀ sched final, Run l (l.initial s) sched final → ¬ Fault l final :=
  h.1.1

namespace Examples

/-- The concrete S1.5 cell store used by the small clients below. -/
def writes : CellWrites where
  put := DistState.putCell
  read_same := DistState.cell_putCell
  read_other := fun s p q v h => s.cell_putCell_ne h v
  local_frame := by intro s p v a; cases a <;> rfl
  commute := fun s p q u v h => s.putCell_commute h u v

def exampleState : DistState where
  numRanks := 2
  cell _ := .of .nat 0
  context _ := ⟨fun _ _ _ => none, fun _ _ => 0, fun _ => 1⟩

def exampleEnv (w : CellWrites) : Launch Unit where
  program a := ⟨fun _ => idleSegment a, fun _ _ => .finish⟩
  start _ := none
  symm _ := true
  reach := .global
  gridRank _ := 1
  abstractInitial _ := 0
  roster _ := none
  cells := w

end Examples
open Examples

/- A finite source replay carries a real Run certificate. The generic
checker below handles only singleton operations used by the concrete
word-ring and rendezvous examples; unexpected events or disabled waits
return none. Every returned transition carries a real step certificate. -/
namespace SourceReplay

private structure Prefix where
  cfg : Config (List Instr)
  pending : cfg.pending = []
  clean : ∀ x ∈ cfg.trace, ∀ t, x.2 ≠ .initiate t

private theorem Prefix.free (s : Prefix) (p : Addr) : ¬ InFlight s.cfg.trace p := by
  rintro ⟨t, pos, _⟩
  have hz : s.cfg.trace.countP (fun x => decide (x.2 = .initiate t)) = 0 := by
    apply List.countP_eq_zero.mpr
    intro x hx
    simp [s.clean x hx t]
  simp [Transfer.pending, hz] at pos

private def start (env : Launch P) (body : Agent → Option (List Instr)) (s : DistState) : Prefix :=
  ⟨(launch env body).initial s, rfl, by simp [Machine.trace, Launch.initial]⟩

private abbrev advance (env : Launch P) (body : Agent → Option (List Instr)) (s : Prefix) (a : Agent) :=
  Σ' t : Prefix, step (launch env body) s.cfg (.agent a) t.cfg

private def enter (env : Launch P) (body : Agent → Option (List Instr)) (s : Prefix) (a : Agent) (pc : List Instr)
    (h : s.cfg.pc a = some (.ready pc)) : advance env body s a := by
  let t : Config (List Instr) := { s.cfg with
    history := s.cfg.history ++ [.segment a ∅ ∅]
    pc := Function.update s.cfg.pc a ((nextAction a id pc).cursor) }
  refine ⟨⟨t, s.pending, ?_⟩, ?_⟩
  · simpa [t, Machine.trace, Occurrence.event?, List.filterMap_append] using s.clean
  · exact step.segment (seg := idleSegment a) h rfl rfl (by simp [idleSegment]) rfl

private def issue (env : Launch P) (body : Agent → Option (List Instr)) (s : Prefix) (a : Agent) (e : Event) (d : AccessValue)
    (k : List (Option MemCell) → List Instr) (mem : DistState) (v : Option MemCell)
    (cursor : s.cfg.pc a = some (.waiting ⟨a,e,d⟩ [] k))
    (owned : a.within a) (accessible : e.AccessibleBy (launch env body).symm a)
    (plain : ∀ t, e ≠ .initiate t) (fire : Fire (launch env body) s.cfg.toMachine ⟨a,e,d⟩ mem s.cfg.pending v) :
    advance env body s a := by
  let m : Machine := ⟨mem, s.cfg.history ++ [.issued a ⟨a,e,d⟩], s.cfg.pending⟩
  let t : Config (List Instr) := { m with pc := Function.update s.cfg.pc a (some (.ready (k [v]))) }
  refine ⟨⟨t, s.pending, ?_⟩, ?_⟩
  · intro x hx
    simp [t, m, Machine.trace, List.filterMap_append, Occurrence.event?] at hx
    rcases hx with prev | rfl
    · exact s.clean x (List.mem_filterMap.mpr prev)
    · exact plain
  · apply step.fire (final := m) (values := [v]) cursor
    · simpa using owned
    · refine .cons accessible (fun _ p _ _ => s.free p) ?_ fire (.nil _)
      rintro (⟨prior, member, _⟩ | ⟨_, prior, member, _⟩) <;> simp [s.pending] at member

/-- Consume the actual program cursor, including the real load continuation.
A bad guard, an inaccessible address, or an unexpected event rejects the replay. -/
private def tick (env : Launch P) (body : Agent → Option (List Instr)) (s : Prefix) (a : Agent) : Option (advance env body s a) := do
  match h : s.cfg.pc a with
  | some (.ready pc) => return enter env body s a pc h
  | some (.waiting ⟨actor,e,d⟩ [] k) =>
    if ha : actor = a then
      if ho : a.within a then
        if accessible : e.accesses.all (fun (_,p,_) => decide (AccessibleAt (launch env body).symm a p)) then
          have access : e.AccessibleBy (launch env body).symm a := fun k p m member =>
            of_decide_eq_true (List.all_eq_true.mp accessible (k,p,m) member)
          match e, d, h, access with
          | .access .store p .plain, .store v, h, acc =>
            return issue env body s a _ _ k _ _ (ha ▸ h) ho acc
              (by intro t bad; cases bad) (.store a p _ v)
          | .access .load p .plain, .noValue, h, acc =>
            return issue env body s a _ _ k _ _ (ha ▸ h) ho acc
              (by intro t bad; cases bad) (.load a p _)
          | .bump ⟨.word p,.set,n,m⟩, .noValue, h, acc =>
            return issue env body s a _ _ k _ _ (ha ▸ h) ho acc
              (by intro t bad; cases bad) (.bump a _ 0 (by intro bad; cases bad))
          | .wait (.word p) .eq n m, .noValue, h, acc =>
            if hn : (s.cfg.mem.cell p).readAs .nat = some n then
              return issue env body s a _ _ k _ _ (ha ▸ h) ho acc
                (by intro t bad; cases bad) (.wait a (.word p) .eq n m n hn rfl)
            else none
          | .bump ⟨.rendezvous i, .add, n, m⟩, .noValue, h, acc =>
            let old := Counter.value (launch env body).initialCount s.cfg.trace (.rendezvous i)
            return issue env body s a _ _ k _ _ (ha ▸ h) ho acc
              (by intro t bad; cases bad) (.bump a _ old (fun _ => rfl))
          | .wait (.rendezvous i) .ge n m, .noValue, h, acc =>
            let old := Counter.value (launch env body).initialCount s.cfg.trace (.rendezvous i)
            if enabled : n ≤ old then
              return issue env body s a _ _ k _ _ (ha ▸ h) ho acc
                (by intro t bad; cases bad) (.wait a (.rendezvous i) .ge n m old rfl enabled)
            else none
          | _, _, _, _ => none
        else none
      else none
    else none
  | _ => none

private def replay (env : Launch P) (body : Agent → Option (List Instr)) (s : Prefix) : (agents : List Agent) →
    Option (Σ' t : Prefix, Run (launch env body) s.cfg (agents.map Choice.agent) t.cfg)
  | [] => some ⟨s, .nil _⟩
  | a :: as => do
    let ⟨next, h⟩ ← tick env body s a
    let ⟨final, rest⟩ ← replay env body next as
    return ⟨final, .cons h rest⟩

end SourceReplay

/-- S6.2/#61 covers rings with two physical memory words per slot. TileLang
mbarrier / T.ws rings have a separate proof obligation. The head/tail index
queues K25, K26 and K28 belong to the DeepEP route (#179).
Slots, synchronization words and permanent outputs are separately allocated. -/
inductive RingCell (stages items width : Nat) where
  | slot (j : Fin stages) (cell : Fin width)
  | full (j : Fin stages)
  | empty (j : Fin stages)
  | output (i : Fin items) (cell : Fin width)
  deriving DecidableEq

/-- An item occupies slot `i % stages` during epoch `i / stages`. The two
candidate guards are operands of the generated code, so an incorrect source
lowering can be submitted to the same obligations. -/
structure RingQueue where
  stages : Nat
  stages_pos : 0 < stages
  items : Nat
  width : Nat
  producer : Agent
  consumer : Agent
  different : producer ≠ consumer
  scope : Scope
  covers : scope.covers producer consumer
  address : RingCell stages items width → Addr
  disjoint : Function.Injective address
  value : Fin items → Fin width → MemCell
  phase : Nat → Nat
  waitEmpty : Fin items → Bool

namespace RingQueue

def slot (q : RingQueue) (i : Fin q.items) : Fin q.stages :=
  ⟨i.val % q.stages, Nat.mod_lt _ q.stages_pos⟩

def epoch (q : RingQueue) (i : Fin q.items) : Nat := i.val / q.stages

/-- Each reused slot waits for the previous consumer. A first-use wait is
permitted: an empty word initially carries the opposite of the first full bit. -/
def WaitsOnReuse (q : RingQueue) : Prop :=
  ∀ i : Fin q.items, q.stages ≤ i.val → q.waitEmpty i = true

def UsesEpochBit (q : RingQueue) : Prop :=
  ∀ i : Fin q.items, q.phase (q.epoch i) = q.epoch i % 2

def produce (q : RingQueue) (i : Fin q.items) : List Instr :=
  let j := q.slot i
  let bit := q.phase (q.epoch i)
  (if q.waitEmpty i then
    [wait (.word (q.address (.empty j))) .eq ((bit + 1) % 2) (.atomic q.scope .acquire)]
   else []) ++
    (List.finRange q.width).map (fun k => store (q.address (.slot j k)) (q.value i k)) ++
    [signal (.word (q.address (.full j))) .set bit (.atomic q.scope .release)]

def consume (q : RingQueue) (i : Fin q.items) : List Instr :=
  let j := q.slot i
  let bit := q.phase (q.epoch i)
  [wait (.word (q.address (.full j))) .eq bit (.atomic q.scope .acquire)] ++
    (List.finRange q.width).map (fun k => .copy (q.address (.slot j k)) (q.address (.output i k))) ++
    [signal (.word (q.address (.empty j))) .set bit (.atomic q.scope .release)]

/-- Synchronization addresses visible to a direct projection. Payload reads
and writes may be hidden without changing the aliasing of the signal words. -/
def wordAddress : Instr → Option Addr
  | .emit (.wait (.word p) ..) _ | .emit (.bump ⟨.word p, _, _, _⟩) _ => some p
  | _ => none

/-- Consumer at T01:124–146 of the pinned 01-distributed-notify-wait.py.
The wait and notify name the same local signal pointer plus queue_offset.
This records the synchronization slice; the payload copy and fence are silent
for this observation. The wait may use gpu or sys; the intra-node SET is a
system-scope release under the registered A2 reading of `dl.notify`
(PrimitiveSources.md §7). Only addresses are used in the negative theorem. -/
def tutorialConsumerWords (word : Addr) (generation : Nat) (scope : Scope) : List Instr :=
  [wait (.word word) .eq (2 * generation + 1) (.atomic scope .acquire),
   signal (.word word) .set (2 * generation + 2) (.atomic .sys .release)]

theorem consumer_word_addresses (q : RingQueue) (i : Fin q.items) :
    (q.consume i).filterMap wordAddress =
      [q.address (.full (q.slot i)), q.address (.empty (q.slot i))] := by
  simp [consume, wait, signal, wordAddress, List.filterMap_map]

/-- No single-valued renaming of tutorial 01's physical word can match the
two-word consumer, even if all non-word operations and both numeric payloads
are erased. This also applies to the sys-scope variant. The theorem
concerns only direct renaming; it makes no claim about other simulations. -/
theorem tutorial01_no_direct_word_projection (q : RingQueue) (i : Fin q.items)
    (word : Addr) (generation : Nat) (scope : Scope) (rename : Addr → Addr) :
    ((tutorialConsumerWords word generation scope).filterMap wordAddress).map rename ≠
      (q.consume i).filterMap wordAddress := by
  rw [consumer_word_addresses]
  intro h
  change [rename word, rename word] = [_, _] at h
  obtain ⟨h₁, h₂⟩ := List.cons.inj h
  have eq := h₁.symm.trans (List.cons.inj h₂).1
  cases q.disjoint eq

def body (q : RingQueue) (a : Agent) : Option (List Instr) :=
  if a = q.producer then some ((List.finRange q.items).flatMap q.produce)
  else if a = q.consumer then some ((List.finRange q.items).flatMap q.consume)
  else none

/-- Each item is fully produced then copied out and retired. The reference
uses the mathematical epoch bit and the input value independently of either
program, its candidate guards, or any interleaving. All flag writes are visible. -/
def sequential (q : RingQueue) (w : CellWrites) (s : DistState) : DistState :=
  (List.finRange q.items).foldl (fun mem i =>
    let j := q.slot i
    let cells := List.finRange q.width
    let bit := MemCell.of .nat (q.epoch i % 2)
    let m₁ := cells.foldl (fun m k => w.put m (q.address (.slot j k)) (q.value i k)) mem
    let m₂ := w.put m₁ (q.address (.full j)) bit
    let m₃ := cells.foldl (fun m k => w.put m (q.address (.output i k)) (q.value i k)) m₂
    w.put m₃ (q.address (.empty j)) bit) s

/-- Both parties can access the slot and both words. Only the consumer
touches an output, which may be private to it. -/
def AccessibleIn (q : RingQueue) (symm : VeriTile.Triton.RegionName → Bool) : Prop :=
  ∀ c, AccessibleAt symm q.consumer (q.address c) ∧
    match c with
    | .output _ _ => True
    | _ => AccessibleAt symm q.producer (q.address c)

/-- Before epoch zero the full bit is unready and the empty bit is ready. -/
def Initialized (q : RingQueue) (s : DistState) : Prop :=
  ∀ j, s.cell (q.address (.full j)) = .of .nat 1 ∧
    s.cell (q.address (.empty j)) = .of .nat 1

/-- UNSIGNED. S6.2/#61. The producer releases full after writing the slot;
the consumer releases empty after copying it. The second handshake orders the
previous read before the next overwrite, including across a parity wrap. -/
theorem ringQueue_correct (q : RingQueue) (l : Launch P) (s : DistState) (sound : SoundLaunch l)
    (code : Realizes l q.body) (accessible : q.AccessibleIn l.symm)
    (init : q.Initialized s) (reuse : q.WaitsOnReuse) (bits : q.UsesEpochBit) :
    Outcome l s (fun final => final = q.sequential l.cells s) := by
  sorry

/-- Three slots and ten items reach the fourth use of slot zero.
Physical regions differ by role and each offset identifies its index. -/
def tiledThreeStage (width : Nat) : RingQueue where
  stages := 3
  stages_pos := by decide
  items := 10
  width := width
  producer := .thread ⟨0, [0]⟩ 0 0
  consumer := .thread ⟨0, [0]⟩ 0 1
  different := by decide
  scope := .cta
  covers := by decide
  address
    | .slot j k => ⟨.shared ⟨0, [0]⟩, ⟨"slot"⟩, k.val * 3 + j.val⟩
    | .full j => ⟨.shared ⟨0, [0]⟩, ⟨"full"⟩, j.val⟩
    | .empty j => ⟨.shared ⟨0, [0]⟩, ⟨"empty"⟩, j.val⟩
    | .output i k => ⟨.global 0, ⟨"out"⟩, k.val * 10 + i.val⟩
  disjoint := by
    intro x y h
    cases x <;> cases y <;> simp_all [Fin.ext_iff] <;> omega
  value i k := .of .nat (i.val + 10 + 100*k.val)
  phase e := e % 2
  waitEmpty i := decide (3 ≤ i.val)

abbrev threeStage := tiledThreeStage 1

example :
    let q := tiledThreeStage 2
    let final := q.sequential writes exampleState
    (final.cell (q.address (.output ⟨9, by decide⟩ ⟨0, by decide⟩))).readAs .nat = some 19 ∧
    (final.cell (q.address (.output ⟨9, by decide⟩ ⟨1, by decide⟩))).readAs .nat = some 119 ∧
    (q.produce ⟨3, by decide⟩).length = 4 ∧ (q.consume ⟨3, by decide⟩).length = 4 := ⟨rfl, rfl, rfl, rfl⟩

theorem threeStage_reuse : threeStage.WaitsOnReuse := by
  intro i hi
  simpa [threeStage, tiledThreeStage] using hi

theorem threeStage_bits : threeStage.UsesEpochBit := fun _ => rfl

theorem threeStage_accessible (symm : VeriTile.Triton.RegionName → Bool) :
    threeStage.AccessibleIn symm := by
  intro c
  cases c <;> simp [threeStage, tiledThreeStage, AccessibleAt, Accessible, Agent.within, Agent.cta?, Agent.rankOf]

/-- Initialize only the two flag regions to one. Payload and output cells
start at zero. The client exercises three reuses of slot zero. -/
def threeStageInitial : DistState :=
  { exampleState with cell := fun p =>
      if p.region = ⟨"full"⟩ ∨ p.region = ⟨"empty"⟩ then .of .nat 1 else .of .nat 0 }

example :
    let l := launch (exampleEnv writes) threeStage.body
    Outcome l threeStageInitial (fun final => final = threeStage.sequential l.cells threeStageInitial) :=
  threeStage.ringQueue_correct _ _ (launch_sound _ _ (by
    intro a c active hc
    simp only [RingQueue.body] at active
    split at active <;> rename_i h
    · subst a; cases hc; rfl
    · split at active
      · rename_i he; subst a; cases hc; rfl
      · cases active) (launch_rosters _ _ (by
    intro a entry active
    simp only [RingQueue.body] at active
    split at active
    · cases active; rfl
    · split at active
      · cases active; rfl
      · cases active))) (launch_realizes _ _) (threeStage_accessible _)
    (fun _ => ⟨rfl, rfl⟩) threeStage_reuse threeStage_bits

example :
    (threeStage.body threeStage.producer).map List.length = some 27 ∧
    (threeStage.body threeStage.consumer).map List.length = some 30 := by decide

example :
    let final := threeStage.sequential writes threeStageInitial
    (final.cell (threeStage.address (.output ⟨0, by decide⟩ ⟨0, by decide⟩))).readAs .nat = some 10 ∧
    (final.cell (threeStage.address (.output ⟨9, by decide⟩ ⟨0, by decide⟩))).readAs .nat = some 19 ∧
    (final.cell (threeStage.address (.slot ⟨0, by decide⟩ ⟨0, by decide⟩))).readAs .nat = some 19 := by
  exact ⟨rfl, rfl, rfl⟩

/-- Change only the producer's wait policy. Item three returns to slot zero,
where the missing acquire permits overwrite before consumption of item zero. -/
def missingEmpty : RingQueue := { threeStage with waitEmpty := fun _ => false }

theorem missingEmpty_rejected : ¬ missingEmpty.WaitsOnReuse := by
  intro h
  exact Bool.noConfusion (h ⟨3, by decide⟩ (by decide))

/-- With three stages the proposed modulus yields 2 at item six, whereas
the binary full/empty words require epoch two to wrap to zero. -/
def stageModulus : RingQueue := { threeStage with phase := fun e => e % threeStage.stages }

theorem stageModulus_rejected : ¬ stageModulus.UsesEpochBit := by
  intro h
  have bad := h (⟨6, by decide⟩ : Fin 10)
  norm_num [stageModulus, threeStage, tiledThreeStage, epoch] at bad

example : (threeStage.produce ⟨3, by decide⟩).length = 3 ∧
    (missingEmpty.produce ⟨3, by decide⟩).length = 2 := by decide

private def observedFullBit : List Instr → Option Nat
  | .emit (.wait (.word _) .eq n (.atomic .cta .acquire)) .noValue :: _ => some n
  | _ => none

example : observedFullBit (threeStage.consume ⟨6, by decide⟩) = some 0 ∧
    observedFullBit (stageModulus.consume ⟨6, by decide⟩) = some 2 := by decide

/- The two actors can be poised at adjacent, unordered accesses. Replay the
concrete prefix with S4.1 steps using the shared finite source replay. -/
namespace ParityRace
open Examples
private abbrev ringLaunch (q : RingQueue) := launch (exampleEnv writes) q.body
private abbrev lch := ringLaunch stageModulus

private abbrev start (q : RingQueue) :=
  SourceReplay.start (exampleEnv writes) q.body threeStageInitial
private abbrev replay (q : RingQueue) :=
  SourceReplay.replay (exampleEnv writes) q.body

private abbrev producer := stageModulus.producer
private abbrev consumer := stageModulus.consumer
private abbrev slot0 := stageModulus.address (.slot ⟨0, by decide⟩ ⟨0, by decide⟩)
private abbrev overwrite : Occurrence :=
  .issued producer ⟨producer, .access .store slot0 .plain, .store (.of .nat 19)⟩
private abbrev readSlot : Occurrence :=
  .issued consumer ⟨consumer, .access .load slot0 .plain, .noValue⟩

/-- Finish items 0–5 in order. Produce 6–8. Before the consumer retires 6,
the bad wait for item 9 already sees the empty bit from item 3. Position both
actors at their memory events, then fire the overwrite and load consecutively.
A singleton emission takes two choices (enter, fire); a copy takes four. -/
private def choices : List Agent :=
  let p := fun n => List.replicate n producer
  let c := fun n => List.replicate n consumer
  (List.replicate 3 (p 4 ++ c 8)).flatten ++
    (List.replicate 3 (p 6 ++ c 8)).flatten ++ p 18 ++ p 2 ++ c 2 ++
    [producer, consumer, producer, consumer]

private theorem directIncreasing {h : History} {i j} (e : DirectHB lch h slot0 i j) : i < j :=
  by
  obtain ⟨_, _, _, _, lt, _⟩ := e
  exact lt

private theorem hbIncreasing {h : History} {i j} (e : HB lch h slot0 i j) : i < j := by
  induction e with
  | single e => exact directIncreasing e
  | tail _ e ih => exact lt_trans ih (directIncreasing e)

private theorem adjacentRace (h : History) (i : Nat)
    (left : h[i]? = some overwrite) (right : h[i+1]? = some readSlot) :
    DataRace lch h := by
  refine ⟨i,i+1,overwrite,readSlot,slot0,.store,.load,.plain,.plain,by omega,
    left,right,by simp [Occurrence.access, Event.accesses],
    by simp [Occurrence.access, Event.accesses],Or.inl rfl,by simp [Mode.AtomicFor],?_⟩
  intro chain
  cases chain with
  | tail earlier last => have := hbIncreasing earlier; have := directIncreasing last; omega
  | single e =>
    obtain ⟨_,_,hx,hy,_,po | barrier | delivery | sync | count | m6 | quiet⟩ := e
    all_goals rw [left] at hx; rw [right] at hy; cases hx; cases hy
    · obtain ⟨a,ha,hb⟩ := po
      simp [Occurrence.program?] at ha hb
      have := ha.trans hb.symm
      contradiction
    · obtain ⟨_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,obs,_⟩ := barrier
      simp [right, Occurrence.event?] at obs
    · obtain ⟨_,_,_,bad⟩ := delivery; cases bad
    · obtain ⟨a,b,_,_,ha,hb,_,_,pair⟩ := sync
      simp [Occurrence.event?] at ha hb
      subst a; subst b
      simp [SyncEdge, Event.releaseOf?, Event.acquireOf?, Mode.Pairs, AccessKind.writes,
        AccessKind.reads] at pair
    · obtain ⟨_,_,_,_,_,_,_,_,_,_,_,_,obs,_⟩ := count
      simp [right, Occurrence.event?] at obs
    · obtain ⟨_, edge⟩ := m6.round
      obtain ⟨_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,dst,_⟩ := edge
      simp [right, Occurrence.event?] at dst
    · obtain ⟨_, _, _, del⟩ := quiet.delivered
      simp [left, overwrite] at del

set_option maxRecDepth 10000 in
set_option maxHeartbeats 4000000 in
/-- A reachable data race in the ten-item program, independent of the
unsigned protocol theorem. Item 9 writes 19 before item 6 can collect 16. -/
theorem stageModulus_races :
    let l := launch (exampleEnv writes) stageModulus.body
    ∃ sched final, Run l (l.initial threeStageInitial) sched final ∧ DataRace l final.history := by
  dsimp only
  let result := replay stageModulus (start stageModulus) choices
  have ok : result.isSome := by decide +revert
  let witness := result.get ok
  refine ⟨_, witness.1.cfg, witness.2, adjacentRace _ 102 ?_ ?_⟩ <;> rfl

/- Advance the consumer through its resulting store. Item 6 actually
receives item 9's payload (19), whereas its sequential value is 16. -/
set_option maxRecDepth 10000 in
set_option maxHeartbeats 4000000 in
example :
    ((replay stageModulus (start stageModulus) (choices ++ [consumer, consumer])).bind fun result =>
      (result.1.cfg.mem.cell (stageModulus.address (.output ⟨6, by decide⟩ ⟨0, by decide⟩))).readAs .nat) =
      some 19 ∧ (stageModulus.value ⟨6, by decide⟩ ⟨0, by decide⟩).readAs .nat = some 16 := ⟨rfl, rfl⟩

private theorem inactivePC {l : Launch P} {s t : Config P} (r : Run l s sched t)
    (a : Agent) (off : s.pc a = none) : t.pc a = none := by
  induction r with
  | nil => exact off
  | cons step _ ih =>
    apply ih
    cases step with
    | @segment b pc seg mem atPC _ _ _ _ =>
      have ne : a ≠ b := by rintro rfl; rw [off] at atPC; contradiction
      simpa [Function.update_of_ne ne] using off
    | @fire b h t k final values atPC _ _ =>
      have ne : a ≠ b := by rintro rfl; rw [off] at atPC; contradiction
      simpa [Function.update_of_ne ne] using off
    | deliver => exact off

private def orderedChoices : List Agent :=
  let p := fun n => List.replicate n threeStage.producer
  let c := fun n => List.replicate n threeStage.consumer
  (List.replicate 3 (p 4 ++ c 8)).flatten ++
    (List.replicate 7 (p 6 ++ c 8)).flatten ++ [threeStage.producer, threeStage.consumer]

set_option maxRecDepth 20000 in
set_option maxHeartbeats 6000000 in
/-- Replay ten items on three slots, spanning four epochs and both
participants' return steps. The entire final memory equals the independent
sequential fold, including every full/empty word and all untouched cells. -/
theorem threeStage_complete_replay :
    let l := launch (exampleEnv writes) threeStage.body
    ∃ sched final, Run l (l.initial threeStageInitial) sched final ∧
      Complete final ∧ final.mem = threeStage.sequential writes threeStageInitial := by
  dsimp only
  let result := replay threeStage (start threeStage) orderedChoices
  have ok : result.isSome := by decide +revert
  let w := result.get ok
  refine ⟨_, w.1.cfg, w.2, ⟨?_, ?_⟩, ?_⟩
  · intro a
    by_cases hp : a = threeStage.producer
    · subst a; rfl
    by_cases hc : a = threeStage.consumer
    · subst a; rfl
    apply inactivePC w.2
    change (threeStage.body a).map Cursor.ready = none
    simp [body, hp, hc]
  · intro o member
    rw [w.1.pending] at member
    cases member
  · -- Check the last reuse of slot zero before comparing the entire memory.
    let empty0 := threeStage.address (.empty ⟨0, by decide⟩)
    guard_expr (decide ((w.1.cfg.mem.cell empty0).readAs .nat =
      ((threeStage.sequential writes threeStageInitial).cell empty0).readAs .nat)) =~ true
    rfl

end ParityRace

end RingQueue

/-- The completion of a blocking or nonblocking put may publish the chunk and
raise its flag in the same delivery occurrence. The writer owns its staging cells. -/
inductive FlagPublication where
  | direct
  | put (source : Addr → Addr) (nbi : Bool)

structure OneShotFlag where
  writer : Agent
  readers : List Agent
  flag : Addr
  chunk : List (Addr × MemCell)
  receipt : Agent → Addr → Addr
  publish : FlagPublication
  release : Mode
  acquire : Mode

namespace OneShotFlag

def staged (f : OneShotFlag) : List (Addr × MemCell) :=
  match f.publish with
  | .direct => []
  | .put source _ => f.chunk.map fun (p,v) => (source p,v)

def receipts (f : OneShotFlag) (a : Agent) : List (Addr × MemCell) :=
  f.chunk.map fun (p,v) => (f.receipt a p,v)

/-- Sequential initialization of source cells (for put), publication of the
chunk and flag, and readback of each observed payload into private result cells. -/
def sequentialWrites (f : OneShotFlag) : List (Addr × MemCell) :=
  f.staged ++ f.chunk ++ [(f.flag, .of .nat 1)] ++ f.readers.flatMap f.receipts

def body (f : OneShotFlag) (a : Agent) : Option (List Instr) :=
  if a = f.writer then some (match f.publish with
    | .direct => f.chunk.map (fun (p,v) => store p v) ++ [signal (.word f.flag) .set 1 f.release]
    | .put _ nbi =>
      let transfer : Transfer := ⟨f.staged.map Prod.fst, f.chunk.map Prod.fst, nbi,
        some ⟨.word f.flag, .set, 1, f.release⟩⟩
      f.staged.map (fun (p,v) => store p v) ++ [.emit (.initiate transfer) .noValue])
  else if a ∈ f.readers then
    some (wait (.word f.flag) .eq 1 f.acquire :: f.chunk.map (fun (p,_) => .copy p (f.receipt a p)))
  else none

structure Valid (f : OneShotFlag) (l : Launch P) (s : DistState) : Prop where
  hasReaders : f.readers ≠ []
  oneRole : f.writer ∉ f.readers
  uniqueReaders : f.readers.Nodup
  hasPayload : f.chunk ≠ []
  separate : (f.sequentialWrites.map Prod.fst).Nodup
  initiallyClear : s.cell f.flag = .of .nat 0
  writerAccess : ∀ p ∈ f.flag :: (f.staged ++ f.chunk).map Prod.fst, AccessibleAt l.symm f.writer p
  readerAccess : ∀ a ∈ f.readers, ∀ p ∈ f.flag :: (f.chunk ++ f.receipts a).map Prod.fst,
    AccessibleAt l.symm a p
  visible : ∀ a ∈ f.readers, ∀ p ∈ f.chunk.map Prod.fst, Mode.Pairs l.reach p f.writer a f.release f.acquire

/-- UNSIGNED. S6.3/#62. Each reader observes the published chunk. The single flag
write or completion separates its producer's stores from the reader's copies. -/
theorem oneShotFlag_correct (f : OneShotFlag) (l : Launch P) (s : DistState) (sound : SoundLaunch l)
    (valid : f.Valid l s) (program : Realizes l f.body) :
    Outcome l s (fun final => final =
      f.sequentialWrites.foldl (fun mem pv => l.cells.put mem pv.1 pv.2) s) := by
  sorry

end OneShotFlag

/-- In each generation, each participant publishes its owned tile, arrives,
waits for all participants, then copies each cell of a peer's tile to an owned result. Each
generation uses separate payload and result cells, so faster participants may
start the next generation before every reader finishes the previous one. -/
structure PhaseBarrier where
  width : Nat
  members : List Agent
  phases : Nat
  counter : Counter
  peer : Agent → Agent
  payload : Nat → Agent → Fin width → Addr
  receipt : Nat → Agent → Fin width → Addr
  value : Nat → Agent → Fin width → MemCell
  release : Mode
  acquire : Mode

namespace PhaseBarrier

def round (b : PhaseBarrier) (n : Nat) (a : Agent) : List Instr :=
  (List.finRange b.width).map (fun k => store (b.payload n a k) (b.value n a k)) ++
    [signal b.counter .add 1 b.release, wait b.counter .ge ((n+1)*b.members.length) b.acquire] ++
    (List.finRange b.width).map (fun k => .copy (b.payload n (b.peer a) k) (b.receipt n a k))

def body (b : PhaseBarrier) (a : Agent) : Option (List Instr) :=
  if a ∈ b.members then some ((List.range b.phases).flatMap (fun n => b.round n a)) else none

/-- Phase-major reference: all publishers write, then all readers copy. The
reference depends only on the inputs and peer map, independent of a schedule. -/
def sequentialWrites (b : PhaseBarrier) : List (Addr × MemCell) :=
  (List.range b.phases).flatMap fun n =>
    b.members.flatMap (fun a => (List.finRange b.width).map fun k => (b.payload n a k, b.value n a k)) ++
    b.members.flatMap (fun a => (List.finRange b.width).map fun k => (b.receipt n a k, b.value n (b.peer a) k))

structure Valid (b : PhaseBarrier) (l : Launch P) : Prop where
  hasMembers : b.members ≠ []
  uniqueMembers : b.members.Nodup
  hasPhases : 0 < b.phases
  barrierObject : match b.counter with
    | .phase c _ => ∀ a ∈ b.members, a.cta? = some c
    | .rendezvous _ => True
    | _ => False
  roster : l.roster b.counter = some b.members
  initiallyZero : l.initialCount b.counter = 0
  participatingPeer : ∀ a ∈ b.members, b.peer a ∈ b.members
  separate : (b.sequentialWrites.map Prod.fst).Nodup
  storage : ∀ n < b.phases, ∀ a ∈ b.members, ∀ k,
    AccessibleAt l.symm a (b.payload n a k) ∧ AccessibleAt l.symm a (b.payload n (b.peer a) k) ∧
      AccessibleAt l.symm a (b.receipt n a k)
  visible : ∀ n < b.phases, ∀ a ∈ b.members, ∀ k,
    Mode.Pairs l.reach (b.payload n (b.peer a) k) (b.peer a) a b.release b.acquire

/-- UNSIGNED. S6.4/#63. With the exact roster, the kth arrival of each member
precedes each kth successful wait. No post-barrier copy reads a future phase. -/
theorem phaseBarrier_correct (b : PhaseBarrier) (l : Launch P) (s : DistState) (sound : SoundLaunch l)
    (valid : b.Valid l) (program : Realizes l b.body) :
    Outcome l s (fun final => final =
      b.sequentialWrites.foldl (fun mem pv => l.cells.put mem pv.1 pv.2) s) := by
  sorry

end PhaseBarrier

namespace Examples

private def syncCell (offset : Nat) : Addr := ⟨.global 1, "protocol", offset⟩

/-- The same two-word publication using direct CUDA stores or the completion
of an NBI NVSHMEM put from separate staging cells. -/
def flagExample (viaPut : Bool) : OneShotFlag where
  writer := .rank 0
  readers := [.rank 1]
  flag := syncCell 0
  chunk := [(syncCell 1, .of .nat 31), (syncCell 2, .of .nat 47)]
  receipt _ p := syncCell (p.offset + 2)
  publish := if viaPut then .put (fun p => ⟨.global 0, "staging", p.offset⟩) true else .direct
  release := if viaPut then .shmem .release else .atomic .sys .release
  acquire := if viaPut then .shmem .acquire else .atomic .sys .acquire

private abbrev flagLaunch (viaPut : Bool) := launch (exampleEnv writes) (flagExample viaPut).body

private theorem flagValid (viaPut : Bool) : (flagExample viaPut).Valid (flagLaunch viaPut) exampleState := by
  constructor
  · cases viaPut <;> decide
  · cases viaPut <;> decide
  · cases viaPut <;> decide
  · intro h; cases h
  · cases viaPut <;> decide
  · rfl
  · cases viaPut <;> decide
  · cases viaPut <;> decide
  · intro _ _ _ _
    cases viaPut
    · exact ⟨rfl, rfl, trivial, trivial⟩
    · exact ⟨rfl, rfl, Or.inl rfl⟩

example (viaPut : Bool) : Outcome (flagLaunch viaPut) exampleState (fun final => final =
    (flagExample viaPut).sequentialWrites.foldl (fun s pv => writes.put s pv.1 pv.2) exampleState) :=
  (flagExample viaPut).oneShotFlag_correct _ _ (launch_sound _ _ (by
    intro a c active hc
    simp only [OneShotFlag.body] at active
    split at active
    · rename_i he; subst a; cases hc
    · split at active
      · rename_i hm; simp [flagExample] at hm; subst a; cases hc
      · cases active) (launch_rosters _ _ (by
    intro a entry active
    simp only [OneShotFlag.body] at active
    split at active
    · cases active; cases viaPut <;> rfl
    · split at active
      · cases active; cases viaPut <;> rfl
      · cases active))) (flagValid viaPut) (launch_realizes _ _)

example (viaPut : Bool) : (((flagExample viaPut).sequentialWrites.foldl (fun s pv => writes.put s pv.1 pv.2)
    exampleState).cell (syncCell 4)).readAs .nat = some 47 := by cases viaPut <;> rfl

-- Inspect the generated operands and completion binding directly.
private def flagSend? : Instr → Option (Sum Bump Transfer)
  | .emit (.bump b) _ => some (.inl b)
  | .emit (.initiate t) _ => some (.inr t)
  | _ => none

example : (((flagExample false).body (.rank 0)).getD []).filterMap flagSend? =
    [.inl ⟨.word (syncCell 0), .set, 1, .atomic .sys .release⟩] := rfl

example : (((flagExample true).body (.rank 0)).getD []).filterMap flagSend? =
    [.inr ⟨[⟨.global 0, "staging", 1⟩, ⟨.global 0, "staging", 2⟩],
      [syncCell 1, syncCell 2], true, some ⟨.word (syncCell 0), .set, 1, .shmem .release⟩⟩] := rfl

/-- A GPU-scoped acquire on rank 1 cannot synchronize with the rank-0 writer. -/
example : ¬ Mode.Pairs .global (syncCell 1) (flagExample false).writer (.rank 1)
    (flagExample false).release (.atomic .gpu .acquire) := by
  intro h; exact Nat.noConfusion h.2.2.2

/-- Two ranks exchange values across two generations of the same rendezvous. -/
def phaseExample : PhaseBarrier where
  width := 2
  members := [.rank 0, .rank 1]
  phases := 2
  counter := .rendezvous 7
  peer a := if a = .rank 0 then .rank 1 else .rank 0
  payload n a k := syncCell (8*n + 2*a.rankOf + k.val)
  receipt n a k := syncCell (8*n + 4 + 2*a.rankOf + k.val)
  value n a k := .of .nat (10*n + a.rankOf + 1 + 100*k.val)
  release := .atomic .sys .release
  acquire := .atomic .sys .acquire

private def phaseEnv : Launch Unit :=
  { exampleEnv writes with roster := fun c => if c = phaseExample.counter then some phaseExample.members else none }
private abbrev phaseLaunch := launch phaseEnv phaseExample.body

private theorem phaseValid : phaseExample.Valid phaseLaunch := by
  constructor
  · decide
  · decide
  · decide
  · trivial
  · rfl
  · rfl
  · decide
  · decide
  · intro n _ a _ k
    exact ⟨⟨trivial, Or.inr rfl⟩, ⟨trivial, Or.inr rfl⟩, ⟨trivial, Or.inr rfl⟩⟩
  · intro _ _ _ _ _; exact ⟨rfl, rfl, trivial, trivial⟩

private theorem phase_code (a : Agent) (mem : a ∈ phaseExample.members) :
    (phaseExample.body a).getD [] =
      phaseExample.round 0 a ++ phaseExample.round 1 a := by
  simp only [PhaseBarrier.body, mem, if_pos, Option.getD_some]
  rfl

private theorem phase_noInit (a : Agent) (transfer : Transfer) :
    (a, .initiate transfer) ∉ scriptTrace a ((phaseExample.body a).getD []) := by
  by_cases mem : a ∈ phaseExample.members
  · rw [phase_code a mem]
    simp [PhaseBarrier.round, phaseExample, List.finRange_succ, store, signal, wait, scriptTrace]
  · simp [PhaseBarrier.body, mem, scriptTrace]

/-- Check the actual two-generation source script entry by entry. The two
arrivals have their own intervening waits, with thresholds 2 and 4. -/
private theorem phase_script_discipline (a : Agent) :
    RosterDiscipline phaseLaunch (scriptTrace a ((phaseExample.body a).getD [])) := by
  by_cases mem : a ∈ phaseExample.members
  · rw [phase_code a mem]
    have roster : phaseLaunch.roster phaseExample.counter = some phaseExample.members := by
      simp [phaseLaunch, launch, phaseEnv]
    have nodup : phaseExample.members.Nodup := by decide
    refine RosterDiscipline.of_entries fun i hi c barrier => ?_
    simp only [PhaseBarrier.round, phaseExample, List.finRange_succ, List.finRange_zero,
      List.map_cons, List.map_nil, List.cons_append, List.nil_append,
      store, signal, wait, scriptTrace, List.length_cons, List.length_nil] at hi ⊢
    interval_cases i <;>
      simp only [List.getElem_cons_succ, List.getElem_cons_zero, List.take_succ_cons,
        List.take_zero] <;>
      refine ⟨fun b hb hc => ?_, fun cmp n m ms hw hr => ?_⟩
    all_goals first
      | (simp only [Event.bump?, reduceCtorEq] at hb; done)
      | (simp only [Event.wait.injEq, reduceCtorEq] at hw; done)
      | (simp only [Event.bump?, Option.some.injEq] at hb; subst hb; subst hc
         refine ⟨_, _, roster, nodup, rfl, mem, rfl, ?_⟩
         first
         | (left; simp [Trace.arrivals, Event.bump?]; done)
         | (right; exact ⟨.atomic .sys .acquire, by simp [Trace.arrivals, Event.bump?, phaseExample]⟩))
      | (simp only [Event.wait.injEq] at hw; obtain ⟨rfl, rfl, rfl, rfl⟩ := hw
         change phaseLaunch.roster phaseExample.counter = some ms at hr
         rw [roster, Option.some.injEq] at hr; subst ms
         refine ⟨mem, rfl, ?_, ?_⟩ <;> simp [Trace.arrivals, Event.bump?, phaseExample])
  · rw [show (phaseExample.body a).getD [] = [] by simp [PhaseBarrier.body, mem]]
    exact RosterDiscipline.of_quiet (by simp [scriptTrace])

/-- Every finite run of the actual two-rank, two-generation phase example
satisfies the full roster discipline. The proof retains the original
rendezvous, payload copies, member list, and thresholds. -/
theorem phaseExample_rosters :
    ∀ s sched f, Run phaseLaunch (phaseLaunch.initial s) sched f →
      RosterDiscipline phaseLaunch f.trace := by
  intro s sched f run
  apply RosterDiscipline.of_actors
  intro a
  exact (phase_script_discipline a).of_prefix (script_prefix phase_noInit run a)

#axiomsClean phaseExample_rosters

private def phaseArrival (a : Agent) : Agent × Event :=
  (a, .bump ⟨phaseExample.counter, .add, 1, phaseExample.release⟩)

-- The actual roster rejects a nonmember's arrival (R-a).
private theorem phaseNonmemberRejected :
    ¬ RosterDiscipline phaseLaunch [phaseArrival (.rank 2)] := by
  intro discipline
  obtain ⟨members, _, roster, _, _, mem, _, _⟩ :=
    (discipline [] (phaseArrival (.rank 2)) [] rfl phaseExample.counter
      (by trivial)).1 _ rfl rfl
  have expected : phaseLaunch.roster phaseExample.counter = some phaseExample.members := rfl
  rw [expected, Option.some.injEq] at roster
  subst members
  exact (by decide : Agent.rank 2 ∉ phaseExample.members) mem

-- A second arrival before the first wait violates alternation (R-b).
private theorem phaseRepeatedArrivalRejected :
    ¬ RosterDiscipline phaseLaunch [phaseArrival (.rank 0), phaseArrival (.rank 0)] := by
  intro discipline
  obtain ⟨_, _, _, _, _, _, _, after⟩ :=
    (discipline [phaseArrival (.rank 0)] (phaseArrival (.rank 0)) [] rfl
      phaseExample.counter (by trivial)).1 _ rfl rfl
  rcases after with before | ⟨m, seen⟩
  · exact (by decide : (1 : Nat) ≠ 0) before
  · simp [phaseArrival] at seen

-- Threshold 3 is neither the actual first round's 2 nor a valid wait (R-c).
private theorem phaseWrongThresholdRejected :
    ¬ RosterDiscipline phaseLaunch
      [phaseArrival (.rank 0), (.rank 0, .wait phaseExample.counter .ge 3 phaseExample.acquire)] := by
  intro discipline
  have threshold := (discipline [phaseArrival (.rank 0)]
    (.rank 0, .wait phaseExample.counter .ge 3 phaseExample.acquire) [] rfl
    phaseExample.counter (by trivial)).2 .ge 3 phaseExample.acquire phaseExample.members rfl rfl
  exact (by decide : (3 : Nat) ≠ 2) threshold.2.2.2

#axiomsClean phaseNonmemberRejected
#axiomsClean phaseRepeatedArrivalRejected
#axiomsClean phaseWrongThresholdRejected

private def phaseChoices : List Agent :=
  List.replicate 6 (.rank 0) ++ List.replicate 6 (.rank 1) ++
  List.replicate 16 (.rank 0) ++ List.replicate 16 (.rank 1) ++
  List.replicate 11 (.rank 0) ++ List.replicate 11 (.rank 1)

set_option maxRecDepth 20000 in
set_option maxHeartbeats 12000000 in
/-- Non-vacuity: the actual two-rank phase launch completes both generations
from its stated initial state. Each member's complete trace contains both
waits, and all eight receipt cells store the other rank's actual payload. -/
theorem phaseExample_complete_replay :
    ∃ sched final, Run phaseLaunch (phaseLaunch.initial exampleState) sched final ∧
      Complete final ∧
      (final.mem.cell (syncCell 4)).readAs .nat = some 2 ∧
      (final.mem.cell (syncCell 5)).readAs .nat = some 102 ∧
      (final.mem.cell (syncCell 6)).readAs .nat = some 1 ∧
      (final.mem.cell (syncCell 7)).readAs .nat = some 101 ∧
      (final.mem.cell (syncCell 12)).readAs .nat = some 12 ∧
      (final.mem.cell (syncCell 13)).readAs .nat = some 112 ∧
      (final.mem.cell (syncCell 14)).readAs .nat = some 11 ∧
      (final.mem.cell (syncCell 15)).readAs .nat = some 111 ∧
      ∀ a ∈ phaseExample.members,
        final.trace.filter (fun y => decide (y.1 = a)) =
          scriptTrace a ((phaseExample.body a).getD []) := by
  let result := SourceReplay.replay phaseEnv phaseExample.body
    (SourceReplay.start phaseEnv phaseExample.body exampleState) phaseChoices
  have ok : result.isSome := by decide +revert
  let witness := result.get ok
  have complete : Complete witness.1.cfg := by
    constructor
    · intro a
      by_cases h0 : a = .rank 0
      · subst a; rfl
      by_cases h1 : a = .rank 1
      · subst a; rfl
      apply RingQueue.ParityRace.inactivePC witness.2
      change (phaseExample.body a).map Cursor.ready = none
      simp [PhaseBarrier.body, phaseExample, h0, h1]
    · intro o member
      rw [witness.1.pending] at member
      cases member
  refine ⟨_, witness.1.cfg, witness.2, complete,
    rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, fun a _ => ?_⟩
  exact script_complete phase_noInit witness.2 complete a

#axiomsClean phaseExample_complete_replay

example : Outcome phaseLaunch exampleState (fun final => final =
    phaseExample.sequentialWrites.foldl (fun s pv => writes.put s pv.1 pv.2) exampleState) :=
  phaseExample.phaseBarrier_correct _ _ (launch_sound _ _ (by
    intro a c active hc
    simp only [PhaseBarrier.body] at active
    split at active
    · rename_i hm; simp [phaseExample] at hm; rcases hm with rfl | rfl <;> cases hc
    · cases active)
    phaseExample_rosters) phaseValid (launch_realizes _ _)

example :
    let final := phaseExample.sequentialWrites.foldl (fun s pv => writes.put s pv.1 pv.2) exampleState
    (final.cell (syncCell 12)).readAs .nat = some 12 ∧
    (final.cell (syncCell 13)).readAs .nat = some 112 := ⟨rfl, rfl⟩

private def phaseWait? : Instr → Option (Counter × Cmp × Nat × Mode)
  | .emit (.wait c cmp n m) _ => some (c,cmp,n,m)
  | _ => none

example : ((phaseExample.body (.rank 0)).getD []).filterMap phaseWait? =
    [(.rendezvous 7, .ge, 2, .atomic .sys .acquire),
     (.rendezvous 7, .ge, 4, .atomic .sys .acquire)] := rfl

-- Rank 1 skips its second generation. The two straight-line programs issue
-- only three arrivals, fewer than rank 0's final threshold of four.
private def skipsLast (a : Agent) : Option (List Instr) :=
  if a = .rank 1 then some (phaseExample.round 0 a) else phaseExample.body a

example : phaseExample.body (.rank 1) ≠ skipsLast (.rank 1) := by
  intro h
  have impossible : (some 12 : Option Nat) = some 6 := congrArg (Option.map List.length) h
  contradiction

example : ¬ Cmp.ge.holds
    ((phaseExample.members.flatMap fun a => (skipsLast a).getD []).countP (fun i =>
      match i with
      | .emit (.bump b) _ => b == ⟨.rendezvous 7, .add, 1, .atomic .sys .release⟩
      | _ => false)) (2 * phaseExample.members.length) := by
  change ¬ 4 ≤ 3
  decide

end Examples

/-- The finite roster fixes the reference order. Each member contributes its listed
exact-real increments in program order, to the same physical cell. -/
structure AtomicAccumulation where
  agents : List Agent
  unique : agents.Nodup
  target : Addr
  increments : Agent → List ℝ

namespace AtomicAccumulation

/-- Use the real payload accessor of the upstream atomic-add trace model.
The initial-state premise excludes its fallback for non-real or undefined cells. -/
noncomputable def add (x : ℝ) (old : VeriTile.Triton.MemCell) : VeriTile.Triton.MemCell :=
  .real (old.realPayload + x)

/-- Only system-scope atomic updates are emitted. The generated per-agent body
depends on the inputs alone, so returned old values never determine later work. -/
noncomputable def body (q : AtomicAccumulation) (a : Agent) : Option (List Instr) :=
  if a ∈ q.agents then
    some ((q.increments a).map fun x =>
      .emit (.access .update q.target (.atomic .sys .relaxed)) (.update (add x)))
  else none

/-- The independent reference visits the roster in the declared order and each
member's increments in list order. It starts from the cell's actual initial value. -/
noncomputable def total (q : AtomicAccumulation) (initial : ℝ) : ℝ :=
  (q.agents.flatMap q.increments).foldl (· + ·) initial

/-- The update in the distributed step contributes exactly the same real
operand as the upstream single-address atomic-add trace event. -/
theorem add_upstream (tid : VeriTile.Triton.ThreadId) (p : Addr) (initial x : ℝ) :
    (add x (.real initial)).realPayload =
      initial + VeriTile.Triton.Trace.atomicAddRealSum
        [VeriTile.Triton.Stmt.atomicTraceEvent tid p.region p.offset .real x]
        (p.region, p.offset) := by
  simp [add]

/-- Two indivisible real additions commute, including at the same address. -/
theorem add_swap (initial x y : ℝ) :
    add y (add x (.real initial)) = add x (add y (.real initial)) := by
  simp [add, add_right_comm]

/-! Proof of S6.5, per cell and without C3: an invariant over every reachable
configuration records each member's remaining increments, the target value as
the initial value plus the increments already applied, and the history as idle
segments and system-scope atomic updates of the target. -/

private noncomputable def instrs (q : AtomicAccumulation) (xs : List ℝ) : List Instr :=
  xs.map fun x => .emit (.access .update q.target (.atomic .sys .relaxed)) (.update (add x))

private theorem body_of_mem (q : AtomicAccumulation) {a : Agent} (h : a ∈ q.agents) :
    q.body a = some (q.instrs (q.increments a)) := by
  simp [body, h, instrs]

private theorem body_of_not_mem (q : AtomicAccumulation) {a : Agent} (h : a ∉ q.agents) :
    q.body a = none := by
  simp [body, h]

private def readyBit {P : Type} : Option (Cursor P) → Nat
  | some (.ready _) => 1
  | _ => 0

/-- The cursor of a member with remaining increments `xs`. -/
private def Shape {P : Type} (q : AtomicAccumulation) (enc : Agent → List Instr → P)
    (cur : Option (Cursor P)) (xs : List ℝ) (a : Agent) : Prop :=
  (cur = none ∧ xs = []) ∨ cur = some (.ready (enc a (q.instrs xs))) ∨
    ∃ x r, xs = x :: r ∧ cur = some (.waiting
      ⟨a, .access .update q.target (.atomic .sys .relaxed), .update (add x)⟩ []
      fun _ => enc a (q.instrs r))

private structure Inv {P : Type} (q : AtomicAccumulation) (s : DistState) (initial : ℝ)
    (enc : Agent → List Instr → P) (c : Config P) (rem : Agent → List ℝ) : Prop where
  pending : c.pending = []
  history : ∀ x ∈ c.history, (∃ a, x = .segment a ∅ ∅) ∨
    ∃ a e, x = .issued a e ∧ e.event = .access .update q.target (.atomic .sys .relaxed)
  outside : ∀ a, a ∉ q.agents → c.pc a = none
  suffix : ∀ a ∈ q.agents, Suffix (q.instrs (q.increments a)) (q.instrs (rem a))
  cursor : ∀ a ∈ q.agents, Shape q enc (c.pc a) (rem a) a
  mem : ∃ acc, c.mem = s.putCell q.target (.real (initial + acc)) ∧
    acc + (q.agents.map fun a => (rem a).sum).sum = (q.agents.map fun a => (q.increments a).sum).sum

/-- Remaining work: two scheduling points per increment and one per ready cursor. -/
private def weight {P : Type} (q : AtomicAccumulation) (c : Config P) (rem : Agent → List ℝ) : Nat :=
  (q.agents.map fun a => 2 * (rem a).length + readyBit (c.pc a)).sum

private theorem sum_update {M : Type} [AddCommMonoid M] {L : List Agent} (nd : L.Nodup)
    {a : Agent} (ha : a ∈ L) (f g : Agent → M) (off : ∀ b, b ≠ a → f b = g b) :
    (L.map f).sum + g a = (L.map g).sum + f a := by
  induction L with
  | nil => cases ha
  | cons b L ih =>
    rw [List.nodup_cons] at nd
    simp only [List.map_cons, List.sum_cons]
    by_cases hb : b = a
    · subst hb
      rw [List.map_congr_left (fun c hc => off c (fun h => nd.1 (h ▸ hc)))]
      abel
    · rw [off b hb, add_assoc, ih nd.2 ((List.mem_cons.mp ha).resolve_left (fun h => hb h.symm)),
        add_assoc]

private theorem putCell_self (s : DistState) (p : Addr) : s.putCell p (s.cell p) = s := by
  cases s
  simp [DistState.putCell]

private theorem putCell_putCell (s : DistState) (p : Addr) (u v : MemCell) :
    (s.putCell p u).putCell p v = s.putCell p v := by
  simp [DistState.putCell]

private theorem total_eq (q : AtomicAccumulation) (initial : ℝ) :
    q.total initial = initial + (q.agents.map fun a => (q.increments a).sum).sum := by
  have fold : ∀ (xs : List ℝ) (init : ℝ), xs.foldl (· + ·) init = init + xs.sum := by
    intro xs
    induction xs with
    | nil => simp
    | cons x xs ih => intro init; simp [ih, add_assoc]
  rw [total, fold]
  congr 1
  induction q.agents with
  | nil => simp
  | cons a as ih => simp [List.flatMap_cons, List.sum_append, ih]

section
variable {P : Type} {q : AtomicAccumulation} {s : DistState} {initial : ℝ}
  {enc : Agent → List Instr → P}

private theorem Inv.free {c : Config P} {rem : Agent → List ℝ}
    (inv : Inv q s initial enc c rem) (p : Addr) : ¬ InFlight c.trace p := by
  rintro ⟨t, pos, _⟩
  have hz : c.trace.countP (fun x => decide (x.2 = .initiate t)) = 0 := by
    apply List.countP_eq_zero.mpr
    intro x hx
    obtain ⟨o, ho, ev⟩ := List.mem_filterMap.mp hx
    rcases inv.history o ho with ⟨a, rfl⟩ | ⟨a, e, rfl, he⟩
    · simp [Occurrence.event?] at ev
    · simp only [Occurrence.event?, Option.some.injEq] at ev
      subst ev
      simp [he]
  simp [Transfer.pending, hz] at pos

/-- A step of one member changes only its cursor, its remaining list and the
recorded history; every other member's obligations carry over. -/
private theorem Inv.update {c t : Config P} {rem : Agent → List ℝ}
    (inv : Inv q s initial enc c rem) {a : Agent} {cur : Option (Cursor P)} {xs : List ℝ}
    {o : Occurrence} (pending : t.pending = []) (history : t.history = c.history ++ [o])
    (fresh : (∃ b, o = .segment b ∅ ∅) ∨
      ∃ b e, o = .issued b e ∧ e.event = .access .update q.target (.atomic .sys .relaxed))
    (pc : t.pc = Function.update c.pc a cur)
    (suffix : Suffix (q.instrs (q.increments a)) (q.instrs xs)) (shape : Shape q enc cur xs a)
    (mem : ∃ acc, t.mem = s.putCell q.target (.real (initial + acc)) ∧
      acc + (q.agents.map fun b => (Function.update rem a xs b).sum).sum =
        (q.agents.map fun b => (q.increments b).sum).sum)
    (ha : a ∈ q.agents) :
    Inv q s initial enc t (Function.update rem a xs) where
  pending := pending
  history := by
    intro y hy
    rw [history] at hy
    rcases List.mem_append.mp hy with old | new
    · exact inv.history y old
    · rw [List.mem_singleton.mp new]; exact fresh
  outside := by
    intro b hb
    rw [pc, Function.update_of_ne (by rintro rfl; exact hb ha)]
    exact inv.outside b hb
  suffix := by
    intro b hb
    by_cases e : b = a
    · subst e; simpa using suffix
    · simpa [Function.update_of_ne e] using inv.suffix b hb
  cursor := by
    intro b hb
    by_cases e : b = a
    · subst e; simpa [pc] using shape
    · simpa [pc, Function.update_of_ne e] using inv.cursor b hb
  mem := mem

private theorem weight_update {c t : Config P} {rem : Agent → List ℝ} {a : Agent}
    (ha : a ∈ q.agents) {cur : Option (Cursor P)} {xs : List ℝ}
    (pc : t.pc = Function.update c.pc a cur)
    (drop : 2 * xs.length + readyBit cur + 1 = 2 * (rem a).length + readyBit (c.pc a)) :
    q.weight t (Function.update rem a xs) + 1 = q.weight c rem := by
  have key := sum_update q.unique ha (fun b => 2 * (rem b).length + readyBit (c.pc b))
    (fun b => 2 * (Function.update rem a xs b).length + readyBit (t.pc b)) (by
      intro b hb
      simp [pc, Function.update_of_ne hb])
  simp only [pc, Function.update_self] at key drop
  unfold weight
  rw [pc]
  omega

variable {l : Launch P}

/-- Every step from a configuration satisfying the invariant keeps it and
consumes exactly one unit of remaining work. -/
private theorem Inv.step
    (prog : ∀ a ∈ q.agents, ∀ code, Suffix (q.instrs (q.increments a)) code →
      (l.program a).segment (enc a code) = idleSegment a ∧
        ∀ σ, (l.program a).next (enc a code) σ = nextAction a (enc a) code)
    (writes : l.cells.put = DistState.putCell)
    {c t : Config P} {rem : Agent → List ℝ} {ch : Choice}
    (inv : Inv q s initial enc c rem) (move : VeriTile.Dist.step l c ch t) :
    ∃ rem', Inv q s initial enc t rem' ∧ q.weight t rem' + 1 = q.weight c rem := by
  cases move with
  | @segment a pc seg mem atPC hcode owner access success =>
    by_cases ha : a ∈ q.agents
    swap
    · simp [inv.outside a ha] at atPC
    obtain ⟨hseg, hnext⟩ := prog a ha _ (inv.suffix a ha)
    rcases inv.cursor a ha with ⟨hn, _⟩ | hr | ⟨x, r, _, hw⟩
    · simp [hn] at atPC
    swap
    · simp [hw] at atPC
    rw [hr] at atPC
    cases atPC
    rw [hseg] at hcode
    subst hcode
    obtain rfl : c.mem = mem := Option.some.inj success
    rw [hnext]
    refine ⟨Function.update rem a (rem a), ?_, ?_⟩
    · refine inv.update inv.pending rfl (.inl ⟨a, rfl⟩) rfl (inv.suffix a ha) ?_
        (by simpa using inv.mem) ha
      cases h : rem a with
      | nil => exact .inl ⟨by simp [instrs, nextAction, Next.cursor], rfl⟩
      | cons x r => exact .inr (.inr ⟨x, r, rfl, by simp [instrs, nextAction, Next.cursor]⟩)
    · refine weight_update ha rfl ?_
      rw [hr]
      cases h : rem a <;> simp [instrs, nextAction, Next.cursor, readyBit]
  | @fire a h es k final values atPC owned events =>
    by_cases ha : a ∈ q.agents
    swap
    · simp [inv.outside a ha] at atPC
    rcases inv.cursor a ha with ⟨hn, _⟩ | hr | ⟨x, r, hx, hw⟩
    · simp [hn] at atPC
    · simp [hr] at atPC
    rw [hw] at atPC
    cases atPC
    cases events with
    | cons acc free ordered fire rest =>
      cases rest
      cases fire
      obtain ⟨acc0, hm, hs⟩ := inv.mem
      refine ⟨Function.update rem a r, ?_, ?_⟩
      · refine inv.update inv.pending rfl (.inr ⟨a, _, rfl, rfl⟩) rfl ?_
          (.inr (.inl rfl)) ⟨acc0 + x, ?_, ?_⟩ ha
        · have suf := inv.suffix a ha
          rw [hx] at suf
          exact .emit suf
        · show l.cells.put c.mem q.target (add x (c.mem.cell q.target)) = _
          rw [writes, hm, DistState.cell_putCell, putCell_putCell]
          simp [add, add_assoc]
        · have key := sum_update q.unique ha (fun b => (rem b).sum)
            (fun b => (Function.update rem a r b).sum) (by
              intro b hb
              simp [Function.update_of_ne hb])
          simp only [Function.update_self, hx, List.sum_cons] at key
          linarith
      · refine weight_update ha rfl ?_
        rw [hw, hx]
        simp [readyBit]
        omega
  | deliver outstanding => simp [inv.pending] at outstanding

private theorem Inv.run
    (prog : ∀ a ∈ q.agents, ∀ code, Suffix (q.instrs (q.increments a)) code →
      (l.program a).segment (enc a code) = idleSegment a ∧
        ∀ σ, (l.program a).next (enc a code) σ = nextAction a (enc a) code)
    (writes : l.cells.put = DistState.putCell)
    {c f : Config P} {sched : Schedule} (run : Run l c sched f) {rem : Agent → List ℝ}
    (inv : Inv q s initial enc c rem) : ∃ rem', Inv q s initial enc f rem' := by
  induction run generalizing rem with
  | nil => exact ⟨rem, inv⟩
  | cons first _ ih =>
    obtain ⟨rem', inv', _⟩ := inv.step prog writes first
    exact ih inv'

/-- Every member with a cursor can step: an idle segment always runs, and an
update of the target is accessible, outside any transfer, and never fenced. -/
private theorem Inv.progress
    (prog : ∀ a ∈ q.agents, ∀ code, Suffix (q.instrs (q.increments a)) code →
      (l.program a).segment (enc a code) = idleSegment a ∧
        ∀ σ, (l.program a).next (enc a code) σ = nextAction a (enc a) code)
    (access : ∀ a ∈ q.agents, AccessibleAt l.symm a q.target)
    {c : Config P} {rem : Agent → List ℝ} (inv : Inv q s initial enc c rem)
    {a : Agent} {cur : Cursor P} (at_ : c.pc a = some cur) :
    ∃ t, VeriTile.Dist.step l c (.agent a) t := by
  by_cases ha : a ∈ q.agents
  swap
  · simp [inv.outside a ha] at at_
  obtain ⟨hseg, -⟩ := prog a ha _ (inv.suffix a ha)
  rcases inv.cursor a ha with ⟨hn, _⟩ | hr | ⟨x, r, _, hw⟩
  · simp [hn] at at_
  · exact ⟨_, .segment (seg := idleSegment a) hr hseg.symm rfl (by simp [idleSegment]) rfl⟩
  · refine ⟨_, .fire (t := []) hw (by simp [withinSelf])
      (.cons ?_ (fun _ p _ _ => inv.free p) ?_ (.update a q.target _ (add x)) (.nil _))⟩
    · intro k p m mem
      simp [Event.accesses] at mem
      rw [mem.2.1]
      exact access a ha
    · simp [PendingFence, inv.pending]

private theorem Inv.finish
    (prog : ∀ a ∈ q.agents, ∀ code, Suffix (q.instrs (q.increments a)) code →
      (l.program a).segment (enc a code) = idleSegment a ∧
        ∀ σ, (l.program a).next (enc a code) σ = nextAction a (enc a) code)
    (access : ∀ a ∈ q.agents, AccessibleAt l.symm a q.target)
    (writes : l.cells.put = DistState.putCell) :
    ∀ n (c : Config P) rem, q.weight c rem = n → Inv q s initial enc c rem →
      ∃ sched g, Run l c sched g ∧ Complete g := by
  intro n
  induction n using Nat.strong_induction_on with
  | _ n ih =>
    intro c rem hw inv
    by_cases done : ∀ a, c.pc a = none
    · exact ⟨[], c, .nil _, done, by simp [inv.pending]⟩
    simp only [not_forall] at done
    obtain ⟨a, ha⟩ := done
    obtain ⟨cur, hcur⟩ := Option.ne_none_iff_exists'.mp ha
    obtain ⟨t, move⟩ := inv.progress prog access hcur
    obtain ⟨rem', inv', dec⟩ := inv.step prog writes move
    obtain ⟨sched, g, run, complete⟩ := ih _ (by omega) t rem' rfl inv'
    exact ⟨_, g, .cons move run, complete⟩

end

/-- UNSIGNED. S6.5. Every complete schedule leaves the canonical sequential
sum in the target and preserves all other memory, local contexts and geometry. -/
theorem atomicAccumulation_correct {P : Type} (q : AtomicAccumulation) (l : Launch P) (s : DistState) (sound : SoundLaunch l)
    (initial : ℝ) (typed : s.cell q.target = .real initial)
    (access : ∀ a ∈ q.agents, AccessibleAt l.symm a q.target)
    (writes : l.cells.put = DistState.putCell) (programs : Realizes l q.body) :
    Outcome l s (fun final => final = s.putCell q.target (.real (q.total initial))) := by
  obtain ⟨enc, hstart, hprog⟩ := programs
  have prog : ∀ a ∈ q.agents, ∀ code, Suffix (q.instrs (q.increments a)) code →
      (l.program a).segment (enc a code) = idleSegment a ∧
        ∀ σ, (l.program a).next (enc a code) σ = nextAction a (enc a) code :=
    fun a ha => hprog a _ (q.body_of_mem ha)
  have init : Inv q s initial enc (l.initial s) q.increments := by
    refine ⟨rfl, by simp [Launch.initial], ?_, fun _ _ => .start, ?_, ⟨0, ?_, by simp⟩⟩
    · intro a ha
      simp [Launch.initial, hstart, q.body_of_not_mem ha]
    · intro a ha
      exact .inr (.inl (by simp [Launch.initial, hstart, q.body_of_mem ha]))
    · rw [add_zero, ← typed, putCell_self]
      rfl
  have reach : ∀ sched f, Run l (l.initial s) sched f → ∃ rem, Inv q s initial enc f rem :=
    fun _ _ run => Inv.run prog writes run init
  have drf : DRF l s := by
    intro sched f run
    obtain ⟨rem, inv⟩ := reach sched f run
    rintro ⟨i, j, x, y, p, k, k', m, m', _, hx, hy, ax, ay, _, apart, _⟩
    have atomic {o : Occurrence} (mem : o ∈ f.history) {k m} (acc : o.access p k m) :
        m = .atomic .sys .relaxed := by
      rcases inv.history o mem with ⟨b, rfl⟩ | ⟨b, e, rfl, he⟩
      · cases k <;> cases m <;> simp [Occurrence.access] at acc
      · simp [Occurrence.access, he, Event.accesses] at acc
        exact acc.2.2
    rw [atomic (List.mem_of_getElem? hx) ax, atomic (List.mem_of_getElem? hy) ay] at apart
    exact apart ⟨trivial, trivial⟩
  refine ⟨⟨⟨sound, drf, ?_⟩, ?_⟩, ?_⟩
  · intro sched f run fault
    obtain ⟨rem, inv⟩ := reach sched f run
    rcases fault with ⟨a, cur, hcur, stuck, _⟩ | ⟨o, ho, _⟩
    · exact stuck (inv.progress prog access hcur)
    · simp [inv.pending] at ho
  · intro sched f run done
    obtain ⟨rem, inv⟩ := reach sched f run
    have empty : ∀ a ∈ q.agents, rem a = [] := by
      intro a ha
      rcases inv.cursor a ha with ⟨_, h⟩ | hr | ⟨_, _, _, hw⟩
      · exact h
      · simp [done.1 a] at hr
      · simp [done.1 a] at hw
    have zero : (q.agents.map fun a => (rem a).sum).sum = 0 := by
      apply List.sum_eq_zero
      intro y hy
      obtain ⟨a, ha, rfl⟩ := List.mem_map.mp hy
      simp [empty a ha]
    obtain ⟨acc, hm, hs⟩ := inv.mem
    have : acc = (q.agents.map fun a => (q.increments a).sum).sum := by linarith
    show f.mem = _
    rw [hm, total_eq, this]
  · obtain ⟨sched, g, run, complete⟩ := Inv.finish prog access writes _ _ _ rfl init
    exact ⟨sched, g, run, complete, drf _ _ run⟩

/-- Two CTAs on one rank independently add 2 and 3 to a single global cell. -/
noncomputable def twoCTAs : AtomicAccumulation where
  agents := [.cta ⟨0, [0]⟩, .cta ⟨0, [1]⟩]
  unique := by decide
  target := ⟨.global 0, "sum", 0⟩
  increments := fun a => if a = .cta ⟨0, [0]⟩ then [2] else [3]

/-- Check the operation at the program boundary independently of the unsigned
theorem: its selected opcode, scope, order and the updater's actual result. -/
example :
    (match twoCTAs.body (.cta ⟨0, [0]⟩) with
     | some [.emit (.access .update p (.atomic .sys .relaxed)) (.update f)] =>
       p = twoCTAs.target ∧ f (.real 7) = .real 9
     | _ => False) := by
  change twoCTAs.target = twoCTAs.target ∧ add 2 (.real 7) = .real 9
  exact ⟨rfl, by norm_num [add]⟩

theorem twoCTAs_total : twoCTAs.total 0 = 5 := by
  norm_num [total, twoCTAs, List.flatMap, List.foldl]

theorem twoCTAs_access (symm : VeriTile.Triton.RegionName → Bool) :
    ∀ a ∈ twoCTAs.agents, AccessibleAt symm a twoCTAs.target := by
  intro a ha
  simp [twoCTAs] at ha
  rcases ha with rfl | rfl <;> simp [twoCTAs, AccessibleAt, Accessible, Agent.rankOf]

/-- All obligations of the two-CTA client, including its actual initial
real cell, program correspondences, cell writer and shared address, hold. -/
example :
    let s := exampleState.putCell twoCTAs.target (.real 0)
    let l := launch (exampleEnv writes) twoCTAs.body
    Outcome l s (fun final => final = s.putCell twoCTAs.target (.real 5)) := by
  dsimp only
  rw [← twoCTAs_total]
  exact twoCTAs.atomicAccumulation_correct _ _ (launch_sound _ _ (by
    intro a c active hc
    simp only [AtomicAccumulation.body] at active
    split at active
    · rename_i hm; simp [twoCTAs] at hm; rcases hm with rfl | rfl <;> cases hc <;> rfl
    · cases active) (launch_rosters _ _ (by
    intro a entry active
    simp only [AtomicAccumulation.body] at active
    split at active
    · cases active
      simp [BarrierFreeCode, List.all_map, touchesBarrier]
    · cases active))) 0 (DistState.cell_putCell ..)
    (twoCTAs_access _) rfl (launch_realizes ..)

/-- The lost-update interleaving reads the same initial cell twice, then writes
those two separately computed results in order. Its final cell differs from the
serial sum. These writes cannot be generated by the atomic body above. -/
example (s : DistState) (h : s.cell twoCTAs.target = .real 0) :
    let p := twoCTAs.target
    let firstRead := s.cell p
    let secondRead := s.cell p
    let afterFirst := s.putCell p (add 2 firstRead)
    (afterFirst.putCell p (add 3 secondRead)).cell p ≠ .real (twoCTAs.total 0) := by
  dsimp only
  rw [DistState.cell_putCell, h, twoCTAs_total]
  intro bad
  have impossible := congrArg MemCell.realPayload bad
  norm_num [add] at impossible

end AtomicAccumulation

/- S6.6/#65: the multimem collective awaits documented completion and
ordering semantics. Its obligations and statement remain open. -/

end VeriTile.Dist.Protocol
