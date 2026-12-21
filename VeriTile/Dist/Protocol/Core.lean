/- Protocol core moved from `VeriTile/Staging/Dist/ProtocolSpec.lean` (#243):
finite protocol instruction programs, `Realizes`, client `launch`, launch soundness,
`Outcome`, script traces and `SourceReplay`. Zero staging imports and zero `sorry`. -/
import VeriTile.Dist.Judgment
import VeriTile.Dist.Roster
import VeriTile.Dist.Slice
import VeriTile.Dist.Protocol.Basic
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

theorem withinSelf (a : Agent) : a.within a := by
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
def scriptTrace (a : Agent) : List Instr → Trace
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
theorem script_prefix {env : Launch P} {body : Agent → Option (List Instr)}
    (noInit : ∀ a transfer, (a, .initiate transfer) ∉ scriptTrace a ((body a).getD []))
    {s : DistState} {sched : Schedule} {f : Config (List Instr)}
    (run : Run (launch env body) ((launch env body).initial s) sched f) (a : Agent) :
    f.trace.filter (fun y => decide (y.1 = a)) <+: scriptTrace a ((body a).getD []) := by
  obtain ⟨_, actors⟩ := script_invariant_run noInit run
  obtain ⟨code, _, h⟩ := actors a
  exact ⟨scriptTrace a code, h⟩

/-- At completion there is no residual source code for any actor: the
prefix invariant specializes to equality with the whole local script. -/
theorem script_complete {env : Launch P} {body : Agent → Option (List Instr)}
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

open Examples

/- A finite source replay carries a real Run certificate. The generic
checker below handles only singleton operations used by the concrete
word-ring and rendezvous examples; unexpected events or disabled waits
return none. Every returned transition carries a real step certificate. -/
namespace SourceReplay

structure Prefix where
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

def start (env : Launch P) (body : Agent → Option (List Instr)) (s : DistState) : Prefix :=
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

def replay (env : Launch P) (body : Agent → Option (List Instr)) (s : Prefix) : (agents : List Agent) →
    Option (Σ' t : Prefix, Run (launch env body) s.cfg (agents.map Choice.agent) t.cfg)
  | [] => some ⟨s, .nil _⟩
  | a :: as => do
    let ⟨next, h⟩ ← tick env body s a
    let ⟨final, rest⟩ ← replay env body next as
    return ⟨final, .cons h rest⟩

end SourceReplay

end VeriTile.Dist.Protocol
