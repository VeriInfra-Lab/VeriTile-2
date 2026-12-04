/- S4.4. The judgment definitions moved from the signed staging modules under
unchanged names. `AgentProgram.NextLocal`, `CASGroup` and `SoundLaunch` lie
under the signed `step_comm` (#47). Decision list ax leaves `ImplementsAll`
and `Completes` on the #50 signing track. The restated source bridge is
UNSIGNED pending #820. Clients and counterexamples are in
`tests/lean/dist/Judgment.lean` and `tests/lean/dist/JudgmentBridge.lean`. -/
import VeriTile.Dist.HB
import VeriTile.Triton.Concurrent.EventProgramIO

namespace VeriTile.Dist

/-- Signed (#47, via step_comm). Part 2. N6. The event, actor, payload and continuation are determined by the
segment's declared reads and its local state. Required of launch programs. -/
def AgentProgram.NextLocal {P : Type} (p : AgentProgram P) : Prop :=
  ∀ pc σ τ, DistState.AgreesOn ((p.segment pc).reads σ) σ τ →
    DistState.SameLocal (p.segment pc).agent σ τ → p.next pc σ = p.next pc τ

def Fault (l : Launch P) (s : Config P) : Prop :=
  ∃ a cursor, s.pc a = some cursor ∧ (¬ ∃ next, step l s (.agent a) next) ∧
    match cursor with
    | .ready _ => True
    | .waiting h t _ => ¬ ((∀ x ∈ h :: t, x.actor.within a) ∧ BlockedGroup l a s.toMachine (h :: t))

/-- `Completes` is existential (#236, condition 4): it provides a completing,
race-free schedule and does not exclude deadlock on other schedules. -/
def Completes (l : Launch P) (s : DistState) : Prop :=
  ∃ sched final, Run l (l.initial s) sched final ∧ Complete final ∧ ¬ DataRace l final.history

/-- UNSIGNED. To be signed with #50. Each reachable finite prefix admits a finite
continuation to completion, including the empty prefix. -/
def CanCompleteFromEveryPrefix (l : Launch P) (s : DistState) : Prop :=
  ∀ sched f, Run l (l.initial s) sched f →
    ∃ rest g, Run l f rest g ∧ Complete g

/-- A multi-event group is exactly one CAS observation and write to the
same word by the same actor. Singleton emissions are ordinary source cuts. -/
def CASGroup (h : Emission) (tail : List Emission) : Prop :=
  tail = [] ∨ ∃ a p expected next scope readOrder writeOrder,
    h = ⟨a,.wait (.word p) .eq expected (.atomic scope readOrder),.noValue⟩ ∧
    tail = [⟨a,.bump ⟨.word p,.set,next,.atomic scope writeOrder⟩,.noValue⟩] ∧
    readOrder.releases = false ∧ writeOrder.acquires = false

/-- #818 B (user, 2026-12-01). The arrivals of `who` at counter `c` in a trace:
its writes of `c`, including the completions it owns. -/
def Trace.arrivals (tr : Trace) (who : Agent) (c : Counter) : Nat :=
  tr.countP fun x => decide (x.1 = who ∧ x.2.bump?.map Bump.counter = some c)

/-- #818 B (user, 2026-12-01: option B, rules R-a, R-b and R-c, and sub-choice 2).
M2's roster and phase discipline of every phase and rendezvous counter `c` in a
trace. Each write of `c` needs a roster `members` of `c`, without duplicates,
with initial count 0. R-a: the write is an `add 1` by a member, and a wait on a
rostered `c` is by a member. R-b: a member makes its arrival `k + 1` only after
it has passed its round-`k` wait. R-c: the wait after a member's `k`-th arrival
is `ge (k * members.length)`, with `k ≥ 1`. A wait on a counter without a roster
is unconstrained, so it can still deadlock. -/
def RosterDiscipline (l : Launch P) (tr : Trace) : Prop :=
  ∀ pre x post, tr = pre ++ x :: post → ∀ c, c.IsBarrier →
    (∀ b, x.2.bump? = some b → b.counter = c →
      ∃ members m, l.roster c = some members ∧ members.Nodup ∧ l.initialCount c = 0 ∧
        x.1 ∈ members ∧ b = ⟨c, .add, 1, m⟩ ∧
        (Trace.arrivals pre x.1 c = 0 ∨
          ∃ m', (x.1, .wait c .ge (Trace.arrivals pre x.1 c * members.length) m') ∈ pre)) ∧
    ∀ cmp n m members, x.2 = .wait c cmp n m → l.roster c = some members →
      x.1 ∈ members ∧ cmp = .ge ∧ 0 < Trace.arrivals pre x.1 c ∧
        n = Trace.arrivals pre x.1 c * members.length

structure SoundLaunch (l : Launch P) : Prop where
  localNext : ∀ a, (l.program a).NextLocal
  footprints : ∀ a pc, ((l.program a).segment pc).FootprintSound
  pidLength : ∀ a c, (l.start a).isSome → a.cta? = some c → c.pid.length = l.gridRank c.rank
  groups : ∀ a pc s h t k, (l.program a).next pc s = .emitGroup h t k →
    CASGroup h t ∧ ∀ x ∈ h :: t, x.actor.within a
  /-- A source path can switch between a collective and a participant. It
  cannot manufacture program order between two different sibling lanes. -/
  nestedPath : ∀ s sched f, Run l (l.initial s) sched f →
    ∀ x ∈ f.history, ∀ y ∈ f.history, ∀ a, x.program? = some a → y.program? = some a →
      x.owner.within y.owner ∨ y.owner.within x.owner

  /-- One thread's explicit instructions belong to one source path. CTA
  collective instructions can still be shared by its participants. -/
  uniqueThreadPath : ∀ s sched f, Run l (l.initial s) sched f →
    ∀ x ∈ f.history, ∀ y ∈ f.history, ∀ c g t, x.owner = .thread c g t →
      y.owner = .thread c g t → ∀ a b, x.program? = some a → y.program? = some b → a = b
  /-- #818 B (user, 2026-12-01): M2's scheduler check of the roster and phase is
  an obligation of the launch, on every reachable trace. -/
  rosters : ∀ s sched f, Run l (l.initial s) sched f → RosterDiscipline l f.trace

def Safe (l : Launch P) (s : DistState) : Prop :=
  SoundLaunch l ∧ DRF l s ∧ ∀ sched final, Run l (l.initial s) sched final → ¬ Fault l final

/-- S4.4/#50. A race is a failure even if another schedule completes. Deadlock
alone leaves the universal postcondition vacuous; Completes is separate. -/
def ImplementsAll (l : Launch P) (s : DistState) (spec : Config P → Prop) : Prop :=
  Safe l s ∧ ∀ sched final, Run l (l.initial s) sched final → Complete final → spec final

open VeriTile.Triton (MemCell)
open VeriTile.Triton.Concurrent (EventProgramIO Backend State Program TapeSafe)

/-- A mapped coordinate is decoded from one physical cell. An unmapped coordinate
retains its initial value, including arbitrary exterior memory. A failed typed
read cannot satisfy the observation. -/
abbrev CellObservation (V : Type) := Option (Addr × (MemCell → Option V))

def CellObservation.read (port : CellObservation V) (mem : DistState) (original : V) : Option V :=
  match port with
  | none => some original
  | some (p, decode) => decode (mem.cell p)

/-- The source layout maps immutable inputs, scalar memory and word memory.
Register files and returned CAS values belong to the upstream execution. -/
structure MemoryObservation (V : Type) where
  input : Nat → Int → CellObservation V := fun _ _ => none
  mem : Nat → Int → CellObservation V := fun _ _ => none
  words : Nat → Int → CellObservation (BitVec 32) := fun _ _ => none

/-- A physical state and the initial exterior determine the three observable memory
projections. `Program.Runs` accounts for the internal register and CAS return values. -/
def MemoryObservation.Observes (v : MemoryObservation V) (initial : State V)
    (s : DistState) (out : State V) : Prop :=
  (∀ i j, (v.input i j).read s (initial.input i j) = some (out.input i j)) ∧
  (∀ i j, (v.mem i j).read s (initial.mem i j) = some (out.mem i j)) ∧
  (∀ i j, (v.words i j).read s (initial.words i j) = some (out.words i j))

theorem MemoryObservation.unique {v : MemoryObservation V} {i a b : State V} {s : DistState}
    (ha : v.Observes i s a) (hb : v.Observes i s b) :
    a.input = b.input ∧ a.mem = b.mem ∧ a.words = b.words := by
  have eqv {α β γ : Type} {f g : α → β → γ} {read : α → β → Option γ}
      (h : ∀ i j, read i j = some (f i j)) (k : ∀ i j, read i j = some (g i j)) : f = g :=
    funext fun i => funext fun j => Option.some.inj ((h i j).symm.trans (k i j))
  exact ⟨eqv ha.1 hb.1, eqv ha.2.1 hb.2.1, eqv ha.2.2 hb.2.2⟩

/-- Fixed source decoding of individual occurrences. A failed decode rejects the
whole history. In particular the empty history always translates to the empty tape. -/
structure SourceObservation (S V : Type) where
  decode : S → Occurrence → Option (List VeriTile.Triton.Concurrent.Event)
  memory : S → MemoryObservation V

def SourceObservation.events (obs : SourceObservation S V) (source : S) (h : List Occurrence) :
    Option (List VeriTile.Triton.Concurrent.Event) := (h.mapM (obs.decode source)).map List.flatten

@[simp] theorem SourceObservation.events_nil (obs : SourceObservation S V) (source : S) :
    obs.events source [] = some [] := rfl

/-- UNSIGNED (#820). Input and output refer to the same physical layout. The
source simulation is needed only on a completing run with no data race; the
`Completes` witness supplies precisely that run and its race-freedom evidence. -/
structure SourceRefinement {P : Type} (io : EventProgramIO S I O V) (backend : Backend V)
    (obs : SourceObservation S V) (initial : State V) (l : Launch P) (s : DistState) : Prop where
  input : (obs.memory io.source).Observes initial s initial
  completed : ∀ sched f, Run l (l.initial s) sched f → Complete f → ¬ DataRace l f.history →
    ∃ program tape final, io.decoded = some program ∧ obs.events io.source f.history = some tape ∧
      (obs.memory io.source).Observes initial f.mem final ∧ program.Runs backend initial tape final ∧
      ∀ bounds, io.InBounds bounds → TapeSafe bounds tape

/-- UNSIGNED (#820, list ax). A fixed history translation and a fixed view of
physical memory connect the same distributed execution to `ImplementsOn`. -/
theorem implementsAll_completes_implementsOn
    {S I O V P : Type} (io : EventProgramIO S I O V) (backend : Backend V)
    (obs : SourceObservation S V) (domain : io.Inputs → Prop) (formula : io.Inputs → io.Outputs)
    (launch : io.Inputs → Launch P) (embed : State V → DistState)
    (implements : ∀ v, domain v → ∀ initial, io.InputBinding v initial →
      ImplementsAll (launch v) (embed initial) (fun f => ∀ out,
        (obs.memory io.source).Observes initial f.mem out → io.OutputBinding (formula v) out ∧ io.Frame initial out))
    (live : ∀ v, domain v → ∀ initial, io.InputBinding v initial → Completes (launch v) (embed initial))
    (refines : ∀ v, domain v → ∀ initial, io.InputBinding v initial →
      SourceRefinement io backend obs initial (launch v) (embed initial)) :
    io.ImplementsOn backend domain formula := by
  intro v hv initial binding
  obtain ⟨sched,f,run,done_,drf⟩ := live v hv initial binding
  obtain ⟨pg,tape,out,decoded,_translated,observed,simulation,safe⟩ :=
    (refines v hv initial binding).completed sched f run done_ drf
  exact ⟨pg,decoded,tape,out,simulation,safe,(implements v hv initial binding).2 sched f run done_ out observed⟩

#axiomsClean MemoryObservation.unique
#axiomsClean implementsAll_completes_implementsOn

end VeriTile.Dist
