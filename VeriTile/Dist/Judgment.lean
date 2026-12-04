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

/-- A configuration is faulty in two ways.

1. An agent has a cursor but no step: a ready segment that cannot run, or a
   waiting group that is not a `BlockedGroup` of its own members.
2. A pending transfer's completion makes an access that its owner may not make
   (decision list cc, option (b1), owner's decision of 2026-12-04). The check is
   `step.deliver`'s `access` premise, so it covers every access of
   `Event.complete`: the destination, the source of an NBI put and the
   completion signal word. Initiation checks only `Event.accesses (.initiate t)`,
   which lists no destination and nothing at all for an NBI put. Without this
   case an illegal transfer stays pending forever (no completion signal) or
   blocks its own delivery and ends in a silent deadlock, and is never a
   `Fault`, although the same access made directly by the agent is one.
   Regressions: `tests/lean/dist/FaultPendingAccess.lean`. -/
def Fault (l : Launch P) (s : Config P) : Prop :=
  (∃ a cursor, s.pc a = some cursor ∧ (¬ ∃ next, step l s (.agent a) next) ∧
    match cursor with
    | .ready _ => True
    | .waiting h t _ => ¬ ((∀ x ∈ h :: t, x.actor.within a) ∧ BlockedGroup l a s.toMachine (h :: t))) ∨
  ∃ o ∈ s.pending, ¬ (Event.complete o.transfer).AccessibleBy l.symm o.owner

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

def Safe (l : Launch P) (s : DistState) : Prop :=
  SoundLaunch l ∧ DRF l s ∧ ∀ sched final, Run l (l.initial s) sched final → ¬ Fault l final

/-- S4.4/#50. A race is a failure even if another schedule completes. Deadlock
alone leaves the universal postcondition vacuous; Completes is separate. -/
def ImplementsAll (l : Launch P) (s : DistState) (spec : Config P → Prop) : Prop :=
  Safe l s ∧ ∀ sched final, Run l (l.initial s) sched final → Complete final → spec final

/-! ## Pending transfers come from emitted initiations

Tools for the pending-transfer case of `Fault` (decision list cc). -/

/-- Some program of `l` emits, in some group, an initiation of `o`'s transfer by `o`'s owner. -/
def Launch.EmitsInitiation (l : Launch P) (o : Outstanding) : Prop :=
  ∃ a pc σ h t k, (l.program a).next pc σ = .emitGroup h t k ∧
    ∃ x ∈ h :: t, x.actor = o.owner ∧ x.event = .initiate o.transfer

private theorem FireGroup.pending_from {l : Launch P} {a : Agent} {m final : Machine} {xs vs}
    (g : FireGroup l a m xs final vs) :
    ∀ o ∈ final.pending, o ∈ m.pending ∨ ∃ x ∈ xs, x.actor = o.owner ∧ x.event = .initiate o.transfer := by
  induction g with
  | nil => exact fun o ho => .inl ho
  | cons _ _ _ fire _ ih =>
    intro o ho
    rcases ih o ho with h | ⟨y, hy, e⟩
    · cases fire with
      | initiate b t _ =>
        rcases List.mem_cons.mp h with rfl | h
        · exact .inr ⟨_, List.mem_cons_self .., rfl, rfl⟩
        · exact .inl h
      | _ => exact .inl h
    · exact .inr ⟨y, List.mem_cons_of_mem _ hy, e⟩

private def PendingInv (l : Launch P) (s : Config P) : Prop :=
  (∀ o ∈ s.pending, l.EmitsInitiation o) ∧
  ∀ a h t k, s.pc a = some (.waiting h t k) → ∃ pc σ, (l.program a).next pc σ = .emitGroup h t k

private theorem PendingInv.step {l : Launch P} {s u : Config P} {c} (i : PendingInv l s)
    (mv : step l s c u) : PendingInv l u := by
  cases mv with
  | @segment a pc seg mem atPC =>
    refine ⟨i.1, fun b h t k hp => ?_⟩
    by_cases hb : b = a
    · subst hb
      simp only [Function.update_self] at hp
      cases e : (l.program b).next pc s.mem <;> simp [e, Next.cursor] at hp
      obtain ⟨rfl, rfl, rfl⟩ := hp
      exact ⟨pc, s.mem, e⟩
    · simp only [Function.update_of_ne hb] at hp; exact i.2 b h t k hp
  | @fire a h t k final values atPC owned events =>
    refine ⟨fun o ho => ?_, fun b h' t' k' hp => ?_⟩
    · rcases events.pending_from o ho with h0 | ⟨x, hx, e⟩
      · exact i.1 o h0
      · obtain ⟨pc, σ, nx⟩ := i.2 a h t k atPC
        exact ⟨a, pc, σ, h, t, k, nx, x, hx, e⟩
    · by_cases hb : b = a
      · subst hb; simp at hp
      · simp only [Function.update_of_ne hb] at hp; exact i.2 b h' t' k' hp
  | @deliver pre post o b old outstanding =>
    refine ⟨fun o' ho' => i.1 o' ?_, i.2⟩
    rw [outstanding]; simp at ho' ⊢; tauto

/-- Every transfer pending on a reachable configuration was initiated, under its
owner, by an emission that some program of the launch issues. -/
theorem Run.pending_within {l : Launch P} {σ : DistState} {sched : Schedule} {f : Config P}
    (run : Run l (l.initial σ) sched f) : ∀ o ∈ f.pending, l.EmitsInitiation o := by
  have go : ∀ {s t : Config P} {cs}, Run l s cs t → PendingInv l s → PendingInv l t := by
    intro s t cs r
    induction r with
    | nil => exact id
    | cons first _ ih => exact fun inv => ih (inv.step first)
  exact (go run ⟨by simp [Launch.initial], fun a h t k hp => by
    cases e : l.start a <;> simp [Launch.initial, e] at hp⟩).1

/-- A static obligation that rules out the pending-transfer case of `Fault`: the
initiator of every emitted transfer may make every access of its completion. -/
def Launch.TransfersAccessible (l : Launch P) : Prop :=
  ∀ a pc σ h t k, (l.program a).next pc σ = .emitGroup h t k →
    ∀ x ∈ h :: t, ∀ tr, x.event = .initiate tr → (Event.complete tr).AccessibleBy l.symm x.actor

/-- Under `TransfersAccessible`, no reachable configuration has the pending-transfer case of `Fault`. -/
theorem Run.no_inaccessible_pending {l : Launch P} (ok : l.TransfersAccessible) {σ sched f}
    (run : Run l (l.initial σ) sched f) :
    ¬ ∃ o ∈ f.pending, ¬ (Event.complete o.transfer).AccessibleBy l.symm o.owner := by
  rintro ⟨o, ho, bad⟩
  apply bad
  obtain ⟨a, pc, τ, h, t, k, nx, x, hx, own, ev⟩ := run.pending_within o ho
  exact own ▸ ok a pc τ h t k nx x hx _ ev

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
