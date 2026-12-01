/- S4.4 (#50): the universal judgment, completion and the bridge to upstream
`ImplementsOn`. Moved verbatim from `VeriTile/Staging/Dist/JudgmentSpec.lean`
(`Fault`, `Completes`, `CASGroup`, `SoundLaunch`, `Safe`, `ImplementsAll`,
`implementsAll_completes_implementsOn`) and `VeriTile/Staging/Dist/SegmentSpec.lean`
(`AgentProgram.NextLocal`, a field type of `SoundLaunch`), under the same names.
Only the docstring of `Completes` is new.

`AgentProgram.NextLocal`, `CASGroup` and `SoundLaunch` lie under the signed
`step_comm` (#47) and keep their recorded fingerprints. The others, including
the bridge, are UNSIGNED: under the #49 Q5 decision they freeze when the user
signs the bridge.

Negative examples: `tests/lean/dist/Judgment.lean`. -/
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

open VeriTile.Triton.Concurrent (EventProgramIO Backend)

/-- S4.4/#50. The adapter proves source decoding, execution/trace refinement,
and observation/frame correspondence. Safety belongs to the same run that
supplies the outputs, as required by upstream ImplementsOn. -/
theorem implementsAll_completes_implementsOn
    {S I O V P : Type} (io : EventProgramIO S I O V) (backend : Backend V)
    (domain : io.Inputs → Prop) (formula : io.Inputs → io.Outputs)
    (launch : io.Inputs → Launch P)
    (embed : VeriTile.Triton.Concurrent.State V → DistState)
    (project : Config P → VeriTile.Triton.Concurrent.State V)
    (events : Config P → List VeriTile.Triton.Concurrent.Event)
    (implements : ∀ v, domain v → ∀ initial, io.InputBinding v initial →
      ImplementsAll (launch v) (embed initial) (fun f =>
        (∀ bounds, io.InBounds bounds → VeriTile.Triton.Concurrent.TapeSafe bounds (events f)) ∧
        io.OutputBinding (formula v) (project f) ∧ io.Frame initial (project f)))
    (live : ∀ v, domain v → ∀ initial, io.InputBinding v initial → Completes (launch v) (embed initial))
    (refines : ∀ v, domain v → ∀ initial, io.InputBinding v initial →
      ∀ sched f, Run (launch v) ((launch v).initial (embed initial)) sched f → Complete f →
        ∃ pg, io.decoded = some pg ∧ pg.Runs backend initial (events f) (project f)) :
    io.ImplementsOn backend domain formula := by
  intro v hv initial binding
  obtain ⟨sched, f, run, done_, _⟩ := live v hv initial binding
  obtain ⟨pg, decoded, simulation⟩ := refines v hv initial binding sched f run done_
  exact ⟨pg, decoded, events f, project f, simulation, (implements v hv initial binding).2 sched f run done_⟩

end VeriTile.Dist
