/- C1 (#51), second counterexample to the former C1 `step_comm` (restated here as
`FormerStepComm`): an unreachable start.

The client below is copied verbatim from the user's probe of 2026-12-01. Its
launch uses the canonical `putCell` writer, but the start configuration `junk`
is arbitrary: empty history, one outstanding blocking put whose recorded start
index is 0, CTA `a` waiting on the group [shmem fence; signal set] and CTA `b`
on a plain fence. `a` then `b` runs; `b` then `a` leaves `a` blocked by the
pending-fence guard, because `b`'s fence shifts `a`'s fence past the start
index. It refutes the signed C1 (`signed_false_canonical_writer`), C1 with the
canonical-writer premise (`optionA_false`) and the weakening to mere
executability of the swapped order (`any_observation_variant_false`).

Appended below the client: `junk_unreachable`. No run from an initial
configuration reaches `junk`, so the reachability premise of the repaired
candidate `step_comm_canonical_reachable` (VeriTile/Staging/Dist/StepComm.lean)
excludes this witness. In reachable configurations every waiting group is a
`CASGroup`, which never places a fence before a signal inside one group. This
file does not use any unproved theorem. -/
import VeriTile.Staging.Dist.JudgmentSpec

/-! Probe: a second counterexample to signed C1 that does NOT use the abstract writer.
The launch's writer is the canonical `putCell`; the start configuration is arbitrary
(the signed statement does not ask for a reachable one). -/
namespace AJFence
open VeriTile.Dist VeriTile.Triton

def ca : Cta := ⟨0,[0]⟩
def cb : Cta := ⟨0,[1]⟩
def a := Agent.cta ca
def b := Agent.cta cb
def p : Addr := ⟨.global 0,"data",0⟩
def q : Addr := ⟨.global 0,"dst",0⟩

def canonical : CellWrites where
  put := DistState.putCell
  read_same := DistState.cell_putCell
  read_other := fun s p q v h => DistState.cell_putCell_ne s h v
  local_frame := by intro s p v a; cases a <;> rfl
  commute := fun s p q u v h => DistState.putCell_commute s h u v

def idle (u : Agent) : Segment := ⟨u,some,fun _ => ∅,fun _ => ∅⟩

/-- Nobody starts: the launch has no run at all from an initial configuration. -/
def launch : Launch Bool where
  program u := ⟨fun _ => idle u,fun _ _ => .finish⟩
  start _ := none
  symm := fun _ => Bool.true
  reach := .global
  gridRank := fun _ => 1
  abstractInitial := fun _ => 0
  roster := fun _ => none
  cells := canonical

theorem launch_canonical : ∀ s p v, launch.cells.put s p v = s.putCell p v := fun _ _ _ => rfl

theorem idle_sound (u : Agent) : (idle u).FootprintSound := by
  constructor
  · intro s t run; cases run; intro _ _; rfl
  · intro s t run; cases run
    exact ⟨⟨s.view u,(s.setView_view u).symm⟩,fun _ _ _ => rfl⟩
  · intro s t _ same
    refine ⟨rfl,rfl,?_⟩; intro z run; cases run
    exact ⟨t,rfl,fun _ h => h.elim,same⟩

theorem idleRun {s : DistState} {cs f} (run : Run launch (launch.initial s) cs f) :
    f = launch.initial s := by
  cases run with
  | nil => rfl
  | cons move _ =>
    cases move with
    | segment atPC _ _ _ _ => simp [Launch.initial,launch] at atPC
    | fire atPC _ _ => simp [Launch.initial,launch] at atPC
    | deliver outstanding _ _ _ _ _ _ => simp [Launch.initial] at outstanding

theorem sound : SoundLaunch launch := by
  constructor
  · exact fun _ _ _ _ _ _ => rfl
  · intro u _; exact idle_sound u
  · intro u c active; simp [launch] at active
  · intro u pc s h es k e; change Next.finish = _ at e; cases e
  · intro s cs f run x hx; rw [idleRun run] at hx; simp [Launch.initial] at hx
  · intro s cs f run x hx; rw [idleRun run] at hx; simp [Launch.initial] at hx
  · intro s cs f run pre x post e; rw [idleRun run] at e; simp [Launch.initial, Machine.trace] at e

abbrev fenceA : Emission := ⟨a,.fence (.shmem .relaxed),.noValue⟩
abbrev setP : Bump := ⟨.word p,.set,1,.shmem .relaxed⟩
abbrev bumpA : Emission := ⟨a,.bump setP,.noValue⟩
abbrev fenceB : Emission := ⟨b,.fence .plain,.noValue⟩
abbrev stale : Outstanding := ⟨a,⟨[],[q],Bool.false,none⟩,0,none⟩
def kont : List (Option MemCell) → Bool := fun _ => Bool.true

theorem ab : a ≠ b := by decide
theorem ba : b ≠ a := ab.symm

/-- Arbitrary start configuration: empty history, one outstanding blocking put of `a`
whose recorded start index is 0, `a` waiting on [fence; signal set], `b` on a plain fence. -/
def junk : Config Bool :=
  { mem := DistState.single default, history := [], pending := [stale],
    pc := fun u => if u = a then some (.waiting fenceA [bumpA] kont)
                   else if u = b then some (.waiting fenceB [] kont) else none }

theorem pcA : junk.pc a = some (.waiting fenceA [bumpA] kont) := by simp [junk]
theorem pcB : junk.pc b = some (.waiting fenceB [] kont) := by simp [junk,ba]

def afterA : Config Bool :=
  { mem := junk.mem.putCell p (.of .nat 1),
    history := [.issued a fenceA,.issued a bumpA], pending := [stale],
    pc := Function.update junk.pc a (some (.ready Bool.true)) }

theorem stepA : step launch junk (.agent a) afterA := by
  have group : FireGroup launch a junk.toMachine [fenceA,bumpA]
      ⟨junk.mem.putCell p (.of .nat 1),[.issued a fenceA,.issued a bumpA],[stale]⟩ [none,none] := by
    refine .cons ?_ ?_ ?_ (.fence a (.shmem .relaxed)) (.cons ?_ ?_ ?_
      (Fire.bump a setP 0 (by intro h; cases h)) (.nil _))
    · intro k r m h; simp [Event.accesses] at h
    · intro k r m h; simp [Event.accesses] at h
    · rintro (⟨_,_,_,_,_,_,_,_,_,_,_,ev,_⟩ | ⟨⟨_,_,ev⟩,_⟩) <;> cases ev
    · intro k r m h
      simp [Event.accesses,Bump.accesses,SignalOp.kind] at h
      obtain ⟨rfl,rfl,rfl⟩ := h
      decide
    · intro k r m _; simp [junk,Machine.trace,Occurrence.event?,InFlight,Transfer.pending]
    · rintro (⟨old,member,i,mode,bb,r,rk,_,_,lt,at_,_⟩ | ⟨⟨_,_,ev⟩,_⟩)
      swap; · cases ev
      simp [junk] at member
      subst member
      cases i with
      | zero => simp at lt
      | succ j => simp [junk] at at_
  have move := step.fire (l := launch) (s := junk) pcA
    (by intro x hx; simp at hx; rcases hx with rfl | rfl <;> decide) group
  exact move

def afterAB : Config Bool :=
  { mem := afterA.mem, history := afterA.history ++ [.issued b fenceB], pending := [stale],
    pc := Function.update afterA.pc b (some (.ready Bool.true)) }

theorem stepAB : step launch afterA (.agent b) afterAB := by
  have ready : afterA.pc b = some (.waiting fenceB [] kont) := by
    simp [afterA,Function.update,ba,pcB]
  have group : FireGroup launch b afterA.toMachine [fenceB]
      ⟨afterA.mem,afterA.history ++ [.issued b fenceB],[stale]⟩ [none] := by
    refine .cons ?_ ?_ ?_ (.fence b .plain) (.nil _)
    · intro k r m h; simp [Event.accesses] at h
    · intro k r m h; simp [Event.accesses] at h
    · rintro (⟨_,_,_,_,_,_,_,_,_,_,_,ev,_⟩ | ⟨⟨_,_,ev⟩,_⟩) <;> cases ev
  exact step.fire (l := launch) (s := afterA) ready
    (by intro x hx; simp at hx; subst hx; decide) group

theorem forward : Run launch junk [.agent a,.agent b] afterAB :=
  .cons stepA (.cons stepAB (.nil _))

def afterB : Config Bool :=
  { mem := junk.mem, history := [.issued b fenceB], pending := [stale],
    pc := Function.update junk.pc b (some (.ready Bool.true)) }

/-- After `b`'s fence, `a`'s own fence lands at history index 1 > 0, so the signal is
held back by the stale put: `a` cannot move. -/
theorem no_reverse : ¬ ∃ t, Run launch junk [.agent b,.agent a] t := by
  rintro ⟨t,run⟩
  cases run with
  | cons mb rest =>
    cases rest with
    | cons ma stop =>
      cases mb with
      | segment atPC _ _ _ _ => simp [pcB] at atPC
      | fire atPC owned events =>
        rw [pcB] at atPC
        cases atPC
        cases events with
        | cons _ _ _ fireB restB =>
          cases restB
          cases fireB
          cases ma with
          | segment atPC' _ _ _ _ => simp [Function.update,ab,pcA] at atPC'
          | fire atPC' owned' events' =>
            simp only [Function.update,ab,dite_false,pcA] at atPC'
            cases atPC'
            cases events' with
            | cons _ _ _ fire1 rest1 =>
              cases fire1
              cases rest1 with
              | cons _ _ ordered _ _ =>
                apply ordered
                refine .inl ⟨stale,?_,1,.relaxed,setP,p,0,rfl,Or.inl rfl,?_,?_,rfl,rfl,⟨_,rfl⟩,rfl,q,?_,rfl⟩
                · simp [junk]
                · decide
                · simp [junk,Occurrence.event?]
                · simp

def resA : Resources := ⟨{a},∅,{p},{.word p},∅⟩
def resB : Resources := ⟨{b},∅,∅,∅,∅⟩

theorem reserveA : Reserves launch junk (.agent a) resA := by
  simp only [Reserves,pcA]
  refine ⟨rfl,?_⟩
  intro x hx; simp at hx
  rcases hx with rfl | rfl
  · simp [resA,Event.accesses,Event.bump?]
  · simp [resA,Event.accesses,Bump.accesses,Event.bump?,SignalOp.kind,AccessKind.reads,AccessKind.writes]
    rintro k r m rfl rfl rfl; simp

theorem reserveB : Reserves launch junk (.agent b) resB := by
  simp only [Reserves,pcB]
  refine ⟨rfl,?_⟩
  intro x hx; simp at hx
  subst hx
  simp [resB,Event.accesses,Event.bump?]

theorem separate : Independent resA resB := by
  simp [Independent,resA,resB]
  decide

/-- Option (A) as written on #51: signed C1 plus the canonical-writer premise. -/
def StepCommA : Prop := ∀ {P : Type} {l : Launch P}, SoundLaunch l →
  (∀ s p v, l.cells.put s p v = s.putCell p v) →
  ∀ {s final : Config P} {a b : Choice}, Run l s [a,b] final → ∀ (ra rb : Resources),
  Reserves l s a ra → Reserves l s b rb → Independent ra rb →
  ∃ swapped, Run l s [b,a] swapped ∧ swapped.mem = final.mem ∧ swapped.pc = final.pc

theorem optionA_false : ¬ StepCommA := fun h =>
  let ⟨t,run,_⟩ := h sound launch_canonical forward resA resB reserveA reserveB separate
  no_reverse ⟨t,run⟩

/-- The former C1 statement `VeriTile.Dist.step_comm` (signed 2026-11-25, unsigned in the
bv package of 2026-12-05, deleted by #51 decision D3 (a)), restated verbatim. -/
def FormerStepComm : Prop := ∀ {P : Type} {l : Launch P}, SoundLaunch l →
  ∀ {s final : Config P} {a b : Choice}, Run l s [a,b] final → ∀ (ra rb : Resources),
  Reserves l s a ra → Reserves l s b rb → Independent ra rb →
  ∃ swapped, Run l s [b,a] swapped ∧ swapped.mem = final.mem ∧ swapped.pc = final.pc

/-- The same witness refutes the former C1 itself, with a canonical writer. -/
theorem signed_false_canonical_writer : ¬ FormerStepComm := fun h =>
  let ⟨t,run,_⟩ := h sound forward resA resB reserveA reserveB separate
  no_reverse ⟨t,run⟩

/-- No weakening of the conclusion to observations helps: there is no reverse run at all,
even with the canonical-writer premise. -/
theorem any_observation_variant_false :
    ¬ (∀ {P : Type} {l : Launch P}, SoundLaunch l → (∀ s p v, l.cells.put s p v = s.putCell p v) →
      ∀ {s final : Config P} {a b : Choice}, Run l s [a,b] final → ∀ (ra rb : Resources),
      Reserves l s a ra → Reserves l s b rb → Independent ra rb → ∃ swapped, Run l s [b,a] swapped) :=
  fun h => no_reverse (h sound launch_canonical forward resA resB reserveA reserveB separate)

#print axioms any_observation_variant_false
#print axioms reserveA
#print axioms reserveB
#print axioms separate
#print axioms stepA
#print axioms optionA_false
#print axioms signed_false_canonical_writer
#print axioms no_reverse
#print axioms forward
#print axioms sound
end AJFence

namespace AJFence
open VeriTile.Dist

/-- The start configuration is unreachable, which is why the repaired C1 asks for reachability. -/
theorem junk_unreachable (σ₀ : DistState) (pre : Schedule) :
    ¬ Run launch (launch.initial σ₀) pre junk := by
  intro run
  have h := congrArg (fun c : Config Bool => c.pc a) (idleRun run)
  simp [junk, Launch.initial, launch] at h

#print axioms junk_unreachable
end AJFence
