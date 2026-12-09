import VeriTile.Dist.Meta.PrintTrustAssumptions
import VeriTile.Staging.Dist.Protocol.OneShotFlag

/-! S6.3/#62 clients of `OneShotFlag.oneShotFlag_correct`
(`VeriTile/Staging/Dist/Protocol/OneShotFlag.lean`).

1. The draft's two-word `flagExample`, published by direct stores or by the
   completion of an NBI put from global staging cells, meets every hypothesis on
   a concrete launch, so the theorem applies to both forms.
2. A reader whose acquire scope does not cover the writer (a GPU-scoped acquire
   on rank 1 against the rank-0 writer) fails `Valid.visible`.
3. `Valid.stagedGlobal` is needed: with NBI staging in the writer CTA's shared
   memory every other premise holds, yet a run reaches a `Fault`. -/
namespace VeriTile.Tests.OneShotFlag
open VeriTile VeriTile.Dist VeriTile.Dist.Protocol VeriTile.Dist.Protocol.Examples

abbrev flagLaunch (viaPut : Bool) := launch (exampleEnv writes) (flagExample viaPut).body

theorem flag_valid (viaPut : Bool) : (flagExample viaPut).Valid (flagLaunch viaPut) exampleState := by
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
  · intro _ _ p hp
    cases viaPut <;> simp [OneShotFlag.staged, flagExample] at hp
    rcases hp with rfl | rfl <;> exact ⟨0, rfl⟩

theorem flag_sound (viaPut : Bool) : SoundLaunch (flagLaunch viaPut) :=
  launch_sound _ _ (by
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
      · cases active))

/-- Both publication forms satisfy every premise, so the theorem is not vacuous. -/
theorem flag_outcome (viaPut : Bool) : Outcome (flagLaunch viaPut) exampleState (fun final => final =
    (flagExample viaPut).sequentialWrites.foldl (fun s pv => writes.put s pv.1 pv.2) exampleState) :=
  OneShotFlag.oneShotFlag_correct _ _ _ (flag_sound viaPut) (flag_valid viaPut) (launch_realizes _ _)

/-- A GPU-scoped acquire on rank 1 does not cover the rank-0 writer: such a
reader fails `Valid.visible`, so the theorem does not apply to it. -/
theorem gpu_scope_not_valid :
    ¬ ({ flagExample false with acquire := .atomic .gpu .acquire } : OneShotFlag).Valid
      (launch (exampleEnv writes) ({ flagExample false with acquire := .atomic .gpu .acquire } : OneShotFlag).body)
      exampleState := by
  intro v
  exact Nat.noConfusion (v.visible (.rank 1) (by decide) ⟨.global 1, "protocol", 1⟩ (by decide)).2.2.2

/-! ### Without `stagedGlobal`: NBI staging in the writer CTA's shared memory

The writer `.cta c0` stores its staging cell in its own shared memory, issues the
NBI put and returns. The reader `.rank 1` still waits on the flag, but it holds no
thread of `c0`, so that shared memory is dead while the completion must still load
it: a `PendingFault`. Every other premise of `oneShotFlag_correct` holds. -/
section SharedStaging
open VeriTile.Triton (MemCell)

def c0 : Cta := ⟨0, [0]⟩
def word (n : Nat) : Addr := ⟨.global 1, "protocol", n⟩
def stage : Addr := ⟨.shared c0, "staging", 1⟩
def v31 : MemCell := .of .nat 31
def putT : Transfer := ⟨[stage], [word 1], true, some ⟨.word (word 0), .set, 1, .shmem .release⟩⟩
def ini : Instr := .emit (.initiate putT) .noValue

def sharedFlag : OneShotFlag where
  writer := .cta c0
  readers := [.rank 1]
  flag := word 0
  chunk := [(word 1, v31)]
  receipt _ p := word (p.offset + 2)
  publish := .put (fun p => ⟨.shared c0, "staging", p.offset⟩) true
  release := .shmem .release
  acquire := .shmem .acquire

abbrev sharedLaunch := launch (exampleEnv writes) sharedFlag.body

/-- The field this PR adds, for `sharedFlag`. -/
def StagedGlobal : Prop :=
  ∀ source, sharedFlag.publish = .put source true →
    ∀ p ∈ sharedFlag.staged.map Prod.fst, ∃ r, p.space = .global r

theorem shared_valid_but_staged : (StagedGlobal → sharedFlag.Valid sharedLaunch exampleState) ∧ ¬ StagedGlobal := by
  refine ⟨fun g => ?_, fun g => ?_⟩
  · constructor
    · decide
    · decide
    · decide
    · intro h; cases h
    · decide
    · rfl
    · decide
    · decide
    · intro _ _ _ _; exact ⟨rfl, rfl, Or.inl rfl⟩
    · exact g
  obtain ⟨r, hr⟩ := g _ rfl stage (by decide)
  cases hr

theorem shared_sound : SoundLaunch sharedLaunch :=
  launch_sound _ _ (by
    intro a c active hc
    simp only [OneShotFlag.body] at active
    split at active
    · rename_i he; subst a; cases hc; rfl
    · split at active
      · rename_i hm; simp [sharedFlag] at hm; subst a; cases hc
      · cases active) (launch_rosters _ _ (by
    intro a entry active
    simp only [OneShotFlag.body] at active
    split at active
    · cases active; rfl
    · split at active
      · cases active; rfl
      · cases active))

abbrev W : Agent := .cta c0
def stx : Emission := ⟨W, .access .store stage .plain, .store v31⟩
def inx : Emission := ⟨W, .initiate putT, .noValue⟩
def o : Outstanding := ⟨W, putT, 3, none⟩

def k0 : Config (List Instr) := sharedLaunch.initial exampleState
def k1 : Config (List Instr) :=
  { k0 with history := [.segment W ∅ ∅], pc := Function.update k0.pc W (some (.waiting stx [] fun _ => [ini])) }
def k2 : Config (List Instr) :=
  { mem := writes.put exampleState stage v31, history := k1.history ++ [.issued W stx], pending := []
    pc := Function.update k1.pc W (some (.ready [ini])) }
def k3 : Config (List Instr) :=
  { k2 with history := k2.history ++ [.segment W ∅ ∅], pc := Function.update k2.pc W (some (.waiting inx [] fun _ => [])) }
def k4 : Config (List Instr) :=
  { mem := k3.mem, history := k3.history ++ [.issued W inx], pending := [o]
    pc := Function.update k3.pc W (some (.ready [])) }
def k5 : Config (List Instr) :=
  { k4 with history := k4.history ++ [.segment W ∅ ∅], pc := Function.update k4.pc W none }

theorem writer_code : sharedFlag.body W = some [store stage v31, ini] := by
  simp [OneShotFlag.body, sharedFlag, OneShotFlag.staged, store, ini, putT, stage, word]

theorem shared_run : Run sharedLaunch k0 [.agent W, .agent W, .agent W, .agent W, .agent W] k5 := by
  have s1 : step sharedLaunch k0 (.agent W) k1 := by
    have := step.segment (l := sharedLaunch) (s := k0) (a := W) (pc := [store stage v31, ini])
      (by simp [k0, Launch.initial, launch, writer_code]) rfl rfl (by simp [launch, idleSegment]) rfl
    convert this using 1
  have s2 : step sharedLaunch k1 (.agent W) k2 := by
    have fg : FireGroup sharedLaunch W k1.toMachine [stx]
        ⟨writes.put exampleState stage v31, k1.history ++ [.issued W stx], []⟩ [none] := by
      refine .cons ?_ ?_ ?_ (.store W stage .plain v31) (.nil _)
      · intro k p m h; simp [stx, Event.accesses] at h; obtain ⟨-, rfl, -⟩ := h
        exact ⟨by simp [stx, stage, Accessible, Agent.within, Agent.cta?], by simp [stage]⟩
      · intro k p m _ ⟨t, pos, _⟩
        simp [k1, k0, Launch.initial, Machine.trace, Occurrence.event?, Transfer.pending] at pos
      · rintro (⟨_, ho, _⟩ | ⟨_, _, ho, _⟩) <;> simp [k1, k0, Launch.initial] at ho
    have := step.fire (l := sharedLaunch) (s := k1) (a := W) (k := fun _ => [ini]) (by simp [k1])
      (by intro x hx; simp at hx; subst hx; simp [stx, Agent.within, Agent.cta?]) fg
    convert this using 1
  have s3 : step sharedLaunch k2 (.agent W) k3 := by
    have := step.segment (l := sharedLaunch) (s := k2) (a := W) (pc := [ini])
      (by simp [k2]) rfl rfl (by simp [launch, idleSegment]) rfl
    convert this using 1
  have s4 : step sharedLaunch k3 (.agent W) k4 := by
    have fg : FireGroup sharedLaunch W k3.toMachine [inx] ⟨k3.mem, k3.history ++ [.issued W inx], [o]⟩ [none] := by
      refine .cons ?_ ?_ ?_ ?_ (.nil _)
      · intro k p m h; simp [inx, Event.accesses, putT] at h
      · intro k p m h; simp [inx, Event.accesses, putT] at h
      · rintro (⟨_, ho, _⟩ | ⟨_, _, ho, _⟩) <;> simp [k3, k2] at ho
      · have := Fire.initiate (l := sharedLaunch) (s := k3.toMachine) W putT rfl
        simpa [k3, k2, k1, k0, Launch.initial, o, putT] using this
    have := step.fire (l := sharedLaunch) (s := k3) (a := W) (k := fun _ => []) (by simp [k3])
      (by intro x hx; simp at hx; subst hx; simp [inx, Agent.within, Agent.cta?]) fg
    convert this using 1
  have s5 : step sharedLaunch k4 (.agent W) k5 := by
    have := step.segment (l := sharedLaunch) (s := k4) (a := W) (pc := [])
      (by simp [k4]) rfl rfl (by simp [launch, idleSegment]) rfl
    convert this using 1
  exact .cons s1 (.cons s2 (.cons s3 (.cons s4 (.cons s5 (.nil _)))))

/-- After the writer returns, only `.rank 1` has a cursor, and it holds no thread of `c0`. -/
theorem dead_stage : ¬ stage.space.live k5.Running := by
  rintro ⟨t, a, g, run, hw⟩
  cases a with
  | rank r => simp [Agent.within, Agent.rankOf, c0] at hw; subst hw
              simp [k5, k4, k3, k2, k1, k0, Launch.initial, launch, OneShotFlag.body, sharedFlag] at run
  | cta c => simp [Agent.within, Agent.cta?] at hw; subst hw; simp [k5] at run
  | group c g' => simp [Agent.within] at hw; obtain ⟨rfl, rfl⟩ := hw
                  simp [k5, k4, k3, k2, k1, k0, Launch.initial, launch, OneShotFlag.body, sharedFlag] at run
  | thread c g' t' => simp [Agent.within] at hw; obtain ⟨rfl, rfl, rfl⟩ := hw
                      simp [k5, k4, k3, k2, k1, k0, Launch.initial, launch, OneShotFlag.body, sharedFlag] at run

/-- Dropping `stagedGlobal` makes the theorem false: every other premise holds, and a
five-step run of the writer reaches a `Fault`, so no postcondition is an `Outcome`. -/
theorem staged_shared_refutes :
    SoundLaunch sharedLaunch ∧ (StagedGlobal → sharedFlag.Valid sharedLaunch exampleState) ∧
      ¬ StagedGlobal ∧ ∀ post, ¬ Outcome sharedLaunch exampleState post :=
  ⟨shared_sound, shared_valid_but_staged.1, shared_valid_but_staged.2, fun _ h =>
    h.safety.2.2 _ _ shared_run (.inr ⟨o, by simp [k5, k4], .inr (.inl ⟨.load, stage, .plain,
      by simp [o, Event.accesses, putT], dead_stage⟩)⟩)⟩

end SharedStaging

#axiomsClean OneShotFlag.oneShotFlag_correct
#axiomsClean staged_shared_refutes
#axiomsClean flag_outcome
#axiomsClean gpu_scope_not_valid
#print_trust_assumptions OneShotFlag.oneShotFlag_correct
#print_trust_assumptions flag_outcome
#print_trust_assumptions staged_shared_refutes

end VeriTile.Tests.OneShotFlag
