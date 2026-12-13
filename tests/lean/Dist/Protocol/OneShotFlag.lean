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
   memory every other premise holds, yet a run reaches a `Fault`.
4. `Valid.visible` is needed (the ticket's negative example, must-fail): with a
   GPU-scoped reader on another rank every other premise holds, yet a run races. -/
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

/-- The one-shot flag codes touch no phase or rendezvous counter, so `launch_rosters` applies. -/
theorem body_barrierFree {f : OneShotFlag} {a : Agent} {entry : List Instr}
    (hb : f.body a = some entry) : BarrierFreeCode entry := by
  unfold OneShotFlag.body at hb
  split at hb
  · cases hb; cases f.publish <;>
      simp [BarrierFreeCode, store, signal, touchesBarrier, barrierCounter]
  · split at hb
    · cases hb; simp [BarrierFreeCode, wait, touchesBarrier, barrierCounter]
    · cases hb

/-! ### A reader whose wait scope does not cover the writer races

The ticket's negative example as a must-fail run. The rank-1 reader acquires at GPU
scope, which does not cover the rank-0 writer. Every other premise holds; the reader
passes its wait once the flag is set, and its load of the chunk cell is not ordered
after the writer's store, so `DataRace`, `¬ DRF` and no `Outcome`. -/
section GpuScope
open VeriTile.Triton (MemCell)
open private bumpMem from VeriTile.Dist.Exec

def gw (n : Nat) : Addr := ⟨.global 1, "protocol", n⟩
def gv : MemCell := .of .nat 31

/-- Direct publication on rank 0; the rank-1 reader acquires at GPU scope only. -/
def gpuFlag : OneShotFlag where
  writer := .rank 0
  readers := [.rank 1]
  flag := gw 0
  chunk := [(gw 1, gv)]
  receipt _ p := gw (p.offset + 2)
  publish := .direct
  release := .atomic .sys .release
  acquire := .atomic .gpu .acquire

abbrev gpuLaunch := launch (exampleEnv writes) gpuFlag.body
abbrev GW : Agent := .rank 0
abbrev GR : Agent := .rank 1

def gBump : Bump := ⟨.word (gw 0), .set, 1, .atomic .sys .release⟩
def gSig : Instr := .emit (.bump gBump) .noValue
def gCopy : Instr := .copy (gw 1) (gw 3)
def gSt : Emission := ⟨GW, .access .store (gw 1) .plain, .store gv⟩
def gRel : Emission := ⟨GW, .bump gBump, .noValue⟩
def gAcq : Emission := ⟨GR, .wait (.word (gw 0)) .eq 1 (.atomic .gpu .acquire), .noValue⟩
def gLd : Emission := ⟨GR, .access .load (gw 1) .plain, .noValue⟩
def gK : List (Option MemCell) → List Instr
  | [some v] => [store (gw 3) v]
  | _ => []

theorem gpu_writer_code : gpuFlag.body GW = some [store (gw 1) gv, gSig] := by
  simp [OneShotFlag.body, gpuFlag, gSig, gBump, signal]

theorem gpu_reader_code : gpuFlag.body GR = some [wait (.word (gw 0)) .eq 1 (.atomic .gpu .acquire), gCopy] := by
  simp [OneShotFlag.body, gpuFlag, gCopy, gw]

def g0 : Config (List Instr) := gpuLaunch.initial exampleState
def g1 : Config (List Instr) :=
  { g0 with history := [.segment GW ∅ ∅], pc := Function.update g0.pc GW (some (.waiting gSt [] fun _ => [gSig])) }
def g2 : Config (List Instr) :=
  { mem := writes.put exampleState (gw 1) gv, history := g1.history ++ [.issued GW gSt], pending := []
    pc := Function.update g1.pc GW (some (.ready [gSig])) }
def g3 : Config (List Instr) :=
  { g2 with history := g2.history ++ [.segment GW ∅ ∅], pc := Function.update g2.pc GW (some (.waiting gRel [] fun _ => [])) }
def g4 : Config (List Instr) :=
  { mem := bumpMem writes g3.mem gBump 0, history := g3.history ++ [.issued GW gRel], pending := []
    pc := Function.update g3.pc GW (some (.ready [])) }
def g5 : Config (List Instr) :=
  { g4 with history := g4.history ++ [.segment GR ∅ ∅], pc := Function.update g4.pc GR (some (.waiting gAcq [] fun _ => [gCopy])) }
def g6 : Config (List Instr) :=
  { g5 with history := g5.history ++ [.issued GR gAcq], pc := Function.update g5.pc GR (some (.ready [gCopy])) }
def g7 : Config (List Instr) :=
  { g6 with history := g6.history ++ [.segment GR ∅ ∅], pc := Function.update g6.pc GR (some (.waiting gLd [] gK)) }
def g8 : Config (List Instr) :=
  { g7 with
    history := g7.history ++ [.issued GR gLd]
    pc := Function.update g7.pc GR (some (.ready (gK [some (g7.mem.cell (gw 1))]))) }

def gHist : History :=
  [.segment GW ∅ ∅, .issued GW gSt, .segment GW ∅ ∅, .issued GW gRel,
   .segment GR ∅ ∅, .issued GR gAcq, .segment GR ∅ ∅, .issued GR gLd]

theorem g8_history : g8.history = gHist := rfl

theorem gpu_run : Run gpuLaunch g0 [.agent GW, .agent GW, .agent GW, .agent GW,
    .agent GR, .agent GR, .agent GR, .agent GR] g8 := by
  have s1 : step gpuLaunch g0 (.agent GW) g1 := by
    have := step.segment (l := gpuLaunch) (s := g0) (a := GW) (pc := [store (gw 1) gv, gSig])
      (by simp [g0, Launch.initial, launch, gpu_writer_code]) rfl rfl (by simp [launch, idleSegment]) rfl
    convert this using 1
  have s2 : step gpuLaunch g1 (.agent GW) g2 := by
    have fg : FireGroup gpuLaunch GW g1.toMachine [gSt]
        ⟨writes.put exampleState (gw 1) gv, g1.history ++ [.issued GW gSt], []⟩ [none] := by
      refine .cons ?_ ?_ ?_ (.store GW (gw 1) .plain gv) (.nil _)
      · intro k p m h; simp [gSt, Event.accesses] at h; obtain ⟨-, rfl, -⟩ := h
        simp [gw, AccessibleAt, Accessible, launch, exampleEnv]
      · intro k p m _ ⟨t, pos, _⟩
        simp [g1, g0, Launch.initial, Machine.trace, Occurrence.event?, Transfer.pending, gSt] at pos
      · rintro (⟨_, ho, _⟩ | ⟨_, _, ho, _⟩) <;> simp [g1, g0, Launch.initial] at ho
    have := step.fire (l := gpuLaunch) (s := g1) (a := GW) (k := fun _ => [gSig]) (by simp [g1])
      (by intro x hx; simp at hx; subst hx; simp [gSt, Agent.within, Agent.rankOf]) fg
    convert this using 1
  have s3 : step gpuLaunch g2 (.agent GW) g3 := by
    have := step.segment (l := gpuLaunch) (s := g2) (a := GW) (pc := [gSig])
      (by simp [g2]) rfl rfl (by simp [launch, idleSegment]) rfl
    convert this using 1
  have s4 : step gpuLaunch g3 (.agent GW) g4 := by
    have fg : FireGroup gpuLaunch GW g3.toMachine [gRel]
        ⟨bumpMem writes g3.mem gBump 0, g3.history ++ [.issued GW gRel], []⟩ [none] := by
      refine .cons ?_ ?_ ?_ (.bump GW gBump 0 (fun h => by cases h)) (.nil _)
      · intro k p m h; simp [gRel, gBump, Event.accesses, Bump.accesses] at h
        obtain ⟨-, rfl, -⟩ := h
        simp [gw, AccessibleAt, Accessible, launch, exampleEnv]
      · intro k p m _ ⟨t, pos, _⟩
        simp [g3, g2, g1, g0, Launch.initial, Machine.trace, Occurrence.event?, Transfer.pending, gSt, gRel] at pos
      · rintro (⟨_, ho, _⟩ | ⟨_, _, ho, _⟩) <;> simp [g3, g2] at ho
    have := step.fire (l := gpuLaunch) (s := g3) (a := GW) (k := fun _ => []) (by simp [g3])
      (by intro x hx; simp at hx; subst hx; simp [gRel, Agent.within, Agent.rankOf]) fg
    convert this using 1
  have s5 : step gpuLaunch g4 (.agent GR) g5 := by
    have := step.segment (l := gpuLaunch) (s := g4) (a := GR) (pc := [wait (.word (gw 0)) .eq 1 (.atomic .gpu .acquire), gCopy])
      (by simp [g4, g3, g2, g1, g0, Launch.initial, launch, gpu_reader_code]) rfl rfl (by simp [launch, idleSegment]) rfl
    convert this using 1
  have s6 : step gpuLaunch g5 (.agent GR) g6 := by
    have fg : FireGroup gpuLaunch GR g5.toMachine [gAcq]
        ⟨g5.mem, g5.history ++ [.issued GR gAcq], g5.pending⟩ [some (.of .nat 1)] := by
      refine .cons ?_ ?_ ?_ (.wait GR (.word (gw 0)) .eq 1 (.atomic .gpu .acquire) 1 ?_ (by simp [Cmp.holds])) (.nil _)
      · intro k p m h; simp [gAcq, Event.accesses] at h; obtain ⟨-, rfl, -⟩ := h
        simp [gw, AccessibleAt, Accessible, launch, exampleEnv]
      · intro k p m _ ⟨t, pos, _⟩
        simp [g5, g4, g3, g2, g1, g0, Launch.initial, Machine.trace, Occurrence.event?, Transfer.pending, gSt, gRel, gAcq] at pos
      · rintro (⟨_, ho, _⟩ | ⟨_, _, ho, _⟩) <;> simp [g5, g4] at ho
      · rfl
    have := step.fire (l := gpuLaunch) (s := g5) (a := GR) (k := fun _ => [gCopy]) (by simp [g5])
      (by intro x hx; simp at hx; subst hx; simp [gAcq, Agent.within, Agent.rankOf]) fg
    convert this using 1
  have s7 : step gpuLaunch g6 (.agent GR) g7 := by
    have := step.segment (l := gpuLaunch) (s := g6) (a := GR) (pc := [gCopy])
      (by simp [g6]) rfl rfl (by simp [launch, idleSegment]) rfl
    convert this using 1
  have s8 : step gpuLaunch g7 (.agent GR) g8 := by
    have fg : FireGroup gpuLaunch GR g7.toMachine [gLd]
        ⟨g7.mem, g7.history ++ [.issued GR gLd], g7.pending⟩ [some (g7.mem.cell (gw 1))] := by
      refine .cons ?_ ?_ ?_ (.load GR (gw 1) .plain) (.nil _)
      · intro k p m h; simp [gLd, Event.accesses] at h; obtain ⟨-, rfl, -⟩ := h
        simp [gw, AccessibleAt, Accessible, launch, exampleEnv]
      · intro k p m _ ⟨t, pos, _⟩
        simp [g7, g6, g5, g4, g3, g2, g1, g0, Launch.initial, Machine.trace, Occurrence.event?, Transfer.pending, gSt, gRel, gAcq, gLd] at pos
      · rintro (⟨_, ho, _⟩ | ⟨_, _, ho, _⟩) <;> simp [g7, g6, g5, g4] at ho
    have := step.fire (l := gpuLaunch) (s := g7) (a := GR) (k := gK) (by simp [g7])
      (by intro x hx; simp at hx; subst hx; simp [gLd, Agent.within, Agent.rankOf]) fg
    convert this using 1
  exact .cons s1 (.cons s2 (.cons s3 (.cons s4 (.cons s5 (.cons s6 (.cons s7 (.cons s8 (.nil _))))))))

theorem gHist_low {k : Nat} {x : Occurrence} (hk : k ≤ 3) (hx : gHist[k]? = some x) :
    x = .segment GW ∅ ∅ ∨ x = .issued GW gSt ∨ x = .issued GW gRel := by
  interval_cases k <;> simp [gHist] at hx <;> simp [← hx]

theorem gHist_high {j : Nat} {y : Occurrence} (hj : 4 ≤ j) (hy : gHist[j]? = some y) :
    y = .segment GR ∅ ∅ ∨ y = .issued GR gAcq ∨ y = .issued GR gLd := by
  have : j < 8 := by simpa [gHist] using (List.getElem?_eq_some_iff.mp hy).1
  interval_cases j <;> simp [gHist] at hy <;> simp [← hy]

/-- No happens-before edge leaves the writer's first four positions for the reader's. -/
theorem no_cross {p : Addr} {k j : Nat} (hk : k ≤ 3) (hj : 4 ≤ j) : ¬ DirectHB gpuLaunch gHist p k j := by
  rintro ⟨x, y, hx, hy, -, po | round | delivery | sync | count | m6 | quiet⟩
  · obtain ⟨a, ha, hb⟩ := po
    rcases gHist_low hk hx with rfl | rfl | rfl <;> rcases gHist_high hj hy with rfl | rfl | rfl <;>
      simp [Occurrence.program?] at ha hb <;> simp [← ha] at hb
  · obtain ⟨_, _, _, _, _, _, _, -, roster, -⟩ := round
    simp [launch, exampleEnv] at roster
  · obtain ⟨_, _, _, rfl⟩ := delivery
    rcases gHist_high hj hy with h | h | h <;> cases h
  · obtain ⟨a, b, c, m, ha, hb, rel, -, se⟩ := sync
    rcases gHist_low hk hx with rfl | rfl | rfl <;> rcases gHist_high hj hy with rfl | rfl | rfl <;>
      simp [Occurrence.event?] at ha hb <;> subst_vars <;>
      simp [SyncEdge, Event.releaseOf?, Event.acquireOf?, Mode.Pairs, Scope.covers, gSt, gRel, gAcq, gLd,
        gBump, Agent.rankOf] at se rel ⊢
  · obtain ⟨_, _, _, _, _, _, _, _, _, -, src, bump, -⟩ := count
    rw [hx] at src
    rcases gHist_low hk hx with rfl | rfl | rfl <;> simp [Occurrence.event?] at src <;>
      obtain ⟨rfl, rfl⟩ := src <;> simp [gSt, gRel, gBump, Event.bump?] at bump
  · obtain ⟨_, _, _, _, _, _, del, -⟩ := m6
    rw [hx] at del
    rcases gHist_low hk hx with rfl | rfl | rfl <;> simp at del
  · obtain ⟨_, _, _, _, _, _, _, _, del, -⟩ := quiet
    rw [hx] at del
    rcases gHist_low hk hx with rfl | rfl | rfl <;> simp at del

theorem hb_stays {p : Addr} {j : Nat} (h : HB gpuLaunch gHist p 1 j) : j ≤ 3 := by
  induction h with
  | single e => exact Nat.le_of_not_lt fun hj => no_cross (by decide) hj e
  | tail _ e ih => exact Nat.le_of_not_lt fun hj => no_cross ih hj e

/-- The writer's store at position 1 and the reader's load at position 7 race on the chunk cell. -/
theorem gpu_race : DataRace gpuLaunch gHist :=
  ⟨1, 7, _, _, gw 1, .store, .load, .plain, .plain, by decide, rfl, rfl,
    by simp [Occurrence.access, gSt, Event.accesses], by simp [Occurrence.access, gLd, Event.accesses],
    Or.inl rfl, by simp [Mode.AtomicFor], fun h => by have := hb_stays h; omega⟩

theorem gpu_sound : SoundLaunch gpuLaunch :=
  launch_sound _ _ (by
    intro a c active hc
    simp only [OneShotFlag.body] at active
    split at active
    · rename_i he; subst a; cases hc
    · split at active
      · rename_i hm; simp [gpuFlag] at hm; subst a; cases hc
      · cases active) (launch_rosters _ _ fun _ _ h => body_barrierFree h)

/-- `Valid.visible` for `gpuFlag`. -/
def GpuVisible : Prop :=
  ∀ a ∈ gpuFlag.readers, ∀ p ∈ gpuFlag.chunk.map Prod.fst,
    Mode.Pairs gpuLaunch.reach p gpuFlag.writer a gpuFlag.release gpuFlag.acquire

theorem gpu_valid_but_visible : (GpuVisible → gpuFlag.Valid gpuLaunch exampleState) ∧ ¬ GpuVisible := by
  refine ⟨fun g => ?_, fun g => Nat.noConfusion (g (.rank 1) (by decide) (gw 1) (by decide)).2.2.2⟩
  constructor
  · decide
  · decide
  · decide
  · intro h; cases h
  · decide
  · rfl
  · decide
  · decide
  · exact g
  · intro _ h; cases h

/-- The ticket's negative example, must-fail: every premise but `visible` holds, and a run in which
the GPU-scoped reader passes its wait and loads the chunk cell races with the writer's store. -/
theorem gpu_scope_races :
    SoundLaunch gpuLaunch ∧ (GpuVisible → gpuFlag.Valid gpuLaunch exampleState) ∧ ¬ GpuVisible ∧
      (∃ sched final, Run gpuLaunch (gpuLaunch.initial exampleState) sched final ∧
        DataRace gpuLaunch final.history) ∧
      ¬ DRF gpuLaunch exampleState ∧ ∀ post, ¬ Outcome gpuLaunch exampleState post :=
  have race : ∃ sched final, Run gpuLaunch (gpuLaunch.initial exampleState) sched final ∧
      DataRace gpuLaunch final.history := ⟨_, g8, gpu_run, g8_history ▸ gpu_race⟩
  have notDRF : ¬ DRF gpuLaunch exampleState := fun d =>
    let ⟨_, _, run, r⟩ := race; d _ _ run r
  ⟨gpu_sound, gpu_valid_but_visible.1, gpu_valid_but_visible.2, race, notDRF,
    fun _ h => notDRF h.safety.2.1⟩

end GpuScope

#axiomsClean OneShotFlag.oneShotFlag_correct
#axiomsClean staged_shared_refutes
#axiomsClean flag_outcome
#axiomsClean gpu_scope_not_valid
#axiomsClean gpu_scope_races
#print_trust_assumptions OneShotFlag.oneShotFlag_correct
#print_trust_assumptions flag_outcome
#print_trust_assumptions staged_shared_refutes
#print_trust_assumptions gpu_scope_races

end VeriTile.Tests.OneShotFlag
