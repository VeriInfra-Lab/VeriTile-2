import VeriTile.Dist.Frontend.TritonExt.WarpPrefixPremise
import VeriTile.Dist.HB
import VeriTile.Meta.StatementAudit

/-! Witnesses and negative examples for `#1137` milestone c0
(`VeriTile.Dist.Frontend.TritonExt.WarpPrefixPremise`, owner decision list cm, option c1′):

1. Non-vacuous 32-lane inclusive-prefix witnesses on distinct nonzero inputs
   (`1, 2, ..., 32`) for exact `Int`, wrapping `BitVec 32`, and partial-warp `len = 5`.
2. Negative example 1 (`wrong_premise_breaks_prefix`, `without_premise_not_unique`):
   a wrong shuffle value oracle breaks the inclusive-prefix conclusion, and without
   `CudaShflUpPremise` the loop does not determine a unique output.
3. Negative example 2 (`nonuniform_control_breaks_prefix`):
   non-uniform warp control flow breaks the conclusion even when `CudaShflUpPremise` holds.
4. Negative example 3 (`shuffle_no_memory_ordering_race`, `shuffle_no_memory_ordering_not_drf`,
   plus concrete `DistState` instantiation `shuffle_no_memory_ordering_not_drf_concrete`):
   a hand-written 1-CTA, 2-lane (`thread cta 0 0` and `thread cta 0 1`) launch in
   `VeriTile.Dist` where lane 0 stores to a shared cell, both lanes perform a warp
   shuffle (emitting no synchronization event, per M7 / option c1′), and lane 1 loads
   the shared cell — proving `DataRace` and `¬ DRF` (a shuffle gives no memory ordering
   between lanes). -/

namespace VeriTile.Tests.WarpPrefixPremise
open VeriTile.Dist VeriTile.Triton
open VeriTile.Dist.Frontend.TritonExt.WarpPrefix
open VeriTile.Dist.Frontend.TritonExt.WarpPrefixPremise

/-! ### 1. Non-vacuous concrete 32-lane witnesses -/

/-- Distinct nonzero 32-lane `Int` input vector: lane `l` holds `l + 1`. -/
def init32 : WarpVec Int := fun l => (l.val : Int) + 1

/-- Distinct nonzero 32-lane `BitVec 32` input vector: lane `l` holds `(l + 1)#32`. -/
def init32BV : WarpVec (BitVec 32) := fun l => BitVec.ofNat 32 (l.val + 1)

private instance : AddCommMonoid (BitVec 32) where
  add := BitVec.add
  zero := 0#32
  add_assoc := BitVec.add_assoc
  zero_add := BitVec.zero_add
  add_zero := BitVec.add_zero
  add_comm := BitVec.add_comm
  nsmul := nsmulRec

private theorem inclusivePrefix_init32_values :
    inclusivePrefix init32 ⟨0, by omega⟩ = 1 ∧
    inclusivePrefix init32 ⟨1, by omega⟩ = 3 ∧
    inclusivePrefix init32 ⟨4, by omega⟩ = 15 ∧
    inclusivePrefix init32 ⟨31, by omega⟩ = 528 := by
  refine ⟨by decide, by decide, by decide, by decide⟩

private theorem inclusivePrefix_init32BV_last :
    inclusivePrefix init32BV ⟨31, by omega⟩ = BitVec.ofNat 32 528 := by
  decide

/-- Concrete 32-lane `Int` witness instantiating `warpPrefix_fullWarp_loopRun` and
`warpPrefix_fullWarp_unrollRun` on `init32 = [1, 2, ..., 32]`. -/
theorem fullWarp_int_witness :
    ∃ out : WarpVec Int,
      LoopRun (min (32 * 2 : Int) 32) (warpStep exactShflUp allActive) 1 init32 out ∧
      UnrollRun (min (32 * 2 : Int) 32) (warpStep exactShflUp allActive) unrollFuel 1 init32 out ∧
      out ⟨0, by omega⟩ = 1 ∧ out ⟨1, by omega⟩ = 3 ∧ out ⟨31, by omega⟩ = 528 := by
  obtain ⟨out, hUnroll⟩ := warpPrefix_unrollRun_exists 32 exactShflUp allActive init32
  have hLoop := (sourceLoop (32 * 2) (warpStep exactShflUp allActive) init32 out).mpr hUnroll
  have hAll := warpPrefix_fullWarp_loopRun 32 (by omega) exactShflUp allActive init32 out
    (allActive_satisfies_uniform _) (exactShflUp_satisfies_premise _) hLoop
  obtain ⟨h0, h1, _, h31⟩ := inclusivePrefix_init32_values
  exact ⟨out, hLoop, hUnroll, by rw [hAll, h0], by rw [hAll, h1], by rw [hAll, h31]⟩

/-- Concrete 32-lane `BitVec 32` witness (wrapping 32-bit `i32` arithmetic). -/
theorem fullWarp_bitvec32_witness :
    ∃ out : WarpVec (BitVec 32),
      UnrollRun (min (32 * 2 : Int) 32) (warpStep exactShflUp allActive) unrollFuel 1 init32BV out ∧
      out ⟨31, by omega⟩ = BitVec.ofNat 32 528 := by
  obtain ⟨out, hUnroll⟩ := warpPrefix_unrollRun_exists 32 exactShflUp allActive init32BV
  have hAll := warpPrefix_fullWarp_unrollRun 32 (by omega) exactShflUp allActive init32BV out
    (allActive_satisfies_uniform _) (exactShflUp_satisfies_premise _) hUnroll
  exact ⟨out, hUnroll, by rw [hAll, inclusivePrefix_init32BV_last]⟩

/-- Concrete partial-warp (`len = 5`) witness instantiating
`warpPrefix_unrollRun_inclusivePrefix` on lanes `0..4`. -/
theorem partialWarp_len5_witness :
    ∃ out : WarpVec Int,
      UnrollRun (min (5 * 2 : Int) 32) (warpStep exactShflUp allActive) unrollFuel 1 init32 out ∧
      out ⟨4, by omega⟩ = 15 := by
  obtain ⟨out, hUnroll⟩ := warpPrefix_unrollRun_exists 5 exactShflUp allActive init32
  have hEq := warpPrefix_unrollRun_inclusivePrefix 5 exactShflUp allActive init32 out
    (allActive_satisfies_uniform _) (exactShflUp_satisfies_premise _) hUnroll
    ⟨4, by omega⟩ (by decide)
  obtain ⟨_, _, h4, _⟩ := inclusivePrefix_init32_values
  exact ⟨out, hUnroll, by rw [hEq, h4]⟩

/-! ### 2. Negative example 1: wrong premise value breaks the conclusion -/

/-- A wrong shuffle oracle that always returns `0` (violates `CudaShflUpPremise`). -/
def zeroOracle : Nat → WarpVec Int → Fin 32 → Int := fun _ _ _ => 0

private theorem zeroOracle_preserves_init :
    ∀ (i : Nat), warpStep zeroOracle allActive i init32 init32 := by
  intro i l
  simp [allActive, zeroOracle]

private theorem zeroOracle_run :
    UnrollRun (min (32 * 2 : Int) 32) (warpStep zeroOracle allActive) unrollFuel 1 init32 init32 := by
  exact
    .next (by decide) (zeroOracle_preserves_init 1)
    (.next (by decide) (zeroOracle_preserves_init 2)
    (.next (by decide) (zeroOracle_preserves_init 4)
    (.next (by decide) (zeroOracle_preserves_init 8)
    (.next (by decide) (zeroOracle_preserves_init 16)
    .exhausted))))

/-- Negative example (acceptance criterion): replacing `CudaShflUpPremise` with a
wrong shuffle oracle (`zeroOracle`) produces a valid 32-lane `LoopRun` and `UnrollRun`
whose outputs disagree with `inclusivePrefix init32` (`2 ≠ 3` at lane 1, `32 ≠ 528` at lane 31). -/
theorem wrong_premise_breaks_prefix :
    ∃ out : WarpVec Int,
      LoopRun (min (32 * 2 : Int) 32) (warpStep zeroOracle allActive) 1 init32 out ∧
      UnrollRun (min (32 * 2 : Int) 32) (warpStep zeroOracle allActive) unrollFuel 1 init32 out ∧
      out ⟨1, by omega⟩ ≠ inclusivePrefix init32 ⟨1, by omega⟩ ∧
      out ⟨31, by omega⟩ ≠ inclusivePrefix init32 ⟨31, by omega⟩ := by
  have hLoop := (sourceLoop (32 * 2) (warpStep zeroOracle allActive) init32 init32).mpr zeroOracle_run
  obtain ⟨_, h1, _, h31⟩ := inclusivePrefix_init32_values
  refine ⟨init32, hLoop, zeroOracle_run, ?_, ?_⟩
  · rw [h1]; decide
  · rw [h31]; decide

/-- Without `CudaShflUpPremise`, two valid `LoopRun`s from the same `init32` under
different value oracles produce distinct outputs (`528 ≠ 32` at lane 31). -/
theorem without_premise_not_unique :
    ∃ (o1 o2 : Nat → WarpVec Int → Fin 32 → Int) (out1 out2 : WarpVec Int),
      LoopRun (min (32 * 2 : Int) 32) (warpStep o1 allActive) 1 init32 out1 ∧
      LoopRun (min (32 * 2 : Int) 32) (warpStep o2 allActive) 1 init32 out2 ∧
      out1 ⟨31, by omega⟩ ≠ out2 ⟨31, by omega⟩ := by
  obtain ⟨out1, hLoop1, _, _, _, h31_1⟩ := fullWarp_int_witness
  obtain ⟨out2, hLoop2, _, _, h31_2⟩ := wrong_premise_breaks_prefix
  refine ⟨exactShflUp, zeroOracle, out1, out2, hLoop1, hLoop2, ?_⟩
  obtain ⟨_, _, _, h31⟩ := inclusivePrefix_init32_values
  intro heq
  rw [h31_1, ← h31] at heq
  exact h31_2 heq.symm

/-! ### 3. Negative example 2: non-uniform warp control flow breaks the conclusion -/

/-- Non-uniform participation mask: lane 1 skips stride `i = 1`, while all other
lanes and strides participate. -/
def divergentActive : Nat → Fin 32 → Bool :=
  fun i l => !(decide (i = 1 ∧ l.val = 1))

/-- Negative example (requirement 2): even when `CudaShflUpPremise` holds (`exactShflUp`),
non-uniform warp control flow (`divergentActive`) yields a valid `LoopRun` and `UnrollRun`
whose lane 1 output disagrees with `inclusivePrefix init32 ⟨1, _⟩` (`2 ≠ 3`). -/
theorem nonuniform_control_breaks_prefix :
    ∃ out : WarpVec Int,
      LoopRun (min (32 * 2 : Int) 32) (warpStep exactShflUp divergentActive) 1 init32 out ∧
      UnrollRun (min (32 * 2 : Int) 32) (warpStep exactShflUp divergentActive) unrollFuel 1 init32 out ∧
      out ⟨1, by omega⟩ ≠ inclusivePrefix init32 ⟨1, by omega⟩ := by
  let s1 := evalWarpStep exactShflUp divergentActive 1 init32
  let s2 := evalWarpStep exactShflUp divergentActive 2 s1
  let s4 := evalWarpStep exactShflUp divergentActive 4 s2
  let s8 := evalWarpStep exactShflUp divergentActive 8 s4
  let s16 := evalWarpStep exactShflUp divergentActive 16 s8
  have hUnroll :
      UnrollRun (min (32 * 2 : Int) 32) (warpStep exactShflUp divergentActive) unrollFuel 1 init32 s16 :=
    .next (by decide) (fun _ => rfl)
    (.next (by decide) (fun _ => rfl)
    (.next (by decide) (fun _ => rfl)
    (.next (by decide) (fun _ => rfl)
    (.next (by decide) (fun _ => rfl)
    .exhausted))))
  have hLoop := (sourceLoop (32 * 2) (warpStep exactShflUp divergentActive) init32 s16).mpr hUnroll
  have hVal : s16 ⟨1, by omega⟩ = 2 := by
    simp [s16, s8, s4, s2, s1, evalWarpStep, divergentActive, init32]
  obtain ⟨_, h1, _, _⟩ := inclusivePrefix_init32_values
  refine ⟨s16, hLoop, hUnroll, ?_⟩
  rw [hVal, h1]
  decide

/-! ### 4. Negative example 3: warp shuffle yields no memory ordering between lanes -/

private def warpCta : Cta := ⟨0, [0]⟩
private def laneAgent (t : Fin 2) : Agent := .thread warpCta 0 t.val
private def sharedCell : Addr := ⟨.shared warpCta, "smem", 0⟩

private def laneStoreSeg (w : CellWrites) : Segment where
  agent := laneAgent 0
  run s := some (w.put s sharedCell (.of .nat 42))
  reads _ := ∅
  writes _ := {sharedCell}

private def laneLoadSeg : Segment where
  agent := laneAgent 1
  run := some
  reads _ := {sharedCell}
  writes _ := ∅

private def idleSeg (a : Agent) : Segment where
  agent := a
  run := some
  reads _ := ∅
  writes _ := ∅

/-- Two-phase thread PC modelling a shuffle with no emitted synchronization event
(M7 / option c1′): lane 0 stores to `sharedCell` before its shuffle; lane 1 loads
from `sharedCell` after its shuffle. Because the shuffle emits no event, both
lanes' segments carry no cross-lane `HB` edge. -/
inductive ShufflePC where
  | preShuffle
  | postShuffle
  deriving DecidableEq

private def lane0Prog (w : CellWrites) : AgentProgram ShufflePC where
  segment
    | .preShuffle => laneStoreSeg w
    | .postShuffle => idleSeg (laneAgent 0)
  next _ _ := .finish

private def lane1Prog : AgentProgram ShufflePC where
  segment
    | .preShuffle => idleSeg (laneAgent 1)
    | .postShuffle => laneLoadSeg
  next _ _ := .finish

private def dummyProg (a : Agent) : AgentProgram ShufflePC where
  segment _ := idleSeg a
  next _ _ := .finish

/-- Hand-written 1-CTA, 2-lane launch in `VeriTile.Dist`: lane 0 performs a plain
store to `sharedCell` and executes an event-free shuffle; lane 1 executes an
event-free shuffle and performs a plain load from `sharedCell`. -/
def shuffleRaceLaunch (w : CellWrites) : Launch ShufflePC where
  program
    | .thread ⟨0, [0]⟩ 0 0 => lane0Prog w
    | .thread ⟨0, [0]⟩ 0 1 => lane1Prog
    | a => dummyProg a
  start
    | .thread ⟨0, [0]⟩ 0 0 => some .preShuffle
    | .thread ⟨0, [0]⟩ 0 1 => some .postShuffle
    | _ => none
  symm := fun _ => Bool.false
  reach := .global
  gridRank _ := 1
  abstractInitial _ := 0
  roster _ := none
  cells := w

private theorem sharedCell_accessible (t : Fin 2) :
    AccessibleAt (fun _ => Bool.false) (laneAgent t) sharedCell := by
  refine ⟨?_, trivial⟩
  fin_cases t <;> simp [Accessible, Agent.within, Agent.cta?, laneAgent, sharedCell, warpCta]

private theorem no_inFlight_empty (p : Addr) : ¬ InFlight [] p := by
  rintro ⟨t, hpos, _⟩
  change 0 < ([] : Trace).countP _ - ([] : Trace).countP _ at hpos
  simp at hpos

/-- Negative example (requirement 3): a warp shuffle emits no synchronization event
and creates no `HB` edge between lanes of a warp, so a plain store by lane 0 followed
by an event-free shuffle and a plain load by lane 1 forms a reachable `DataRace`. -/
theorem shuffle_no_memory_ordering_race (w : CellWrites) (mem : DistState) :
    ∃ cs f, Run (shuffleRaceLaunch w) ((shuffleRaceLaunch w).initial mem) cs f ∧
      DataRace (shuffleRaceLaunch w) f.history := by
  let l := shuffleRaceLaunch w
  let s0 := l.initial mem
  let s1 : Config ShufflePC := { s0 with
    mem := w.put s0.mem sharedCell (.of .nat 42)
    history := [.segment (laneAgent 0) ∅ {sharedCell}]
    pc := Function.update s0.pc (laneAgent 0) none }
  have step1 : step l s0 (.agent (laneAgent 0)) s1 :=
    step.segment (a := laneAgent 0) (pc := .preShuffle) (seg := laneStoreSeg w)
      rfl rfl rfl (by
        intro p hp
        simp [laneStoreSeg] at hp
        subst p
        exact ⟨sharedCell_accessible 0, no_inFlight_empty _⟩) rfl
  let s2 : Config ShufflePC := { s1 with
    history := [.segment (laneAgent 0) ∅ {sharedCell}, .segment (laneAgent 1) {sharedCell} ∅]
    pc := Function.update s1.pc (laneAgent 1) none }
  have step2 : step l s1 (.agent (laneAgent 1)) s2 :=
    step.segment (a := laneAgent 1) (pc := .postShuffle) (seg := laneLoadSeg)
      (by simp [s1, s0, l, Launch.initial, shuffleRaceLaunch, laneAgent, warpCta]) rfl rfl (by
        intro p hp
        simp [laneLoadSeg] at hp
        subst p
        refine ⟨sharedCell_accessible 1, ?_⟩
        simpa [s1, Machine.trace, Occurrence.event?] using no_inFlight_empty sharedCell) rfl
  have unordered : ¬ HB l s2.history sharedCell 0 1 := by
    intro hb
    cases hb with
    | tail first last =>
      have h1 := HB.lt first
      have h2 := HB.lt (Relation.TransGen.single last)
      omega
    | single e =>
      obtain ⟨x, y, hx, hy, _, po | round | delivery | sync | count⟩ := e
      all_goals simp [s2] at hx hy; subst x; subst y
      · obtain ⟨a, ha1, ha2⟩ := po
        simp [Occurrence.program?] at ha1 ha2
        have : laneAgent 0 = laneAgent 1 := ha1.trans ha2.symm
        exact absurd this (by decide)
      · obtain ⟨_, _, _, _, _, _, _, _, _, _, _, _, _, _, _, hsrc, _⟩ := round
        simp [s2, Occurrence.event?] at hsrc
      · obtain ⟨_, _, hsrc, _⟩ := delivery
        simp [Occurrence.event?] at hsrc
      · obtain ⟨_, _, _, _, hsrc, _⟩ := sync
        simp [Occurrence.event?] at hsrc
      · obtain ⟨_, _, _, _, _, _, _, _, _, _, hsrc, _⟩ := count
        simp [s2, Occurrence.event?] at hsrc
  refine ⟨[.agent (laneAgent 0), .agent (laneAgent 1)], s2,
    .cons step1 (.cons step2 (.nil _)), ?_⟩
  exact ⟨0, 1, .segment (laneAgent 0) ∅ {sharedCell}, .segment (laneAgent 1) {sharedCell} ∅,
    sharedCell, .store, .load, .plain, .plain, by decide, rfl, rfl,
    by simp [Occurrence.access], by simp [Occurrence.access], Or.inl rfl,
    by simp [Mode.AtomicFor], unordered⟩

/-- The 2-lane store/shuffle/load launch is not DRF. -/
theorem shuffle_no_memory_ordering_not_drf (w : CellWrites) (mem : DistState) :
    ¬ DRF (shuffleRaceLaunch w) mem := by
  obtain ⟨cs, f, run, race⟩ := shuffle_no_memory_ordering_race w mem
  exact fun safe => safe cs f run race

private def canonicalWrites : CellWrites where
  put := DistState.putCell
  read_same := DistState.cell_putCell
  read_other := fun s p q v h => DistState.cell_putCell_ne s h v
  local_frame := by intro s p v a; cases a <;> rfl
  commute := fun s p q u v h => DistState.putCell_commute s h u v

private def emptyDistState : DistState :=
  ⟨1, fun _ => .of .nat 0, fun _ => ⟨fun _ _ _ => none, fun _ _ => 0, fun _ => 1⟩⟩

/-- Concrete non-vacuous instantiation on `DistState.putCell` and `emptyDistState`. -/
theorem shuffle_no_memory_ordering_not_drf_concrete :
    ¬ DRF (shuffleRaceLaunch canonicalWrites) emptyDistState :=
  shuffle_no_memory_ordering_not_drf canonicalWrites emptyDistState

/-! ### 5. Axiom audits -/

#axiomsClean warpStep_windowSum
#axiomsClean warpPrefix_loopRun_inclusivePrefix
#axiomsClean warpPrefix_unrollRun_inclusivePrefix
#axiomsClean warpPrefix_fullWarp_loopRun
#axiomsClean warpPrefix_fullWarp_unrollRun
#axiomsClean warpPrefix_unrollRun_exists
#axiomsClean warpPrefix_loopRun_exists
#axiomsClean fullWarp_int_witness
#axiomsClean fullWarp_bitvec32_witness
#axiomsClean partialWarp_len5_witness
#axiomsClean wrong_premise_breaks_prefix
#axiomsClean without_premise_not_unique
#axiomsClean nonuniform_control_breaks_prefix
#axiomsClean shuffle_no_memory_ordering_race
#axiomsClean shuffle_no_memory_ordering_not_drf
#axiomsClean shuffle_no_memory_ordering_not_drf_concrete

end VeriTile.Tests.WarpPrefixPremise
