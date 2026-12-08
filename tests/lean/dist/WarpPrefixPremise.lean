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
   `VeriTile.Dist` where lane 0 executes a plain store to `sharedCell` followed by an
   explicit zero-footprint shuffle segment (`shuffleSeg`), and lane 1 executes an explicit
   zero-footprint shuffle segment followed by a plain load of `sharedCell` (stepping between
   segments via the ordering-free W2 `Event.fence .plain`, which emits no synchronization edge
   and performs no memory access). The 6-step `Run` exercises both lanes' shuffle segments
   and proves `DataRace` and `¬ DRF` (a shuffle gives no memory ordering between lanes). -/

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

private def shuffleSeg (a : Agent) : Segment where
  agent := a
  run := some
  reads _ := ∅
  writes _ := ∅

private def idleSeg (a : Agent) : Segment where
  agent := a
  run := some
  reads _ := ∅
  writes _ := ∅

private def noOrderStep (a : Agent) : Emission :=
  ⟨a, .fence .plain, .noValue⟩

/-- Two-phase thread PC modelling an explicit zero-memory-footprint shuffle segment
between the store and load: lane 0 runs `.store` then `.shuffle`; lane 1 runs
`.shuffle` then `.load`. Because `VeriTile.Dist.Next` requires a nonempty emission to
advance to a second segment, the transition uses the ordering-free W2 `Event.fence .plain`
(`accesses = []`, `releaseOf? = none`, `acquireOf? = none`), which creates no `HB` edge. -/
inductive ShufflePC where
  | store
  | shuffle
  | load
  deriving DecidableEq

private def lane0Prog (w : CellWrites) : AgentProgram ShufflePC where
  segment
    | .store => laneStoreSeg w
    | .shuffle => shuffleSeg (laneAgent 0)
    | .load => idleSeg (laneAgent 0)
  next
    | .store, _ => .emitGroup (noOrderStep (laneAgent 0)) [] (fun _ => .shuffle)
    | _, _ => .finish

private def lane1Prog : AgentProgram ShufflePC where
  segment
    | .shuffle => shuffleSeg (laneAgent 1)
    | .load => laneLoadSeg
    | .store => idleSeg (laneAgent 1)
  next
    | .shuffle, _ => .emitGroup (noOrderStep (laneAgent 1)) [] (fun _ => .load)
    | _, _ => .finish

private def dummyProg (a : Agent) : AgentProgram ShufflePC where
  segment _ := idleSeg a
  next _ _ := .finish

/-- Hand-written 1-CTA, 2-lane launch in `VeriTile.Dist`: lane 0 runs a plain store
to `sharedCell` followed by an explicit zero-footprint shuffle segment (`shuffleSeg`);
lane 1 runs an explicit zero-footprint shuffle segment followed by a plain load from
`sharedCell` (bridged between segments by the ordering-free W2 `Event.fence .plain`). -/
def shuffleRaceLaunch (w : CellWrites) : Launch ShufflePC where
  program
    | .thread ⟨0, [0]⟩ 0 0 => lane0Prog w
    | .thread ⟨0, [0]⟩ 0 1 => lane1Prog
    | a => dummyProg a
  start
    | .thread ⟨0, [0]⟩ 0 0 => some .store
    | .thread ⟨0, [0]⟩ 0 1 => some .shuffle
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

private theorem no_inFlight_of_no_initiate {tr : Trace}
    (h : ∀ ae ∈ tr, ∀ t, ae.2 ≠ .initiate t) (p : Addr) : ¬ InFlight tr p := by
  rintro ⟨t, hpos, _⟩
  change 0 < tr.countP _ - tr.countP _ at hpos
  have hzero : tr.countP (fun x => decide (x.2 = .initiate t)) = 0 := by
    rw [List.countP_eq_zero]
    intro ae hae
    simp [h ae hae t]
  omega

private def raceHistory : History :=
  [ .segment (laneAgent 0) ∅ {sharedCell},
    .issued (laneAgent 0) (noOrderStep (laneAgent 0)),
    .segment (laneAgent 0) ∅ ∅,
    .segment (laneAgent 1) ∅ ∅,
    .issued (laneAgent 1) (noOrderStep (laneAgent 1)),
    .segment (laneAgent 1) {sharedCell} ∅ ]

private theorem directHB_stays_in_lane0 {w : CellWrites} {i j : Nat}
    (e : DirectHB (shuffleRaceLaunch w) raceHistory sharedCell i j) (hi : i ≤ 2) : j ≤ 2 := by
  obtain ⟨x, y, hx, hy, hlt, po | round | delivery | sync | count | m6 | quiet⟩ := e
  · obtain ⟨a, ha1, ha2⟩ := po
    have hjlt : j < 6 := by
      have := (List.getElem?_eq_some_iff.mp hy).1
      simpa [raceHistory] using this
    have : i = 0 ∨ i = 1 ∨ i = 2 := by omega
    have hjcases : j ≤ 2 ∨ j = 3 ∨ j = 4 ∨ j = 5 := by omega
    rcases hjcases with hj | hj | hj | hj
    · exact hj
    all_goals
      subst hj
      rcases this with rfl | rfl | rfl <;>
        (simp [raceHistory] at hx hy; subst x; subst y;
         simp [Occurrence.program?] at ha1 ha2;
         have heq : laneAgent 0 = laneAgent 1 := ha1.trans ha2.symm;
         exact absurd heq (by decide))
  · obtain ⟨_, _, _, _, _, _, _, _, _, _, _, _, _, _, _, hsrc, _⟩ := round
    have : i = 0 ∨ i = 1 ∨ i = 2 := by omega
    rcases this with rfl | rfl | rfl <;>
      simp [raceHistory, Occurrence.event?, noOrderStep] at hsrc
  · obtain ⟨_, _, hsrc, _⟩ := delivery
    have : i = 0 ∨ i = 1 ∨ i = 2 := by omega
    rcases this with rfl | rfl | rfl <;>
      (simp [raceHistory] at hx; subst x; simp [Occurrence.event?, noOrderStep] at hsrc)
  · obtain ⟨_, _, _, _, hsrc, _, hrel, _⟩ := sync
    have : i = 0 ∨ i = 1 ∨ i = 2 := by omega
    rcases this with rfl | rfl | rfl <;>
      (simp [raceHistory] at hx; subst x; simp [Occurrence.event?, noOrderStep] at hsrc;
       try (subst hsrc; simp [Event.releaseOf?] at hrel))
  · obtain ⟨_, _, _, _, _, _, _, _, _, _, hsrc, hbump, _⟩ := count
    have : i = 0 ∨ i = 1 ∨ i = 2 := by omega
    rcases this with rfl | rfl | rfl <;>
      (simp [raceHistory, Occurrence.event?, noOrderStep] at hsrc;
       try (rcases hsrc with ⟨_, rfl⟩; simp [Event.bump?] at hbump))
  · obtain ⟨_, _, _, del⟩ := m6.delivered
    have : i = 0 ∨ i = 1 ∨ i = 2 := by omega
    rcases this with rfl | rfl | rfl <;> simp [raceHistory] at del
  · obtain ⟨_, _, _, del⟩ := quiet.delivered
    have : i = 0 ∨ i = 1 ∨ i = 2 := by omega
    rcases this with rfl | rfl | rfl <;> simp [raceHistory] at del

private theorem hb_stays_in_lane0 {w : CellWrites} {i j : Nat}
    (h : HB (shuffleRaceLaunch w) raceHistory sharedCell i j) (hi : i ≤ 2) : j ≤ 2 := by
  induction h with
  | single e => exact directHB_stays_in_lane0 e hi
  | tail _ e ih => exact directHB_stays_in_lane0 e ih

/-- Negative example (requirement 3): in the 6-step `Run` containing lane 0's plain
store, lane 0's shuffle segment, lane 1's shuffle segment, and lane 1's plain load,
neither the shuffle segments nor the ordering-free W2 `Event.fence .plain` segment
transitions create any cross-lane `HB` edge, yielding a reachable `DataRace`. -/
theorem shuffle_no_memory_ordering_race (w : CellWrites) (mem : DistState) :
    ∃ cs f, Run (shuffleRaceLaunch w) ((shuffleRaceLaunch w).initial mem) cs f ∧
      DataRace (shuffleRaceLaunch w) f.history := by
  let l := shuffleRaceLaunch w
  let s0 := l.initial mem
  -- Step 1: lane 0 plain store to sharedCell.
  let s1 : Config ShufflePC := { s0 with
    mem := w.put s0.mem sharedCell (.of .nat 42)
    history := [.segment (laneAgent 0) ∅ {sharedCell}]
    pc := Function.update s0.pc (laneAgent 0) (some (.waiting (noOrderStep (laneAgent 0)) [] (fun _ => .shuffle))) }
  have step1 : step l s0 (.agent (laneAgent 0)) s1 :=
    step.segment (l := l) (s := s0) (a := laneAgent 0) (pc := ShufflePC.store) (seg := laneStoreSeg w)
      rfl rfl rfl (by
        intro p hp; simp [laneStoreSeg] at hp; subst p
        exact ⟨sharedCell_accessible 0, no_inFlight_of_no_initiate (by simp [s0, l, Launch.initial, Machine.trace]) _⟩) rfl
  -- Step 2: lane 0 ordering-free segment transition to its shuffle segment.
  let s2 : Config ShufflePC := { s1 with
    history := s1.history ++ [.issued (laneAgent 0) (noOrderStep (laneAgent 0))]
    pc := Function.update s1.pc (laneAgent 0) (some (.ready .shuffle)) }
  have step2 : step l s1 (.agent (laneAgent 0)) s2 := by
    apply step.fire (l := l) (s := s1) (a := laneAgent 0) (h := noOrderStep (laneAgent 0))
      (t := []) (k := fun _ => ShufflePC.shuffle) (final := s2.toMachine) (values := [none]) (by simp [s1])
    · intro y hy; simp at hy; subst y; simp [noOrderStep, laneAgent, Agent.within]
    · exact FireGroup.cons
        (by intro k p m h; simp [noOrderStep, Event.accesses] at h)
        (by intro k p m h; simp [noOrderStep, Event.accesses] at h)
        (by rintro (⟨o, ho, _⟩ | ⟨_, o, ho, _⟩) <;> simp [s1, s0, l, Launch.initial] at ho)
        (Fire.fence _ _)
        (FireGroup.nil _)
  -- Step 3: lane 0 explicit zero-footprint shuffle segment.
  let s3 : Config ShufflePC := { s2 with
    history := s2.history ++ [.segment (laneAgent 0) ∅ ∅]
    pc := Function.update s2.pc (laneAgent 0) none }
  have step3 : step l s2 (.agent (laneAgent 0)) s3 :=
    step.segment (l := l) (s := s2) (a := laneAgent 0) (pc := ShufflePC.shuffle) (seg := shuffleSeg (laneAgent 0))
      (by simp [s2]) rfl rfl (by intro p hp; simp [shuffleSeg] at hp) rfl
  -- Step 4: lane 1 explicit zero-footprint shuffle segment.
  let s4 : Config ShufflePC := { s3 with
    history := s3.history ++ [.segment (laneAgent 1) ∅ ∅]
    pc := Function.update s3.pc (laneAgent 1) (some (.waiting (noOrderStep (laneAgent 1)) [] (fun _ => .load))) }
  have step4 : step l s3 (.agent (laneAgent 1)) s4 :=
    step.segment (l := l) (s := s3) (a := laneAgent 1) (pc := ShufflePC.shuffle) (seg := shuffleSeg (laneAgent 1))
      (by simp [s3, s2, s1, s0, l, Launch.initial, shuffleRaceLaunch, laneAgent, warpCta]) rfl rfl
      (by intro p hp; simp [shuffleSeg] at hp) rfl
  -- Step 5: lane 1 ordering-free segment transition to its load segment.
  let s5 : Config ShufflePC := { s4 with
    history := s4.history ++ [.issued (laneAgent 1) (noOrderStep (laneAgent 1))]
    pc := Function.update s4.pc (laneAgent 1) (some (.ready .load)) }
  have step5 : step l s4 (.agent (laneAgent 1)) s5 := by
    apply step.fire (l := l) (s := s4) (a := laneAgent 1) (h := noOrderStep (laneAgent 1))
      (t := []) (k := fun _ => ShufflePC.load) (final := s5.toMachine) (values := [none]) (by simp [s4])
    · intro y hy; simp at hy; subst y; simp [noOrderStep, laneAgent, Agent.within]
    · exact FireGroup.cons
        (by intro k p m h; simp [noOrderStep, Event.accesses] at h)
        (by intro k p m h; simp [noOrderStep, Event.accesses] at h)
        (by rintro (⟨o, ho, _⟩ | ⟨_, o, ho, _⟩) <;> simp [s4, s3, s2, s1, s0, l, Launch.initial] at ho)
        (Fire.fence _ _)
        (FireGroup.nil _)
  -- Step 6: lane 1 plain load of sharedCell.
  let s6 : Config ShufflePC := { s5 with
    history := s5.history ++ [.segment (laneAgent 1) {sharedCell} ∅]
    pc := Function.update s5.pc (laneAgent 1) none }
  have step6 : step l s5 (.agent (laneAgent 1)) s6 :=
    step.segment (l := l) (s := s5) (a := laneAgent 1) (pc := ShufflePC.load) (seg := laneLoadSeg)
      (by simp [s5]) rfl rfl (by
        intro p hp; simp [laneLoadSeg] at hp; subst p
        refine ⟨sharedCell_accessible 1, no_inFlight_of_no_initiate ?_ sharedCell⟩
        intro ae hae t
        simp [s5, s4, s3, s2, s1, Machine.trace, Occurrence.event?, noOrderStep] at hae
        rcases hae with rfl | rfl <;> simp) rfl
  have hhist : s6.history = raceHistory := by
    simp [s6, s5, s4, s3, s2, s1, raceHistory]
  have unordered : ¬ HB l s6.history sharedCell 0 5 := by
    rw [hhist]
    intro hb
    have hle := hb_stays_in_lane0 hb (by decide)
    omega
  refine ⟨[ .agent (laneAgent 0), .agent (laneAgent 0), .agent (laneAgent 0),
            .agent (laneAgent 1), .agent (laneAgent 1), .agent (laneAgent 1) ],
    s6, .cons step1 (.cons step2 (.cons step3 (.cons step4 (.cons step5 (.cons step6 (.nil _)))))), ?_⟩
  refine ⟨0, 5, .segment (laneAgent 0) ∅ {sharedCell}, .segment (laneAgent 1) {sharedCell} ∅,
    sharedCell, .store, .load, .plain, .plain, by decide, ?_, ?_,
    by simp [Occurrence.access], by simp [Occurrence.access], Or.inl rfl,
    by simp [Mode.AtomicFor], unordered⟩
  · rw [hhist]; rfl
  · rw [hhist]; rfl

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
