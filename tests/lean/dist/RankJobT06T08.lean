import VeriTile.Dist.RankJob
import bench.dist.tutorials.T06.Proofs.FallbackBarrier
import tests.lean.dist.Tutorial06FallbackBarrier
import tests.lean.dist.Tutorial08RingHandoff
import tests.lean.dist.FetchAddObservation

/-! #1787 / #2036. Rank-job predicates for the signed T06 fallback (`K15`, `K16`,
`N = 2`) and T08 single-node ring (`K19`, `K21`, `N = 4`) launches on `main`.
These predicates constrain only the launch start map and `DistState.numRanks`;
flag initialization, memory contents, and synchronization contracts stay in the
existing signed theorems. No signed statement currently uses these predicates. -/

namespace VeriTile.Tests.RankJobT06T08

open VeriTile.Dist
open VeriTile.Tests.FetchAddObservation (putCellWrites)

section T06Fallback
open VeriTile.Bench.T06.Proofs.FallbackBarrier
open VeriTile.Tests.K15CursorLaunch
open VeriTile.Tests.Tutorial06FallbackBarrier

/-- Both signed `N = 2` K15 fallback barrier launches on `main`
(`k15CursorLaunch` for a single round and `k15TwoRoundLaunch` for two
sequential rounds) have one nonempty rank slice per rank `0 .. n - 1` and
`s.numRanks = n`. -/
def k15Job (n : Nat) (w : CellWrites) (segs : K15CallerSegments) (s : DistState) : Prop :=
  RankJob n (k15CursorLaunch w) s ∧ RankJob n (k15TwoRoundLaunch w segs) s

/-- K16 (`_barrier_all_intra_node_non_atomic_once_block`) is inlined on both
banks `[0, 2)` and `[2, 4)` inside K15 with no separate signed launch on `main`.
Both signed two-rank launches form `n`-rank jobs and start all four peer-lane
threads (`r, l : Fin 2`) participating in the cross-rank flag exchange. -/
def k16Job (n : Nat) (w : CellWrites) (segs : K15CallerSegments) (s : DistState) : Prop :=
  RankJob n (k15CursorLaunch w) s ∧
  RankJob n (k15TwoRoundLaunch w segs) s ∧
  ∀ r l : Fin 2,
    ((k15CursorLaunch w).start (laneAgent r l)).isSome ∧
    (k15TwoRoundLaunch w segs).start (laneAgent r l) = some (.pre r l)

private theorem k15CursorLaunch_rankJob (w : CellWrites) {s : DistState}
    (size : s.numRanks = 2) : RankJob 2 (k15CursorLaunch w) s := by
  refine ⟨by decide, size, ?_, ?_⟩
  · intro a ha
    dsimp only [k15CursorLaunch] at ha
    split at ha
    · rename_i args body hs
      obtain ⟨r, _, rfl, -, -⟩ := k15ThreadSpec_cases hs
      exact r.isLt
    · cases ha
  · intro r
    refine ⟨laneAgent r 0, rfl, ?_⟩
    dsimp only [k15CursorLaunch, laneAgent]
    have hs := k15ThreadSpec_lane r 0
    split
    · rfl
    · rename_i hnone
      rw [hs] at hnone
      cases hnone

private theorem k15TwoRoundLaunch_rankJob (w : CellWrites) (segs : K15CallerSegments)
    {s : DistState} (size : s.numRanks = 2) : RankJob 2 (k15TwoRoundLaunch w segs) s := by
  refine ⟨by decide, size, ?_, ?_⟩
  · intro a ha
    dsimp only [k15TwoRoundLaunch] at ha
    split at ha
    · rename_i rv lv
      split at ha
      · rename_i h
        exact h.1
      · cases ha
    · cases ha
  · intro r
    refine ⟨laneAgent r 0, rfl, ?_⟩
    dsimp only [k15TwoRoundLaunch, laneAgent]
    rw [dif_pos ⟨r.isLt, by decide⟩]
    rfl

/-- Parametric two-rank constructor for `k15Job`. -/
theorem k15Job_of_size (w : CellWrites) (segs : K15CallerSegments) {s : DistState}
    (size : s.numRanks = 2) : k15Job 2 w segs s :=
  ⟨k15CursorLaunch_rankJob w size, k15TwoRoundLaunch_rankJob w segs size⟩

/-- Parametric two-rank constructor for `k16Job`. -/
theorem k16Job_of_size (w : CellWrites) (segs : K15CallerSegments) {s : DistState}
    (size : s.numRanks = 2) : k16Job 2 w segs s := by
  refine ⟨k15CursorLaunch_rankJob w size, k15TwoRoundLaunch_rankJob w segs size, ?_⟩
  intro r l
  refine ⟨?_, ?_⟩
  · dsimp only [k15CursorLaunch, laneAgent]
    have hs := k15ThreadSpec_lane r l
    split
    · rfl
    · rename_i hnone
      rw [hs] at hnone
      cases hnone
  · dsimp only [k15TwoRoundLaunch, laneAgent]
    rw [dif_pos ⟨r.isLt, l.isLt⟩]

/-- Non-vacuous witness for `k15Job` at the signed two-rank zero-initialized
fallback barrier configuration (`k15ZeroInit`, `putCellWrites`, `payloadSegs`). -/
theorem k15Job_witness :
    FlagsInitZero k15ZeroInit ∧ k15Job 2 putCellWrites payloadSegs k15ZeroInit :=
  ⟨k15ZeroInit_flagsZero, k15Job_of_size putCellWrites payloadSegs rfl⟩

/-- Non-vacuous witness for `k16Job` at the signed two-rank zero-initialized
fallback barrier configuration (`k15ZeroInit`, `putCellWrites`, `payloadSegs`). -/
theorem k16Job_witness :
    FlagsInitZero k15ZeroInit ∧ k16Job 2 putCellWrites payloadSegs k15ZeroInit :=
  ⟨k15ZeroInit_flagsZero, k16Job_of_size putCellWrites payloadSegs rfl⟩

/-- Changing `numRanks` alone cannot convert the signed K15 launches to another
world size: rank 1 always starts, and rank 2 never does. -/
theorem k15Job_two_only {n : Nat} {w : CellWrites} {segs : K15CallerSegments} {s : DistState}
    (job : k15Job n w segs s) : n = 2 := by
  have fixed : RankJob 2 (k15CursorLaunch w) { s with numRanks := 2 } :=
    k15CursorLaunch_rankJob w rfl
  obtain ⟨a, ha, alive⟩ := fixed.represented ⟨1, by decide⟩
  have lo := job.1.bounded a alive
  change a.rankOf = 1 at ha
  rw [ha] at lo
  change 1 < n at lo
  by_contra ne
  obtain ⟨b, hb, active⟩ := job.1.represented ⟨2, by omega⟩
  have hi := fixed.bounded b active
  change b.rankOf = 2 at hb
  rw [hb] at hi
  exact Nat.lt_irrefl 2 hi

/-- Same world-size rigidity for `k16Job`. -/
theorem k16Job_two_only {n : Nat} {w : CellWrites} {segs : K15CallerSegments} {s : DistState}
    (job : k16Job n w segs s) : n = 2 :=
  k15Job_two_only ⟨job.1, job.2.1⟩

/-- Negative checks for `k15Job`: out-of-range rank (`n = 1`), empty rank-2 slice
(`n = 3`), and mismatched state count (`numRanks = 4` with `n = 2`) are all rejected. -/
theorem k15Job_neg :
    ¬ k15Job 1 putCellWrites payloadSegs { k15ZeroInit with numRanks := 1 } ∧
    ¬ k15Job 3 putCellWrites payloadSegs { k15ZeroInit with numRanks := 3 } ∧
    ¬ k15Job 2 putCellWrites payloadSegs { k15ZeroInit with numRanks := 4 } :=
  ⟨fun h => by have := k15Job_two_only h; omega,
   fun h => by have := k15Job_two_only h; omega,
   fun h => by have := h.1.size; simp at this⟩

/-- Negative checks for `k16Job`: out-of-range rank (`n = 1`), empty rank-2 slice
(`n = 3`), and mismatched state count (`numRanks = 4` with `n = 2`) are all rejected. -/
theorem k16Job_neg :
    ¬ k16Job 1 putCellWrites payloadSegs { k15ZeroInit with numRanks := 1 } ∧
    ¬ k16Job 3 putCellWrites payloadSegs { k15ZeroInit with numRanks := 3 } ∧
    ¬ k16Job 2 putCellWrites payloadSegs { k15ZeroInit with numRanks := 4 } :=
  ⟨fun h => by have := k16Job_two_only h; omega,
   fun h => by have := k16Job_two_only h; omega,
   fun h => by have := h.1.size; simp at this⟩

/-- Negative check: dropping rank 1 from `k15TwoRoundLaunch` leaves rank 1's slice
empty and is rejected by `RankJob 2`. -/
theorem k15TwoRound_missing_rank1_not_rankJob (w : CellWrites) (segs : K15CallerSegments)
    (s : DistState) :
    ¬ RankJob 2
      { k15TwoRoundLaunch w segs with
        start := fun a => if a.rankOf = 0 then (k15TwoRoundLaunch w segs).start a else none } s := by
  intro job
  obtain ⟨a, ha, active⟩ := job.represented ⟨1, by decide⟩
  change a.rankOf = 1 at ha
  simp [ha] at active

#axiomsClean k15CursorLaunch_rankJob
/--
info: Trust assumptions used by k15CursorLaunch_rankJob:
  none
-/
#guard_msgs in
#print_trust_assumptions k15CursorLaunch_rankJob

#axiomsClean k15TwoRoundLaunch_rankJob
/--
info: Trust assumptions used by k15TwoRoundLaunch_rankJob:
  none
-/
#guard_msgs in
#print_trust_assumptions k15TwoRoundLaunch_rankJob

#axiomsClean k15Job_of_size
/--
info: Trust assumptions used by k15Job_of_size:
  none
-/
#guard_msgs in
#print_trust_assumptions k15Job_of_size

#axiomsClean k16Job_of_size
/--
info: Trust assumptions used by k16Job_of_size:
  none
-/
#guard_msgs in
#print_trust_assumptions k16Job_of_size

#axiomsClean k15Job_witness
/--
info: Trust assumptions used by k15Job_witness:
  none
-/
#guard_msgs in
#print_trust_assumptions k15Job_witness

#axiomsClean k16Job_witness
/--
info: Trust assumptions used by k16Job_witness:
  none
-/
#guard_msgs in
#print_trust_assumptions k16Job_witness

#axiomsClean k15Job_two_only
/--
info: Trust assumptions used by k15Job_two_only:
  none
-/
#guard_msgs in
#print_trust_assumptions k15Job_two_only

#axiomsClean k16Job_two_only
/--
info: Trust assumptions used by k16Job_two_only:
  none
-/
#guard_msgs in
#print_trust_assumptions k16Job_two_only

#axiomsClean k15Job_neg
/--
info: Trust assumptions used by k15Job_neg:
  none
-/
#guard_msgs in
#print_trust_assumptions k15Job_neg

#axiomsClean k16Job_neg
/--
info: Trust assumptions used by k16Job_neg:
  none
-/
#guard_msgs in
#print_trust_assumptions k16Job_neg

#axiomsClean k15TwoRound_missing_rank1_not_rankJob
/--
info: Trust assumptions used by k15TwoRound_missing_rank1_not_rankJob:
  none
-/
#guard_msgs in
#print_trust_assumptions k15TwoRound_missing_rank1_not_rankJob

end T06Fallback

section T08Ring
open VeriTile.Bench.T08 VeriTile.Bench.T08.RingHandoff
open VeriTile.Tests.T08RingHandoff

/-- K19 and K21 share the signed single-node `N = 4` repaired ring launch on `main`
(`RingHandoff.launch`). Every rank has a nonempty slice and starts all 8 of its
repaired K19 producer CTAs (`prod r seg q`). -/
def k19Job (n : Nat) (w : CellWrites) (vals : Fin 4 → Fin 4 → Bool → ℝ) (s : DistState) : Prop :=
  RankJob n (RingHandoff.launch w vals) s ∧
    ∀ (r seg : Fin 4) (q : Bool),
      (RingHandoff.launch w vals).start (prod r seg q) = some .prodStore

/-- Every rank in the signed `N = 4` repaired ring launch has a nonempty slice
and starts its ring consumer CTA (`ring r`), which runs the verbatim K21
`add_continuous_kernel` S3 segment at stages 1–3. -/
def k21Job (n : Nat) (w : CellWrites) (vals : Fin 4 → Fin 4 → Bool → ℝ) (s : DistState) : Prop :=
  RankJob n (RingHandoff.launch w vals) s ∧
    ∀ r : Fin 4,
      (RingHandoff.launch w vals).start (ring r) = some (.ringWaitIn ⟨0, by decide⟩)

private theorem ringLaunch_rankJob (w : CellWrites) (vals : Fin 4 → Fin 4 → Bool → ℝ)
    {s : DistState} (size : s.numRanks = 4) : RankJob 4 (RingHandoff.launch w vals) s := by
  refine ⟨by decide, size, ?_, ?_⟩
  · intro a ha
    dsimp only [RingHandoff.launch] at ha
    cases hp : prodLookup a with
    | some t =>
        rw [prodLookup_eq_some hp]
        exact t.1.isLt
    | none =>
        rw [hp] at ha
        cases hr : ringLookup a with
        | some r =>
            rw [ringLookup_eq_some hr]
            exact r.isLt
        | none =>
            rw [hr] at ha
            cases ha
  · intro r
    exact ⟨ring r, rfl, by rw [launch_start_ring]; rfl⟩

/-- Parametric four-rank constructor for `k19Job`. -/
theorem k19Job_of_size (w : CellWrites) (vals : Fin 4 → Fin 4 → Bool → ℝ)
    {s : DistState} (size : s.numRanks = 4) : k19Job 4 w vals s :=
  ⟨ringLaunch_rankJob w vals size, launch_start_prod w vals⟩

/-- Parametric four-rank constructor for `k21Job`. -/
theorem k21Job_of_size (w : CellWrites) (vals : Fin 4 → Fin 4 → Bool → ℝ)
    {s : DistState} (size : s.numRanks = 4) : k21Job 4 w vals s :=
  ⟨ringLaunch_rankJob w vals size, launch_start_ring w vals⟩

/-- Non-vacuous witness for `k19Job` at the signed four-rank repaired ring
configuration (`cleanInit`, `putCellWrites`, `concreteVals`). -/
theorem k19Job_witness :
    ClearedRingFlags cleanInit ∧ RingK21Env cleanInit ∧
    k19Job 4 putCellWrites concreteVals cleanInit :=
  ⟨cleanInit_cleared, cleanInit_k21Env, k19Job_of_size putCellWrites concreteVals rfl⟩

/-- Non-vacuous witness for `k21Job` at the signed four-rank repaired ring
configuration (`cleanInit`, `putCellWrites`, `concreteVals`). -/
theorem k21Job_witness :
    ClearedRingFlags cleanInit ∧ RingK21Env cleanInit ∧
    k21Job 4 putCellWrites concreteVals cleanInit :=
  ⟨cleanInit_cleared, cleanInit_k21Env, k21Job_of_size putCellWrites concreteVals rfl⟩

/-- Changing `numRanks` alone cannot convert the signed T08 ring launch to another
world size: rank 3 always starts, and rank 4 never does. -/
theorem k19Job_four_only {n : Nat} {w : CellWrites} {vals : Fin 4 → Fin 4 → Bool → ℝ}
    {s : DistState} (job : k19Job n w vals s) : n = 4 := by
  have fixed : RankJob 4 (RingHandoff.launch w vals) { s with numRanks := 4 } :=
    ringLaunch_rankJob w vals rfl
  obtain ⟨a, ha, alive⟩ := fixed.represented ⟨3, by decide⟩
  have lo := job.1.bounded a alive
  change a.rankOf = 3 at ha
  rw [ha] at lo
  change 3 < n at lo
  by_contra ne
  obtain ⟨b, hb, active⟩ := job.1.represented ⟨4, by omega⟩
  have hi := fixed.bounded b active
  change b.rankOf = 4 at hb
  rw [hb] at hi
  exact Nat.lt_irrefl 4 hi

/-- Same world-size rigidity for `k21Job`. -/
theorem k21Job_four_only {n : Nat} {w : CellWrites} {vals : Fin 4 → Fin 4 → Bool → ℝ}
    {s : DistState} (job : k21Job n w vals s) : n = 4 :=
  k19Job_four_only ⟨job.1, launch_start_prod w vals⟩

/-- Negative checks for `k19Job`: out-of-range rank (`n = 3`), empty rank-4 slice
(`n = 5`), and mismatched state count (`numRanks = 2` with `n = 4`) are all rejected. -/
theorem k19Job_neg :
    ¬ k19Job 3 putCellWrites concreteVals { cleanInit with numRanks := 3 } ∧
    ¬ k19Job 5 putCellWrites concreteVals { cleanInit with numRanks := 5 } ∧
    ¬ k19Job 4 putCellWrites concreteVals { cleanInit with numRanks := 2 } :=
  ⟨fun h => by have := k19Job_four_only h; omega,
   fun h => by have := k19Job_four_only h; omega,
   fun h => by have := h.1.size; simp at this⟩

/-- Negative checks for `k21Job`: out-of-range rank (`n = 3`), empty rank-4 slice
(`n = 5`), and mismatched state count (`numRanks = 2` with `n = 4`) are all rejected. -/
theorem k21Job_neg :
    ¬ k21Job 3 putCellWrites concreteVals { cleanInit with numRanks := 3 } ∧
    ¬ k21Job 5 putCellWrites concreteVals { cleanInit with numRanks := 5 } ∧
    ¬ k21Job 4 putCellWrites concreteVals { cleanInit with numRanks := 2 } :=
  ⟨fun h => by have := k21Job_four_only h; omega,
   fun h => by have := k21Job_four_only h; omega,
   fun h => by have := h.1.size; simp at this⟩

/-- Negative check: dropping rank 3 from `RingHandoff.launch` leaves rank 3's slice
empty and is rejected by `RankJob 4`. -/
theorem ringLaunch_missing_rank3_not_rankJob (w : CellWrites)
    (vals : Fin 4 → Fin 4 → Bool → ℝ) (s : DistState) :
    ¬ RankJob 4
      { RingHandoff.launch w vals with
        start := fun a => if a.rankOf < 3 then (RingHandoff.launch w vals).start a else none } s := by
  intro job
  obtain ⟨a, ha, active⟩ := job.represented ⟨3, by decide⟩
  change a.rankOf = 3 at ha
  simp [ha] at active

#axiomsClean ringLaunch_rankJob
/--
info: Trust assumptions used by ringLaunch_rankJob:
  none
-/
#guard_msgs in
#print_trust_assumptions ringLaunch_rankJob

#axiomsClean k19Job_of_size
/--
info: Trust assumptions used by k19Job_of_size:
  none
-/
#guard_msgs in
#print_trust_assumptions k19Job_of_size

#axiomsClean k21Job_of_size
/--
info: Trust assumptions used by k21Job_of_size:
  none
-/
#guard_msgs in
#print_trust_assumptions k21Job_of_size

#axiomsClean k19Job_witness
/--
info: Trust assumptions used by k19Job_witness:
  none
-/
#guard_msgs in
#print_trust_assumptions k19Job_witness

#axiomsClean k21Job_witness
/--
info: Trust assumptions used by k21Job_witness:
  none
-/
#guard_msgs in
#print_trust_assumptions k21Job_witness

#axiomsClean k19Job_four_only
/--
info: Trust assumptions used by k19Job_four_only:
  none
-/
#guard_msgs in
#print_trust_assumptions k19Job_four_only

#axiomsClean k21Job_four_only
/--
info: Trust assumptions used by k21Job_four_only:
  none
-/
#guard_msgs in
#print_trust_assumptions k21Job_four_only

#axiomsClean k19Job_neg
/--
info: Trust assumptions used by k19Job_neg:
  none
-/
#guard_msgs in
#print_trust_assumptions k19Job_neg

#axiomsClean k21Job_neg
/--
info: Trust assumptions used by k21Job_neg:
  none
-/
#guard_msgs in
#print_trust_assumptions k21Job_neg

#axiomsClean ringLaunch_missing_rank3_not_rankJob
/--
info: Trust assumptions used by ringLaunch_missing_rank3_not_rankJob:
  none
-/
#guard_msgs in
#print_trust_assumptions ringLaunch_missing_rank3_not_rankJob

end T08Ring

end VeriTile.Tests.RankJobT06T08
