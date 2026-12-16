import bench.dist.moe.moe_reduce_rs.Proofs.OtherGeomStepBound
import bench.dist.moe.moe_reduce_rs.Proofs.OtherGeomRingProofs
import bench.dist.moe.moe_reduce_rs.Proofs.OtherGeomA2AProofs
import VeriTile.Dist.FiniteRuns
import VeriTile.Dist.Meta.PrintTrustAssumptions
import VeriTile.Meta.StatementAudit

/-!
# D4 (`moe_reduce_rs`) Issue #1938: Public Client for Parametric Step Bounds

Sibling public client (**zero `open private`**) for `OtherGeomStepBound`:

1. **4-rank non-vacuous witnesses (`geom4x6`):** `numRanks = 4`, `tokensPerRank = 3`,
   `topk = 2`, `nChunks = 2`, `nPerChunk = 2`, `numProdPerChunk = 2`, `numRingCtas = 6`,
   `numA2ACtas = 16`, `reach = .ownRank`, `putCellWrites`, both `persist` values:
   - Ring (`d4_geom4x6_ring_step_bound`): every run has `cs.length ≤ 1640`, and an actual
     non-empty completed run exists (`1 ≤ cs.length ∧ cs.length ≤ 1640`), with zero A21/A22.
   - A2A (`d4_geom4x6_a2a_step_bound`): every run has `cs.length ≤ 728`, and an actual
     non-empty completed run exists (`1 ≤ cs.length ∧ cs.length ≤ 728`), with zero A21/A22.
2. **2-rank specialization witnesses (`geom2Ring`, `geom2A2A`):**
   - Ring (`d4_geom2_ring_step_bound`): every run has `cs.length ≤ 88` (`88 ≤ 120`, the
     `#1802` fixed bound of `RingConsumerComplete.run_length_le`), with a non-empty completed
     run.
   - A2A (`d4_geom2_a2a_step_bound`): every run has `cs.length ≤ 54` (`54 ≤ 104`, the
     `#1802` fixed bound of `A2AConsumerMeasure.run_length_le`), with a non-empty completed
     run.
3. **`#axiomsClean`** and **`#guard_msgs in #print_trust_assumptions`** pinning `none` on
   all headline and client theorems.
-/

namespace VeriTile.Tests.D4OtherGeomStepBound

open VeriTile VeriTile.Triton VeriTile.Dist
open VeriTile.Bench.MoeReduceRS.OtherGeom
open VeriTile.Bench.MoeReduceRS.OtherGeomRing
open VeriTile.Bench.MoeReduceRS.OtherGeomA2A

private noncomputable def putCellWrites : CellWrites where
  put s p v := s.putCell p v
  read_same s p v := by simp [DistState.putCell]
  read_other s p q v hne := by simp [DistState.putCell, Function.update_of_ne hne]
  local_frame s p v a := by unfold DistState.SameLocal; cases a <;> rfl
  commute s p q u v hne := by
    cases s
    simp only [DistState.putCell]
    congr 1
    funext x
    by_cases hxp : x = p
    · subst hxp; simp [Function.update_of_ne hne]
    · by_cases hxq : x = q
      · subst hxq; simp [Function.update_of_ne (Ne.symm hne)]
      · simp [Function.update_of_ne hxp, Function.update_of_ne hxq]

/-- 4-rank, 3-token/rank, top-2, 2-chunk, N=4, 2-producer/chunk, 6-ring-CTA/rank,
16-A2A-CTA/rank geometry matching `D4OtherGeometries.geom4x6`. -/
def geom4x6 : D4Geom where
  numRanks := 4
  tokensPerRank := 3
  topk := 2
  nChunks := 2
  nPerChunk := 2
  blockM := 1
  blockN := 1
  numProdPerChunk := 2
  numRingCtas := 6
  numA2ACtas := 16
  hRanks := by decide
  hTokens := by decide
  hTopk := by decide
  hChunks := by decide
  hNPerChunk := by decide
  hBlockM := by decide
  hBlockN := by decide
  hProd := by decide
  hRingCtas := by decide
  hA2ACtas := by decide

/-- 2-rank geometry matching the actor counts of the signed two-rank compiled ring launch
(`numRanks = 2`, `tokensPerRank = 1`, `topk = 2`, `nChunks = 1`, `nPerChunk = 1`,
`numProdPerChunk = 2`, `numRingCtas = 2`). -/
def geom2Ring : D4Geom where
  numRanks := 2
  tokensPerRank := 1
  topk := 2
  nChunks := 1
  nPerChunk := 1
  blockM := 1
  blockN := 1
  numProdPerChunk := 2
  numRingCtas := 2
  numA2ACtas := 1
  hRanks := by decide
  hTokens := by decide
  hTopk := by decide
  hChunks := by decide
  hNPerChunk := by decide
  hBlockM := by decide
  hBlockN := by decide
  hProd := by decide
  hRingCtas := by decide
  hA2ACtas := by decide

/-- Cleared zero initial state parameterized by rank count. -/
noncomputable def zeroState (ranks : Nat) : DistState where
  numRanks := ranks
  cell _ := .of .nat 0
  context _ := { regs := fun _ _ _ => none, undef := fun _ _ => 0, numPids := fun _ => 1 }

private theorem zeroState_clearedRing (G : D4Geom) :
    ClearedRingFlags G (zeroState G.numRanks) where
  cntZero _ _ := rfl
  flagZero _ _ := rfl
  rsCntZero _ _ _ := rfl
  symmSigZero _ _ _ := rfl

private theorem zeroState_clearedA2A (G : D4Geom) :
    ClearedA2AFlags G (zeroState G.numRanks) :=
  ⟨fun _ _ => rfl, fun _ _ => rfl, fun _ => rfl, fun _ => rfl, fun _ _ => rfl⟩

/-- Unit real post-GEMM input tensor for arbitrary `G : D4Geom`. -/
def unitVals (G : D4Geom) :
    Fin G.numRanks → Fin G.numRanks → Fin G.tokensPerRank →
      Fin G.topk → Fin G.nChunks → Fin G.nPerChunk → ℝ :=
  fun _ _ _ _ _ _ => 1

private theorem ring_complete_nonempty (G : D4Geom) (persist : Bool) (reach : ShmemReach)
    (w : CellWrites) (vals : Fin G.numRanks → Fin G.numRanks → Fin G.tokensPerRank →
      Fin G.topk → Fin G.nChunks → Fin G.nPerChunk → ℝ)
    (s₀ : DistState) {cs : Schedule} {f : Config (RingPC G)}
    (run : Run (ringLaunch G persist reach w vals)
      ((ringLaunch G persist reach w vals).initial s₀) cs f)
    (hcomp : Complete f) :
    1 ≤ cs.length := by
  cases run with
  | nil =>
    have hnone := hcomp.1 (prodAgent G ⟨0, G.numRanks_pos⟩ ⟨0, G.nChunks_pos⟩ ⟨0, G.numProd_pos⟩)
    change (Launch.initial (ringLaunch G persist reach w vals) s₀).pc
      (RingWho.prod ⟨0, G.numRanks_pos⟩ ⟨0, G.nChunks_pos⟩ ⟨0, G.numProd_pos⟩).agent = none at hnone
    simp [Launch.initial, ringLaunch, ringWho?_agent] at hnone
  | cons _ _ => simp

private theorem a2a_complete_nonempty (G : D4Geom) (persist : Bool) (reach : ShmemReach)
    (w : CellWrites) (vals : Fin G.numRanks → Fin G.numRanks → Fin G.tokensPerRank →
      Fin G.topk → Fin G.nChunks → Fin G.nPerChunk → ℝ)
    (s₀ : DistState) {cs : Schedule} {f : Config (A2APC G)}
    (run : Run (a2aLaunch G persist reach w vals)
      ((a2aLaunch G persist reach w vals).initial s₀) cs f)
    (hcomp : Complete f) :
    1 ≤ cs.length := by
  cases run with
  | nil =>
    have hnone := hcomp.1 (prodAgent G ⟨0, G.numRanks_pos⟩ ⟨0, G.nChunks_pos⟩ ⟨0, G.numProd_pos⟩)
    change (Launch.initial (a2aLaunch G persist reach w vals) s₀).pc
      (A2AWho.prod ⟨0, G.numRanks_pos⟩ ⟨0, G.nChunks_pos⟩ ⟨0, G.numProd_pos⟩).agent = none at hnone
    simp [Launch.initial, a2aLaunch, a2aWho?_agent] at hnone
  | cons _ _ => simp

/-! ## 4-Rank Non-Vacuous Step-Bound Witnesses (`geom4x6`, `reach = .ownRank`) -/

/-- Non-vacuous 4-rank Ring step-bound witness (`geom4x6`, `reach = .ownRank`, both `persist`,
zero A21/A22): every run from `zeroState 4` has at most `1640` scheduler choices, and a
non-empty completed run (`1 ≤ cs.length ≤ 1640`) exists. -/
theorem d4_geom4x6_ring_step_bound (persist : Bool) :
    (∀ cs f, Run (ringLaunch geom4x6 persist .ownRank putCellWrites (unitVals geom4x6))
      ((ringLaunch geom4x6 persist .ownRank putCellWrites (unitVals geom4x6)).initial (zeroState 4)) cs f →
      cs.length ≤ 1640) ∧
    (∃ cs f, Run (ringLaunch geom4x6 persist .ownRank putCellWrites (unitVals geom4x6))
      ((ringLaunch geom4x6 persist .ownRank putCellWrites (unitVals geom4x6)).initial (zeroState 4)) cs f ∧
      Complete f ∧ 1 ≤ cs.length ∧ cs.length ≤ 1640) := by
  have hall : ∀ cs f,
      Run (ringLaunch geom4x6 persist .ownRank putCellWrites (unitVals geom4x6))
        ((ringLaunch geom4x6 persist .ownRank putCellWrites (unitVals geom4x6)).initial (zeroState 4)) cs f →
      cs.length ≤ 1640 := fun cs f run =>
    ringGeom_step_bound geom4x6 persist .ownRank putCellWrites (unitVals geom4x6) (zeroState 4) run
  obtain ⟨cs, f, hrun, hcomp⟩ :=
    ringGeom_can_complete geom4x6 persist .ownRank putCellWrites (unitVals geom4x6)
      (zeroState 4) (zeroState_clearedRing geom4x6) [] _ (.nil _)
  exact ⟨hall, cs, f, hrun, hcomp, ring_complete_nonempty _ _ _ _ _ _ hrun hcomp, hall cs f hrun⟩

/-- Non-vacuous 4-rank A2A step-bound witness (`geom4x6`, `reach = .ownRank`, both `persist`,
zero A21/A22): every run from `zeroState 4` has at most `728` scheduler choices, and a
non-empty completed run (`1 ≤ cs.length ≤ 728`) exists. -/
theorem d4_geom4x6_a2a_step_bound (persist : Bool) :
    (∀ cs f, Run (a2aLaunch geom4x6 persist .ownRank putCellWrites (unitVals geom4x6))
      ((a2aLaunch geom4x6 persist .ownRank putCellWrites (unitVals geom4x6)).initial (zeroState 4)) cs f →
      cs.length ≤ 728) ∧
    (∃ cs f, Run (a2aLaunch geom4x6 persist .ownRank putCellWrites (unitVals geom4x6))
      ((a2aLaunch geom4x6 persist .ownRank putCellWrites (unitVals geom4x6)).initial (zeroState 4)) cs f ∧
      Complete f ∧ 1 ≤ cs.length ∧ cs.length ≤ 728) := by
  have hall : ∀ cs f,
      Run (a2aLaunch geom4x6 persist .ownRank putCellWrites (unitVals geom4x6))
        ((a2aLaunch geom4x6 persist .ownRank putCellWrites (unitVals geom4x6)).initial (zeroState 4)) cs f →
      cs.length ≤ 728 := fun cs f run =>
    a2aGeom_step_bound geom4x6 persist .ownRank putCellWrites (unitVals geom4x6) (zeroState 4) run
  obtain ⟨cs, f, hrun, hcomp⟩ :=
    a2aGeom_can_complete geom4x6 persist .ownRank putCellWrites (unitVals geom4x6)
      (zeroState 4) (zeroState_clearedA2A geom4x6) [] _ (.nil _)
  exact ⟨hall, cs, f, hrun, hcomp, a2a_complete_nonempty _ _ _ _ _ _ hrun hcomp, hall cs f hrun⟩

/-! ## 2-Rank Specialization Witnesses (Comparison with `#1802`: 88 ≤ 120, 54 ≤ 104) -/

/-- Two-rank Ring specialization witness (`geom2Ring`, `reach = .ownRank`, both `persist`,
zero A21/A22): every run has `cs.length ≤ 88` (`88 ≤ 120`) and a non-empty completed run exists. -/
theorem d4_geom2_ring_step_bound (persist : Bool) :
    (∀ cs f, Run (ringLaunch geom2Ring persist .ownRank putCellWrites (unitVals geom2Ring))
      ((ringLaunch geom2Ring persist .ownRank putCellWrites (unitVals geom2Ring)).initial (zeroState 2)) cs f →
      cs.length ≤ 88 ∧ 88 ≤ 120) ∧
    (∃ cs f, Run (ringLaunch geom2Ring persist .ownRank putCellWrites (unitVals geom2Ring))
      ((ringLaunch geom2Ring persist .ownRank putCellWrites (unitVals geom2Ring)).initial (zeroState 2)) cs f ∧
      Complete f ∧ 1 ≤ cs.length ∧ cs.length ≤ 88) := by
  have hall : ∀ cs f,
      Run (ringLaunch geom2Ring persist .ownRank putCellWrites (unitVals geom2Ring))
        ((ringLaunch geom2Ring persist .ownRank putCellWrites (unitVals geom2Ring)).initial (zeroState 2)) cs f →
      cs.length ≤ 88 ∧ 88 ≤ 120 := fun cs f run =>
    ringGeom_step_bound_twoRanks geom2Ring rfl rfl rfl rfl persist .ownRank putCellWrites
      (unitVals geom2Ring) (zeroState 2) run
  obtain ⟨cs, f, hrun, hcomp⟩ :=
    ringGeom_can_complete geom2Ring persist .ownRank putCellWrites (unitVals geom2Ring)
      (zeroState 2) (zeroState_clearedRing geom2Ring) [] _ (.nil _)
  exact ⟨hall, cs, f, hrun, hcomp, ring_complete_nonempty _ _ _ _ _ _ hrun hcomp, (hall cs f hrun).1⟩

/-- Two-rank A2A specialization witness (`geom2Ring`, which has `numA2ACtas = 1`, `reach = .ownRank`,
both `persist`, zero A21/A22): every run has `cs.length ≤ 54` (`54 ≤ 104`) and a non-empty
completed run exists. -/
theorem d4_geom2_a2a_step_bound (persist : Bool) :
    (∀ cs f, Run (a2aLaunch geom2Ring persist .ownRank putCellWrites (unitVals geom2Ring))
      ((a2aLaunch geom2Ring persist .ownRank putCellWrites (unitVals geom2Ring)).initial (zeroState 2)) cs f →
      cs.length ≤ 54 ∧ 54 ≤ 104) ∧
    (∃ cs f, Run (a2aLaunch geom2Ring persist .ownRank putCellWrites (unitVals geom2Ring))
      ((a2aLaunch geom2Ring persist .ownRank putCellWrites (unitVals geom2Ring)).initial (zeroState 2)) cs f ∧
      Complete f ∧ 1 ≤ cs.length ∧ cs.length ≤ 54) := by
  have hall : ∀ cs f,
      Run (a2aLaunch geom2Ring persist .ownRank putCellWrites (unitVals geom2Ring))
        ((a2aLaunch geom2Ring persist .ownRank putCellWrites (unitVals geom2Ring)).initial (zeroState 2)) cs f →
      cs.length ≤ 54 ∧ 54 ≤ 104 := fun cs f run =>
    a2aGeom_step_bound_twoRanks geom2Ring rfl rfl rfl rfl persist .ownRank putCellWrites
      (unitVals geom2Ring) (zeroState 2) run
  obtain ⟨cs, f, hrun, hcomp⟩ :=
    a2aGeom_can_complete geom2Ring persist .ownRank putCellWrites (unitVals geom2Ring)
      (zeroState 2) (zeroState_clearedA2A geom2Ring) [] _ (.nil _)
  exact ⟨hall, cs, f, hrun, hcomp, a2a_complete_nonempty _ _ _ _ _ _ hrun hcomp, (hall cs f hrun).1⟩

/-! ## Axiom and Trust Audits -/

#axiomsClean d4_geom4x6_ring_step_bound
#axiomsClean d4_geom4x6_a2a_step_bound
#axiomsClean d4_geom2_ring_step_bound
#axiomsClean d4_geom2_a2a_step_bound

/--
info: Trust assumptions used by VeriTile.Bench.MoeReduceRS.OtherGeomRing.ringGeom_step_bound:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.MoeReduceRS.OtherGeomRing.ringGeom_step_bound

/--
info: Trust assumptions used by VeriTile.Bench.MoeReduceRS.OtherGeomRing.ringGeom_step_bound_twoRanks:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.MoeReduceRS.OtherGeomRing.ringGeom_step_bound_twoRanks

/--
info: Trust assumptions used by VeriTile.Bench.MoeReduceRS.OtherGeomA2A.a2aGeom_step_bound:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.MoeReduceRS.OtherGeomA2A.a2aGeom_step_bound

/--
info: Trust assumptions used by VeriTile.Bench.MoeReduceRS.OtherGeomA2A.a2aGeom_step_bound_twoRanks:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.MoeReduceRS.OtherGeomA2A.a2aGeom_step_bound_twoRanks

/--
info: Trust assumptions used by d4_geom4x6_ring_step_bound:
  none
-/
#guard_msgs in
#print_trust_assumptions d4_geom4x6_ring_step_bound

/--
info: Trust assumptions used by d4_geom4x6_a2a_step_bound:
  none
-/
#guard_msgs in
#print_trust_assumptions d4_geom4x6_a2a_step_bound

/--
info: Trust assumptions used by d4_geom2_ring_step_bound:
  none
-/
#guard_msgs in
#print_trust_assumptions d4_geom2_ring_step_bound

/--
info: Trust assumptions used by d4_geom2_a2a_step_bound:
  none
-/
#guard_msgs in
#print_trust_assumptions d4_geom2_a2a_step_bound

end VeriTile.Tests.D4OtherGeomStepBound
