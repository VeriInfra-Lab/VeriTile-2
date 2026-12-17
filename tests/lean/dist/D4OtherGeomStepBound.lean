import bench.dist.moe.moe_reduce_rs.Proofs.OtherGeomStepBound
import bench.dist.moe.moe_reduce_rs.Proofs.OtherGeomRingProofs
import bench.dist.moe.moe_reduce_rs.Proofs.OtherGeomA2AProofs
import VeriTile.Dist.FiniteRuns
import VeriTile.Dist.Meta.PrintTrustAssumptions
import VeriTile.Meta.StatementAudit

/-!
# D4 (`moe_reduce_rs`) Issue #1938: Public Client for Exact Parametric Step Bounds

Sibling public client (**zero `open private`**) for `OtherGeomStepBound`:

1. **4-rank non-vacuous attained witnesses & sharpness refutations (`geom4x6`):**
   `numRanks = 4`, `tokensPerRank = 3`, `topk = 2`, `nChunks = 2`, `nPerChunk = 2`,
   `numProdPerChunk = 2`, `numRingCtas = 6`, `numA2ACtas = 16`, `reach = .ownRank`,
   `putCellWrites`, both `persist` values:
   - Ring (`d4_geom4x6_ring_step_bound`): every run from `zeroState 4` has `cs.length ≤ 984`,
     an actual completed run attains `cs.length = 984`, and `¬ ∀ cs f, Run ... → cs.length ≤ 983`,
     with zero A21/A22.
   - A2A (`d4_geom4x6_a2a_step_bound`): every run from `zeroState 4` has `cs.length ≤ 592`,
     an actual completed run attains `cs.length = 592`, and `¬ ∀ cs f, Run ... → cs.length ≤ 591`,
     with zero A21/A22.
2. **2-rank specialization attained witnesses & sharpness refutations (`geom2Ring`):**
   - Ring (`d4_geom2_ring_step_bound`): every run from `zeroState 2` has `cs.length ≤ 68`
     (`68 ≤ 120`, the gate-checked, unsigned `#1802` bound `120`, `RingConsumerComplete.run_length_le`,
     on the signed two-rank compiled launch, rows 272–274), a completed run attains `cs.length = 68`,
     and `¬ ∀ cs f, Run ... → cs.length ≤ 67`.
   - A2A (`d4_geom2_a2a_step_bound`): every run from `zeroState 2` has `cs.length ≤ 50`
     (`50 ≤ 104`, the gate-checked, unsigned `#1802` bound `104`, `A2AConsumerMeasure.run_length_le`,
     on the signed two-rank compiled launch, rows 275–277), a completed run attains `cs.length = 50`,
     and `¬ ∀ cs f, Run ... → cs.length ≤ 49`.
3. **`#axiomsClean`** and **`#guard_msgs in #print_trust_assumptions`** pinning `none` on
   all headline, exactness-companion, and client theorems.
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

/-- 2-rank geometry matching the actor counts of the signed two-rank compiled launches
(`numRanks = 2`, `tokensPerRank = 1`, `topk = 2`, `nChunks = 1`, `nPerChunk = 1`,
`numProdPerChunk = 2`, `numRingCtas = 2`, `numA2ACtas = 1`). -/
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

/-! ## 4-Rank Non-Vacuous Attained Witnesses & Sharpness Refutations (`geom4x6`, `reach = .ownRank`) -/

/-- Non-vacuous 4-rank Ring exact step-bound witness (`geom4x6`, `reach = .ownRank`, both
`persist`, zero A21/A22): every run from `zeroState 4` has at most `984` scheduler choices,
an actual completed run attains `cs.length = 984`, and `983` is formally refuted. -/
theorem d4_geom4x6_ring_step_bound (persist : Bool) :
    (∀ cs f, Run (ringLaunch geom4x6 persist .ownRank putCellWrites (unitVals geom4x6))
      ((ringLaunch geom4x6 persist .ownRank putCellWrites (unitVals geom4x6)).initial (zeroState 4)) cs f →
      cs.length ≤ 984) ∧
    (∃ cs f, Run (ringLaunch geom4x6 persist .ownRank putCellWrites (unitVals geom4x6))
      ((ringLaunch geom4x6 persist .ownRank putCellWrites (unitVals geom4x6)).initial (zeroState 4)) cs f ∧
      Complete f ∧ cs.length = 984) ∧
    (¬ ∀ cs f, Run (ringLaunch geom4x6 persist .ownRank putCellWrites (unitVals geom4x6))
      ((ringLaunch geom4x6 persist .ownRank putCellWrites (unitVals geom4x6)).initial (zeroState 4)) cs f →
      cs.length ≤ 983) := by
  have hclr := zeroState_clearedRing geom4x6
  have hall : ∀ cs f,
      Run (ringLaunch geom4x6 persist .ownRank putCellWrites (unitVals geom4x6))
        ((ringLaunch geom4x6 persist .ownRank putCellWrites (unitVals geom4x6)).initial (zeroState 4)) cs f →
      cs.length ≤ 984 := fun cs f run =>
    ringGeom_step_bound geom4x6 persist .ownRank putCellWrites (unitVals geom4x6) (zeroState 4) hclr run
  obtain ⟨cs, f, hrun, hcomp⟩ :=
    ringGeom_can_complete geom4x6 persist .ownRank putCellWrites (unitVals geom4x6)
      (zeroState 4) hclr [] _ (.nil _)
  have hexact : cs.length = 984 :=
    ringGeom_complete_steps geom4x6 persist .ownRank putCellWrites (unitVals geom4x6)
      (zeroState 4) hclr hrun hcomp
  refine ⟨hall, ⟨cs, f, hrun, hcomp, hexact⟩, fun hle => ?_⟩
  have := hle cs f hrun
  omega

/-- Non-vacuous 4-rank A2A exact step-bound witness (`geom4x6`, `reach = .ownRank`, both
`persist`, zero A21/A22): every run from `zeroState 4` has at most `592` scheduler choices,
an actual completed run attains `cs.length = 592`, and `591` is formally refuted. -/
theorem d4_geom4x6_a2a_step_bound (persist : Bool) :
    (∀ cs f, Run (a2aLaunch geom4x6 persist .ownRank putCellWrites (unitVals geom4x6))
      ((a2aLaunch geom4x6 persist .ownRank putCellWrites (unitVals geom4x6)).initial (zeroState 4)) cs f →
      cs.length ≤ 592) ∧
    (∃ cs f, Run (a2aLaunch geom4x6 persist .ownRank putCellWrites (unitVals geom4x6))
      ((a2aLaunch geom4x6 persist .ownRank putCellWrites (unitVals geom4x6)).initial (zeroState 4)) cs f ∧
      Complete f ∧ cs.length = 592) ∧
    (¬ ∀ cs f, Run (a2aLaunch geom4x6 persist .ownRank putCellWrites (unitVals geom4x6))
      ((a2aLaunch geom4x6 persist .ownRank putCellWrites (unitVals geom4x6)).initial (zeroState 4)) cs f →
      cs.length ≤ 591) := by
  have hclr := zeroState_clearedA2A geom4x6
  have hall : ∀ cs f,
      Run (a2aLaunch geom4x6 persist .ownRank putCellWrites (unitVals geom4x6))
        ((a2aLaunch geom4x6 persist .ownRank putCellWrites (unitVals geom4x6)).initial (zeroState 4)) cs f →
      cs.length ≤ 592 := fun cs f run =>
    a2aGeom_step_bound geom4x6 persist .ownRank putCellWrites (unitVals geom4x6) (zeroState 4) hclr run
  obtain ⟨cs, f, hrun, hcomp⟩ :=
    a2aGeom_can_complete geom4x6 persist .ownRank putCellWrites (unitVals geom4x6)
      (zeroState 4) hclr [] _ (.nil _)
  have hexact : cs.length = 592 :=
    a2aGeom_complete_steps geom4x6 persist .ownRank putCellWrites (unitVals geom4x6)
      (zeroState 4) hclr hrun hcomp
  refine ⟨hall, ⟨cs, f, hrun, hcomp, hexact⟩, fun hle => ?_⟩
  have := hle cs f hrun
  omega

/-! ## 2-Rank Specialization Attained Witnesses & Sharpness Refutations (68 ≤ 120, 50 ≤ 104) -/

/-- Two-rank Ring specialization witness (`geom2Ring`, `reach = .ownRank`, both `persist`,
zero A21/A22): every run has `cs.length ≤ 68` (`68 ≤ 120`), an actual completed run attains
`cs.length = 68`, and `67` is formally refuted. -/
theorem d4_geom2_ring_step_bound (persist : Bool) :
    (∀ cs f, Run (ringLaunch geom2Ring persist .ownRank putCellWrites (unitVals geom2Ring))
      ((ringLaunch geom2Ring persist .ownRank putCellWrites (unitVals geom2Ring)).initial (zeroState 2)) cs f →
      cs.length ≤ 68 ∧ 68 ≤ 120) ∧
    (∃ cs f, Run (ringLaunch geom2Ring persist .ownRank putCellWrites (unitVals geom2Ring))
      ((ringLaunch geom2Ring persist .ownRank putCellWrites (unitVals geom2Ring)).initial (zeroState 2)) cs f ∧
      Complete f ∧ cs.length = 68) ∧
    (¬ ∀ cs f, Run (ringLaunch geom2Ring persist .ownRank putCellWrites (unitVals geom2Ring))
      ((ringLaunch geom2Ring persist .ownRank putCellWrites (unitVals geom2Ring)).initial (zeroState 2)) cs f →
      cs.length ≤ 67) := by
  have hclr := zeroState_clearedRing geom2Ring
  have hall : ∀ cs f,
      Run (ringLaunch geom2Ring persist .ownRank putCellWrites (unitVals geom2Ring))
        ((ringLaunch geom2Ring persist .ownRank putCellWrites (unitVals geom2Ring)).initial (zeroState 2)) cs f →
      cs.length ≤ 68 ∧ 68 ≤ 120 := fun cs f run =>
    ringGeom_step_bound_twoRanks geom2Ring rfl rfl rfl rfl persist .ownRank putCellWrites
      (unitVals geom2Ring) (zeroState 2) hclr run
  obtain ⟨cs, f, hrun, hcomp⟩ :=
    ringGeom_can_complete geom2Ring persist .ownRank putCellWrites (unitVals geom2Ring)
      (zeroState 2) hclr [] _ (.nil _)
  have hexact : cs.length = 68 :=
    ringGeom_complete_steps geom2Ring persist .ownRank putCellWrites (unitVals geom2Ring)
      (zeroState 2) hclr hrun hcomp
  refine ⟨hall, ⟨cs, f, hrun, hcomp, hexact⟩, fun hle => ?_⟩
  have := hle cs f hrun
  omega

/-- Two-rank A2A specialization witness (`geom2Ring`, which has `numA2ACtas = 1`,
`reach = .ownRank`, both `persist`, zero A21/A22): every run has `cs.length ≤ 50`
(`50 ≤ 104`), an actual completed run attains `cs.length = 50`, and `49` is formally refuted. -/
theorem d4_geom2_a2a_step_bound (persist : Bool) :
    (∀ cs f, Run (a2aLaunch geom2Ring persist .ownRank putCellWrites (unitVals geom2Ring))
      ((a2aLaunch geom2Ring persist .ownRank putCellWrites (unitVals geom2Ring)).initial (zeroState 2)) cs f →
      cs.length ≤ 50 ∧ 50 ≤ 104) ∧
    (∃ cs f, Run (a2aLaunch geom2Ring persist .ownRank putCellWrites (unitVals geom2Ring))
      ((a2aLaunch geom2Ring persist .ownRank putCellWrites (unitVals geom2Ring)).initial (zeroState 2)) cs f ∧
      Complete f ∧ cs.length = 50) ∧
    (¬ ∀ cs f, Run (a2aLaunch geom2Ring persist .ownRank putCellWrites (unitVals geom2Ring))
      ((a2aLaunch geom2Ring persist .ownRank putCellWrites (unitVals geom2Ring)).initial (zeroState 2)) cs f →
      cs.length ≤ 49) := by
  have hclr := zeroState_clearedA2A geom2Ring
  have hall : ∀ cs f,
      Run (a2aLaunch geom2Ring persist .ownRank putCellWrites (unitVals geom2Ring))
        ((a2aLaunch geom2Ring persist .ownRank putCellWrites (unitVals geom2Ring)).initial (zeroState 2)) cs f →
      cs.length ≤ 50 ∧ 50 ≤ 104 := fun cs f run =>
    a2aGeom_step_bound_twoRanks geom2Ring rfl rfl rfl rfl persist .ownRank putCellWrites
      (unitVals geom2Ring) (zeroState 2) hclr run
  obtain ⟨cs, f, hrun, hcomp⟩ :=
    a2aGeom_can_complete geom2Ring persist .ownRank putCellWrites (unitVals geom2Ring)
      (zeroState 2) hclr [] _ (.nil _)
  have hexact : cs.length = 50 :=
    a2aGeom_complete_steps geom2Ring persist .ownRank putCellWrites (unitVals geom2Ring)
      (zeroState 2) hclr hrun hcomp
  refine ⟨hall, ⟨cs, f, hrun, hcomp, hexact⟩, fun hle => ?_⟩
  have := hle cs f hrun
  omega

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
info: Trust assumptions used by VeriTile.Bench.MoeReduceRS.OtherGeomRing.ringGeom_complete_steps:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.MoeReduceRS.OtherGeomRing.ringGeom_complete_steps

/--
info: Trust assumptions used by VeriTile.Bench.MoeReduceRS.OtherGeomRing.ringGeom_step_bound_sharp:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.MoeReduceRS.OtherGeomRing.ringGeom_step_bound_sharp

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
info: Trust assumptions used by VeriTile.Bench.MoeReduceRS.OtherGeomA2A.a2aGeom_complete_steps:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.MoeReduceRS.OtherGeomA2A.a2aGeom_complete_steps

/--
info: Trust assumptions used by VeriTile.Bench.MoeReduceRS.OtherGeomA2A.a2aGeom_step_bound_sharp:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.MoeReduceRS.OtherGeomA2A.a2aGeom_step_bound_sharp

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
