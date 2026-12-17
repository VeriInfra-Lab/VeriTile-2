import VeriTile.Dist.RankJob
import bench.dist.moe.moe_reduce_rs.Proofs.RingConsumerImplements
import bench.dist.moe.moe_reduce_rs.Proofs.A2AConsumerImplements
import bench.dist.moe.moe_reduce_rs.Proofs.A2AConsumerOwnRank
import bench.dist.moe.moe_reduce_rs.Proofs.OtherGeomRingProofs
import bench.dist.moe.moe_reduce_rs.Proofs.OtherGeomA2AProofs
import bench.dist.moe.moe_reduce_ar.Proofs.UnifiedCompiled
import bench.dist.moe.moe_reduce_ar.Proofs.ScaledConsumerProofs
import bench.dist.moe.moe_reduce_ar.Proofs.ScaledRawTransfer
import bench.dist.moe.moe_reduce_ar.Proofs.MultiRank
import bench.dist.moe.moe_reduce_ar.Proofs.OwnRank
import tests.lean.dist.D4A2AConsumerOwnRank
import tests.lean.dist.D4OtherGeometries
import tests.lean.dist.D5RestCompiled
import tests.lean.dist.D5OwnRank
import tests.lean.dist.D5MultiRank
import tests.lean.dist.FetchAddObservation

/-! #1787 / #2037. Rank-job predicates for all signed D4 (`moe_reduce_rs`) and
D5 (`moe_reduce_ar`) launches on `main`.

- `d4Job` covers the 2-rank compiled ring consumer launch (rows 272–274), the
  2-rank compiled A2A consumer launch (rows 275–277), the 2-rank A2A own-rank
  companion (rows 325–327), and the parametric `D4Geom` ring and A2A launches
  (rows 303–310).
- `d5Job` covers the 2-rank compiled unified producer+consumer launch
  (rows 228–230), the 2-rank compiled scaled consumer launch (rows 231–233),
  the 2-rank raw `agentProgram` scaled consumer launch (rows 234–238), the
  parametric `Geo` multi-rank launch (rows 311–314), and all eleven own-rank
  companions (rows 332–342).

No signed D4 or D5 statement currently takes `d4Job` or `d5Job` as a premise.
All checks use public exports only (zero `open private`) and zero trust
assumptions (`none`). -/

namespace VeriTile.Tests.RankJobD4D5

open VeriTile VeriTile.Triton VeriTile.Dist
open VeriTile.Tests.FetchAddObservation (putCellWrites)

noncomputable section

/-- Two `RankJob` witnesses on the same launch must agree on the rank count. -/
private theorem rankJob_unique_width {P : Type} {l : Launch P} {n m : Nat} {s t : DistState}
    (h1 : RankJob n l s) (h2 : RankJob m l t) : n = m := by
  apply Nat.le_antisymm
  · by_contra hgt
    have hlt : m < n := Nat.lt_of_not_ge hgt
    obtain ⟨a, ha, active⟩ := h1.represented ⟨m, hlt⟩
    have hb := h2.bounded a active
    rw [ha] at hb
    exact Nat.lt_irrefl m hb
  · by_contra hgt
    have hlt : n < m := Nat.lt_of_not_ge hgt
    obtain ⟨a, ha, active⟩ := h2.represented ⟨n, hlt⟩
    have hb := h1.bounded a active
    rw [ha] at hb
    exact Nat.lt_irrefl n hb

/-! ## D4 (`moe_reduce_rs`) -/

section D4

open VeriTile.Bench.MoeReduceRS
open VeriTile.Bench.MoeReduceRS.OtherGeom

/-- Every signed D4 (`moe_reduce_rs`) launch configuration on `main`:
- `ring2`: 2-rank compiled ring consumer + repaired producers (rows 272–274);
- `a2a2`: 2-rank compiled A2A consumer + K11 lanes + repaired producers (rows 275–277);
- `a2a2OwnRank`: 2-rank compiled A2A own-rank companion (rows 325–327);
- `ringGeom`: parametric `D4Geom` ring launch (rows 303–306);
- `a2aGeom`: parametric `D4Geom` A2A launch (rows 307–310). -/
inductive D4Launch where
  | ring2 (keep : Bool)
  | a2a2 (keep : Bool)
  | a2a2OwnRank (keep : Bool)
  | ringGeom (G : D4Geom) (persist : Bool) (reach : ShmemReach)
      (vals : Fin G.numRanks → Fin G.numRanks → Fin G.tokensPerRank →
        Fin G.topk → Fin G.nChunks → Fin G.nPerChunk → ℝ)
  | a2aGeom (G : D4Geom) (persist : Bool) (reach : ShmemReach)
      (vals : Fin G.numRanks → Fin G.numRanks → Fin G.tokensPerRank →
        Fin G.topk → Fin G.nChunks → Fin G.nPerChunk → ℝ)

/-- Expected rank count of each signed D4 launch configuration. -/
def D4Launch.numRanks : D4Launch → Nat
  | .ring2 _ | .a2a2 _ | .a2a2OwnRank _ => 2
  | .ringGeom G _ _ _ | .a2aGeom G _ _ _ => G.numRanks

/-- Rank-job predicate for all signed D4 (`moe_reduce_rs`) launches on `main`.
No signed D4 statement currently uses `d4Job`. -/
def d4Job (n : Nat) (cfg : D4Launch) (w : CellWrites) (s : DistState) : Prop :=
  match cfg with
  | .ring2 keep =>
      RankJob n (RingConsumerSound.launch keep w) s
  | .a2a2 keep =>
      RankJob n (A2AConsumerSound.launch keep w) s
  | .a2a2OwnRank keep =>
      RankJob n (A2AConsumerOwnRank.launchOwnRank keep w) s
  | .ringGeom G persist reach vals =>
      RankJob n (OtherGeomRing.ringLaunch G persist reach w vals) s
  | .a2aGeom G persist reach vals =>
      RankJob n (OtherGeomA2A.a2aLaunch G persist reach w vals) s

private theorem d4_ring2_job (keep : Bool) (w : CellWrites) {s : DistState}
    (size : s.numRanks = 2) : d4Job 2 (.ring2 keep) w s := by
  refine ⟨by decide, size, ?_, ?_⟩
  · intro a ha
    change ((RingConsumerSound.who? a).map RingConsumerSound.startOf).isSome at ha
    cases hw : RingConsumerSound.who? a with
    | none => simp [hw] at ha
    | some x =>
      rw [RingConsumerSound.eq_of_who? hw]
      cases x with
      | ring r _ => exact r.isLt
      | prod r _ => exact r.isLt
  · intro r
    let x : RingConsumerSound.Who := .ring r ⟨0, by decide⟩
    refine ⟨x.agent, rfl, ?_⟩
    change ((RingConsumerSound.who? x.agent).map RingConsumerSound.startOf).isSome
    rw [RingConsumerSound.who?_agent]
    rfl

private theorem d4_a2a2_job (keep : Bool) (w : CellWrites) {s : DistState}
    (size : s.numRanks = 2) : d4Job 2 (.a2a2 keep) w s := by
  refine ⟨by decide, size, ?_, ?_⟩
  · intro a ha
    change ((A2AConsumerSound.who? a).map A2AConsumerSound.startOf).isSome at ha
    cases hw : A2AConsumerSound.who? a with
    | none => simp [hw] at ha
    | some x =>
      rw [A2AConsumerSound.eq_of_who? hw]
      cases x with
      | cta r => exact r.isLt
      | lane r _ => exact r.isLt
      | prod r _ => exact r.isLt
  · intro r
    let x : A2AConsumerSound.Who := .cta r
    refine ⟨x.agent, rfl, ?_⟩
    change ((A2AConsumerSound.who? x.agent).map A2AConsumerSound.startOf).isSome
    rw [A2AConsumerSound.who?_agent]
    rfl

private theorem d4_ringGeom_job (G : D4Geom) (persist : Bool) (reach : ShmemReach)
    (vals : Fin G.numRanks → Fin G.numRanks → Fin G.tokensPerRank →
      Fin G.topk → Fin G.nChunks → Fin G.nPerChunk → ℝ)
    (w : CellWrites) {s : DistState} (size : s.numRanks = G.numRanks) :
    d4Job G.numRanks (.ringGeom G persist reach vals) w s := by
  refine ⟨G.numRanks_pos, size, ?_, ?_⟩
  · intro a ha
    dsimp only [OtherGeomRing.ringLaunch] at ha
    cases hw : OtherGeomRing.ringWho? G a with
    | none => simp [hw] at ha
    | some x =>
      rw [OtherGeomRing.eq_of_ringWho? hw]
      cases x with
      | prod r _ _ => exact r.isLt
      | ring r _ => exact r.isLt
  · intro r
    let x : OtherGeomRing.RingWho G := .ring r ⟨0, G.numRingCtas_pos⟩
    refine ⟨x.agent, rfl, ?_⟩
    dsimp only [OtherGeomRing.ringLaunch]
    rw [OtherGeomRing.ringWho?_agent]
    rfl

private theorem d4_a2aGeom_job (G : D4Geom) (persist : Bool) (reach : ShmemReach)
    (vals : Fin G.numRanks → Fin G.numRanks → Fin G.tokensPerRank →
      Fin G.topk → Fin G.nChunks → Fin G.nPerChunk → ℝ)
    (w : CellWrites) {s : DistState} (size : s.numRanks = G.numRanks) :
    d4Job G.numRanks (.a2aGeom G persist reach vals) w s := by
  refine ⟨G.numRanks_pos, size, ?_, ?_⟩
  · intro a ha
    dsimp only [OtherGeomA2A.a2aLaunch] at ha
    cases hw : OtherGeomA2A.a2aWho? G a with
    | none => simp [hw] at ha
    | some x =>
      rw [OtherGeomA2A.eq_of_a2aWho? hw]
      cases x with
      | prod r _ _ => exact r.isLt
      | a2a r _ => exact r.isLt
  · intro r
    let x : OtherGeomA2A.A2AWho G := .a2a r ⟨0, G.numA2ACtas_pos⟩
    refine ⟨x.agent, rfl, ?_⟩
    dsimp only [OtherGeomA2A.a2aLaunch]
    rw [OtherGeomA2A.a2aWho?_agent]
    rfl

/-- General rank-job theorem covering every signed D4 launch configuration
(2-rank compiled ring, A2A, A2A own-rank, and parametric symbolic-rank
`G.numRanks` ring and A2A launches). -/
theorem d4_of_size (cfg : D4Launch) (w : CellWrites) {s : DistState}
    (size : s.numRanks = cfg.numRanks) : d4Job cfg.numRanks cfg w s := by
  cases cfg with
  | ring2 keep => exact d4_ring2_job keep w size
  | a2a2 keep => exact d4_a2a2_job keep w size
  | a2a2OwnRank keep =>
      have h := d4_a2a2_job keep w size
      exact ⟨h.positive, h.size, h.bounded, h.represented⟩
  | ringGeom G persist reach vals => exact d4_ringGeom_job G persist reach vals w size
  | a2aGeom G persist reach vals => exact d4_a2aGeom_job G persist reach vals w size

/-- Every signed D4 launch uniquely fixes its rank count to `cfg.numRanks`. -/
theorem d4_rankCount_unique {n : Nat} {cfg : D4Launch} {w : CellWrites} {s : DistState}
    (job : d4Job n cfg w s) : n = cfg.numRanks := by
  have ref := d4_of_size cfg w (s := { s with numRanks := cfg.numRanks }) rfl
  cases cfg with
  | ring2 _ | a2a2 _ | a2a2OwnRank _ | ringGeom _ _ _ _ | a2aGeom _ _ _ _ =>
      exact rankJob_unique_width job ref

/-- Concrete 2-rank compiled D4 witnesses on the exact signed initial states:
ring first-call (`rows 272–274`), ring non-zero payload (`rows 272–274`), A2A
first-call (`rows 275–277`), and A2A own-rank non-zero (`rows 325–327`). -/
theorem d4_two_rank_witness (keep : Bool) :
    d4Job 2 (.ring2 keep) putCellWrites
      (RingConsumerComplete.ringInstalled RingConsumerComplete.firstCall) ∧
    d4Job 2 (.ring2 keep) putCellWrites
      (RingConsumerComplete.ringInstalled RingConsumerImplements.nonzeroCall) ∧
    d4Job 2 (.a2a2 keep) putCellWrites
      (A2AConsumerComplete.installed (A2AConsumerComplete.symmInstalled A2AConsumerComplete.firstCall)) ∧
    d4Job 2 (.a2a2OwnRank keep) putCellWrites
      (A2AConsumerComplete.installed VeriTile.Tests.D4A2AConsumerOwnRank.d4A2aOwnRankNonzeroCall) :=
  ⟨d4_of_size (.ring2 keep) putCellWrites rfl,
   d4_of_size (.ring2 keep) putCellWrites rfl,
   d4_of_size (.a2a2 keep) putCellWrites rfl,
   d4_of_size (.a2a2OwnRank keep) putCellWrites rfl⟩

/-- Concrete parametric 4-rank (`geom4x6`, `n = 4`) D4 witnesses for both
`OtherGeomRing` (`rows 303–306`) and `OtherGeomA2A` (`rows 307–310`) on the
concrete 4-rank initial state `cleanState4`. -/
theorem d4_geom4x6_witness (persist : Bool) (reach : ShmemReach) :
    geom4x6.numRanks = 4 ∧
    d4Job 4 (.ringGeom geom4x6 persist reach vals4x6) putCellWrites cleanState4 ∧
    d4Job 4 (.a2aGeom geom4x6 persist reach vals4x6) putCellWrites cleanState4 :=
  ⟨rfl,
   d4_of_size (.ringGeom geom4x6 persist reach vals4x6) putCellWrites rfl,
   d4_of_size (.a2aGeom geom4x6 persist reach vals4x6) putCellWrites rfl⟩

/-! ### D4 negative checks -/

/-- Negative (1): `n = 0` is rejected for every D4 launch configuration and state. -/
theorem d4_neg_zero_ranks (cfg : D4Launch) (w : CellWrites) (s : DistState) :
    ¬ d4Job 0 cfg w s := by
  intro job
  cases cfg with
  | ring2 _ | a2a2 _ | a2a2OwnRank _ | ringGeom _ _ _ _ | a2aGeom _ _ _ _ =>
      exact Nat.lt_irrefl 0 job.positive

/-- Negative (2): wrong rank count `n ≠ cfg.numRanks` fails even when `s.numRanks = n`
(tested on 2-rank compiled ring at `n = 4`, A2A own-rank at `n = 3`, and 4-rank
`geom4x6` ring & A2A at `n = 2`). -/
theorem d4_neg_wrong_numRanks (keep persist : Bool) (reach : ShmemReach) :
    ¬ d4Job 4 (.ring2 keep) putCellWrites
        { RingConsumerComplete.firstCall with numRanks := 4 } ∧
    ¬ d4Job 3 (.a2a2OwnRank keep) putCellWrites
        { VeriTile.Tests.D4A2AConsumerOwnRank.d4A2aOwnRankNonzeroCall with numRanks := 3 } ∧
    ¬ d4Job 2 (.ringGeom geom4x6 persist reach vals4x6) putCellWrites
        { cleanState4 with numRanks := 2 } ∧
    ¬ d4Job 2 (.a2aGeom geom4x6 persist reach vals4x6) putCellWrites
        { cleanState4 with numRanks := 2 } := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro h; exact absurd (show 4 = 2 from d4_rankCount_unique h) (by decide)
  · intro h; exact absurd (show 3 = 2 from d4_rankCount_unique h) (by decide)
  · intro h; exact absurd (show 2 = 4 from d4_rankCount_unique h) (by decide)
  · intro h; exact absurd (show 2 = 4 from d4_rankCount_unique h) (by decide)

/-- Negative (3): mismatched state `s.numRanks ≠ n` fails even when `n = cfg.numRanks`. -/
theorem d4_neg_mismatched_state_numRanks (keep persist : Bool) (reach : ShmemReach) :
    ¬ d4Job 2 (.ring2 keep) putCellWrites
        { RingConsumerComplete.firstCall with numRanks := 4 } ∧
    ¬ d4Job 4 (.ringGeom geom4x6 persist reach vals4x6) putCellWrites
        { cleanState4 with numRanks := 2 } := by
  refine ⟨?_, ?_⟩
  · intro h; exact absurd h.size (by decide)
  · intro h; exact absurd h.size (by decide)

/-- Negative (4): dropping a rank slice (rank 1 from 2-rank ring, or rank 3 from
4-rank `geom4x6` ring) breaks `RankJob` representation. -/
theorem d4_neg_dropped_rank_slice (keep persist : Bool) (reach : ShmemReach) :
    let l2 := { RingConsumerSound.launch keep putCellWrites with
      start := fun a => if a.rankOf = 1 then none
        else (RingConsumerSound.launch keep putCellWrites).start a }
    let l4 := { OtherGeomRing.ringLaunch geom4x6 persist reach putCellWrites vals4x6 with
      start := fun a => if a.rankOf = 3 then none
        else (OtherGeomRing.ringLaunch geom4x6 persist reach putCellWrites vals4x6).start a }
    ¬ RankJob 2 l2 RingConsumerComplete.firstCall ∧
    ¬ RankJob 4 l4 cleanState4 := by
  refine ⟨?_, ?_⟩
  · intro h
    obtain ⟨a, ha, active⟩ := h.represented ⟨1, by decide⟩
    change a.rankOf = 1 at ha
    simp [ha] at active
  · intro h
    obtain ⟨a, ha, active⟩ := h.represented ⟨3, by decide⟩
    change a.rankOf = 3 at ha
    simp [ha] at active

/-- Negative (5): adding an active out-of-range rank agent (rank 2 in a 2-rank A2A
launch, or rank 4 in a 4-rank `geom4x6` A2A launch) breaks `RankJob.bounded`. -/
theorem d4_neg_out_of_range_rank (keep persist : Bool) (reach : ShmemReach) :
    let extra2 : Agent := .cta ⟨2, [0]⟩
    let l2 := { A2AConsumerSound.launch keep putCellWrites with
      start := fun a => if a = extra2 then some (.cta .start)
        else (A2AConsumerSound.launch keep putCellWrites).start a }
    let extra4 : Agent := .cta ⟨4, [2, 0, 0]⟩
    let l4 := { OtherGeomA2A.a2aLaunch geom4x6 persist reach putCellWrites vals4x6 with
      start := fun a => if a = extra4 then some .a2aInit
        else (OtherGeomA2A.a2aLaunch geom4x6 persist reach putCellWrites vals4x6).start a }
    ¬ RankJob 2 l2 A2AConsumerComplete.firstCall ∧
    ¬ RankJob 4 l4 cleanState4 := by
  refine ⟨?_, ?_⟩
  · intro h
    have hb := h.bounded (.cta ⟨2, [0]⟩) (by simp)
    exact Nat.lt_irrefl 2 hb
  · intro h
    have hb := h.bounded (.cta ⟨4, [2, 0, 0]⟩) (by simp)
    exact Nat.lt_irrefl 4 hb

end D4

/-! ## D5 (`moe_reduce_ar`) -/

section D5

open VeriTile.Bench.MoeReduceAR

/-- Every signed D5 (`moe_reduce_ar`) launch configuration on `main`:
- `unified`: 2-rank compiled unified producer + consumer (rows 228–230);
- `unifiedOwnRank`: 2-rank unified own-rank companion (rows 332–334);
- `scaled`: 2-rank compiled scaled consumer (rows 231–233);
- `scaledOwnRank`: 2-rank scaled own-rank companion (rows 335–337);
- `scaledSource`: 2-rank raw `agentProgram` scaled consumer (rows 234–238);
- `scaledSourceOwnRank`: 2-rank raw scaled own-rank companion (rows 338–342);
- `multiRank`: parametric `Geo` multi-rank producer + consumer (rows 311–314). -/
inductive D5Launch where
  | unified (persistent : Bool) (inp : RepairedSourceConsumer.Inputs)
  | unifiedOwnRank (persistent : Bool) (inp : RepairedSourceConsumer.Inputs)
  | scaled (P : Nat) (hP : 0 < P) (twoChunks : Bool)
  | scaledOwnRank (P : Nat) (hP : 0 < P) (twoChunks : Bool)
  | scaledSource (P : Nat) (hP : 0 < P) (twoChunks : Bool)
  | scaledSourceOwnRank (P : Nat) (hP : 0 < P) (twoChunks : Bool)
  | multiRank (g : MultiRank.Geo) (inp : MultiRank.Inputs g) (reach : ShmemReach)

/-- Expected rank count of each signed D5 launch configuration. -/
def D5Launch.numRanks : D5Launch → Nat
  | .unified _ _ | .unifiedOwnRank _ _
  | .scaled _ _ _ | .scaledOwnRank _ _ _
  | .scaledSource _ _ _ | .scaledSourceOwnRank _ _ _ => 2
  | .multiRank g _ _ => g.R

/-- Rank-job predicate for all signed D5 (`moe_reduce_ar`) launches on `main`.
No signed D5 statement currently uses `d5Job`. -/
def d5Job (n : Nat) (cfg : D5Launch) (w : CellWrites) (s : DistState) : Prop :=
  match cfg with
  | .unified persistent inp =>
      RankJob n (UnifiedCompiled.unifiedLaunch persistent inp w) s
  | .unifiedOwnRank persistent inp =>
      RankJob n (OwnRank.unifiedLaunchOwnRank persistent inp w) s
  | .scaled P hP twoChunks =>
      RankJob n (ScaledConsumer.scaledLaunch P hP twoChunks w) s
  | .scaledOwnRank P hP twoChunks =>
      RankJob n (OwnRank.scaledLaunchOwnRank P hP twoChunks w) s
  | .scaledSource P hP twoChunks =>
      RankJob n (ScaledRawTransfer.scaledSourceLaunch P hP twoChunks w) s
  | .scaledSourceOwnRank P hP twoChunks =>
      RankJob n (OwnRank.scaledSourceLaunchOwnRank P hP twoChunks w) s
  | .multiRank g inp reach =>
      RankJob n (MultiRank.repMultiRankLaunch g inp reach w) s

private theorem d5_unified_job (persistent : Bool) (inp : RepairedSourceConsumer.Inputs)
    (w : CellWrites) {s : DistState} (size : s.numRanks = 2) :
    d5Job 2 (.unified persistent inp) w s := by
  refine ⟨by decide, size, ?_, ?_⟩
  · intro a ha
    match a with
    | .thread ⟨0, [2]⟩ 0 0 | .thread ⟨0, [3]⟩ 0 0
    | .thread ⟨1, [2]⟩ 0 0 | .thread ⟨1, [3]⟩ 0 0
    | .cta ⟨0, [0]⟩ | .cta ⟨0, [1]⟩
    | .cta ⟨1, [0]⟩ | .cta ⟨1, [1]⟩ => decide
    | .thread ⟨0, [0]⟩ 0 0 | .thread ⟨0, [1]⟩ 0 0
    | .thread ⟨0, [_ + 4]⟩ 0 0 | .thread ⟨0, []⟩ 0 0 | .thread ⟨0, _ :: _ :: _⟩ 0 0
    | .thread ⟨1, [0]⟩ 0 0 | .thread ⟨1, [1]⟩ 0 0
    | .thread ⟨1, [_ + 4]⟩ 0 0 | .thread ⟨1, []⟩ 0 0 | .thread ⟨1, _ :: _ :: _⟩ 0 0
    | .thread ⟨_ + 2, _⟩ 0 0
    | .thread _ (_ + 1) _ | .thread _ 0 (_ + 1)
    | .cta ⟨0, [_ + 2]⟩ | .cta ⟨0, []⟩ | .cta ⟨0, _ :: _ :: _⟩
    | .cta ⟨1, [_ + 2]⟩ | .cta ⟨1, []⟩ | .cta ⟨1, _ :: _ :: _⟩
    | .cta ⟨_ + 2, _⟩
    | .rank _ | .group _ _ =>
        simp [UnifiedCompiled.unifiedLaunch] at ha
  · intro r
    fin_cases r
    · exact ⟨.cta ⟨0, [0]⟩, rfl, rfl⟩
    · exact ⟨.cta ⟨1, [0]⟩, rfl, rfl⟩

private theorem d5_scaled_job (P : Nat) (hP : 0 < P) (twoChunks : Bool)
    (w : CellWrites) {s : DistState} (size : s.numRanks = 2) :
    d5Job 2 (.scaled P hP twoChunks) w s := by
  refine ⟨by decide, size, ?_, ?_⟩
  · intro a ha
    have ⟨r, _, hEq⟩ := (ScaledConsumer.scaledLaunch_start_iff P hP twoChunks w a).mp ha
    rw [hEq]
    exact r.isLt
  · intro r
    refine ⟨ScaledConsumer.cta r ⟨0, hP⟩, rfl, ?_⟩
    rw [ScaledConsumer.scaledLaunch_start_cta]
    rfl

private theorem d5_scaledSource_job (P : Nat) (hP : 0 < P) (twoChunks : Bool)
    (w : CellWrites) {s : DistState} (size : s.numRanks = 2) :
    d5Job 2 (.scaledSource P hP twoChunks) w s := by
  refine ⟨by decide, size, ?_, ?_⟩
  · intro a ha
    by_contra hout
    have hna : ¬ ∃ (r : Fin 2) (p : Fin P), a = ScaledConsumer.cta r p := by
      rintro ⟨r, p, rfl⟩
      exact hout r.isLt
    rw [ScaledRawTransfer.scaledSourceLaunch_start_none_of_not_cta P hP twoChunks w a hna] at ha
    contradiction
  · intro r
    refine ⟨ScaledConsumer.cta r ⟨0, hP⟩, rfl, ?_⟩
    rw [ScaledRawTransfer.scaledSourceLaunch_start_cta]
    rfl

private theorem d5_multiRank_job (g : MultiRank.Geo) (inp : MultiRank.Inputs g)
    (reach : ShmemReach) (w : CellWrites) {s : DistState} (size : s.numRanks = g.R) :
    d5Job g.R (.multiRank g inp reach) w s := by
  refine ⟨by have := g.hR; omega, size, ?_, ?_⟩
  · intro a ha
    dsimp only [MultiRank.repMultiRankLaunch, MultiRank.multiRankLaunch] at ha
    cases hdec : MultiRank.decodeAgent g a with
    | none => simp [hdec] at ha
    | some res =>
      cases res with
      | inl rp =>
        rcases rp with ⟨r, p⟩
        rw [(MultiRank.decodeAgent_eq_inl_iff g a r p).mp hdec]
        exact r.isLt
      | inr rck =>
        rcases rck with ⟨r, ch, k⟩
        rw [(MultiRank.decodeAgent_eq_inr_iff g a r ch k).mp hdec]
        exact r.isLt
  · intro r
    refine ⟨MultiRank.cons g r ⟨0, g.hP⟩, rfl, ?_⟩
    rw [MultiRank.repMultiRankLaunch, MultiRank.start_cons]
    rfl

/-- General rank-job theorem covering every signed D5 launch configuration
(2-rank unified, scaled, scaledSource, all three own-rank companions, and
parametric symbolic-rank `g.R` `MultiRank`). -/
theorem d5_of_size (cfg : D5Launch) (w : CellWrites) {s : DistState}
    (size : s.numRanks = cfg.numRanks) : d5Job cfg.numRanks cfg w s := by
  cases cfg with
  | unified persistent inp => exact d5_unified_job persistent inp w size
  | unifiedOwnRank persistent inp =>
      have h := d5_unified_job persistent inp w size
      exact ⟨h.positive, h.size, h.bounded, h.represented⟩
  | scaled P hP twoChunks => exact d5_scaled_job P hP twoChunks w size
  | scaledOwnRank P hP twoChunks =>
      have h := d5_scaled_job P hP twoChunks w size
      exact ⟨h.positive, h.size, h.bounded, h.represented⟩
  | scaledSource P hP twoChunks => exact d5_scaledSource_job P hP twoChunks w size
  | scaledSourceOwnRank P hP twoChunks =>
      have h := d5_scaledSource_job P hP twoChunks w size
      exact ⟨h.positive, h.size, h.bounded, h.represented⟩
  | multiRank g inp reach => exact d5_multiRank_job g inp reach w size

/-- Every signed D5 launch uniquely fixes its rank count to `cfg.numRanks`. -/
theorem d5_rankCount_unique {n : Nat} {cfg : D5Launch} {w : CellWrites} {s : DistState}
    (job : d5Job n cfg w s) : n = cfg.numRanks := by
  have ref := d5_of_size cfg w (s := { s with numRanks := cfg.numRanks }) rfl
  cases cfg with
  | unified _ _ | unifiedOwnRank _ _
  | scaled _ _ _ | scaledOwnRank _ _ _
  | scaledSource _ _ _ | scaledSourceOwnRank _ _ _
  | multiRank _ _ _ =>
      exact rankJob_unique_width job ref

/-- Concrete 2-rank compiled D5 witnesses on the exact signed initial states:
unified + unifiedOwnRank (`rows 228–230, 332–334`, with `UnifiedValidInit`),
scaled + scaledOwnRank (`rows 231–233, 335–337`, `P = 32, N_CHUNKS = 2`, with
`ScaledValidInit`), and scaledSource + scaledSourceOwnRank (`rows 234–238, 338–342`). -/
theorem d5_two_rank_witness (persistent : Bool) :
    UnifiedCompiled.UnifiedValidInit VeriTile.Tests.Dist.D5RestCompiled.uniSampleInit ∧
    d5Job 2 (.unified persistent VeriTile.Tests.Dist.D5RestCompiled.uniSampleInputs)
      putCellWrites VeriTile.Tests.Dist.D5RestCompiled.uniSampleInit ∧
    d5Job 2 (.unifiedOwnRank persistent VeriTile.Tests.D5OwnRank.uniSampleInputs)
      putCellWrites VeriTile.Tests.D5OwnRank.uniSampleInit ∧
    ScaledConsumer.ScaledValidInit 32 Bool.true VeriTile.Tests.D5OwnRank.sm32C2Inputs
      VeriTile.Tests.D5OwnRank.sm32C2Init ∧
    d5Job 2 (.scaled 32 (by decide) Bool.true)
      putCellWrites VeriTile.Tests.D5OwnRank.sm32C2Init ∧
    d5Job 2 (.scaledOwnRank 32 (by decide) Bool.true)
      putCellWrites VeriTile.Tests.D5OwnRank.sm32C2Init ∧
    d5Job 2 (.scaledSource 32 (by decide) Bool.true)
      putCellWrites VeriTile.Tests.D5OwnRank.sm32C2Init ∧
    d5Job 2 (.scaledSourceOwnRank 32 (by decide) Bool.true)
      putCellWrites VeriTile.Tests.D5OwnRank.sm32C2Init :=
  ⟨VeriTile.Tests.Dist.D5RestCompiled.uniSampleInit_valid,
   d5_of_size (.unified persistent VeriTile.Tests.Dist.D5RestCompiled.uniSampleInputs)
     putCellWrites rfl,
   d5_of_size (.unifiedOwnRank persistent VeriTile.Tests.D5OwnRank.uniSampleInputs)
     putCellWrites rfl,
   VeriTile.Tests.D5OwnRank.sm32C2Init_valid,
   d5_of_size (.scaled 32 (by decide) Bool.true) putCellWrites rfl,
   d5_of_size (.scaledOwnRank 32 (by decide) Bool.true) putCellWrites rfl,
   d5_of_size (.scaledSource 32 (by decide) Bool.true) putCellWrites rfl,
   d5_of_size (.scaledSourceOwnRank 32 (by decide) Bool.true) putCellWrites rfl⟩

/-- Concrete parametric 4-rank (`geo4`, `n = 4`) D5 `MultiRank` witness
(`rows 311–314`) alongside `ClearedFlags geo4 sampleInit4`. -/
theorem d5_multiRank_r4_witness (reach : ShmemReach) :
    VeriTile.Tests.Dist.D5MultiRank.geo4.R = 4 ∧
    MultiRank.ClearedFlags VeriTile.Tests.Dist.D5MultiRank.geo4
      VeriTile.Tests.Dist.D5MultiRank.sampleInit4 ∧
    d5Job 4 (.multiRank VeriTile.Tests.Dist.D5MultiRank.geo4
      VeriTile.Tests.Dist.D5MultiRank.sampleInputs4 reach)
      putCellWrites VeriTile.Tests.Dist.D5MultiRank.sampleInit4 :=
  ⟨rfl,
   VeriTile.Tests.Dist.D5MultiRank.sampleInit4_cleared,
   d5_of_size (.multiRank VeriTile.Tests.Dist.D5MultiRank.geo4
     VeriTile.Tests.Dist.D5MultiRank.sampleInputs4 reach) putCellWrites rfl⟩

/-! ### D5 negative checks -/

/-- Negative (1): `n = 0` is rejected for every D5 launch configuration and state. -/
theorem d5_neg_zero_ranks (cfg : D5Launch) (w : CellWrites) (s : DistState) :
    ¬ d5Job 0 cfg w s := by
  intro job
  cases cfg with
  | unified _ _ | unifiedOwnRank _ _
  | scaled _ _ _ | scaledOwnRank _ _ _
  | scaledSource _ _ _ | scaledSourceOwnRank _ _ _
  | multiRank _ _ _ =>
      exact Nat.lt_irrefl 0 job.positive

/-- Negative (2): wrong rank count `n ≠ cfg.numRanks` fails even when `s.numRanks = n`
(tested on 2-rank unified at `n = 4`, scaled at `n = 3`, scaledSourceOwnRank at `n = 4`,
and 4-rank `geo4` `MultiRank` at `n = 2`). -/
theorem d5_neg_wrong_numRanks (persistent : Bool) (reach : ShmemReach) :
    ¬ d5Job 4 (.unified persistent VeriTile.Tests.Dist.D5RestCompiled.uniSampleInputs)
        putCellWrites { VeriTile.Tests.Dist.D5RestCompiled.uniSampleInit with numRanks := 4 } ∧
    ¬ d5Job 3 (.scaled 32 (by decide) Bool.true)
        putCellWrites { VeriTile.Tests.D5OwnRank.sm32C2Init with numRanks := 3 } ∧
    ¬ d5Job 4 (.scaledSourceOwnRank 32 (by decide) Bool.true)
        putCellWrites { VeriTile.Tests.D5OwnRank.sm32C2Init with numRanks := 4 } ∧
    ¬ d5Job 2 (.multiRank VeriTile.Tests.Dist.D5MultiRank.geo4
        VeriTile.Tests.Dist.D5MultiRank.sampleInputs4 reach)
        putCellWrites { VeriTile.Tests.Dist.D5MultiRank.sampleInit4 with numRanks := 2 } := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro h; exact absurd (show 4 = 2 from d5_rankCount_unique h) (by decide)
  · intro h; exact absurd (show 3 = 2 from d5_rankCount_unique h) (by decide)
  · intro h; exact absurd (show 4 = 2 from d5_rankCount_unique h) (by decide)
  · intro h; exact absurd (show 2 = 4 from d5_rankCount_unique h) (by decide)

/-- Negative (3): mismatched state `s.numRanks ≠ n` fails even when `n = cfg.numRanks`. -/
theorem d5_neg_mismatched_state_numRanks (persistent : Bool) (reach : ShmemReach) :
    ¬ d5Job 2 (.unified persistent VeriTile.Tests.Dist.D5RestCompiled.uniSampleInputs)
        putCellWrites { VeriTile.Tests.Dist.D5RestCompiled.uniSampleInit with numRanks := 1 } ∧
    ¬ d5Job 4 (.multiRank VeriTile.Tests.Dist.D5MultiRank.geo4
        VeriTile.Tests.Dist.D5MultiRank.sampleInputs4 reach)
        putCellWrites { VeriTile.Tests.Dist.D5MultiRank.sampleInit4 with numRanks := 2 } := by
  refine ⟨?_, ?_⟩
  · intro h; exact absurd h.size (by decide)
  · intro h; exact absurd h.size (by decide)

/-- Negative (4): dropping a rank slice (rank 1 from 2-rank unified, or rank 3 from
4-rank `geo4` `MultiRank`) breaks `RankJob` representation. -/
theorem d5_neg_dropped_rank_slice (persistent : Bool) (reach : ShmemReach) :
    let l2 := { UnifiedCompiled.unifiedLaunch persistent
        VeriTile.Tests.Dist.D5RestCompiled.uniSampleInputs putCellWrites with
      start := fun a => if a.rankOf = 1 then none
        else (UnifiedCompiled.unifiedLaunch persistent
          VeriTile.Tests.Dist.D5RestCompiled.uniSampleInputs putCellWrites).start a }
    let l4 := { MultiRank.repMultiRankLaunch VeriTile.Tests.Dist.D5MultiRank.geo4
        VeriTile.Tests.Dist.D5MultiRank.sampleInputs4 reach putCellWrites with
      start := fun a => if a.rankOf = 3 then none
        else (MultiRank.repMultiRankLaunch VeriTile.Tests.Dist.D5MultiRank.geo4
          VeriTile.Tests.Dist.D5MultiRank.sampleInputs4 reach putCellWrites).start a }
    ¬ RankJob 2 l2 VeriTile.Tests.Dist.D5RestCompiled.uniSampleInit ∧
    ¬ RankJob 4 l4 VeriTile.Tests.Dist.D5MultiRank.sampleInit4 := by
  refine ⟨?_, ?_⟩
  · intro h
    obtain ⟨a, ha, active⟩ := h.represented ⟨1, by decide⟩
    change a.rankOf = 1 at ha
    simp [ha] at active
  · intro h
    obtain ⟨a, ha, active⟩ := h.represented ⟨3, by decide⟩
    change a.rankOf = 3 at ha
    simp [ha] at active

/-- Negative (5): adding an active out-of-range rank agent (rank 2 in a 2-rank
`scaledSource` launch, or rank 4 in a 4-rank `geo4` `MultiRank` launch) breaks
`RankJob.bounded`. -/
theorem d5_neg_out_of_range_rank (reach : ShmemReach) :
    let extra2 : Agent := .cta ⟨2, [0]⟩
    let l2 := { ScaledRawTransfer.scaledSourceLaunch 32 (by decide) Bool.true putCellWrites with
      start := fun a => if a = extra2 then some RepairedSourceConsumer.arFixedBody.start
        else (ScaledRawTransfer.scaledSourceLaunch 32 (by decide) Bool.true putCellWrites).start a }
    let extra4 : Agent := .cta ⟨4, [0]⟩
    let l4 := { MultiRank.repMultiRankLaunch VeriTile.Tests.Dist.D5MultiRank.geo4
        VeriTile.Tests.Dist.D5MultiRank.sampleInputs4 reach putCellWrites with
      start := fun a => if a = extra4
        then some (.consGemmWait (MultiRank.chZero VeriTile.Tests.Dist.D5MultiRank.geo4))
        else (MultiRank.repMultiRankLaunch VeriTile.Tests.Dist.D5MultiRank.geo4
          VeriTile.Tests.Dist.D5MultiRank.sampleInputs4 reach putCellWrites).start a }
    ¬ RankJob 2 l2 VeriTile.Tests.D5OwnRank.sm32C2Init ∧
    ¬ RankJob 4 l4 VeriTile.Tests.Dist.D5MultiRank.sampleInit4 := by
  refine ⟨?_, ?_⟩
  · intro h
    have hb := h.bounded (.cta ⟨2, [0]⟩) (by simp)
    exact Nat.lt_irrefl 2 hb
  · intro h
    have hb := h.bounded (.cta ⟨4, [0]⟩) (by simp)
    exact Nat.lt_irrefl 4 hb

end D5

/-! ## Axiom and Trust Assumption Audits -/

#axiomsClean rankJob_unique_width
/--
info: Trust assumptions used by rankJob_unique_width:
  none
-/
#guard_msgs in
#print_trust_assumptions rankJob_unique_width

#axiomsClean d4_ring2_job
/--
info: Trust assumptions used by d4_ring2_job:
  none
-/
#guard_msgs in
#print_trust_assumptions d4_ring2_job

#axiomsClean d4_a2a2_job
/--
info: Trust assumptions used by d4_a2a2_job:
  none
-/
#guard_msgs in
#print_trust_assumptions d4_a2a2_job

#axiomsClean d4_ringGeom_job
/--
info: Trust assumptions used by d4_ringGeom_job:
  none
-/
#guard_msgs in
#print_trust_assumptions d4_ringGeom_job

#axiomsClean d4_a2aGeom_job
/--
info: Trust assumptions used by d4_a2aGeom_job:
  none
-/
#guard_msgs in
#print_trust_assumptions d4_a2aGeom_job

#axiomsClean d4_of_size
/--
info: Trust assumptions used by d4_of_size:
  none
-/
#guard_msgs in
#print_trust_assumptions d4_of_size

#axiomsClean d4_rankCount_unique
/--
info: Trust assumptions used by d4_rankCount_unique:
  none
-/
#guard_msgs in
#print_trust_assumptions d4_rankCount_unique

#axiomsClean d4_two_rank_witness
/--
info: Trust assumptions used by d4_two_rank_witness:
  none
-/
#guard_msgs in
#print_trust_assumptions d4_two_rank_witness

#axiomsClean d4_geom4x6_witness
/--
info: Trust assumptions used by d4_geom4x6_witness:
  none
-/
#guard_msgs in
#print_trust_assumptions d4_geom4x6_witness

#axiomsClean d4_neg_zero_ranks
/--
info: Trust assumptions used by d4_neg_zero_ranks:
  none
-/
#guard_msgs in
#print_trust_assumptions d4_neg_zero_ranks

#axiomsClean d4_neg_wrong_numRanks
/--
info: Trust assumptions used by d4_neg_wrong_numRanks:
  none
-/
#guard_msgs in
#print_trust_assumptions d4_neg_wrong_numRanks

#axiomsClean d4_neg_mismatched_state_numRanks
/--
info: Trust assumptions used by d4_neg_mismatched_state_numRanks:
  none
-/
#guard_msgs in
#print_trust_assumptions d4_neg_mismatched_state_numRanks

#axiomsClean d4_neg_dropped_rank_slice
/--
info: Trust assumptions used by d4_neg_dropped_rank_slice:
  none
-/
#guard_msgs in
#print_trust_assumptions d4_neg_dropped_rank_slice

#axiomsClean d4_neg_out_of_range_rank
/--
info: Trust assumptions used by d4_neg_out_of_range_rank:
  none
-/
#guard_msgs in
#print_trust_assumptions d4_neg_out_of_range_rank

#axiomsClean d5_unified_job
/--
info: Trust assumptions used by d5_unified_job:
  none
-/
#guard_msgs in
#print_trust_assumptions d5_unified_job

#axiomsClean d5_scaled_job
/--
info: Trust assumptions used by d5_scaled_job:
  none
-/
#guard_msgs in
#print_trust_assumptions d5_scaled_job

#axiomsClean d5_scaledSource_job
/--
info: Trust assumptions used by d5_scaledSource_job:
  none
-/
#guard_msgs in
#print_trust_assumptions d5_scaledSource_job

#axiomsClean d5_multiRank_job
/--
info: Trust assumptions used by d5_multiRank_job:
  none
-/
#guard_msgs in
#print_trust_assumptions d5_multiRank_job

#axiomsClean d5_of_size
/--
info: Trust assumptions used by d5_of_size:
  none
-/
#guard_msgs in
#print_trust_assumptions d5_of_size

#axiomsClean d5_rankCount_unique
/--
info: Trust assumptions used by d5_rankCount_unique:
  none
-/
#guard_msgs in
#print_trust_assumptions d5_rankCount_unique

#axiomsClean d5_two_rank_witness
/--
info: Trust assumptions used by d5_two_rank_witness:
  none
-/
#guard_msgs in
#print_trust_assumptions d5_two_rank_witness

#axiomsClean d5_multiRank_r4_witness
/--
info: Trust assumptions used by d5_multiRank_r4_witness:
  none
-/
#guard_msgs in
#print_trust_assumptions d5_multiRank_r4_witness

#axiomsClean d5_neg_zero_ranks
/--
info: Trust assumptions used by d5_neg_zero_ranks:
  none
-/
#guard_msgs in
#print_trust_assumptions d5_neg_zero_ranks

#axiomsClean d5_neg_wrong_numRanks
/--
info: Trust assumptions used by d5_neg_wrong_numRanks:
  none
-/
#guard_msgs in
#print_trust_assumptions d5_neg_wrong_numRanks

#axiomsClean d5_neg_mismatched_state_numRanks
/--
info: Trust assumptions used by d5_neg_mismatched_state_numRanks:
  none
-/
#guard_msgs in
#print_trust_assumptions d5_neg_mismatched_state_numRanks

#axiomsClean d5_neg_dropped_rank_slice
/--
info: Trust assumptions used by d5_neg_dropped_rank_slice:
  none
-/
#guard_msgs in
#print_trust_assumptions d5_neg_dropped_rank_slice

#axiomsClean d5_neg_out_of_range_rank
/--
info: Trust assumptions used by d5_neg_out_of_range_rank:
  none
-/
#guard_msgs in
#print_trust_assumptions d5_neg_out_of_range_rank

end
end VeriTile.Tests.RankJobD4D5
