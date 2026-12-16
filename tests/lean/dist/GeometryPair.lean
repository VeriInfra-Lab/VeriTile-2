import bench.dist.moe.moe_reduce_rs.Proofs.PairReference
import bench.dist.moe.moe_reduce_rs.Proofs.OtherGeomRingProofs
import bench.dist.moe.moe_reduce_rs.Proofs.OtherGeomA2AProofs
import bench.dist.moe.moe_reduce_ar.Proofs.PairReference
import tests.lean.dist.FetchAddObservation
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! Public two-rank clients of the parametric D4 and D5 models (#1788).
Each launch starts with zeros everywhere. The completed runs must write
nonzero values. This does not identify different launch models. -/

namespace VeriTile.Tests.GeometryPair
open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Bench
open VeriTile.Tests.FetchAddObservation (putCellWrites)
noncomputable section

def cleared : DistState where
  numRanks := 2
  cell _ := .of .nat 0
  context _ := { regs := fun _ _ _ => none, undef := fun _ _ => 0, numPids := fun _ => 1 }

namespace D4
open VeriTile.Bench.MoeReduceRS.OtherGeom
open VeriTile.Bench.MoeReduceRS.OtherGeomRing
open VeriTile.Bench.MoeReduceRS.OtherGeomA2A

def vals (r dst : Fin 2) (_ : Fin 1) (k : Fin 2) (_ _ : Fin 1) : ℝ :=
  1 + 2 * (r.val : ℝ) + 4 * dst.val + k.val

theorem rows_sum (dst : Fin 2) :
    (∑ r : Fin 2, ∑ k : Fin 2, vals r dst 0 k 0 0) = 10 + 16 * (dst.val : ℝ) := by
  simp [Fin.sum_univ_two, vals]
  ring

/-- Progress at both persistence settings needs neither A21 nor A22. -/
theorem ring_progress (persist : Bool) :
    SoundLaunch (ringLaunch pair persist .ownRank putCellWrites vals) ∧
    CanCompleteFromEveryPrefix (ringLaunch pair persist .ownRank putCellWrites vals) cleared :=
  ⟨ringGeom_sound pair persist .ownRank putCellWrites vals,
   ringGeom_can_complete pair persist .ownRank putCellWrites vals cleared
     ⟨fun _ _ => rfl, fun _ _ => rfl, fun _ _ _ => rfl, fun _ _ _ => rfl⟩⟩

/-- With A21 and A22, the two ring destinations receive 10 and 26. -/
theorem ring_result (persist : Bool)
    (fsrc : Assumption.d4_ring_signal_fence_cumulative)
    (wsrc : Assumption.d4_ring_signal_wait_acquire) :
    ImplementsAll (ringLaunch pair persist .ownRank putCellWrites vals) cleared
      (fun f =>
        (∀ dst : Fin 2, f.mem.cell (pair.outAddr dst 0 0 0) =
          .of .fp16 (some (10 + 16 * (dst.val : ℝ)))) ∧
        RingGeomPost pair vals cleared f) ∧
    Completes (ringLaunch pair persist .ownRank putCellWrites vals) cleared := by
  have hc : ClearedRingFlags pair cleared :=
    ⟨fun _ _ => rfl, fun _ _ => rfl, fun _ _ _ => rfl, fun _ _ _ => rfl⟩
  obtain ⟨hsafe, hpost⟩ :=
    ringGeom_implements_all pair persist .ownRank putCellWrites vals cleared hc fsrc wsrc
  refine ⟨⟨hsafe, fun sched f hrun hcomp => ?_⟩,
    ringGeom_completes pair persist .ownRank putCellWrites vals cleared hc fsrc wsrc⟩
  have hp := hpost sched f hrun hcomp
  refine ⟨fun dst => ?_, hp⟩
  rw [hp.1 dst 0 0 0, pair.refOutput_eq_sum _ _ _ _ _ _ (pair.ringReduceOrder_covers _),
    rows_sum dst]

/-- All-to-all gives the same destination values without ring assumptions. -/
theorem a2a_result (persist : Bool) :
    SoundLaunch (a2aLaunch pair persist .ownRank putCellWrites vals) ∧
    CanCompleteFromEveryPrefix (a2aLaunch pair persist .ownRank putCellWrites vals) cleared ∧
    ImplementsAll (a2aLaunch pair persist .ownRank putCellWrites vals) cleared
      (fun f =>
        (∀ dst : Fin 2, f.mem.cell (pair.outAddr dst 0 0 0) =
          .of .fp16 (some (10 + 16 * (dst.val : ℝ)))) ∧
        A2AGeomPost pair vals cleared f) ∧
    Completes (a2aLaunch pair persist .ownRank putCellWrites vals) cleared := by
  have hc : ClearedA2AFlags pair cleared :=
    ⟨fun _ _ => rfl, fun _ _ => rfl, fun _ => rfl, fun _ => rfl, fun _ _ => rfl⟩
  obtain ⟨hsafe, hpost⟩ :=
    a2aGeom_implements_all pair persist .ownRank putCellWrites vals cleared hc
  refine ⟨a2aGeom_sound pair persist .ownRank putCellWrites vals,
    a2aGeom_can_complete pair persist .ownRank putCellWrites vals cleared hc,
    ⟨hsafe, fun sched f hrun hcomp => ?_⟩,
    a2aGeom_completes pair persist .ownRank putCellWrites vals cleared hc⟩
  have hp := hpost sched f hrun hcomp
  refine ⟨fun dst => ?_, hp⟩
  rw [hp.1 dst 0 0 0, pair.refOutput_eq_sum _ _ _ _ _ _ pair.a2aReduceOrder_covers,
    rows_sum dst]

#axiomsClean rows_sum
#print_trust_assumptions rows_sum
#axiomsClean ring_progress
#print_trust_assumptions ring_progress
#axiomsClean ring_result
#print_trust_assumptions ring_result
#axiomsClean a2a_result
#print_trust_assumptions a2a_result

end D4

namespace D5
open VeriTile.Bench.MoeReduceAR.MultiRank

abbrev g := MoeReduceAR.pairGeometry 2 (by decide) Bool.true

def inp : Inputs g := fun r _ k ch p =>
  1 + 2 * (r.val : ℝ) + k.val + 4 * ch.val + 8 * p.val

/-- Both ranks read the four values 10, 42, 26 and 58 in chunk-major order. -/
theorem multi_result :
    SoundLaunch (repMultiRankLaunch g inp .ownRank putCellWrites) ∧
    CanCompleteFromEveryPrefix (repMultiRankLaunch g inp .ownRank putCellWrites) cleared ∧
    ImplementsAll (repMultiRankLaunch g inp .ownRank putCellWrites) cleared
      (fun f =>
        (∀ dst ch p : Fin 2, f.mem.cell (outCell g dst.val 0 ch.val p.val) =
          MemCell.real (10 + 16 * ch.val + 32 * p.val)) ∧
        multiRankPost g inp cleared f) ∧
    Completes (repMultiRankLaunch g inp .ownRank putCellWrites) cleared := by
  have hc : ClearedFlags g cleared := fun _ _ => ⟨rfl, rfl, rfl⟩
  obtain ⟨⟨hsafe, hpost⟩, hcomplete, hprefix⟩ :=
    multiRank_moe_reduce_ar g inp .ownRank putCellWrites hc
  refine ⟨multiRank_sound g inp .ownRank putCellWrites, hprefix,
    ⟨hsafe, fun sched f hrun hcomp => ?_⟩, hcomplete⟩
  have hp := hpost sched f hrun hcomp
  refine ⟨fun dst ch p => ?_, hp⟩
  refine (hp.1 dst (0 : Fin 1) ch p).trans ?_
  rw [expectedOutput_eq]
  congr 1
  change (∑ r : Fin 2, ∑ k : Fin 2, inp r (0 : Fin 1) k ch p) = _
  simp [Fin.sum_univ_two, inp]
  ring

#axiomsClean multi_result
#print_trust_assumptions multi_result

end D5
end
end VeriTile.Tests.GeometryPair
