import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.ScanExec

/-! #1530. A concrete shuffle oracle for the first aligned D2 batch.
Each of the 32 warps has its own input vector. Only the first row scan's
five up-shuffle sites have specified results. -/

namespace VeriTile.Bench.AllToAllVdev2DOffset.AlignedOracle
open VeriTile.Dist.Frontend.TritonDist
open VeriTile.Dist.Frontend.TritonExt.WarpPremise
open ScanExtract ScanI32 ScanExec

def oracle (b : Bool) (input : Fin 32 → WarpVec Int) : WarpPremiseOracle where
  laneId := fun _ t _ => t % 32
  shuffle := fun kind site t step =>
    match kind with
    | .index => 0
    | .up =>
      let base := (scanLayout b).siteBase + 19 + 5
      let j := site - base
      if hw : t / 32 < 32 then
        if base ≤ site ∧ j < 5 ∧ step = 1 + j then
          exactShflUp (2 ^ j) (windowSumInt j (input ⟨t / 32, hw⟩))
            ⟨t % 32, Nat.mod_lt t (by decide)⟩
        else 0
      else 0

/-- The lane-id call consumes step zero. The first shuffle uses step
one and the first helper site at offset 5 from the aligned loop base. -/
theorem stages (b : Bool) (input : Fin 32 → WarpVec Int) (w : Fin 32) :
    ∀ j < 5, CudaShflUpWarpStepI32 w.val ((scanLayout b).siteBase + 19 + 5 + j)
      (1 + j) (2 ^ j) (windowSumInt j (input w)) (oracle b input) := by
  intro j hj _ l
  have warp : (w.val * 32 + l.val) / 32 = w.val := by omega
  have lane : (w.val * 32 + l.val) % 32 = l.val := by omega
  simp only [oracle, warp, lane, w.isLt, ↓reduceDIte, Nat.add_sub_cancel_left,
    Nat.le_add_right, hj, and_self, ↓reduceIte, exactShflUp]

#axiomsClean stages
/--
info: Trust assumptions used by stages:
  none
-/
#guard_msgs in
#print_trust_assumptions stages

end VeriTile.Bench.AllToAllVdev2DOffset.AlignedOracle
