import bench.dist.tutorials.T04.Proofs.WholeStageCore

namespace VeriTile.Bench.T04.WholeStage
open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open Delivered (Route)
open WholePath
open private atMostOne from bench.dist.tutorials.T04.Proofs.WholePath
open private flatRun from bench.dist.tutorials.T04.Proofs.RepairedSource
set_option maxRecDepth 100000
set_option maxHeartbeats 4500000
noncomputable section

/-- The combine staging of CTAs with PID 0 and start row 4 as a store fold. -/
theorem copy_0_4 (r : Fin 2) (bank count rows recv : Nat) (b : BlockState) (hr : rows ≤ 4) :
    (flatRun atMostOne (stageCode Bool.true) (entry Bool.true (r, ⟨0, by decide⟩) bank count 4 rows recv b)).map (·.mem) =
      some (copyFold (srcBase Bool.true (r, ⟨0, by decide⟩) bank 4) 4 rows
        (entry Bool.true (r, ⟨0, by decide⟩) bank count 4 rows recv b)).mem := by
  interval_cases rows <;> kernel_rfl

end

end VeriTile.Bench.T04.WholeStage
