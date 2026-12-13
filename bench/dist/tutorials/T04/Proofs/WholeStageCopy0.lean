import bench.dist.tutorials.T04.Proofs.WholeStage

/-!
# T04 whole launch: the combine copy at PID 0

The combine staging's memory as `copyFold`, kernel-compared per start row and row count for
the CTAs with PID 0, for every rank, bank, count, return offset and payload. The two PIDs
are separate modules so that they are checked in parallel; `WholeStageCopy` joins them.
-/

namespace VeriTile.Bench.T04.WholeStage
open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open Delivered (Route)
open WholePath
open private atMostOne from bench.dist.tutorials.T04.Proofs.WholePath
open private flatRun from bench.dist.tutorials.T04.Proofs.RepairedSource
set_option maxRecDepth 100000
set_option maxHeartbeats 4500000
noncomputable section

/-- The combine staging of CTAs with PID 0 and start row 0 as a store fold. -/
theorem copy_0_0 (r : Fin 2) (bank count rows recv : Nat) (b : BlockState) (hr : rows ≤ 4) :
    (flatRun atMostOne (stageCode Bool.true) (entry Bool.true (r, ⟨0, by decide⟩) bank count 0 rows recv b)).map (·.mem) =
      some (copyFold (srcBase Bool.true (r, ⟨0, by decide⟩) bank 0) 0 rows
        (entry Bool.true (r, ⟨0, by decide⟩) bank count 0 rows recv b)).mem := by
  interval_cases rows <;> kernel_rfl

/-- The combine staging of CTAs with PID 0 and start row 1 as a store fold. -/
theorem copy_0_1 (r : Fin 2) (bank count rows recv : Nat) (b : BlockState) (hr : rows ≤ 4) :
    (flatRun atMostOne (stageCode Bool.true) (entry Bool.true (r, ⟨0, by decide⟩) bank count 1 rows recv b)).map (·.mem) =
      some (copyFold (srcBase Bool.true (r, ⟨0, by decide⟩) bank 1) 1 rows
        (entry Bool.true (r, ⟨0, by decide⟩) bank count 1 rows recv b)).mem := by
  interval_cases rows <;> kernel_rfl

/-- The combine staging of CTAs with PID 0 and start row 2 as a store fold. -/
theorem copy_0_2 (r : Fin 2) (bank count rows recv : Nat) (b : BlockState) (hr : rows ≤ 4) :
    (flatRun atMostOne (stageCode Bool.true) (entry Bool.true (r, ⟨0, by decide⟩) bank count 2 rows recv b)).map (·.mem) =
      some (copyFold (srcBase Bool.true (r, ⟨0, by decide⟩) bank 2) 2 rows
        (entry Bool.true (r, ⟨0, by decide⟩) bank count 2 rows recv b)).mem := by
  interval_cases rows <;> kernel_rfl

/-- The combine staging of CTAs with PID 0 and start row 3 as a store fold. -/
theorem copy_0_3 (r : Fin 2) (bank count rows recv : Nat) (b : BlockState) (hr : rows ≤ 4) :
    (flatRun atMostOne (stageCode Bool.true) (entry Bool.true (r, ⟨0, by decide⟩) bank count 3 rows recv b)).map (·.mem) =
      some (copyFold (srcBase Bool.true (r, ⟨0, by decide⟩) bank 3) 3 rows
        (entry Bool.true (r, ⟨0, by decide⟩) bank count 3 rows recv b)).mem := by
  interval_cases rows <;> kernel_rfl

/-- The combine staging of CTAs with PID 0 and start row 4 as a store fold. -/
theorem copy_0_4 (r : Fin 2) (bank count rows recv : Nat) (b : BlockState) (hr : rows ≤ 4) :
    (flatRun atMostOne (stageCode Bool.true) (entry Bool.true (r, ⟨0, by decide⟩) bank count 4 rows recv b)).map (·.mem) =
      some (copyFold (srcBase Bool.true (r, ⟨0, by decide⟩) bank 4) 4 rows
        (entry Bool.true (r, ⟨0, by decide⟩) bank count 4 rows recv b)).mem := by
  interval_cases rows <;> kernel_rfl

end

end VeriTile.Bench.T04.WholeStage
