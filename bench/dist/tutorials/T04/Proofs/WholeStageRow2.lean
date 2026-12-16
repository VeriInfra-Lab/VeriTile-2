import bench.dist.tutorials.T04.Proofs.WholeStageCore

/-! Footprint and dispatch comparisons for both CTAs starting at row 2. -/

namespace VeriTile.Bench.T04.WholeStage
open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open Delivered (Route)
open WholePath
open private dispRun dispSpec from bench.dist.tutorials.T04.Proofs.WholeStageCore
set_option maxRecDepth 100000
set_option maxHeartbeats 4500000
noncomputable section

private theorem cells_f_0_2 (r : Fin 2) (bank count rows recv : Nat) (b : BlockState) (hr : rows ≤ 4) :
    codeCells (stageCode Bool.false) (entry Bool.false (r, ⟨0, by decide⟩) bank count 2 rows recv b) =
      some (stageReads Bool.false (r, ⟨0, by decide⟩) 2 rows, stageWrites Bool.false (r, ⟨0, by decide⟩) bank 2 rows) := by
  interval_cases rows <;> kernel_rfl

private theorem cells_t_0_2 (r : Fin 2) (bank count rows recv : Nat) (b : BlockState) (hr : rows ≤ 4) :
    codeCells (stageCode Bool.true) (entry Bool.true (r, ⟨0, by decide⟩) bank count 2 rows recv b) =
      some (stageReads Bool.true (r, ⟨0, by decide⟩) 2 rows, stageWrites Bool.true (r, ⟨0, by decide⟩) bank 2 rows) := by
  interval_cases rows <;> kernel_rfl

private theorem disp_0_2 (r : Fin 2) (bank count rows recv : Nat) (b : BlockState) (hr : rows ≤ 4) :
    dispRun (r, ⟨0, by decide⟩) bank count 2 rows recv b = dispSpec (r, ⟨0, by decide⟩) bank count 2 rows recv b := by
  interval_cases rows <;> kernel_rfl

private theorem cells_f_1_2 (r : Fin 2) (bank count rows recv : Nat) (b : BlockState) (hr : rows ≤ 4) :
    codeCells (stageCode Bool.false) (entry Bool.false (r, ⟨1, by decide⟩) bank count 2 rows recv b) =
      some (stageReads Bool.false (r, ⟨1, by decide⟩) 2 rows, stageWrites Bool.false (r, ⟨1, by decide⟩) bank 2 rows) := by
  interval_cases rows <;> kernel_rfl

private theorem cells_t_1_2 (r : Fin 2) (bank count rows recv : Nat) (b : BlockState) (hr : rows ≤ 4) :
    codeCells (stageCode Bool.true) (entry Bool.true (r, ⟨1, by decide⟩) bank count 2 rows recv b) =
      some (stageReads Bool.true (r, ⟨1, by decide⟩) 2 rows, stageWrites Bool.true (r, ⟨1, by decide⟩) bank 2 rows) := by
  interval_cases rows <;> kernel_rfl

private theorem disp_1_2 (r : Fin 2) (bank count rows recv : Nat) (b : BlockState) (hr : rows ≤ 4) :
    dispRun (r, ⟨1, by decide⟩) bank count 2 rows recv b = dispSpec (r, ⟨1, by decide⟩) bank count 2 rows recv b := by
  interval_cases rows <;> kernel_rfl

end

end VeriTile.Bench.T04.WholeStage
