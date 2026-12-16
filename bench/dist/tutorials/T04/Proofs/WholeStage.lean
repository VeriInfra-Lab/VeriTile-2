import bench.dist.tutorials.T04.Proofs.WholeStageRow0
import bench.dist.tutorials.T04.Proofs.WholeStageRow1
import bench.dist.tutorials.T04.Proofs.WholeStageRow2
import bench.dist.tutorials.T04.Proofs.WholeStageRow3
import bench.dist.tutorials.T04.Proofs.WholeStageRow4

/-!
# T04 whole launch: the staging segment's footprint and staged memory

The first code segment of a K6 CTA (local prologue, header staging and the 16 × 128 copy
loop) as a finite footprint and as memory contents, for every CTA, bank, count, return
offset and payload, at most four rows starting at row four or below (`stage_exists`).

The signed footprint `stmtsFoot` is `Set`-valued and the masked copy is not decided by the
kernel. `codeCells` is a finite shadow for the statement forms that occur: loads and stores
whose addresses and masks read only registers, register operands, and a copy loop of at most
one iteration. `codeCells_sound` proves that every cell the signed footprint holds is in the
shadow's lists.

- `stage_cells`: the shadow's read and write lists of the staging segment, in the IR's own
  arithmetic, kernel-compared per case.
- `stage_foot`: the signed footprint of the staging segment is within those lists.
- `stage_frame`: the staging segment leaves every cell outside the write list unchanged.
- `stage_header`: the dispatch staging writes the row count and the start row to the two
  `splits_src` words of the CTA.
- `stage_rows`: the dispatch staging copies each `send` row cell to the `src` cell at the
  same offset.

- `copyFold`, `copyFold_hit`: the combine copy as a store fold, and the value of each copied
  cell in it. The combine copy's `src` base is symbolic in the bank, so the kernel does not
  decide where each lane lands. `WholeStageCopy` compares the combine staging with this fold
  per case and proves the combine copy's cell values (`stage_rows_combine`). -/

namespace VeriTile.Bench.T04.WholeStage
open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open Delivered (Route)
open WholePath
open private lazyStep lazyStep_eq atMostOne atMostOne_eq code from bench.dist.tutorials.T04.Proofs.WholePath
open private flatRun flatRun_eq from bench.dist.tutorials.T04.Proofs.RepairedSource
open private dispRun dispSpec from bench.dist.tutorials.T04.Proofs.WholeStageCore
open private cells_f_0_0 cells_t_0_0 disp_0_0 from bench.dist.tutorials.T04.Proofs.WholeStageRow0
open private cells_f_1_0 cells_t_1_0 disp_1_0 from bench.dist.tutorials.T04.Proofs.WholeStageRow0
open private cells_f_0_1 cells_t_0_1 disp_0_1 from bench.dist.tutorials.T04.Proofs.WholeStageRow1
open private cells_f_1_1 cells_t_1_1 disp_1_1 from bench.dist.tutorials.T04.Proofs.WholeStageRow1
open private cells_f_0_2 cells_t_0_2 disp_0_2 from bench.dist.tutorials.T04.Proofs.WholeStageRow2
open private cells_f_1_2 cells_t_1_2 disp_1_2 from bench.dist.tutorials.T04.Proofs.WholeStageRow2
open private cells_f_0_3 cells_t_0_3 disp_0_3 from bench.dist.tutorials.T04.Proofs.WholeStageRow3
open private cells_f_1_3 cells_t_1_3 disp_1_3 from bench.dist.tutorials.T04.Proofs.WholeStageRow3
open private cells_f_0_4 cells_t_0_4 disp_0_4 from bench.dist.tutorials.T04.Proofs.WholeStageRow4
open private cells_f_1_4 cells_t_1_4 disp_1_4 from bench.dist.tutorials.T04.Proofs.WholeStageRow4
set_option maxRecDepth 100000
set_option maxHeartbeats 4500000
noncomputable section

private theorem stageCode_eq (c : Bool) : stageCode c = code c := rfl

/-- The finite footprint of the staging segment, kernel-compared per case. -/
theorem stage_cells (c : Bool) (q : Route 2) (bank count mst rows recv : Nat) (b : BlockState)
    (hm : mst ≤ 4) (hr : rows ≤ 4) :
    codeCells (stageCode c) (entry c q bank count mst rows recv b) =
      some (stageReads c q mst rows, stageWrites c q bank mst rows) := by
  obtain ⟨r, ⟨p, hp⟩⟩ := q
  interval_cases p <;> interval_cases mst <;> cases c
  · exact cells_f_0_0 r bank count rows recv b hr
  · exact cells_t_0_0 r bank count rows recv b hr
  · exact cells_f_0_1 r bank count rows recv b hr
  · exact cells_t_0_1 r bank count rows recv b hr
  · exact cells_f_0_2 r bank count rows recv b hr
  · exact cells_t_0_2 r bank count rows recv b hr
  · exact cells_f_0_3 r bank count rows recv b hr
  · exact cells_t_0_3 r bank count rows recv b hr
  · exact cells_f_0_4 r bank count rows recv b hr
  · exact cells_t_0_4 r bank count rows recv b hr
  · exact cells_f_1_0 r bank count rows recv b hr
  · exact cells_t_1_0 r bank count rows recv b hr
  · exact cells_f_1_1 r bank count rows recv b hr
  · exact cells_t_1_1 r bank count rows recv b hr
  · exact cells_f_1_2 r bank count rows recv b hr
  · exact cells_t_1_2 r bank count rows recv b hr
  · exact cells_f_1_3 r bank count rows recv b hr
  · exact cells_t_1_3 r bank count rows recv b hr
  · exact cells_f_1_4 r bank count rows recv b hr
  · exact cells_t_1_4 r bank count rows recv b hr

/-- **Staging footprint.** The signed footprint of the staging segment reads only
`stageReads` and writes only `stageWrites`. -/
theorem stage_foot (c : Bool) (q : Route 2) (bank count mst rows recv : Nat) (b : BlockState)
    (hm : mst ≤ 4) (hr : rows ≤ 4) :
    (stmtsFoot (stageCode c) (entry c q bank count mst rows recv b)).1 ⊆ {x | x ∈ stageReads c q mst rows} ∧
    (stmtsFoot (stageCode c) (entry c q bank count mst rows recv b)).2 ⊆
      {x | x ∈ stageWrites c q bank mst rows} :=
  codeCells_sound (stage_cells c q bank count mst rows recv b hm hr)

/-- **Staging frame.** The staging segment leaves every cell outside `stageWrites`
unchanged. -/
theorem stage_frame {c : Bool} {q : Route 2} {bank count mst rows recv : Nat} {b s : BlockState}
    (hm : mst ≤ 4) (hr : rows ≤ 4) (ok : stepStmts (stageCode c) (entry c q bank count mst rows recv b) = some s)
    (x : BlockCell) (out : x ∉ stageWrites c q bank mst rows) :
    s.mem x.1 x.2 = (entry c q bank count mst rows recv b).mem x.1 x.2 := by
  have sim := (stmtsFoot_congr (stageCode c) _ _ _
    (BlockState.AgreeOn.refl _ (entry c q bank count mst rows recv b)) (subset_refl _)).2
  rw [ok] at sim
  cases sim with
  | some h => exact h.2.1 x (fun hx => out ((stage_foot c q bank count mst rows recv b hm hr).2 hx))

private theorem disp_run (q : Route 2) (bank count mst rows recv : Nat) (b : BlockState)
    (hm : mst ≤ 4) (hr : rows ≤ 4) :
    dispRun q bank count mst rows recv b = dispSpec q bank count mst rows recv b := by
  obtain ⟨r, ⟨p, hp⟩⟩ := q
  interval_cases p <;> interval_cases mst
  · exact disp_0_0 r bank count rows recv b hr
  · exact disp_0_1 r bank count rows recv b hr
  · exact disp_0_2 r bank count rows recv b hr
  · exact disp_0_3 r bank count rows recv b hr
  · exact disp_0_4 r bank count rows recv b hr
  · exact disp_1_0 r bank count rows recv b hr
  · exact disp_1_1 r bank count rows recv b hr
  · exact disp_1_2 r bank count rows recv b hr
  · exact disp_1_3 r bank count rows recv b hr
  · exact disp_1_4 r bank count rows recv b hr

/-- **Staged header.** The dispatch staging writes the row count and the start row to the
two `splits_src` words of the CTA. -/
theorem stage_header {q : Route 2} {bank count mst rows recv : Nat} {b s : BlockState}
    (hm : mst ≤ 4) (hr : rows ≤ 4)
    (ok : stepStmts (stageCode Bool.false) (entry Bool.false q bank count mst rows recv b) = some s) :
    s.mem ⟨"splits_src"⟩ (q.2.val*2) = stored .int (rows:Int) ∧
    s.mem ⟨"splits_src"⟩ (q.2.val*2 + 1) = stored .int (mst:Int) := by
  have h := disp_run q bank count mst rows recv b hm hr
  unfold dispRun dispSpec at h
  rw [flatRun_eq atMostOne_eq, ← stageCode_eq, ok] at h
  simp only [Option.map_some, Option.some.injEq, Prod.mk.injEq] at h
  exact h.1

/-- **Staged rows.** The dispatch staging copies each `send` row cell of the CTA's rows to
the `src` cell at the same offset. -/
theorem stage_rows {q : Route 2} {bank count mst rows recv : Nat} {b s : BlockState}
    (hm : mst ≤ 4) (hr : rows ≤ 4)
    (ok : stepStmts (stageCode Bool.false) (entry Bool.false q bank count mst rows recv b) = some s)
    (k : Nat) (hk : k < rows*128) :
    s.mem ⟨"src"⟩ (mst*128 + k) = stored .bf16
      ((entry Bool.false q bank count mst rows recv b).readMemValue .bf16 ⟨"send"⟩ (mst*128 + k)) := by
  have h := disp_run q bank count mst rows recv b hm hr
  unfold dispRun dispSpec at h
  rw [flatRun_eq atMostOne_eq, ← stageCode_eq, ok] at h
  simp only [Option.map_some, Option.some.injEq, Prod.mk.injEq] at h
  have := congrArg (fun l => l[k]?) h.2
  simpa [List.getElem?_map, List.getElem?_range hk] using this

/-- The staging hypotheses hold: the segment runs at every case (`stage_exists`), e.g. here. -/
example : ∃ s, stepStmts (stageCode Bool.false) (entry Bool.false ((0 : Fin 2), (1 : Fin 2)) 0 0 2 3 0 default) = some s := by
  have h := stage_exists Bool.false ((0 : Fin 2), (1 : Fin 2)) 0 0 2 3 0 default (by decide) (by decide)
  rw [flatRun_eq atMostOne_eq] at h
  exact Option.isSome_iff_exists.mp h

end

#axiomsClean codeCells_sound
#axiomsClean stage_cells
#axiomsClean stage_foot
#axiomsClean stage_frame
#axiomsClean stage_header
#axiomsClean stage_rows
#axiomsClean copyFold_hit
#print_trust_assumptions stage_frame

end VeriTile.Bench.T04.WholeStage
