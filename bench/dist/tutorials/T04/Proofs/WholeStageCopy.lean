import bench.dist.tutorials.T04.Proofs.WholeStageCopy0
import bench.dist.tutorials.T04.Proofs.WholeStageCopy1

/-!
# T04 whole launch: the combine copy's cell values

`stage_rows_combine`: the combine staging copies each `send` row cell of the CTA's rows to
the `src` cell at the same offset after the CTA's bank-dependent base, for every bank. The
kernel cannot decide where a lane lands when the base is symbolic, so the staged memory is
compared with the store fold `copyFold` per case (`WholeStageCopy0`, `WholeStageCopy1`), and
`copyFold_hit` reads each copied cell from the fold.
-/

namespace VeriTile.Bench.T04.WholeStage
open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open Delivered (Route)
open WholePath
open private atMostOne atMostOne_eq from bench.dist.tutorials.T04.Proofs.WholePath
open private flatRun flatRun_eq from bench.dist.tutorials.T04.Proofs.RepairedSource
set_option maxRecDepth 100000
set_option maxHeartbeats 4500000
noncomputable section

private theorem combine_run (q : Route 2) (bank count mst rows recv : Nat) (b : BlockState)
    (hm : mst ≤ 4) (hr : rows ≤ 4) :
    (flatRun atMostOne (stageCode Bool.true) (entry Bool.true q bank count mst rows recv b)).map (·.mem) =
      some (copyFold (srcBase Bool.true q bank mst) mst rows (entry Bool.true q bank count mst rows recv b)).mem := by
  obtain ⟨r, ⟨p, hp⟩⟩ := q
  interval_cases p <;> interval_cases mst
  · exact copy_0_0 r bank count rows recv b hr
  · exact copy_0_1 r bank count rows recv b hr
  · exact copy_0_2 r bank count rows recv b hr
  · exact copy_0_3 r bank count rows recv b hr
  · exact copy_0_4 r bank count rows recv b hr
  · exact copy_1_0 r bank count rows recv b hr
  · exact copy_1_1 r bank count rows recv b hr
  · exact copy_1_2 r bank count rows recv b hr
  · exact copy_1_3 r bank count rows recv b hr
  · exact copy_1_4 r bank count rows recv b hr

/-- **Staged combine rows.** The combine staging copies each `send` row cell of the CTA's
rows to the `src` cell at the same offset after the CTA's bank-dependent base, for every
bank. -/
theorem stage_rows_combine {q : Route 2} {bank count mst rows recv : Nat} {b s : BlockState}
    (hm : mst ≤ 4) (hr : rows ≤ 4)
    (ok : stepStmts (stageCode Bool.true) (entry Bool.true q bank count mst rows recv b) = some s)
    (k : Nat) (hk : k < rows*128) :
    s.mem ⟨"src"⟩ (srcBase Bool.true q bank mst + k) = stored .bf16
      ((entry Bool.true q bank count mst rows recv b).readMemValue .bf16 ⟨"send"⟩ (mst*128 + k)) := by
  have h := combine_run q bank count mst rows recv b hm hr
  rw [flatRun_eq atMostOne_eq, ok] at h
  simp only [Option.map_some, Option.some.injEq] at h
  rw [h]
  exact copyFold_hit _ mst rows _ k hk (by omega)

/-- The staging hypotheses hold for the combine staging too, e.g. here. -/
example : ∃ s, stepStmts (stageCode Bool.true) (entry Bool.true ((0 : Fin 2), (1 : Fin 2)) 0 0 2 3 0 default) = some s := by
  have h := stage_exists Bool.true ((0 : Fin 2), (1 : Fin 2)) 0 0 2 3 0 default (by decide) (by decide)
  rw [flatRun_eq atMostOne_eq] at h
  exact Option.isSome_iff_exists.mp h

end

#axiomsClean stage_rows_combine
#print_trust_assumptions stage_rows_combine

end VeriTile.Bench.T04.WholeStage
