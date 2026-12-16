import bench.nanogpt.generate.topk.tilelang.Correct

/-! A two-way tie for first place at non-unit temperature. -/
namespace VeriTile.Bench.NanoGPT.Generate.TopK.Tile
open VeriTile.Dist VeriTile.TileLang VeriTile.Triton

example : kernel.accepted = true := by with_unfolding_all rfl
example : kernel.fastMath = some false := by with_unfolding_all rfl

/-- Both logits survive, even though k is one. -/
theorem tied (j : Fin 2) :
    temperatureTopK 2 1 (fun _ : Fin 2 => 4) j = ((2 : ℝ) : WithBot ℝ) := by
  unfold temperatureTopK
  rw [topKFilter_eq_count _ le_rfl (by decide)]
  norm_num [scaleRow, countAbove]

-- Only an executable front-end check. The real-number proofs use Floats.real R.
private def shapeOnly : Expr.Floats :=
  ⟨.triv, fun _ _ _ => 0, fun _ _ => false, fun x _ => x, fun x _ => x, id, id, id⟩
private def state : DistState :=
  { DistState.single default with cell := fun _ => .of .fp32 (some 1) }
#guard (kernel.evalExprThread ⟨0, [0]⟩ 0 state (some shapeOnly)).toOption.isSome
#guard (kernel.evalExprThread ⟨0, [1]⟩ 0 state (some shapeOnly)).toOption.isNone

/-- Reach the whole-program theorem with actual inputs. Both cells have value 1,
the temperature and threshold are 1, and the tied logits survive k = 1. -/
theorem tied_launch (R : RoundingModel) (fast : kernel.fastMath = some false) :
    kernel.evalFloatThread R ⟨0, [0]⟩ 0 state =
      .ok (state.putCell (addr `Z)
        (Expr.storeCell R (.global 0) .fp32 .fp32 (some 1))) := by
  let x : Fin 2 → ℝ := fun _ => 1
  have cut : kthLargest (scaleRow 1 x) 1 = 1 := by
    obtain ⟨i, hi⟩ := kthLargest_mem (scaleRow 1 x) le_rfl (by decide)
    simpa [scaleRow, x] using hi
  have out : temperatureTopK 1 1 x 0 = some 1 := by
    unfold temperatureTopK topKFilter
    rw [cut]
    simp [x, scaleRow]
    rfl
  rw [filter_cell R fast state (by decide) x 0 1 1 rfl rfl (by rw [cut]; rfl), out]

#axiomsClean tied_launch
#print_trust_assumptions tied_launch
#axiomsClean tied
#print_trust_assumptions tied
end VeriTile.Bench.NanoGPT.Generate.TopK.Tile
