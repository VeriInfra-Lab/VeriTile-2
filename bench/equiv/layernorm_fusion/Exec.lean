import bench.examples.FusedLayerNorm.Proofs.LegacyRealEquiv
import VeriTile.Equiv.Grid

/-! # Two-pass and fused Welford LayerNorm (#250)

Both algorithms are projections of the full FusedLayerNorm sources. The
native BF16 cast and store stay in the programs. The algebraic interpreter
uses real arithmetic between the explicit rounding sites.
-/

namespace VeriTile.Bench.Equiv.LayerNormFusion
open VeriTile Triton VeriTile.Equiv VeriTile.Examples
open VeriTile.Bench.Examples LayerNorm FusedLayerNorm.Kernels FusedLayerNormCorrect
open VeriTile.Triton.TiledReduction.WelfordRec
noncomputable section

/-- Both programs use one block per row. `false` computes mean and squared
residuals in two passes, `true` computes the statistics online. -/
def algorithm (online : Bool) (N stride : Nat) (ε : ℝ) : AlgKernel :=
  if online then (layerNormFusedIO N stride ε).kernel.toAlgKernel
  else (layerNormTwoPassIO N stride ε).kernel.toAlgKernel

def rows (M : Nat) : Grid := ⟨[M]⟩

def outputCell (R : RoundingModel) (N stride : Nat) (ε : ℝ) (s : BlockState)
    (i : Fin N) : MemCell :=
  let x := fun j : Fin N => s.readMem "x" (s.pid * stride + j.val)
  let y := (x i - twoPassMean x) / Real.sqrt (twoPassS x / N + ε) *
    s.readMem "γ" i.val + s.readMem "β" i.val
  MemCell.of .bf16 (FloatDType.bf16.ofReal (R.round .bf16 y))

open private native_two_algorithm nativeTwoStatements nativeStore
  twoPass_execR_run fused_execR_run from bench.examples.FusedLayerNorm.Proofs.LegacyRealEquiv

set_option maxHeartbeats 1800000 in
private theorem read_two (R : RoundingModel) {N : Nat} (hw : N < 2^64)
    (stride : Nat) (ε : ℝ) (s t : BlockState)
    (run : execR R (algorithm Bool.false N stride ε) s = some t) (i : Fin N) :
    t.mem "y" (s.pid * stride + i.val) = outputCell R N stride ε s i := by
  have hmod : N % 18446744073709551616 = N := Nat.mod_eq_of_lt hw
  have hinj : Function.Injective (fun j : TileIndex [N] => s.pids 0 * stride + j.1.val) := by
    rintro ⟨a, _⟩ ⟨b, _⟩ hab
    obtain rfl : a = b := Fin.ext (Nat.add_left_cancel hab)
    rfl
  simp [algorithm, layerNormTwoPassIO, execR, native_two_algorithm, nativeTwoStatements,
    nativeStore, twoPassStatements, affineTail, WelfordCorrect.twoPassStatements,
    stepStmtsR, stepStmtR, evalOpR.eq_def, hmod, Tile.bop, Tile.uop, Tile.natToReal,
    NumericDType.add, NumericDType.mul, NumericDType.sub, NumericDType.div,
    Tile.reduceSum, Tile.reduceSumDrop, TileShape.axisDim,
    TileShape.eraseAxis, TileShape.insertAxisIndex, WithBot.realMul] at run
  subst t
  rw [BlockState.pid_eq, BlockState.scatter_memcell_R_nd R .bf16 _ _ _ hinj (i, PUnit.unit)]
  simp [outputCell, RoundingModel.storeValue_cast, twoPassMean, twoPassS, pow_two,
    div_eq_mul_inv, BlockState.pid_eq]
  rfl

/-- A successful execution from *every* input state, with a typed readback
at every output lane and preservation of all cells outside this row. -/
theorem run_row (R : RoundingModel) (online : Bool) {N : Nat} (hn : 0 < N)
    (hw : N < 2^64) (stride : Nat) (ε : ℝ) (s : BlockState) :
    ∃ f, execR R (algorithm online N stride ε) s = some f ∧
      (∀ i : Fin N, f.mem "y" (s.pid * stride + i.val) = outputCell R N stride ε s i) ∧
      ∀ (r : RegionName) n, (∀ i : Fin N, ¬(r = "y" ∧ n = s.pid * stride + i.val)) →
        f.mem r n = s.mem r n := by
  obtain ⟨a, ha, fa⟩ := twoPass_execR_run "x" "γ" "β" "y" N stride ε R s
  have values := read_two R hw stride ε s a ha
  cases online with
  | «false» => exact ⟨a, ha, values, fa⟩
  | «true» =>
    obtain ⟨b, hb, fb⟩ := fused_execR_run "x" "γ" "β" "y" N stride ε R s
    refine ⟨b, hb, fun i => ?_, fb⟩
    have eq := (layernorm_kernels_refinement_view "x" "γ" "β" "y" N stride hn ε s
      (fun j => s.readMem "x" ((rowTileView s "x" stride N).offset (j, PUnit.unit)))
      (fun j => s.readMem "γ" ((featureView "γ" N).offset (j, PUnit.unit)))
      (fun j => s.readMem "β" ((featureView "β" N).offset (j, PUnit.unit)))
      R hw ⟨fun _ => rfl, fun _ => rfl, fun _ => rfl, trivial⟩).out rfl rfl ha hb
    exact (eq "y" (by simp) _).symm.trans (values i)

theorem all_orders (R : RoundingModel) (online : Bool) (M : Nat) {N : Nat}
    (hn : 0 < N) (hw : N < 2^64) (stride : Nat) (ε : ℝ) (s : BlockState) :
    AllOrdersSucceed R (algorithm online N stride ε) (.grid (rows M)) s := by
  apply allOrdersSucceed_of_total
  intro t
  obtain ⟨f, run, _⟩ := run_row R online hn hw stride ε t
  exact ⟨f, run⟩

end
end VeriTile.Bench.Equiv.LayerNormFusion
