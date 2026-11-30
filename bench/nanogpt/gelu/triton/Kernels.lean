import bench.nanogpt.gelu.Spec
import VeriTile.Triton.Semantics

/-! Real interpretation of the scalar programs in `kernels.py`. One program ID
owns one element. The state equalities also cover memory away from that element. -/
namespace VeriTile.Bench.NanoGPT.GELU.Triton

open VeriTile.Triton

private abbrev Scalar := Op .real []
private def add (a b : Scalar) : Scalar := .add .real .nil a b
private def sub (a b : Scalar) : Scalar := .sub .real .nil a b
private def mul (a b : Scalar) : Scalar := .mul .real .nil a b
private def div (a b : Scalar) : Scalar := .div .real .nil a b
private def load (r : Region .real) : Scalar := .load .real (.region r (.programId 0)) .none
private def cdf (x : Scalar) : Scalar :=
  div (add (.const 1) (.erf (div x (.sqrt (.const 2))))) (.const 2)

private noncomputable def density (x : Scalar) : Scalar :=
  div (.exp (div (sub (.const 0) (mul x x)) (.const 2))) (.sqrt (mul (.const 2) (.const Real.pi)))

private def store (dst : Region .real) (v : Scalar) : Stmt :=
  .store .real [] (.region dst (.programId 0)) v .none

def forwardKernel (x out : Region .real) : Kernel :=
  ⟨[Region.cast x], [Region.cast out], [store out (mul (load x) (cdf (load x)))]⟩

noncomputable def backwardKernel (x dy dx : Region .real) : Kernel :=
  ⟨[Region.cast x, Region.cast dy], [Region.cast dx],
    [store dx (mul (load dy) (add (cdf (load x)) (mul (load x) (density (load x)))))]⟩

private theorem run_store (dst : Region .real) (v : Scalar) (s : BlockState) (y : ℝ)
    (h : evalOp v s = some (Tile.scalar (some y : WithBot ℝ))) :
    stepStmts [store dst v] s =
      some (s.writeMemTyped .real (Region.cast dst) (s.pids 0) (some y)) := by
  simp only [store, stepStmts, stepStmt, h, evalOp_programId, TileShape.allIndices, List.foldl_cons, List.foldl_nil]
  rfl

private theorem eval_load (x : Region .real) (s : BlockState) (v : ℝ)
    (h : s.readMemValue .real (Region.cast x) (s.pids 0) = some v) :
    evalOp (load x) s = some (Tile.scalar (some v : WithBot ℝ)) := by
  simp only [load, evalOp_load_region_none, evalOp_programId]
  change some (Tile.scalar (s.readMemValue .real (Region.cast x) (s.pids 0))) = _
  rw [h]

private theorem eval_sqrt (x : Scalar) (s : BlockState) :
    evalOp (.sqrt x) s = (do
      let value ← evalOp x s
      some (Tile.uop WithBot.realSqrt value)) := by
  simp [evalOp]

private theorem eval_erf (x : Scalar) (s : BlockState) :
    evalOp (.erf x) s = (do
      let value ← evalOp x s
      some (Tile.uop WithBot.realErf value)) := by
  simp [evalOp]

theorem forward_exec (x out : Region .real) (s : BlockState) (v : ℝ)
    (hx : s.readMemValue .real (Region.cast x) (s.pids 0) = some v) :
    exec (forwardKernel x out) s =
      some (s.writeMemTyped .real (Region.cast out) (s.pids 0) (some (forward v))) := by
  apply run_store
  simp [mul, cdf, add, div, eval_sqrt, eval_erf, eval_load x s v hx, Tile.bop, Tile.uop,
    -Tile.scalar_eta, Tile.scalar, NumericDType.add, NumericDType.mul, NumericDType.div, forward_eq, normalCdf]

theorem backward_exec (x dy dx : Region .real) (s : BlockState) (v g : ℝ)
    (hx : s.readMemValue .real (Region.cast x) (s.pids 0) = some v)
    (hg : s.readMemValue .real (Region.cast dy) (s.pids 0) = some g) :
    exec (backwardKernel x dy dx) s =
      some (s.writeMemTyped .real (Region.cast dx) (s.pids 0) (some (backward v g))) := by
  apply run_store
  simp [mul, cdf, add, sub, div, density, eval_sqrt, eval_erf, eval_load x s v hx, eval_load dy s g hg,
    Tile.bop, Tile.uop, -Tile.scalar_eta, Tile.scalar, NumericDType.add, NumericDType.sub, NumericDType.mul,
    NumericDType.div, backward, normalCdf, normalDensity, Real.sqrt_mul (by norm_num : (0:ℝ) ≤ 2)]

end VeriTile.Bench.NanoGPT.GELU.Triton
