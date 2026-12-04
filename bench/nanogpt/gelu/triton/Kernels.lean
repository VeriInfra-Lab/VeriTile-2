import bench.nanogpt.gelu.Spec
import bench.nanogpt.gelu.triton.SourceKernels
import VeriTile.Triton.Semantics
/-! Real-semantics execution of the actual `with_triton_call` bodies.
The structural equalities pin every register assignment, load and store. Both
results describe the entire resulting physical memory; the source also uses
temporary registers. `math.pi` denotes mathematical π in this real projection. -/
namespace VeriTile.Bench.NanoGPT.GELU.Triton
open VeriTile.Triton

private abbrev Scalar := Op .real []
private def add (a b : Scalar) : Scalar := .add .real .nil a b
private def mul (a b : Scalar) : Scalar := .mul .real .nil a b
private def div (a b : Scalar) : Scalar := .div .real .nil a b
private def reg (a : String) : Scalar := .ref .real [] a
private def index : Op .nat [] := .ref .nat [] "i"
private def readAt (r : RegionName) : Scalar := .load .real (.region r index) .none
private def cdf : Scalar :=
  div (add (.const 1.0) (.erf (div (reg "x") (.sqrt (.const 2.0))))) (.const 2.0)
private noncomputable def density : Scalar :=
  div (.exp (div (.negFloat .real (mul (reg "x") (reg "x"))) (.const 2.0))) (.sqrt (mul (.const 2.0) (.const Real.pi)))
private def store (dst : RegionName) (v : Scalar) : Stmt := .store .real [] (.region dst index) v .none
private def front (x out : RegionName) : List Stmt :=
  [.assign .nat [] "i" (.programId 0), .assign .real [] "x" (readAt x),
   .assign .real [] "cdf" cdf, store out (mul (reg "x") (reg "cdf"))]
private noncomputable def back (x dy dx : RegionName) : List Stmt :=
  [.assign .nat [] "i" (.programId 0), .assign .real [] "x" (readAt x), .assign .real [] "dy" (readAt dy),
   .assign .real [] "cdf" cdf, .assign .real [] "density" density,
   store dx (mul (reg "dy") (add (reg "cdf") (mul (reg "x") (reg "density"))))]
theorem forward_projects (x out : RegionName) :
    (Source.gelu_forward x out).toAlgorithm? = .ok (Source.gelu_forward x out).toAlgKernel := by rfl'

theorem backward_projects (x dy dx : RegionName) :
    (Source.gelu_backward x dy dx).toAlgorithm? = .ok (Source.gelu_backward x dy dx).toAlgKernel := by rfl'

private theorem front_eq (x out) : (Source.gelu_forward x out).toAlgKernel.body = front x out := by rfl'
private theorem back_eq (x dy dx) : (Source.gelu_backward x dy dx).toAlgKernel.body = back x dy dx := by rfl'
private theorem eval_sqrt (x : Scalar) (s : BlockState) :
    evalOp (.sqrt x) s = (do let v ← evalOp x s; some (Tile.uop WithBot.realSqrt v)) := by simp [evalOp]
private theorem eval_erf (x : Scalar) (s : BlockState) :
    evalOp (.erf x) s = (do let v ← evalOp x s; some (Tile.uop WithBot.realErf v)) := by simp [evalOp]
private def put (s : BlockState) (key : String) (v : ℝ) := s.setReg key .real [] (Tile.scalar (some v))
private def pid (s : BlockState) := s.setReg "i" .nat [] (Tile.scalar (s.pids 0))

set_option maxRecDepth 4096
set_option maxHeartbeats 900000
/-- The actual source stores the exact GELU and otherwise preserves physical memory. -/
theorem forward_exec (x out : RegionName) (s : BlockState) (v : ℝ)
    (hx : s.readMemValue .real x (s.pids 0) = some v) :
    ∃ t, exec (Source.gelu_forward x out).toAlgKernel s = some t ∧
      t.mem = (s.writeMemTyped .real out (s.pids 0) (some (forward v))).mem := by
  let regs := put (put (pid s) "x" v) "cdf" (normalCdf v)
  refine ⟨regs.writeMemTyped .real out (s.pids 0) (some (forward v)), ?_, rfl⟩
  rw [BlockState.readMemValue_real] at hx
  have hxm : s.readMem x (s.pids 0) = v := Option.some.inj hx
  unfold exec
  rw [front_eq]
  simp [show (1.0 : ℝ) = 1 by norm_num, show (2.0 : ℝ) = 2 by norm_num, front, store, stepStmts, stepStmt, reg, index, readAt, mul, div, add, cdf, eval_sqrt, eval_erf,
    -Tile.scalar_eta, Tile.scalar, Tile.bop, Tile.uop, NumericDType.add, NumericDType.mul, NumericDType.div,
    TileShape.allIndices, put, pid, regs, hxm, forward_eq, normalCdf]

/-- The actual source stores the propagated cotangent and otherwise preserves physical memory. -/
theorem backward_exec (x dy out : RegionName) (s : BlockState) (v g : ℝ)
    (hx : s.readMemValue .real x (s.pids 0) = some v)
    (hg : s.readMemValue .real dy (s.pids 0) = some g) :
    ∃ t, exec (Source.gelu_backward x dy out).toAlgKernel s = some t ∧
      t.mem = (s.writeMemTyped .real out (s.pids 0) (some (backward v g))).mem := by
  let s0 := put (put (pid s) "x" v) "dy" g
  let regs := put (put s0 "cdf" (normalCdf v)) "density" (normalDensity v)
  refine ⟨regs.writeMemTyped .real out (s.pids 0) (some (backward v g)), ?_, rfl⟩
  rw [BlockState.readMemValue_real] at hx
  have hxm : s.readMem x (s.pids 0) = v := Option.some.inj hx
  rw [BlockState.readMemValue_real] at hg
  have hgm : s.readMem dy (s.pids 0) = g := Option.some.inj hg
  unfold exec
  rw [back_eq]
  simp [show (1.0 : ℝ) = 1 by norm_num, show (2.0 : ℝ) = 2 by norm_num, back, store, stepStmts, stepStmt, reg, index, readAt, mul, div, add, cdf, density, eval_sqrt, eval_erf,
    -Tile.scalar_eta, Tile.scalar, Tile.bop, Tile.uop, NumericDType.add, NumericDType.mul, NumericDType.div,
    TileShape.allIndices, put, pid, hxm, hgm, s0, regs, backward, normalCdf, normalDensity, Real.sqrt_mul (by norm_num : (0 : ℝ) ≤ 2)]
  erw [evalOp.eq_19]
  simp [WithBot.map, FloatDType.ofWithBot, FloatDType.toWithBot, -Tile.scalar_eta,
    Tile.bop, NumericDType.mul]

end VeriTile.Bench.NanoGPT.GELU.Triton
