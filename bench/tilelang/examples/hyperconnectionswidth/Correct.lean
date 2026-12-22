import bench.tilelang.examples.hyperconnectionswidth.Kernels
import bench.tilelang.examples.hyperconnectionsdepth.Sinkhorn
import bench.examples.HyperConnectionsWidth.RealCorrect

/-! Width. The first S rows go to res_mix, the following N to branch_in.
The guarded real model returns the two slices in that order. -/
namespace VeriTile.Bench.TileLang.Examples.HyperConnectionsWidth
open VeriTile.TileLang VeriTile.Triton VeriTile.Triton.LogSinkhorn
open VeriTile.Bench.TileLang.Examples.Sinkhorn
open VeriTile.Bench.TileLang.Examples.Sinkhorn.Pattern
open VeriTile.Bench.Examples.HyperConnectionsWidth

noncomputable section
open scoped Classical
set_option maxRecDepth 16384
set_option maxHeartbeats 6400000

inductive Form where
  | original | middle | optimized
  deriving DecidableEq

def first (f : Form) := decide (f ≠ .original)
def second (f : Form) := decide (f = .optimized)

def src (matrix : Bool) (f : Form) : Program :=
  match f with
  | .original => if matrix then matrixKernel else scalarKernel
  | .middle => if matrix then matrixMiddle else scalarMiddle
  | .optimized => if matrix then matrixOptimized else scalarOptimized

private def product (swap : Bool) (logits : Lean.Name) : Value :=
  let x := loadAt `Res [.ident `b]
  let w := exponential (scaled Bool.false (loadAt logits [.integer 0]))
  if swap then .binary .mul x w else .binary .mul w x

def patternFor (matrix : Bool) (f : Form) : Program :=
  let b := Value.ident `b
  let m := Value.ident `M
  let n := Value.ident `N
  let s := Value.ident `S
  let w := Value.ident `D
  let i := Value.ident `i
  let j := Value.ident `j
  let d := Value.ident `d
  if matrix then
    kernel (match f with | .original => `matrixKernel | .middle => `matrixMiddle | .optimized => `matrixOptimized)
      [(`Res, [m,s,w]), (`Logits, [s,s]), (`Pre, [s,n])] [m,.binary .add s n,w] [`M,`S,`N,`D,`Iters]
      (Pattern.normalize `RZ `RU `RV `RAcc `Logits `S `S (first f) ++
       Pattern.normalize `PZ `PU `PV `PAcc `Pre `S `N (second f) ++
       [alloc `Mix [.integer 1],
        serial `i `S [serial `d `D (accumulate `j `S (loadAt `RZ [i,j]) (loadAt `Res [b,j,d])
          (put `Out [b,i,d] mix))],
        serial `j `N [serial `d `D (accumulate `i `S (loadAt `PZ [i,j]) (loadAt `Res [b,i,d])
          (put `Out [b,.binary .add s j,d] mix))]])
  else
    kernel (match f with | .original => `scalarKernel | .middle => `scalarMiddle | .optimized => `scalarOptimized)
      [(`Res, [m]), (`Logits, [.integer 1]), (`Pre, [.integer 1])] [m,.integer 2] [`M]
      [put `Out [b,.integer 0] (product (first f) `Logits),
       put `Out [b,.integer 1] (product (second f) `Pre)]

theorem pinned (matrix : Bool) (f : Form) : src matrix f = patternFor matrix f := by
  cases matrix <;> cases f <;> rfl

theorem admitted (matrix : Bool) (f : Form) : (src matrix f).accepted = Bool.true := by
  cases matrix <;> cases f <;> decide +kernel

def scalar (p : Program) (f : Form) (r logits pre tau : ℝ) : Option (ℝ × ℝ) :=
  let mul := fun (swap : Bool) (x : ℝ) =>
    let w := expBaseTwo (x / tau)
    if swap then r * w else w * r
  if p = patternFor Bool.false f then some (mul (first f) logits, mul (second f) pre) else none

def tritonScalar (tau : ℝ) : Form → ComputeKernel
  | .original => Kernels.originalKernel tau
  | .middle => Kernels.middleKernel tau
  | .optimized => Kernels.optimizedKernel tau

private theorem middle_exec (tau : ℝ) (s : BlockState) :
    exec (Kernels.middleKernel tau).toAlgKernel s = exec (Kernels.originalKernel tau).toAlgKernel s := by
  simp [Kernels.middleKernel, Kernels.originalKernel, Kernels.scalarKernel, exec, stepStmts, stepStmt,
    evalOp.eq_def, Region.cast, Tile.bop, Tile.uop, NumericDType.mul, NumericDType.div, mul_comm,
    ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?, ComputeDType.eraseDType,
    ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?, ComputeStmt.listToAlgorithm?,
    ComputeStmt.toAlgorithm?]

theorem scalar_cross_frontend (f : Form) (tau : ℝ) (s : BlockState) :
    ∃ t, exec (tritonScalar tau f).toAlgKernel s = some t ∧
      scalar (src Bool.false f) f (s.readMem "res" s.pid) (s.readMem "h_res" 0)
        (s.readMem "h_pre" 0) tau = some (t.readMem "res_mix" s.pid, t.readMem "branch_in" s.pid) := by
  obtain ⟨t, ht, hv, hw, _⟩ := mhcWidth_region_run tau s
    (fun j => s.readMem "res" (s.pid + j.val))
    (fun j => s.readMem "h_res" (0 + j.val))
    (fun j => s.readMem "h_pre" (0 + j.val)) (fun _ => rfl) (fun _ => rfl) (fun _ => rfl)
  refine ⟨t, ?_, ?_⟩
  · cases f
    · exact ht
    · exact (middle_exec tau s).trans ht
    · exact (optimized_exec tau s).trans ht
  · have h := hv 0
    have k := hw 0
    simp only [Fin.val_zero, Nat.add_zero] at h k
    simp [scalar, pinned, exp_eq, h, k, mul_comm]

def tritonMatrix (S N D iters : Nat) (tau : ℝ) : Form → ComputeKernel
  | .original => Kernels.matrixOriginal S N D iters tau
  | .middle => Kernels.matrixMiddleKernel "res" "h_res" "h_pre" "res_mix" "branch_in" S N D iters tau
  | .optimized => Kernels.matrixOptimizedKernel "res" "h_res" "h_pre" "res_mix" "branch_in" S N D iters tau

def matrixRow (p : Program) (f : Form) (S N D iters : Nat) (tau : ℝ)
    (res : Fin (S * D) → ℝ) (logits : Fin (S * S) → ℝ) (pre : Fin (S * N) → ℝ) :
    Option ((Fin (S * D) → ℝ) × (Fin (N * D) → ℝ)) := do
  guard (p = patternFor Bool.true f)
  let x := matrixTile res
  let r := Sinkhorn.normalize (first f) (matrixTile logits) tau iters
  let w := Sinkhorn.normalize (second f) (matrixTile pre) tau iters
  return ((fun i => ((Tile.dot [] r x).data (matrixIndex i)).unbotD 0),
    (fun j => ((Tile.dot [] (Tile.transpose [] w) x).data (matrixIndex j)).unbotD 0))

theorem matrix_cross_frontend (f : Form) (S N D iters : Nat) (tau : ℝ)
    (s : BlockState) (xs : Fin (S * D) → ℝ) (ys : Fin (S * S) → ℝ) (zs : Fin (S * N) → ℝ)
    (hx : ∀ i, s.readMem "res" (s.pid * (S * D) + i.val) = xs i)
    (hy : ∀ i, s.readMem "h_res" (0 + i.val) = ys i)
    (hz : ∀ i, s.readMem "h_pre" (0 + i.val) = zs i) :
    ∃ t, exec (tritonMatrix S N D iters tau f) s = some t ∧
      matrixRow (src Bool.true f) f S N D iters tau xs ys zs =
        some ((fun i => t.readMem "res_mix" (s.pid * (S * D) + i.val)),
          (fun j => t.readMem "branch_in" (s.pid * (N * D) + j.val))) := by
  obtain ⟨t, ht, hv, hw, _⟩ := MatrixCorrect.matrix_region_run (second f) S N D iters tau s xs ys zs hx hy hz
  refine ⟨t, ?_, ?_⟩
  · cases f
    · exact ht
    · exact MatrixRewrite.div_mul_rcp ((Kernels.matrixOriginal S N D iters tau).body.take 9)
        ((Kernels.matrixOriginal S N D iters tau).body.drop 10) "z" _ tau s t ht
    · exact ht
  · simp only [matrixRow, pinned, guard, if_pos, normalize_eq, hv, hw]
    rfl

-- The optimized entry cannot be used as the original scalar or matrix program.
example (matrix : Bool) : src matrix .optimized ≠
    patternFor matrix .original := by
  cases matrix <;> intro h <;>
    have he := congrArg (fun p => match p.definition with
      | .direct f => f.name | _ => Lean.Name.anonymous) h
  · exact (by decide : (`scalarOptimized : Lean.Name) ≠ `scalarKernel) he
  · exact (by decide : (`matrixOptimized : Lean.Name) ≠ `matrixKernel) he

#guard_msgs (drop info) in
#auditModuleAxioms
end
end VeriTile.Bench.TileLang.Examples.HyperConnectionsWidth
