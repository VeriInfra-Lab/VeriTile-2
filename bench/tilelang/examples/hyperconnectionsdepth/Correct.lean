import bench.tilelang.examples.hyperconnectionsdepth.Kernels
import bench.tilelang.examples.hyperconnectionsdepth.Sinkhorn
import bench.examples.HyperConnectionsDepth.RealCorrect

/-! Depth. Check the entire quotation against the serial loop pattern before
interpreting the two local reductions and the terminal transposed dot. -/
namespace VeriTile.Bench.TileLang.Examples.HyperConnectionsDepth
open VeriTile.TileLang VeriTile.Triton VeriTile.Triton.LogSinkhorn
open VeriTile.Bench.TileLang.Examples.Sinkhorn
open VeriTile.Bench.TileLang.Examples.Sinkhorn.Pattern
open VeriTile.Bench.Examples.HyperConnectionsDepth

noncomputable section
open scoped Classical
set_option maxRecDepth 16384
set_option maxHeartbeats 4000000

def src (matrix opt : Bool) : Program :=
  if matrix then (if opt then matrixOptimized else matrixKernel)
  else if opt then scalarOptimized else scalarKernel

private def plus (opt : Bool) (r m : Value) : Value :=
  if opt then .binary .add m r else .binary .add r m

def patternFor (matrix opt : Bool) : Program :=
  let b := Value.ident `b
  let m := Value.ident `M
  let n := Value.ident `N
  let s := Value.ident `S
  let w := Value.ident `D
  let i := Value.ident `i
  let j := Value.ident `j
  let d := Value.ident `d
  if matrix then
    kernel (if opt then `matrixOptimized else `matrixKernel)
      [(`Res, [m,s,w]), (`Branch, [m,n,w]), (`Post, [n,s])] [m,s,w] [`M,`S,`N,`D,`Iters]
      (Pattern.normalize `PZ `PU `PV `PAcc `Post `N `S Bool.false ++
        [alloc `Mix [.integer 1], serial `j `S [serial `d `D
          (accumulate `i `N (loadAt `PZ [i,j]) (loadAt `Branch [b,i,d])
            (put `Out [b,j,d] (plus opt (loadAt `Res [b,j,d]) mix)))]])
  else
    kernel (if opt then `scalarOptimized else `scalarKernel)
      [(`Res, [m]), (`Branch, [m]), (`Post, [.integer 1])] [m] [`M]
      [.assign (.variable `mix) (.binary .mul
         (exponential (scaled Bool.false (loadAt `Post [.integer 0]))) (loadAt `Branch [b])),
       put `Out [b] (plus opt (loadAt `Res [b]) (.ident `mix))]

theorem pinned (matrix opt : Bool) : src matrix opt = patternFor matrix opt := by
  cases matrix <;> cases opt <;> rfl

theorem admitted (matrix opt : Bool) : (src matrix opt).accepted = Bool.true := by
  cases matrix <;> cases opt <;> decide +kernel

def scalar (p : Program) (opt : Bool) (r branch post tau : ℝ) : Option ℝ :=
  let product := expBaseTwo (post / tau) * branch
  if p = patternFor Bool.false opt then some (if opt then product + r else r + product) else none

theorem scalar_cross_frontend (opt : Bool) (tau : ℝ) (s : BlockState) :
    ∃ t, exec (if opt then (Kernels.optimizedKernel tau).toAlgKernel
      else (Kernels.mhcDepthConnectionKernel "res_mix" "branch_out" "h_post" "out" 1 1 1 0 tau).toAlgKernel)
      s = some t ∧ scalar (src Bool.false opt) opt (s.readMem "res_mix" s.pid)
        (s.readMem "branch_out" s.pid) (s.readMem "h_post" 0) tau =
        some (t.readMem "out" s.pid) := by
  obtain ⟨t, ht, hv, _⟩ := mhcDepth_region_run tau s
    (fun j => s.readMem "res_mix" (s.pid + j.val))
    (fun j => s.readMem "branch_out" (s.pid + j.val))
    (fun j => s.readMem "h_post" (0 + j.val)) (fun _ => rfl) (fun _ => rfl) (fun _ => rfl)
  refine ⟨t, ?_, ?_⟩
  · cases opt
    · exact ht
    · exact (optimized_exec tau s).trans ht
  · have h := hv 0
    simp only [Fin.val_zero, Nat.add_zero] at h
    simp [scalar, pinned, exp_eq, h, add_comm]

def matrixRow (p : Program) (opt : Bool) (S N D iters : Nat) (tau : ℝ)
    (res : Fin (S * D) → ℝ) (branch : Fin (N * D) → ℝ) (post : Fin (N * S) → ℝ) :
    Option (Fin (S * D) → ℝ) := do
  guard (p = patternFor Bool.true opt)
  let w := Sinkhorn.normalize Bool.false (matrixTile post) tau iters
  let y := Tile.dot [] (Tile.transpose [] w) (matrixTile branch)
  return fun j =>
    let x := (matrixTile res).data (matrixIndex j)
    let z := y.data (matrixIndex j)
    (if opt then WithBot.realAdd z x else WithBot.realAdd x z).unbotD 0

private theorem commute (x y : WithBot ℝ) : WithBot.realAdd x y = WithBot.realAdd y x := by
  cases x <;> cases y <;> try rfl
  rename_i a b
  exact congrArg some (add_comm a b)

theorem matrix_cross_frontend (opt : Bool) (S N D iters : Nat) (tau : ℝ)
    (s : BlockState) (xs : Fin (S * D) → ℝ) (ys : Fin (N * D) → ℝ) (zs : Fin (N * S) → ℝ)
    (hx : ∀ i, s.readMem "res_mix" (s.pid * (S * D) + i.val) = xs i)
    (hy : ∀ i, s.readMem "branch_out" (s.pid * (N * D) + i.val) = ys i)
    (hz : ∀ i, s.readMem "h_post" (0 + i.val) = zs i) :
    ∃ t, exec (if opt then
        Kernels.matrixOptimizedKernel "res_mix" "branch_out" "h_post" "out" S N D iters tau
      else Kernels.matrixOriginal S N D iters tau) s = some t ∧
      matrixRow (src Bool.true opt) opt S N D iters tau xs ys zs =
        some (fun j => t.readMem "out" (s.pid * (S * D) + j.val)) := by
  obtain ⟨t, ht, hv, _⟩ := MatrixCorrect.matrix_region_run opt S N D iters tau s xs ys zs hx hy hz
  refine ⟨t, ht, ?_⟩
  simp only [matrixRow, pinned, guard, if_pos, normalize_eq, Option.bind_eq_bind, Option.bind,
    pure, hv]
  congr 1
  funext j
  split
  · rw [commute]; rfl
  · rfl

-- The optimized entry cannot be used as the original scalar or matrix program.
example (matrix : Bool) : src matrix Bool.true ≠
    patternFor matrix Bool.false := by
  cases matrix <;> intro h <;>
    have he := congrArg (fun p => match p.definition with
      | .direct f => f.name | _ => Lean.Name.anonymous) h
  · exact (by decide : (`scalarOptimized : Lean.Name) ≠ `scalarKernel) he
  · exact (by decide : (`matrixOptimized : Lean.Name) ≠ `matrixKernel) he

#guard_msgs (drop info) in
#auditModuleAxioms
end
end VeriTile.Bench.TileLang.Examples.HyperConnectionsDepth
