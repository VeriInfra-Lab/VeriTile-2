import bench.nanogpt.attention.Spec
import bench.nanogpt.attention.triton.Forward.Kernels
import VeriTile.Examples.FlashAttention1.Boundary.Views
import VeriTile.Triton.Float.MaximumPrimitive
import VeriTile.Meta.StatementAudit

namespace VeriTile.Bench.NanoGPT.Attention.Forward
open VeriTile.Triton VeriTile.Examples

/-- The host binds every view stride and the logical head/sequence widths.
The physical tiling can pad both token and feature dimensions. -/
noncomputable def kernel {B H T D : Nat} (views : FA1Views4D B H T T D)
    (M Bd Bk blocks : Nat) : ComputeKernel :=
  let l := views.layout
  causal_forward views.qReg views.kReg views.vReg views.outReg (defaultScale D)
    M Bd Bk blocks T T D l.qB l.qH l.qS l.qD l.kB l.kH l.kS l.kD
    l.vB l.vH l.vS l.vD l.oB l.oH l.oS l.oD


private theorem consHead {x y : Stmt} (tail : List Stmt)
    (eq : ∀ s, stepStmt x s = stepStmt y s) (s : BlockState) :
    stepStmts (x :: tail) s = stepStmts (y :: tail) s := by
  simp only [stepStmts, eq]

private theorem consTail (x : Stmt) {xs ys : List Stmt}
    (eq : ∀ s, stepStmts xs s = stepStmts ys s) (s : BlockState) :
    stepStmts (x :: xs) s = stepStmts (x :: ys) s := by
  simp only [stepStmts]
  cases stepStmt x s with
  | none => rfl
  | some t => exact eq t

private theorem loop_congr (idx : String) (n : Nat) {xs ys : List Stmt}
    (eq : ∀ s, stepStmts xs s = stepStmts ys s) (s : BlockState) :
    stepStmt (.forLoop idx n xs) s = stepStmt (.forLoop idx n ys) s := by
  simpa only [stepForLoopAux.forLoop_unfold] using loop_aux 0 s
where
  loop_aux (i : Nat) (s : BlockState) :
      stepForLoopAux idx i n xs s = stepForLoopAux idx i n ys s := by
    by_cases h : i < n
    · rw [stepForLoopAux.step_lt h, stepForLoopAux.step_lt h, eq]
      congr 1
      funext t
      exact loop_aux (i + 1) t
    · rw [stepForLoopAux.step_ge (by omega), stepForLoopAux.step_ge (by omega)]
  termination_by n - i

set_option maxRecDepth 100000
set_option maxHeartbeats 4000000

theorem projection_ok {B H T D : Nat} (views : FA1Views4D B H T T D)
    (M Bd Bk blocks : Nat) :
    (kernel views M Bd Bk blocks).toAlgorithm? = .ok (kernel views M Bd Bk blocks).toAlgKernel := by rfl'

/-- The typed Python maximum projects to maximumFloat, and the FA-1 model uses max2.
They evaluate equally in real semantics. Every other statement matches definitionally. -/
theorem exec_eq {B H T D : Nat} (views : FA1Views4D B H T T D)
    (M Bd Bk blocks : Nat) (s : BlockState) :
    exec (kernel views M Bd Bk blocks).toAlgKernel s =
      exec (views.causalBoundaryKernelD M Bd Bk blocks (defaultScale D)).toAlgKernel s := by
  unfold exec
  with_unfolding_all
    -- The 17 pre-loop assignments and the entire post-loop store are identical.
    iterate 17 (apply consTail; intro)
    apply consHead
    intro
    apply loop_congr
    intro
    -- In each iteration, m_new follows 14 identical operations, including the causal mask.
    iterate 14 (apply consTail; intro)
    apply consHead
    intro t
    simp only [stepStmt]
    exact congrArg (fun result : Option (Tile .real [M]) =>
      result.bind fun v => some (t.setReg "m_new" .real [M] v))
      (evalOp_maximumFloat_real (.consSame .nil) (.ref .real [M] "m_i") (.ref .real [M] "m_block") t)

/-- Every valid output lane of the executable kernel completes with the square causal
SDPA result. This covers tails in both token tiles and feature lanes. -/
theorem forward_correct {B H T D M Bd Bk blocks : Nat}
    (hBk : 0 < Bk) (hT : 0 < T) (tiles : T ≤ Bk * blocks) (width : D ≤ Bd)
    (views : FA1Views4D B H T T D) (q k v : Tensor B H T D) (s : BlockState)
    (batch : s.pids 2 < B) (head : s.pids 1 < H)
    (hq : TensorView.loaded s views.qView q) (hk : TensorView.loaded s views.kView k)
    (hv : TensorView.loaded s views.vView v) (idx : TileIndex [M, Bd])
    (row : s.pids 0 * M + idx.1.val < T) (feature : idx.2.1.val < D) :
    ∃ finished, exec (kernel views M Bd Bk blocks).toAlgKernel s = some finished ∧
      finished.readMem views.outReg (views.outBlockOffsetD s M Bd idx) =
        sdpa q k v (⟨_, batch⟩, ⟨_, head⟩, ⟨_, row⟩, ⟨_, feature⟩, ⟨⟩) := by
  have observed := fa1_forward_correct_4D_causal_boundaryD_views hBk hT tiles width views
    q k v (defaultScale D) s batch head hq hk hv idx row feature
  rw [← exec_eq] at observed
  cases run : exec (kernel views M Bd Bk blocks).toAlgKernel s with
  | none => simp [observeTileAt, run] at observed
  | some finished => exact ⟨finished, rfl, by simpa [observeTileAt, run, sdpa_eq_fa1] using observed⟩

#axiomsClean projection_ok
#axiomsClean exec_eq
#axiomsClean forward_correct

end VeriTile.Bench.NanoGPT.Attention.Forward
