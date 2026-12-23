import VeriTile.Triton.KernelLemmas.ScatterStore
import bench.nanogpt.embedding.triton.Forward
import bench.tritonbench_g.matrix_transpose.Kernels

/-! UNSIGNED (#2686). One rectangular tile, contiguous input and output.
The host checks positive powers of two and a tile length bound. The proof
works for arbitrary natural dimensions in the model, including those shapes.
No assertion about host validation, address overflow or device execution. -/

namespace VeriTile.Bench.Repairs.MatrixTranspose
open VeriTile.Triton NanoGPT.Embedding
set_option maxHeartbeats 4000000
set_option maxRecDepth 8000
attribute [local simp] ComputeExpr.toAlgorithm? ComputeOp.toAlgorithm? ComputeDType.eraseDType
-- Match the two explicit singleton-axis insertions in the projected quotations.
private theorem col {d : TileDType} {n : Nat} (a : Op d [n]) (s : BlockState) :
    @evalOp d [n, 1] (Op.expandDim (shape := [n]) (1 : Fin (0+2)) a) s = (evalOp a s).map (fun x => ⟨fun i => x.data (i.1, ())⟩) :=
  (evalOp_expandDim _ a s).trans (by cases evalOp a s <;> rfl)

private theorem row {d : TileDType} {n : Nat} (a : Op d [n]) (s : BlockState) :
    @evalOp d [1, n] (Op.expandDim (shape := [n]) (0 : Fin (0+2)) a) s = (evalOp a s).map (fun x => ⟨fun i => x.data (i.2.1, ())⟩) :=
  (evalOp_expandDim _ a s).trans (by cases evalOp a s <;> rfl)


private theorem trans {m d : Nat} (x : Op .fp16 [m,d]) (s : BlockState) :
    @evalOp .fp16 [d,m] (Op.transpose (batch := []) (M := m) (N := d) x) s =
      (evalOp x s).map (fun t => ⟨fun i => t.data (i.2.1, i.1, ())⟩) :=
  (evalOp_transpose [] x s).trans (by
    change (do let t ← evalOp x s; some (Tile.transpose [] (M := m) (N := d) t)) = _
    cases evalOp x s <;> rfl)

private theorem fp16 (s : BlockState) (X : RegionName) (p : Nat) :
    FloatDType.fp16.ofReal (FloatDType.fp16.storeValue (s.readMemValue .fp16 X p)) =
      s.readMemValue .fp16 X p := by
  simp only [BlockState.readMemValue, BlockState.readMemAs]
  split <;> rfl

private theorem frame {α : Type} (l : List α) (f : α → Nat)
    (v : α → TileCarrier .fp16) (Y b : RegionName) (o : Nat) (s : BlockState)
    (h : ∀ i, ¬(b = Y ∧ o = f i)) :
    (l.foldl (fun t i => t.writeMemTyped .fp16 Y (f i) (v i)) s).mem b o = s.mem b o := by
  induction l generalizing s with
  | nil => rfl
  | cons i l ih =>
    rw [List.foldl_cons, ih]
    simp [BlockState.writeMemTyped, BlockState.writeMemAs, h i]

theorem transposed (m d : Nat) (X Y : RegionName) (s : BlockState) :
    ∃ F, exec (sourceKernel X Y m d d 1 m 1).toAlgKernel s = some F ∧
    (∀ i : Fin m, ∀ j : Fin d,
      F.mem Y (j.val * m + i.val) = MemCell.of .fp16 (s.readMemValue .fp16 X (i.val * d + j.val))) ∧
    ∀ b o, (b ≠ Y ∨ m * d ≤ o) → F.mem b o = s.mem b o := by
  simp only [sourceKernel, ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?,
    ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?,
    Except.bind, bind]
  simp (config := {maxSteps := 20000000}) [exec, stepStmts, stepStmt, evalOp,
    Tile.bop, NumericDType.add, NumericDType.mul,
    col, row, Tile.ptrAdd, Tile.vec, Broadcast.leftIndex, Broadcast.rightIndex,
    Tile.scalar, -Tile.scalar_eta, trans]
  let f (k : TileIndex [d,m]) := k.1.val * m + k.2.1.val
  have inj : Function.Injective f := by
    intro x y h
    obtain ⟨a,b⟩ := row_eq x.2.1.isLt y.2.1.isLt h
    exact Prod.ext (Fin.ext a) (Prod.ext (Fin.ext b) rfl)
  constructor
  · intro i j
    erw [scatter_memcell_fp16_nd (shape := [d,m]) _ f _ inj (j,i,())]
    exact congrArg (MemCell.of .fp16) (fp16 s X (i.val * d + j.val))
  · intro b o h
    erw [frame _ f _ Y b o _ ?_]
    · rfl
    · rintro k ⟨rfl,rfl⟩
      have lt : f k < m * d := calc
        _ < (k.1.val + 1) * m := by rw [Nat.succ_mul]; exact Nat.add_lt_add_left k.2.1.isLt _
        _ ≤ d * m := Nat.mul_le_mul_right m k.1.isLt
        _ = m * d := Nat.mul_comm _ _
      exact h.elim (fun ne => ne rfl) lt.not_ge

/-- The wrapper launches one program. For all its ordinary launches the typed
FP16 output is the transposed input, with every other cell preserved. The
model's typed read uses its ordinary finite fallback for ill-typed cells. -/
theorem transpose_grid (m d : Nat) (X Y : RegionName) (s : BlockState) :
    let k := (sourceKernel X Y m d d 1 m 1).toAlgKernel
    (∃ F, Nonempty (Kernel.GridLaunchedOrdinary k (tokenGrid 1) s F)) ∧
    ∀ F, Kernel.GridLaunchedOrdinary k (tokenGrid 1) s F →
      (∀ i : Fin m, ∀ j : Fin d,
        F.mem Y (j.val * m + i.val) = MemCell.of .fp16 (s.readMemValue .fp16 X (i.val * d + j.val))) ∧
      ∀ b o, (b ≠ Y ∨ m * d ≤ o) → F.mem b o = s.mem b o := by
  intro k
  have one (i : GridIndex (tokenGrid 1)) := transposed m d X Y (s.withGridIndex i)
  let frames : Kernel.GridFrames k (tokenGrid 1) s := fun i =>
    { final := (one i).choose
      writes := fun p => p.1 = Y ∧ p.2 < m * d
      h_exec := (one i).choose_spec.1
      h_writeWithin := by
        intro b o hn
        apply ((one i).choose_spec.2.2 b o _).symm
        by_cases h : b = Y
        · exact .inr (le_of_not_gt fun lt => hn ⟨h, lt⟩)
        · exact .inl h }
  have uniq (i j : GridIndex (tokenGrid 1)) : i = j := tokenOf_inj (Subsingleton.elim _ _)
  have disj : Kernel.GridWritesDisjoint frames := fun i j h => absurd (uniq i j) h
  refine ⟨⟨_, ⟨⟨frames, disj, rfl⟩⟩⟩, fun F launch => ?_⟩
  let i := (gridEquiv 1).symm 0
  obtain ⟨f, hf, hit, off⟩ := one i
  have same (b : RegionName) (o : Nat) : F.mem b o = f.mem b o := by
    have eq := Option.some.inj ((launch.frames i).h_exec.symm.trans hf)
    rw [← eq]
    by_cases h : Kernel.GridWriteFootprint launch.frames (b, o)
    · obtain ⟨j, hj⟩ := h
      exact launch.observeOrdinaryCell i b o (uniq j i ▸ hj)
    · exact (launch.observeUnwrittenCell b o h).trans
        (Kernel.execFrame_mem_eq_initial_of_not_writes i (launch.frames i) b o
          (fun hw => h ⟨i, hw⟩)).symm
  constructor
  · intro r c
    rw [same, hit, withGridIndex_readMemValue]
  · intro b o h
    exact (same b o).trans (off b o h)

#axiomsClean transpose_grid

private def A : RegionName := ⟨"M"⟩
private def B : RegionName := ⟨"Out"⟩

private noncomputable def initial : BlockState :=
  { mem := fun b o => MemCell.of .fp16 (FloatDType.fp16.ofReal
      (if b = A then if o = 6 then 17 else 23 else 99))
    regs := fun _ _ _ => none
    pids := fun _ => 0 }

/-- Rectangular, with unequal off-diagonal values. Cell 8 is just outside the tile. -/
example :
    ∃ F, Nonempty (Kernel.GridLaunchedOrdinary (sourceKernel A B 2 4).toAlgKernel (tokenGrid 1) initial F) ∧
      F.mem B 5 = MemCell.of .fp16 (FloatDType.fp16.ofReal 17) ∧
      F.mem B 6 = MemCell.of .fp16 (FloatDType.fp16.ofReal 23) ∧
      F.mem B 8 = MemCell.of .fp16 (FloatDType.fp16.ofReal 99) := by
  obtain ⟨⟨F, ⟨launch⟩⟩, every⟩ := transpose_grid 2 4 A B initial
  obtain ⟨hit, off⟩ := every F launch
  refine ⟨F, ⟨launch⟩, ?_, ?_, ?_⟩
  · exact (hit 1 2).trans (by rfl')
  · exact (hit 0 3).trans (by rfl')
  · exact (off B 8 (.inr (by decide))).trans (by rfl')

end VeriTile.Bench.Repairs.MatrixTranspose
