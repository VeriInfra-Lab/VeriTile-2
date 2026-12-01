import VeriTile.Equiv.Judgment
import VeriTile.Meta.StatementAudit

/-! Regression for #835: any two fp32 constants stored in the output cell satisfy both
signed single-program judgments under every rounding model (`grid_fp32_blind`,
`dist_fp32_blind`), although under the exact model the stored cells differ
(`fp32_cells_differ`). -/
open VeriTile VeriTile.Equiv VeriTile.Triton VeriTile.Dist
noncomputable section
namespace VeriTile.Tests.JudgmentBlindFp32
def saveF (x : ℝ) : Stmt := .store .fp32 [] (.region "y" (.programId 0)) (.constFloat .fp32 x) .none
def mk (body : List Stmt) : KernelIO₁ where
  kernel := .fromKernelBody ["x"] ["y"] body
  projection := by simp [ComputeKernel.toAlgKernel]
  inp := "x"
  out := "y"
  Bin := 1
  Bout := 1
  read := id
  write := id
theorem nadd (a b : Nat) : NumericDType.nat.add a b = a + b := rfl
theorem flat0 (A : FlatAlloc) (x : ℝ) :
    A.flattenOp (Op.constFloat .fp32 x) = Op.constFloat .fp32 x := by
  rw [FlatAlloc.flattenOp]
theorem eval0 (R : RoundingModel) (x : ℝ) (s : BlockState) :
    evalOpR R (Op.constFloat .fp32 x) s = some (Tile.scalar (FloatDType.fp32.ofReal x)) := by
  rw [evalOpR]
theorem runF (R) (A : FlatAlloc) (s : BlockState) (x : ℝ) :
    execR R (A.flattenKernel (mk [saveF x]).kernel.toAlgKernel) s =
      some (BlockState.writeMemAsR R s .fp32 A.flat (A.base "y" + s.pids 0) (FloatDType.fp32.ofReal x)) := by
  simp [mk, saveF, FlatAlloc.flattenKernel, FlatAlloc.flattenStmts, FlatAlloc.flattenStmt,
    FlatAlloc.flattenAccess, FlatAlloc.flattenMask, FlatAlloc.shiftBroadcast, FlatAlloc.flattenOp,
    execR, stepStmtsR, stepStmtR, BlockState.writeMemTypedR, ComputeKernel.toAlgKernel,
    evalOpR, nadd]
  have key : evalOpR R (A.flattenOp (Op.constFloat FloatDType.fp32 x)) s =
      some (Tile.scalar (FloatDType.fp32.ofReal x)) := by rw [flat0]; exact eval0 R x s
  erw [key]; rfl
/-- One-cell kernels: equivalence from the two runs, the read of the output cell and the frames. -/
theorem equiv_cell {body₁ body₂ : List Stmt} {R : RoundingModel}
    (F G : FlatAlloc → BlockState → BlockState)
    (run₁ : ∀ A s, execR R (A.flattenKernel (mk body₁).kernel.toAlgKernel) s = some (F A s))
    (run₂ : ∀ A s, execR R (A.flattenKernel (mk body₂).kernel.toAlgKernel) s = some (G A s))
    (obs : ∀ A s, (F A s).readMem A.flat (A.base "y" + s.pids 0) =
      (G A s).readMem A.flat (A.base "y" + s.pids 0))
    (fr₁ : ∀ A s r o, ¬ (r = A.flat ∧ o = A.base "y" + s.pids 0) → (F A s).mem r o = s.mem r o)
    (fr₂ : ∀ A s r o, ¬ (r = A.flat ∧ o = A.base "y" + s.pids 0) → (G A s).mem r o = s.mem r o) :
    KernelIO₁.Equiv (mk body₁) (mk body₂) R := by
  intro A hd reg un pid hin hout hl hr s hp hu
  subst hp
  refine ⟨_, _, run₁ A _, run₂ A _, fun j => ?_, fun r o h => fr₁ A _ r o ?_, fun r o h => fr₂ A _ r o ?_⟩
  · have hj : j = ⟨0, Nat.one_pos⟩ := Fin.ext (by have := j.isLt; change j.val < 1 at this; show j.val = 0; omega)
    subst hj; exact obs A _
  · rintro ⟨rfl, rfl⟩
    rcases h with h | ⟨h, _⟩
    · exact h rfl
    · exact h ⟨0, Nat.one_pos⟩ rfl
  · rintro ⟨rfl, rfl⟩
    rcases h with h | ⟨h, _⟩
    · exact h rfl
    · exact h ⟨0, Nat.one_pos⟩ rfl


/-- Any two fp32 constants stored in the output cell are judged equivalent, under every
rounding model: the signed window never sees an fp32-tagged cell. -/
theorem fp32_equiv (R) (x y : ℝ) : KernelIO₁.Equiv (mk [saveF x]) (mk [saveF y]) R :=
  equiv_cell _ _ (fun A s => runF R A s x) (fun A s => runF R A s y)
    (by intro A s; simp [BlockState.readMem, BlockState.writeMemAsR, MemCell.readAs, MemCell.of])
    (by intro A s r o h; simp [BlockState.writeMemAsR, h])
    (by intro A s r o h; simp [BlockState.writeMemAsR, h])
theorem grid_fp32_blind (R) (x y : ℝ) :
    AtSingleIO (mk [saveF x]) (mk [saveF y]) R (GridSingle _ _ R) :=
  (grid_single_io _ _ R).mpr (fp32_equiv R x y)
theorem dist_fp32_blind (R) (w : CellWrites) (x y : ℝ) :
    AtSingleIO (mk [saveF x]) (mk [saveF y]) R (DistSingle _ _ R w) :=
  (dist_single_io _ _ R w).mpr (fp32_equiv R x y)
#axiomsClean runF
#axiomsClean grid_fp32_blind
#axiomsClean dist_fp32_blind
/-- Under the exact model the two stored cells really differ. -/
theorem fp32_cells_differ (s : BlockState) (r o) :
    (BlockState.writeMemAsR .triv s .fp32 r o (FloatDType.fp32.ofReal 1)).mem r o ≠
    (BlockState.writeMemAsR .triv s .fp32 r o (FloatDType.fp32.ofReal 2)).mem r o := by
  simp [BlockState.writeMemAs, MemCell.of, FloatDType.ofReal, FloatDType.storeValue]
  intro h; have h2 := Option.some.inj h; norm_num at h2
#axiomsClean fp32_cells_differ
end VeriTile.Tests.JudgmentBlindFp32
