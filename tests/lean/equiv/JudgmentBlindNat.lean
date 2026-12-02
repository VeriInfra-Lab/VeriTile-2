import VeriTile.Staging.Equiv.EquivSpec
import VeriTile.Meta.StatementAudit

/-! Regression for #835: the signed single-program judgments `GridSingle` and `DistSingle`
observe the output window through `readMem`, which reads only `.real`-tagged cells. Two
one-cell programs that store DIFFERENT natural numbers satisfy both judgments
(`grid_nat_blind`, `dist_nat_blind`) although their output cells differ
(`nat_cells_differ`); every fp32-tagged cell reads as 0 (`fp32_cell_reads_zero`).
Controls: the admissible case is inhabited, real-valued stores are distinguished
(`grid_real_not`), and no rule table is sound on the unrestricted fragment. -/
open VeriTile VeriTile.Equiv VeriTile.Triton VeriTile.Dist
noncomputable section
namespace VeriTile.Tests.JudgmentBlindNat

def saveR (x : ℝ) : Stmt := .store .real [] (.region "y" (.programId 0)) (.const x) .none
def saveN (n : Nat) : Stmt := .store .nat [] (.region "y" (.programId 0)) (.constNat n) .none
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

theorem runR1 (R) (A : FlatAlloc) (s : BlockState) (x : ℝ) :
    execR R (A.flattenKernel (mk [saveR x]).kernel.toAlgKernel) s =
      some (s.writeMem A.flat (A.base "y" + s.pids 0) x) := by
  simp [mk, saveR, FlatAlloc.flattenKernel, FlatAlloc.flattenStmts, FlatAlloc.flattenStmt,
    FlatAlloc.flattenAccess, FlatAlloc.flattenOp, FlatAlloc.flattenMask, FlatAlloc.shiftBroadcast,
    execR, stepStmtsR, stepStmtR, evalOpR, BlockState.writeMemTypedR, ComputeKernel.toAlgKernel, nadd]

theorem runR2 (R) (A : FlatAlloc) (s : BlockState) (x y : ℝ) :
    execR R (A.flattenKernel (mk [saveR x, saveR y]).kernel.toAlgKernel) s =
      some ((s.writeMem A.flat (A.base "y" + s.pids 0) x).writeMem A.flat (A.base "y" + s.pids 0) y) := by
  simp [mk, saveR, FlatAlloc.flattenKernel, FlatAlloc.flattenStmts, FlatAlloc.flattenStmt,
    FlatAlloc.flattenAccess, FlatAlloc.flattenOp, FlatAlloc.flattenMask, FlatAlloc.shiftBroadcast,
    execR, stepStmtsR, stepStmtR, evalOpR, BlockState.writeMemTypedR, ComputeKernel.toAlgKernel, nadd]

theorem runN1 (R) (A : FlatAlloc) (s : BlockState) (n : Nat) :
    execR R (A.flattenKernel (mk [saveN n]).kernel.toAlgKernel) s =
      some (s.writeMemTyped .nat A.flat (A.base "y" + s.pids 0) n) := by
  simp [mk, saveN, FlatAlloc.flattenKernel, FlatAlloc.flattenStmts, FlatAlloc.flattenStmt,
    FlatAlloc.flattenAccess, FlatAlloc.flattenOp, FlatAlloc.flattenMask, FlatAlloc.shiftBroadcast,
    execR, stepStmtsR, stepStmtR, evalOpR, BlockState.writeMemTypedR, ComputeKernel.toAlgKernel, nadd]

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

theorem real_equiv (R) : KernelIO₁.Equiv (mk [saveR 7]) (mk [saveR 0, saveR 7]) R :=
  equiv_cell _ _ (fun A s => runR1 R A s 7) (fun A s => runR2 R A s 0 7)
    (by intro A s; simp [BlockState.readMem, BlockState.writeMem])
    (by intro A s r o h; simp [BlockState.writeMem, h])
    (by intro A s r o h; simp [BlockState.writeMem, h])

/-- Blindness: different natural-number outputs are judged equivalent. -/
theorem nat_equiv (R) : KernelIO₁.Equiv (mk [saveN 0]) (mk [saveN 1]) R :=
  equiv_cell _ _ (fun A s => runN1 R A s 0) (fun A s => runN1 R A s 1)
    (by intro A s; simp [BlockState.readMem, BlockState.writeMemTyped, MemCell.readAs, MemCell.of])
    (by intro A s r o h; simp [BlockState.writeMemTyped, h])
    (by intro A s r o h; simp [BlockState.writeMemTyped, h])

/-! An admissible case exists: the hypotheses of the judgments are satisfiable. -/
def A0 : FlatAlloc where
  flat := "flat"
  regions := ["x", "y"]
  base := fun r => if r = "y" then 1 else 0
  extent := fun r => if r = "x" ∨ r = "y" then 1 else 0

theorem A0_disj : A0.Disjoint := by
  intro r hr r' hr' hne
  simp only [A0, List.mem_cons, List.mem_nil_iff, or_false] at hr hr'
  rcases hr with rfl | rfl <;> rcases hr' with rfl | rfl <;> simp [A0] at hne ⊢

def c0 (b₁ b₂ : List Stmt) : IOCase (mk b₁) (mk b₂) where
  alloc := A0
  disjoint := A0_disj
  regions := rfl
  unused := by intro r hr; simp [A0] at hr ⊢; simp [hr]
  pid := 0
  inputFits := by simp [mk, A0]
  outputFits := by simp [mk, A0]
  leftFits := by intro p hp; simp [mk] at hp
  rightFits := by intro p hp; simp [mk] at hp
  initial := default
  atPid := rfl
  clean := rfl

theorem p0 (A : FlatAlloc) : (A.flattenState default).pids 0 = 0 := rfl
theorem dp : (default : BlockState).pids 0 = 0 := rfl

/-- (4) Both proved single-program statements at a concrete pair of DIFFERENT programs. -/
theorem grid_real (R) :
    AtSingleIO (mk [saveR 7]) (mk [saveR 0, saveR 7]) R (GridSingle _ _ R) :=
  (grid_single_io _ _ R).mpr (real_equiv R)
theorem dist_real (R) (w : CellWrites) :
    AtSingleIO (mk [saveR 7]) (mk [saveR 0, saveR 7]) R (DistSingle _ _ R w) :=
  (dist_single_io _ _ R w).mpr (real_equiv R)

/-- The case is inhabited, the run succeeds and the observed window really holds the stored 7. -/
theorem window_is_7 (R) : ∃ l, (c0 [saveR 7] [saveR 0, saveR 7]).run R (mk [saveR 7]) = some l ∧
    (c0 [saveR 7] [saveR 0, saveR 7]).window l.mem ⟨0, Nat.one_pos⟩ = 7 := by
  refine ⟨_, runR1 R A0 _ 7, ?_⟩
  simp [IOCase.window, BlockState.readMem, BlockState.writeMem, c0, A0, FlatAlloc.addr, mk, p0]

/-- The grid output set at that case is non-empty (the equivalence is not between empty sets). -/
theorem grid_output_nonempty (R) : ∃ out,
    GridOutput R (A0.flattenKernel (mk [saveR 7]).kernel.toAlgKernel) .single
      (A0.flattenState default) (c0 [saveR 7] [saveR 0, saveR 7]).window out :=
  ⟨_, (ambientOutput R _ _ _).mpr ⟨_, runR1 R A0 _ 7, rfl⟩⟩

/-- The judgments are not trivially true: storing 7 and storing 8 are distinguished. -/
theorem real_not_equiv (R) : ¬ KernelIO₁.Equiv (mk [saveR 7]) (mk [saveR 8]) R := by
  intro h
  obtain ⟨l, r, hl, hr, obs, -, -⟩ := h A0 A0_disj rfl (c0 [] []).unused 0
    (c0 [] []).inputFits (c0 [] []).outputFits (by intro p hp; simp [mk] at hp)
    (by intro p hp; simp [mk] at hp) default rfl rfl
  rw [runR1] at hl hr
  cases hl; cases hr
  have := obs ⟨0, Nat.one_pos⟩
  simp [BlockState.readMem, BlockState.writeMem, A0, FlatAlloc.addr, mk, p0] at this
theorem grid_real_not (R) : ¬ AtSingleIO (mk [saveR 7]) (mk [saveR 8]) R (GridSingle _ _ R) :=
  fun h => real_not_equiv R ((grid_single_io _ _ R).mp h)
theorem dist_real_not (R) (w : CellWrites) :
    ¬ AtSingleIO (mk [saveR 7]) (mk [saveR 8]) R (DistSingle _ _ R w) :=
  fun h => real_not_equiv R ((dist_single_io _ _ R w).mp h)

/-- Weakness: the signed window reads through `readMem`, which sees only cells tagged `.real`.
Two programs that store DIFFERENT natural numbers in the output cell satisfy both signed
single-program judgments. -/
theorem grid_nat_blind (R) : AtSingleIO (mk [saveN 0]) (mk [saveN 1]) R (GridSingle _ _ R) :=
  (grid_single_io _ _ R).mpr (nat_equiv R)
theorem dist_nat_blind (R) (w : CellWrites) :
    AtSingleIO (mk [saveN 0]) (mk [saveN 1]) R (DistSingle _ _ R w) :=
  (dist_single_io _ _ R w).mpr (nat_equiv R)
/-- ... although their final output cells differ. -/
theorem nat_cells_differ (R) : ∃ l r,
    (c0 [saveN 0] [saveN 1]).run R (mk [saveN 0]) = some l ∧
    (c0 [saveN 0] [saveN 1]).run R (mk [saveN 1]) = some r ∧
    l.mem A0.flat (A0.addr "y" 0) ≠ r.mem A0.flat (A0.addr "y" 0) := by
  refine ⟨_, _, runN1 R A0 _ 0, runN1 R A0 _ 1, ?_⟩
  simp [BlockState.writeMemTyped, A0, FlatAlloc.addr, FlatAlloc.flattenState, MemCell.of, c0, dp]
/-- The same blindness for every float-tagged store: such a cell reads as 0. -/
theorem fp32_cell_reads_zero (s : BlockState) (r o) (v : TileCarrier .fp32) :
    (s.writeMemAs .fp32 r o v).readMem r o = 0 := by
  simp [BlockState.readMem, BlockState.writeMemAs, MemCell.readAs, MemCell.of]

#axiomsClean grid_real
#axiomsClean dist_real
#axiomsClean window_is_7
#axiomsClean grid_output_nonempty
#axiomsClean grid_real_not
#axiomsClean dist_real_not
#axiomsClean grid_nat_blind
#axiomsClean dist_nat_blind
#axiomsClean nat_cells_differ
#axiomsClean fp32_cell_reads_zero
/-- (3) The hypotheses of the two `*_single_rules` statements are jointly satisfiable. -/
theorem self_equiv (R) : KernelIO₁.Equiv (mk [saveR 7]) (mk [saveR 7]) R :=
  equiv_cell _ _ (fun A s => runR1 R A s 7) (fun A s => runR1 R A s 7) (fun _ _ => rfl)
    (by intro A s r o h; simp [BlockState.writeMem, h])
    (by intro A s r o h; simp [BlockState.writeMem, h])
theorem rules_hyps_satisfiable (R : RoundingModel) :
    ∃ (F : KernelIO₁ → Prop) (rules : Spec.Assumptions ComputeStmt) (a b : KernelIO₁),
      RulesSound F rules R ∧ F a ∧ F b ∧ Spec.Equiv a b rules :=
  ⟨(· = mk [saveR 7]), [], _, _, (by rintro a b rfl rfl _; exact self_equiv R), rfl, rfl,
    Spec.FloatingPoint.refl _⟩
/-- A kernel that fails (reads an unset register) is not self-equivalent, so no rule table is
sound on the unrestricted fragment: the fragment parameter carries real content. -/
def bad : KernelIO₁ := mk [.assign .nat [] "t" (.ref .nat [] "u")]
theorem bad_not_self (R) : ¬ KernelIO₁.Equiv bad bad R := by
  intro h
  obtain ⟨l, r, hl, -⟩ := h A0 A0_disj rfl (c0 [] []).unused 0
    (c0 [] []).inputFits (c0 [] []).outputFits (by intro p hp; simp [bad, mk] at hp)
    (by intro p hp; simp [bad, mk] at hp) default rfl rfl
  simp [bad, mk, FlatAlloc.flattenKernel, FlatAlloc.flattenStmts, FlatAlloc.flattenStmt,
    FlatAlloc.flattenOp, execR, stepStmtsR, stepStmtR, evalOpR, ComputeKernel.toAlgKernel,
    FlatAlloc.flattenState, FlatAlloc.trRegs] at hl
  simp [default] at hl
theorem no_rules_sound_on_everything (rules) (R) : ¬ RulesSound (fun _ => True) rules R :=
  fun sound => bad_not_self R (sound trivial trivial (Spec.FloatingPoint.refl bad))
#axiomsClean rules_hyps_satisfiable
#axiomsClean no_rules_sound_on_everything
end VeriTile.Tests.JudgmentBlindNat
