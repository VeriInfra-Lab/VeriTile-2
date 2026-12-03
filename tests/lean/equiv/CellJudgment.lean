import VeriTile.Staging.Equiv.CellIntro
import tests.lean.equiv.JudgmentBlindNat
import VeriTile.Meta.StatementAudit
/-! Public clients for the full-cell single-program judgments. One-cell kernels as in the PR #837 regressions. -/
open VeriTile VeriTile.Equiv VeriTile.Triton VeriTile.Dist
noncomputable section
namespace VeriTile.Tests.Equiv.CellExamples

def saveR (x : ℝ) : Stmt := .store .real [] (.region "y" (.programId 0)) (.const x) .none
def saveN (n : Nat) : Stmt := .store .nat [] (.region "y" (.programId 0)) (.constNat n) .none
def saveF (x : ℝ) : Stmt := .store .fp32 [] (.region "y" (.programId 0)) (.constFloat .fp32 x) .none
def loadT : Stmt := .assign .real [] "t" (.load .real (.region "y" (.programId 0)) .none)
def saveT : Stmt := .store .real [] (.region "y" (.programId 0)) (.ref .real [] "t") .none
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

theorem runNil (R) (A : FlatAlloc) (s : BlockState) :
    execR R (A.flattenKernel (mk []).kernel.toAlgKernel) s = some s := by
  simp [mk, FlatAlloc.flattenKernel, FlatAlloc.flattenStmts, execR, stepStmtsR,
    ComputeKernel.toAlgKernel]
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
/-- "Read the output cell as `.real` and write it back." -/
def rw (s : BlockState) (r : RegionName) (o : Nat) : BlockState :=
  (s.setReg "t" TileDType.real [] (Tile.scalar (some (s.readMem r o)))).writeMem r o (s.readMem r o)
theorem runRW (R) (A : FlatAlloc) (s : BlockState) :
    execR R (A.flattenKernel (mk [loadT, saveT]).kernel.toAlgKernel) s =
      some (rw s A.flat (A.base "y" + s.pids 0)) := by
  simp [mk, loadT, saveT, FlatAlloc.flattenKernel, FlatAlloc.flattenStmts, FlatAlloc.flattenStmt,
    FlatAlloc.flattenAccess, FlatAlloc.flattenOp, FlatAlloc.flattenMask, FlatAlloc.shiftBroadcast,
    execR, stepStmtsR, stepStmtR, evalOpR, BlockState.writeMemTypedR, ComputeKernel.toAlgKernel, nadd,
    rw]
theorem flat0 (A : FlatAlloc) (x : ℝ) :
    A.flattenOp (Op.constFloat .fp32 x) = Op.constFloat .fp32 x := by
  first | rfl | (rw [FlatAlloc.flattenOp])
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

/-- One-cell kernels: both relations from the two runs, the output cell and the frames. -/
theorem cell_cell {body₁ body₂ : List Stmt} {R : RoundingModel}
    (F G : FlatAlloc → BlockState → BlockState)
    (run₁ : ∀ A s, execR R (A.flattenKernel (mk body₁).kernel.toAlgKernel) s = some (F A s))
    (run₂ : ∀ A s, execR R (A.flattenKernel (mk body₂).kernel.toAlgKernel) s = some (G A s))
    (obs : ∀ A s, (F A s).mem A.flat (A.base "y" + s.pids 0) =
      (G A s).mem A.flat (A.base "y" + s.pids 0))
    (fr₁ : ∀ A s r o, ¬ (r = A.flat ∧ o = A.base "y" + s.pids 0) → (F A s).mem r o = s.mem r o)
    (fr₂ : ∀ A s r o, ¬ (r = A.flat ∧ o = A.base "y" + s.pids 0) → (G A s).mem r o = s.mem r o) :
    CellEquiv (mk body₁) (mk body₂) R := by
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

/-! An admissible allocation. -/
def A0 : FlatAlloc where
  flat := "flat"
  regions := ["x", "y"]
  base := fun r => if r = "y" then 1 else 0
  extent := fun r => if r = "x" ∨ r = "y" then 1 else 0
theorem A0_disj : A0.Disjoint := by
  intro r hr r' hr' hne
  simp only [A0, List.mem_cons, List.mem_nil_iff, or_false] at hr hr'
  rcases hr with rfl | rfl <;> rcases hr' with rfl | rfl <;> simp [A0] at hne ⊢
theorem A0_unused : ∀ r, r ∉ A0.regions → A0.extent r = 0 := by
  intro r hr; simp [A0] at hr ⊢; simp [hr]

/-- Refute the whole-cell relation from one admissible initial state at which the cells differ. -/
theorem not_cell {body₁ body₂ : List Stmt} {R : RoundingModel}
    (F G : FlatAlloc → BlockState → BlockState)
    (run₁ : ∀ A s, execR R (A.flattenKernel (mk body₁).kernel.toAlgKernel) s = some (F A s))
    (run₂ : ∀ A s, execR R (A.flattenKernel (mk body₂).kernel.toAlgKernel) s = some (G A s))
    (s₀ : BlockState) (hp : s₀.pid = 0) (hu : s₀.undef = fun _ _ => 0)
    (diff : (F A0 (A0.flattenState s₀)).mem A0.flat (A0.addr "y" 0) ≠
      (G A0 (A0.flattenState s₀)).mem A0.flat (A0.addr "y" 0)) :
    ¬ CellEquiv (mk body₁) (mk body₂) R := by
  intro h
  obtain ⟨l, r, hl, hr, obs, -, -⟩ := h A0 A0_disj rfl A0_unused 0
    (by simp [mk, A0]) (by simp [mk, A0]) (by intro p hp; simp [mk] at hp)
    (by intro p hp; simp [mk] at hp) s₀ hp hu
  rw [run₁] at hl; rw [run₂] at hr
  cases hl; cases hr
  exact diff (obs ⟨0, Nat.one_pos⟩)

theorem dpid : (default : BlockState).pid = 0 := rfl
theorem dp (A : FlatAlloc) : (A.flattenState default).pids 0 = 0 := rfl

/-! ### Dead-store elimination and the two blind pairs, now rejected -/

/-- Two DIFFERENT programs (dead-store elimination) related by the whole-cell relation. -/
theorem cell_real (R) : CellEquiv (mk [saveR 7]) (mk [saveR 0, saveR 7]) R :=
  cell_cell _ _ (fun A s => runR1 R A s 7) (fun A s => runR2 R A s 0 7)
    (by intro A s; simp [BlockState.writeMem])
    (by intro A s r o h; simp [BlockState.writeMem, h])
    (by intro A s r o h; simp [BlockState.writeMem, h])
theorem grid_cell_real (R) :
    AtSingleIO (mk [saveR 7]) (mk [saveR 0, saveR 7]) R (GridSingleC _ _ R) :=
  (grid_single_io_cell _ _ R).mpr (cell_real R)
theorem dist_cell_real (R) :
    AtSingleIO (mk [saveR 7]) (mk [saveR 0, saveR 7]) R (DistSingleC _ _ R) :=
  (dist_single_io_cell _ _ R).mpr (cell_real R)

/-- The nat pair of `JudgmentBlindNat`: accepted by the signed relation ... -/
theorem nat_blind (R) : KernelIO₁.Equiv (mk [saveN 0]) (mk [saveN 1]) R :=
  equiv_cell _ _ (fun A s => runN1 R A s 0) (fun A s => runN1 R A s 1)
    (by intro A s; simp [BlockState.readMem, BlockState.writeMemTyped, MemCell.readAs, MemCell.of])
    (by intro A s r o h; simp [BlockState.writeMemTyped, h])
    (by intro A s r o h; simp [BlockState.writeMemTyped, h])
/-- ... and rejected by the whole-cell one (the regression inverted). -/
theorem nat_not_cell (R) : ¬ CellEquiv (mk [saveN 0]) (mk [saveN 1]) R :=
  not_cell _ _ (fun A s => runN1 R A s 0) (fun A s => runN1 R A s 1) default dpid rfl
    (by simp [BlockState.writeMemTyped, A0, FlatAlloc.addr, MemCell.of, dp])
theorem grid_nat_rejected (R) : ¬ AtSingleIO (mk [saveN 0]) (mk [saveN 1]) R (GridSingleC _ _ R) :=
  fun h => nat_not_cell R ((grid_single_io_cell _ _ R).mp h)
theorem dist_nat_rejected (R) :
    ¬ AtSingleIO (mk [saveN 0]) (mk [saveN 1]) R (DistSingleC _ _ R) :=
  fun h => nat_not_cell R ((dist_single_io_cell _ _ R).mp h)

/-- A counterexample to reversing the signed real projection. Every writer
permits this blind comparison; the writer-free whole-cell root rejects it. -/
theorem signed_not_converse (R : RoundingModel) (w : CellWrites) :
    AtSingleIO (mk [saveN 0]) (mk [saveN 1]) R (DistSingle _ _ R w) ∧
    ¬ AtSingleIO (mk [saveN 0]) (mk [saveN 1]) R (DistSingleC _ _ R) :=
  ⟨(dist_single_io _ _ R w).mpr (nat_blind R), dist_nat_rejected R⟩

theorem fp32_cells_differ (s : BlockState) (r o) :
    (BlockState.writeMemAsR .triv s .fp32 r o (FloatDType.fp32.ofReal 1)).mem r o ≠
    (BlockState.writeMemAsR .triv s .fp32 r o (FloatDType.fp32.ofReal 2)).mem r o := by
  simp [BlockState.writeMemAs, MemCell.of, FloatDType.ofReal, FloatDType.storeValue]
  intro h; have h2 := Option.some.inj h; norm_num at h2
/-- The fp32 pair of `JudgmentBlindFp32` is rejected under the exact model. -/
theorem fp32_not_cell : ¬ CellEquiv (mk [saveF 1]) (mk [saveF 2]) .triv :=
  not_cell _ _ (fun A s => runF .triv A s 1) (fun A s => runF .triv A s 2) default dpid rfl
    (by simpa [dp, FlatAlloc.addr] using fp32_cells_differ (A0.flattenState default) A0.flat (A0.base "y" + 0))

/-! ### An unwritten output cell brings the blind spot back -/

/-- Initial state whose every cell is a `nat` 5. -/
def natState : BlockState := { (default : BlockState) with mem := fun _ _ => MemCell.of .nat (5 : Nat) }
theorem natState_pid : natState.pid = 0 := rfl
theorem natState_undef : natState.undef = fun _ _ => 0 := rfl

/-- "Does not write" vs "reads the output cell as `.real` and writes it back": both store only
`.real` (the second one), and the signed relation accepts the pair ... -/
theorem noop_rw_blind (R) : KernelIO₁.Equiv (mk []) (mk [loadT, saveT]) R :=
  equiv_cell (fun _ s => s) _ (fun A s => runNil R A s) (fun A s => runRW R A s)
    (by intro A s; simp [rw, BlockState.readMem, BlockState.writeMem])
    (by intro A s r o h; rfl)
    (by intro A s r o h; simp [rw, BlockState.writeMem, BlockState.setReg, h])
/-- ... although from a state where that cell holds a `nat`, the first leaves the `nat` and the
second leaves a `.real` 0: the whole-cell relation rejects the pair. -/
theorem noop_rw_not_cell (R) : ¬ CellEquiv (mk []) (mk [loadT, saveT]) R :=
  not_cell (fun _ s => s) _ (fun A s => runNil R A s) (fun A s => runRW R A s)
    natState natState_pid natState_undef (by
      intro h
      have h1 : ((A0.flattenState natState).mem A0.flat (A0.addr "y" 0)).1 = TileDType.nat := by
        rw [FlatAlloc.flattenState_mem_addr A0 A0_disj natState (r := "y") (by simp [A0]) (o := 0)
          (by simp [A0])]
        rfl
      have h2 : ((rw (A0.flattenState natState) A0.flat (A0.base "y" + (A0.flattenState natState).pids 0)).mem
          A0.flat (A0.addr "y" 0)).1 = TileDType.real := by
        simp [rw, BlockState.writeMem, BlockState.setReg, FlatAlloc.addr, MemCell.real, MemCell.of]
        rfl
      rw [h] at h1
      rw [h1] at h2
      cases h2)

/-! ### `RulesSound` under the two readings -/

def entry (lhs rhs : List Stmt) : Spec.RuleEntry ComputeStmt where
  rule := { lhs := (mk lhs).kernel.surfaceBody, rhs := (mk rhs).kernel.surfaceBody,
            contract := ⟨"rule", "key", .null, .passOnly, ""⟩ }
  evidence := { instanceKey := "key", artifact := some "artifact", bias := .pass, vars := .pass }
def pair (x y : KernelIO₁) (io : KernelIO₁) : Prop := io = x ∨ io = y

/-- A derivation from the one atom, available only under the opaque evidence premise. -/
theorem derive (lhs rhs : List Stmt) (acc : Spec.AcceptedAtom (entry lhs rhs)) :
    Spec.Equiv (mk lhs) (mk rhs) [entry lhs rhs] :=
  Spec.FloatingPoint.ofDerivation rfl rfl
    (@Spec.Derivation.atom _ (Spec.ProgramSyntax.theory (Program := KernelIO₁)) _
      (entry lhs rhs) (by simp) acc)

theorem self_nat (R) (n : Nat) : KernelIO₁.Equiv (mk [saveN n]) (mk [saveN n]) R :=
  equiv_cell _ _ (fun A s => runN1 R A s n) (fun A s => runN1 R A s n) (fun _ _ => rfl)
    (by intro A s r o h; simp [BlockState.writeMemTyped, h])
    (by intro A s r o h; simp [BlockState.writeMemTyped, h])
theorem nat_blind' (R) : KernelIO₁.Equiv (mk [saveN 1]) (mk [saveN 0]) R :=
  equiv_cell _ _ (fun A s => runN1 R A s 1) (fun A s => runN1 R A s 0)
    (by intro A s; simp [BlockState.readMem, BlockState.writeMemTyped, MemCell.readAs, MemCell.of])
    (by intro A s r o h; simp [BlockState.writeMemTyped, h])
    (by intro A s r o h; simp [BlockState.writeMemTyped, h])

/-- The WRONG rule "store nat 0 ⇒ store nat 1" is provably sound under the signed reading ... -/
theorem wrong_rule_sound_blind (R) :
    RulesSound (pair (mk [saveN 0]) (mk [saveN 1])) [entry [saveN 0] [saveN 1]] R := by
  intro a b ha hb _
  rcases ha with rfl | rfl <;> rcases hb with rfl | rfl
  · exact self_nat R 0
  · exact nat_blind R
  · exact nat_blind' R
  · exact self_nat R 1
/-- ... and unsound under the whole-cell reading as soon as its evidence is accepted. -/
theorem wrong_rule_unsound_cell (R) (acc : Spec.AcceptedAtom (entry [saveN 0] [saveN 1])) :
    ¬ RulesSoundC (pair (mk [saveN 0]) (mk [saveN 1])) [entry [saveN 0] [saveN 1]] R :=
  fun sound => nat_not_cell R (sound (Or.inl rfl) (Or.inr rfl) (derive _ _ acc))

theorem cell_real' (R) : CellEquiv (mk [saveR 0, saveR 7]) (mk [saveR 7]) R :=
  cell_cell _ _ (fun A s => runR2 R A s 0 7) (fun A s => runR1 R A s 7)
    (by intro A s; simp [BlockState.writeMem])
    (by intro A s r o h; simp [BlockState.writeMem, h])
    (by intro A s r o h; simp [BlockState.writeMem, h])
theorem cell_self1 (R) : CellEquiv (mk [saveR 7]) (mk [saveR 7]) R :=
  cell_cell _ _ (fun A s => runR1 R A s 7) (fun A s => runR1 R A s 7) (fun _ _ => rfl)
    (by intro A s r o h; simp [BlockState.writeMem, h])
    (by intro A s r o h; simp [BlockState.writeMem, h])
theorem cell_self2 (R) : CellEquiv (mk [saveR 0, saveR 7]) (mk [saveR 0, saveR 7]) R :=
  cell_cell _ _ (fun A s => runR2 R A s 0 7) (fun A s => runR2 R A s 0 7) (fun _ _ => rfl)
    (by intro A s r o h; simp [BlockState.writeMem, h])
    (by intro A s r o h; simp [BlockState.writeMem, h])

/-- A non-empty rule set that IS sound under the whole-cell reading (dead-store elimination on
a two-kernel fragment), with its hypotheses jointly satisfiable up to the evidence premise. -/
theorem good_rule_sound_cell (R) :
    RulesSoundC (pair (mk [saveR 7]) (mk [saveR 0, saveR 7])) [entry [saveR 7] [saveR 0, saveR 7]] R := by
  intro a b ha hb _
  rcases ha with rfl | rfl <;> rcases hb with rfl | rfl
  · exact cell_self1 R
  · exact cell_real R
  · exact cell_real' R
  · exact cell_self2 R
/-- The signed `RulesSound` and both signed `_rules` conclusions follow from it. -/
theorem good_rule_signed (R) (w : CellWrites)
    (acc : Spec.AcceptedAtom (entry [saveR 7] [saveR 0, saveR 7])) :
    AtSingleIO (mk [saveR 7]) (mk [saveR 0, saveR 7]) R (GridSingle _ _ R) ∧
    AtSingleIO (mk [saveR 7]) (mk [saveR 0, saveR 7]) R (DistSingle _ _ R w) :=
  ⟨signed_grid_rules_of_cell (good_rule_sound_cell R) (Or.inl rfl) (Or.inr rfl) (derive _ _ acc),
   signed_dist_rules_of_cell (good_rule_sound_cell R) (Or.inl rfl) (Or.inr rfl) w (derive _ _ acc)⟩

private theorem storeStructural (rules : Spec.Assumptions ComputeStmt) :
    Spec.Equiv (mk [saveR 7]) (mk [saveR 0, saveR 7]) rules := by
  apply Spec.FloatingPoint.ofStructural (lhs := mk [saveR 7]) (rhs := mk [saveR 0, saveR 7]) (structural := FP.Structural.IO₁Equiv) rfl rfl
  refine ⟨by simp [FP.Structural.IO₁PrivateScratch, mk], by simp [FP.Structural.IO₁PrivateScratch, mk], ?_⟩
  intro α _ M s
  let write (t : FP.Structural.State α) (v : ℝ) := t.write "y" (s.pids 0) (.mk .real (M.literal none .real v))
  refine ⟨write s 7, write (write s 0) 7, ?_, ?_, ?_, ?_, ?_⟩
  · simp [write, mk, saveR, ComputeKernel.fromKernelBody, FP.Structural.exec, FP.Structural.run, FP.Structural.step, FP.Structural.stepAlg, FP.Structural.store, FP.Structural.evalOp, Region.cast]
  · simp [write, mk, saveR, ComputeKernel.fromKernelBody, FP.Structural.exec, FP.Structural.run, FP.Structural.step, FP.Structural.stepAlg, FP.Structural.store, FP.Structural.evalOp, Region.cast]
  · intro j
    simp [write, mk, FP.Structural.State.write]
  all_goals
    intro r o outside _
    have h : ¬(r = "y" ∧ o = s.pids 0) := by
      rintro ⟨rfl, rfl⟩
      rcases outside with h | h
      · exact h rfl
      · exact h ⟨0, Nat.one_pos⟩ (by simp [mk])
    simp [write, FP.Structural.State.write, h]

/-- The public rule judgments accept two different kernels in a nonempty rule set.
The unconditional structural derivation uses the last real store for every algebra. -/
theorem good_rule_clients (R : RoundingModel) :
    AtSingleIO (mk [saveR 7]) (mk [saveR 0, saveR 7]) R (GridSingleC _ _ R) ∧
    AtSingleIO (mk [saveR 7]) (mk [saveR 0, saveR 7]) R (DistSingleC _ _ R) :=
  ⟨grid_single_rules_cell (good_rule_sound_cell R) (Or.inl rfl) (Or.inr rfl) (storeStructural _),
   dist_single_rules_cell (good_rule_sound_cell R) (Or.inl rfl) (Or.inr rfl) (storeStructural _)⟩

/-- Matching numerical zero still leaves the output tags distinguishable. -/
theorem zero_tags (R : RoundingModel) :
    KernelIO₁.Equiv (mk [saveR 0]) (mk [saveN 0]) R ∧
    ¬ CellEquiv (mk [saveR 0]) (mk [saveN 0]) R := by
  constructor
  · apply equiv_cell _ _ (fun A s => runR1 R A s 0) (fun A s => runN1 R A s 0)
    · intro A s
      simp only [BlockState.writeMem_readMem, and_self, if_true]
      simp [BlockState.readMem, BlockState.writeMemTyped, MemCell.readAs, MemCell.of]
    · intro A s r o h; simp [BlockState.writeMem, h]
    · intro A s r o h; simp [BlockState.writeMemTyped, h]
  · apply not_cell _ _ (fun A s => runR1 R A s 0) (fun A s => runN1 R A s 0) default dpid rfl
    simp [BlockState.writeMem, BlockState.writeMemTyped, A0, FlatAlloc.addr, MemCell.real, MemCell.of, dp]

/-- Two arbitrary writers give the same complete physical observation for a
successful single program, including its cell tags. -/
theorem writer_independent (w v : CellWrites) (hr : execR R k s = some f)
    (read : (RegionName → Nat → MemCell) → O) (out : O) :
    CompleteOutput (singleLaunch w R k s) (singleInitial s) (fun cells => read (rankZeroMemory cells)) out ↔
    CompleteOutput (singleLaunch v R k s) (singleInitial s) (fun cells => read (rankZeroMemory cells)) out :=
  (oneActorOutputs w hr read).trans (oneActorOutputs v hr read).symm

/-- The signed IO projection accepts an arbitrary caller-supplied writer. -/
theorem signed_io_client (R : RoundingModel) (w : CellWrites) :
    AtSingleIO (mk [saveR 7]) (mk [saveR 0, saveR 7]) R (DistSingle _ _ R w) :=
  dist_blind_of_cell (dist_cell_real R)

/-- The signed rules projection uses a derivation of the actual kernel pair. -/
theorem signed_rules_client (R : RoundingModel) (w : CellWrites) :
    AtSingleIO (mk [saveR 7]) (mk [saveR 0, saveR 7]) R (DistSingle _ _ R w) :=
  signed_dist_rules_of_cell (good_rule_sound_cell R) (Or.inl rfl) (Or.inr rfl) w (storeStructural _)

/-- On the real fragment the two readings coincide: the real pair lies in `RealOut`. -/
theorem realOut1 (R) (x : ℝ) : RealOut (mk [saveR x]) (mk [saveR x]) R := by
  intro A s₀ s' h j
  rw [runR1] at h; cases h
  have hj : j = ⟨0, Nat.one_pos⟩ := Fin.ext (by have := j.isLt; change j.val < 1 at this; show j.val = 0; omega)
  subst hj
  have hp : (A.flattenState s₀).pids 0 = s₀.pids 0 := rfl
  exact ⟨x, by simp [BlockState.writeMem, FlatAlloc.addr, mk, BlockState.pid_eq, hp]⟩

/-- The programs in the positive full-cell instance have different surface bodies. -/
theorem instance_distinct : mk [saveR 7] ≠ mk [saveR 0, saveR 7] := by
  intro h
  have lens := congrArg (fun k : KernelIO₁ => k.kernel.surfaceBody.length) h
  simp [mk, ComputeKernel.fromKernelBody, ComputeKernel.surfaceBody] at lens

/-- Both programs complete on an admissible one-cell allocation and expose a raw real 7. -/
theorem window_is_7 (R : RoundingModel) :
    ∃ (c : IOCase (mk [saveR 7]) (mk [saveR 0, saveR 7])) (l r : BlockState),
      c.run R (mk [saveR 7]) = some l ∧ c.run R (mk [saveR 0, saveR 7]) = some r ∧
      cellWindow c l.mem ⟨0, Nat.one_pos⟩ = MemCell.real 7 ∧
      cellWindow c r.mem ⟨0, Nat.one_pos⟩ = MemCell.real 7 := by
  let c : IOCase (mk [saveR 7]) (mk [saveR 0, saveR 7]) :=
    JudgmentBlindNat.c0 [saveR 7] [saveR 0, saveR 7]
  refine ⟨c, _, _, runR1 R c.alloc _ 7, runR2 R c.alloc _ 0 7, ?_, ?_⟩ <;>
    simp [cellWindow, BlockState.writeMem, FlatAlloc.addr, mk, c,
      JudgmentBlindNat.c0, JudgmentBlindNat.A0, JudgmentBlindNat.p0]

/-- Exercise the proposed flat-memory introduction API on the one-cell dead-store
elimination pair. Both sides are trace-safe for every fitting allocation. -/
theorem oneCellIntro (R : RoundingModel) :
    CellEquiv (mk [saveR 7]) (mk [saveR 0, saveR 7]) R := by
  apply KernelIO₁.cellEquiv_intro
  · simp [mk, saveR, ComputeKernel.toAlgKernel, Kernel.FlattenOk, StmtList.FlattenOk,
      Stmt.FlattenOk, Op.FlattenOk.eq_def]
  · simp [mk, saveR, ComputeKernel.toAlgKernel, Kernel.FlattenOk, StmtList.FlattenOk,
      Stmt.FlattenOk, Op.FlattenOk.eq_def]
  all_goals try
    intro bounds s _ fits _
    simp [mk, BlockState.pid_eq] at fits
    simp [mk, saveR, ComputeKernel.toAlgKernel, Kernel.TraceSafeR, Stmt.TraceSafeListR,
      Stmt.TraceSafeR, Op.SafeAtR.eq_def, MemAccess.SafeAtR, MemAccess.ActiveAddressSafeR,
      memAccessActiveAddressSafeR, MaskOpt.SafeAtR, MaskOpt.ActiveR, evalOpR, stepStmtR,
      BlockState.writeMemTypedR, BlockState.writeMem, fits]
  · intro s
    let left := s.writeMem "y" (s.pids 0) 7
    let right := (s.writeMem "y" (s.pids 0) 0).writeMem "y" (s.pids 0) 7
    refine ⟨left, right, ?_, ?_, ?_, ?_, ?_⟩
    · simp [left, mk, saveR, ComputeKernel.toAlgKernel, execR, stepStmtsR, stepStmtR, evalOpR,
        BlockState.writeMemTypedR]
    · simp [right, mk, saveR, ComputeKernel.toAlgKernel, execR, stepStmtsR, stepStmtR, evalOpR,
        BlockState.writeMemTypedR]
    · intro j
      simp [left, right, BlockState.writeMem, mk]
    all_goals
      intro r o outside _
      have h : ¬(r = "y" ∧ o = s.pids 0) := by
        rintro ⟨rfl,rfl⟩
        rcases outside with h | h
        · exact h rfl
        · exact h ⟨0, Nat.one_pos⟩ (by simp [mk, BlockState.pid_eq])
      simp [left, right, BlockState.writeMem, h]

/-- The public canonical writer replaces the full cell on rank zero while
preserving the different type and value at the same offset on rank one. -/
theorem canonical_writer_readback :
    let target : Addr := ⟨.global 0, "y", 3⟩
    let peer : Addr := ⟨.global 1, "y", 3⟩
    let initial : DistState := { DistState.single default with
      numRanks := 2, cell := fun _ => .real 7 }
    let final := VeriTile.Equiv.singleCellWrites.put initial target (.of .nat 1)
    final.cell target = .of .nat 1 ∧ final.cell peer = .real 7 := by
  constructor
  · exact VeriTile.Equiv.singleCellWrites.read_same _ _ _
  · exact VeriTile.Equiv.singleCellWrites.read_other _ _ _ _ (by decide)

end VeriTile.Tests.Equiv.CellExamples
#axiomsClean VeriTile.Tests.Equiv.CellExamples.cell_real
#axiomsClean VeriTile.Tests.Equiv.CellExamples.grid_cell_real
#axiomsClean VeriTile.Tests.Equiv.CellExamples.dist_cell_real
#axiomsClean VeriTile.Tests.Equiv.CellExamples.nat_blind
#axiomsClean VeriTile.Tests.Equiv.CellExamples.nat_not_cell
#axiomsClean VeriTile.Tests.Equiv.CellExamples.grid_nat_rejected
#axiomsClean VeriTile.Tests.Equiv.CellExamples.dist_nat_rejected
#axiomsClean VeriTile.Tests.Equiv.CellExamples.fp32_not_cell
#axiomsClean VeriTile.Tests.Equiv.CellExamples.noop_rw_blind
#axiomsClean VeriTile.Tests.Equiv.CellExamples.noop_rw_not_cell
#axiomsClean VeriTile.Tests.Equiv.CellExamples.wrong_rule_sound_blind
#axiomsClean VeriTile.Tests.Equiv.CellExamples.wrong_rule_unsound_cell
#axiomsClean VeriTile.Tests.Equiv.CellExamples.good_rule_sound_cell
#axiomsClean VeriTile.Tests.Equiv.CellExamples.good_rule_signed
#axiomsClean VeriTile.Tests.Equiv.CellExamples.realOut1

#axiomsClean VeriTile.Tests.Equiv.CellExamples.good_rule_clients
#axiomsClean VeriTile.Tests.Equiv.CellExamples.zero_tags

#axiomsClean VeriTile.Tests.Equiv.CellExamples.writer_independent
#axiomsClean VeriTile.Tests.Equiv.CellExamples.signed_io_client
#axiomsClean VeriTile.Tests.Equiv.CellExamples.signed_rules_client
#axiomsClean VeriTile.Tests.Equiv.CellExamples.signed_not_converse

#axiomsClean VeriTile.Tests.Equiv.CellExamples.instance_distinct
#axiomsClean VeriTile.Tests.Equiv.CellExamples.window_is_7
#axiomsClean VeriTile.Tests.Equiv.CellExamples.oneCellIntro
#axiomsClean VeriTile.Tests.Equiv.CellExamples.canonical_writer_readback
