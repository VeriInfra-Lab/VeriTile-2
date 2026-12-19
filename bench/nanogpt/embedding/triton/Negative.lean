import bench.nanogpt.embedding.triton.Forward

/-! Negative examples (#199).

* A plain-store scatter: `storeScatterKernel` is `backwardKernel` with `tl.store`
  in place of `tl.atomic_add`. It emits no atomic events, so over every schedule
  of events no cell gains anything (`backward_correct`'s semantics). Its writes are
  ordinary, and when two tokens share an id and their stored values differ from
  the cell's initial value, no ordinary launch of it exists: both programs must
  claim the cell, and an ordinary launch needs disjoint writes. So no plain-store
  launch produces the gradient sum. (The no-launch half alone would also hold for
  the atomic kernel, whose run changes the cell too; the event half separates them.)
* Out-of-range ids fall outside the precondition `Spec.IdsInRange` under which
  `forward_correct` and `backward_correct` are stated. -/

namespace VeriTile.Bench.NanoGPT.Embedding
open VeriTile.Triton Kernels SumLemmas

attribute [local simp] VeriTile.Triton.ComputeExpr.toAlgorithm?
  VeriTile.Triton.ComputeOp.toAlgorithm? VeriTile.Triton.ComputeDType.eraseDType

abbrev sto (idx dout dwte dwpe : RegionName) (T C BLOCK : Nat) : Kernel :=
  (storeScatterKernel idx dout dwte dwpe T C BLOCK).toAlgKernel

/-- Lane `j` of the plain-store scatter leaves `dout[n, j]` in its `dwte` cell. -/
theorem sto_exec (idx dout dwte dwpe : RegionName) (T C BLOCK : Nat) (hReg : dwte ≠ dwpe)
    (hC : C ≤ BLOCK) (s : BlockState) (hTok : 0 ≤ s.readMemValue .int idx (s.pids 0)) (hT : 0 < T) :
    ∃ F, exec (sto idx dout dwte dwpe T C BLOCK) s = some F ∧
      ∀ j : Fin C, F.mem dwte ((s.readMemValue .int idx (s.pids 0)).toNat * C + j) =
        MemCell.real (s.readMem dout (s.pids 0 * C + j)) := by
  simp only [sto, storeScatterKernel, ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?,
    ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?,
    Except.bind, bind]
  simp (config := {maxSteps := 20000000}) [exec, stepStmts, stepStmt, evalOp,
    Tile.bop, Tile.cop, NumericDType.add, NumericDType.mul, ComparableDType.lt,
    ComparableDType.ne, hT.ne', show TileShape.allIndices [] = [PUnit.unit] from rfl, Broadcast.leftIndex, Broadcast.rightIndex,
    Tile.scalar, -Tile.scalar_eta]
  intro j
  rw [foldl_store_preserve _ _ dwpe _ _ dwte _ (fun _ _ _ h => hReg h.1)]
  have hoff : ∀ i : TileIndex [BLOCK],
      Int.toNat (s.readMemValue .int idx (s.pids 0) * C + ((i.1 : Nat) : ℤ)) =
        (s.readMemValue .int idx (s.pids 0)).toNat * C + i.1 := fun i => toNat_row _ hTok C i.1
  simp only [hoff]
  rw [row_store_hit C BLOCK hC dwte _ _ j]
  simp [lane]

/-- Every program of the plain-store scatter runs and emits no atomic event. -/
theorem sto_trace (idx dout dwte dwpe : RegionName) (T C BLOCK : Nat) (tid : ThreadId) (s : BlockState) (hT : 0 < T) :
    ∃ F, Kernel.AtomicTraceStatefulList tid (sto idx dout dwte dwpe T C BLOCK).body s = some ([], F) := by
  simp only [sto, storeScatterKernel, ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?,
    ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?,
    Except.bind, bind]
  simp (config := {maxSteps := 20000000}) [Kernel.AtomicTraceStatefulList, Stmt.atomicTraceEvents, stepStmt,
    evalOp, Tile.bop, Tile.cop, NumericDType.add, NumericDType.mul, ComparableDType.lt,
    ComparableDType.ne, hT.ne', show TileShape.allIndices [] = [PUnit.unit] from rfl, Broadcast.leftIndex, Broadcast.rightIndex,
    Tile.scalar, -Tile.scalar_eta]

/-- The plain-store scatter has no ordinary launch when two tokens share an id
and both stored values differ from the cell's initial value. -/
theorem storeScatter_no_launch {N V C BLOCK T : Nat} (idx doutR dwte dwpe : RegionName)
    (hReg : dwte ≠ dwpe) (hC : C ≤ BLOCK) (s : BlockState)
    (raw : Fin N → ℤ) (hRange : Spec.IdsInRange V raw)
    (hIdx : ∀ n : Fin N, s.readMemValue .int idx n = raw n)
    (n₁ n₂ : Fin N) (hne : n₁ ≠ n₂) (hSame : raw n₁ = raw n₂) (c : Fin C)
    (h₁ : s.readMem doutR (n₁ * C + c) ≠ s.readMem dwte ((raw n₁).toNat * C + c))
    (h₂ : s.readMem doutR (n₂ * C + c) ≠ s.readMem dwte ((raw n₁).toNat * C + c))
    (sFinal : BlockState) :
    IsEmpty (Kernel.GridLaunchedOrdinary (sto idx doutR dwte dwpe T C BLOCK) (tokenGrid N) s sFinal) := by
  refine ⟨fun hL => ?_⟩
  have hT : 0 < T := by
    by_contra! hzero
    have hz : T = 0 := by omega
    subst T
    have run := (hL.frames ((gridEquiv N).symm n₁)).h_exec
    simp [exec, sto, storeScatterKernel, ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?,
      ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?,
      Except.bind, bind, stepStmts, stepStmt, evalOp] at run
  -- each of the two programs must list the shared cell as written
  have hWrites : ∀ n : Fin N, raw n = raw n₁ →
      s.readMem doutR (n * C + c) ≠ s.readMem dwte ((raw n₁).toNat * C + c) →
      (hL.frames ((gridEquiv N).symm n)).writes (dwte, (raw n₁).toNat * C + c) := by
    intro n hn hv
    by_contra hw
    let i := (gridEquiv N).symm n
    have hti : tokenOf i = n := (gridEquiv N).apply_symm_apply n
    have hpid : (s.withGridIndex i).pids 0 = n := by rw [withGridIndex_pids_zero, hti]
    have hTok : 0 ≤ (s.withGridIndex i).readMemValue .int idx ((s.withGridIndex i).pids 0) := by
      rw [hpid, withGridIndex_readMemValue, hIdx]; exact (hRange n).1
    obtain ⟨F, hEx, hHit⟩ := sto_exec idx doutR dwte dwpe T C BLOCK hReg hC (s.withGridIndex i) hTok hT
    have h := (hL.frames i).h_exec
    rw [hEx, Option.some.injEq] at h
    have hCell := hHit c
    simp only [withGridIndex_pids_zero, withGridIndex_readMemValue, withGridIndex_readMem, hti, hIdx,
      hn] at hCell
    have hInit := Kernel.execFrame_mem_eq_initial_of_not_writes i (hL.frames i) _ _ hw
    rw [← h, hCell] at hInit
    exact hv (readMem_real s _ _ _ hInit.symm).symm
  have hne' : (gridEquiv N).symm n₁ ≠ (gridEquiv N).symm n₂ :=
    fun h => hne ((gridEquiv N).symm.injective h)
  exact hL.h_disjoint _ _ hne' _ (hWrites n₁ rfl h₁) (hWrites n₂ hSame.symm h₂)

/-- An id equal to `V`, or negative, violates the precondition. -/
theorem not_idsInRange {N V : Nat} (raw : Fin N → ℤ) (n : Fin N) (h : raw n < 0 ∨ V ≤ raw n) :
    ¬ Spec.IdsInRange V raw := fun hR => by have := hR n; omega

example : ¬ Spec.IdsInRange 4 ![(1 : ℤ), 4] := by decide
example : ¬ Spec.IdsInRange 4 ![(-1 : ℤ), 2] := by decide
example : Spec.IdsInRange 4 ![(0 : ℤ), 3] := by decide

/-- The original statement was signed under #199 (decision bz, #1151).
The added `0 < T` premise in #1752 awaits re-signing.
Negative example for `backward_correct`: the plain-store
scatter. Every program runs and emits no atomic event, so for every order of all
events no cell gains anything; and with a repeated id whose stored values differ
from the cell's initial value, no ordinary launch exists. -/
specification storeScatter_fails {N V C BLOCK T : Nat} (idx doutR dwte dwpe : RegionName)
    (hReg : dwte ≠ dwpe) (hC : C ≤ BLOCK) (hT : 0 < T) (s : BlockState)
    (raw : Fin N → ℤ) (hRange : Spec.IdsInRange V raw)
    (hIdx : ∀ n : Fin N, s.readMemValue .int idx n = raw n)
    (n₁ n₂ : Fin N) (hne : n₁ ≠ n₂) (hSame : raw n₁ = raw n₂) (c : Fin C)
    (h₁ : s.readMem doutR (n₁ * C + c) ≠ s.readMem dwte ((raw n₁).toNat * C + c))
    (h₂ : s.readMem doutR (n₂ * C + c) ≠ s.readMem dwte ((raw n₁).toNat * C + c)) :
    (∀ i : GridIndex (tokenGrid N), ∃ final,
        Kernel.AtomicTraceStateful (sto idx doutR dwte dwpe T C BLOCK) (Kernel.threadIdOf i)
          (s.withGridIndex i) [] final) ∧
    (∀ (runs : (i : GridIndex (tokenGrid N)) →
          Kernel.ProgramRun (sto idx doutR dwte dwpe T C BLOCK) (tokenGrid N) s i)
      (sched : Trace), sched.Perm (allEvents runs) → ∀ cell, Trace.atomicAddRealSum sched cell = 0) ∧
    ∀ sFinal, IsEmpty
      (Kernel.GridLaunchedOrdinary (sto idx doutR dwte dwpe T C BLOCK) (tokenGrid N) s sFinal) := by
  refine ⟨fun i => sto_trace idx doutR dwte dwpe T C BLOCK _ _ hT, fun runs sched hPerm cell => ?_,
    storeScatter_no_launch idx doutR dwte dwpe hReg hC s raw hRange hIdx n₁ n₂ hne hSame c h₁ h₂⟩
  rw [atomicAddRealSum_perm hPerm, allEvents_sum]
  refine Finset.sum_eq_zero fun i _ => ?_
  have h := (runs i).h_trace
  obtain ⟨F, hF⟩ := sto_trace idx doutR dwte dwpe T C BLOCK (Kernel.threadIdOf i) (s.withGridIndex i) hT
  unfold Kernel.AtomicTraceStateful at h
  rw [hF, Option.some.injEq, Prod.mk.injEq] at h
  rw [← h.1]
  rfl

#axiomsClean storeScatter_fails

/-- For the plain-store variant of `storeScatter_fails`, the event-level
weight gradient differs from the tied specification exactly at coordinates
with a nonzero embedding contribution. The IDs, upstream gradient and initial
weight gradient all come from the same entry memory as the scheduled runs. -/
theorem storeScatter_misses_tied_iff {N V C BLOCK T : Nat} (idx doutR dwte dwpe : RegionName)
    (s : BlockState) (valid : Spec.IdsInRange V (fun n : Fin N => s.readMemValue .int idx n))
    (runs : (i : GridIndex (tokenGrid N)) →
      Kernel.ProgramRun (sto idx doutR dwte dwpe T C BLOCK) (tokenGrid N) s i)
    (sched : Trace) (order : sched.Perm (allEvents runs)) (v : Fin V) (c : Fin C) :
    let ids := Spec.ids _ valid
    let dout := fun (n : Fin N) (j : Fin C) => s.readMem doutR (n * C + j)
    let initial := fun (row : Fin V) (j : Fin C) => s.readMem dwte (row * C + j)
    initial v c + Trace.atomicAddRealSum sched (dwte, v * C + c) ≠
      Spec.wteGradTied initial ids dout v c ↔ Spec.wteGrad ids dout v c ≠ 0 := by
  have empty (i : GridIndex (tokenGrid N)) : (runs i).trace = [] := by
    have hT : 0 < T := by
      by_contra! hzero
      have hz : T = 0 := by omega
      subst T
      have h := (runs i).h_trace
      simp [Kernel.AtomicTraceStateful, sto, storeScatterKernel, ComputeKernel.toAlgKernel,
        ComputeKernel.toAlgorithm?, ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?,
        ComputeExpr.toAlgorithm?, Except.bind, bind, Kernel.AtomicTraceStatefulList,
        Stmt.atomicTraceEvents, stepStmt, evalOp] at h
    obtain ⟨f, traced⟩ := sto_trace idx doutR dwte dwpe T C BLOCK (Kernel.threadIdOf i) (s.withGridIndex i) hT
    have actual := (runs i).h_trace
    unfold Kernel.AtomicTraceStateful at actual
    rw [traced, Option.some.injEq, Prod.mk.injEq] at actual
    exact actual.1.symm
  have noEvents : allEvents runs = [] := by simp [allEvents, empty]
  rw [noEvents, List.perm_nil] at order
  subst sched
  dsimp only
  rw [Trace.atomicAddRealSum_nil, add_zero, Spec.wteGradTied]
  apply not_congr
  constructor <;> intro h <;> linarith

#axiomsClean storeScatter_misses_tied_iff

end VeriTile.Bench.NanoGPT.Embedding
