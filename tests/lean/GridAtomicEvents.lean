import tests.lean.GridComposition
import bench.nanogpt.embedding.triton.Backward
import VeriTile.Meta.StatementAudit

/-! Event-level restatement of #790 F5 (manifest row 30, and algebraic core of row 31):
- Row 30 (`splitKAtomicAddKernel`): every program in the 1-D grid `tokenGrid n`
  (corresponding to the manifest row's 1-D `G1 n`) completes
  (`Nonempty (Kernel.ProgramRun ...)`), emits its statefully computed real
  atomic-add event, and every permutation `sched` of all programs' events
  accumulates `init + ∑ i : Fin n, i.val`. No `GridLaunchedAtomic` or
  `hNoOrdinaryWrite` appears. Demonstrated on a concrete `n = 3` nonzero
  instance (where `GridLaunchedAtomic` is provably empty by #790), with a
  negative check dropping PID 2's event.
- Row 31 algebraic core (`RMWTrace.applyLinearized` for `atomic_xchg`):
  order-sensitive linearization of two hand-built `atomic_xchg` events (via
  upstream `RMWTrace.applyLinearized_xchg_two`, without `GridLaunchedRMW` or
  `h_no_ordinary`), plus a concrete two-event instance showing the two
  linearization orders produce distinct final cells (`11 ≠ 7`). No kernel,
  `ProgramRun`, or computed RMW event appears here; a kernel-level row 31
  remains on demand per coordinator decision D2. -/

namespace VeriTile.Tests.GridAtomicEvents
open VeriTile.Triton VeriTile.Bench.Examples.GridComposition
open VeriTile.Bench.NanoGPT.Embedding
open scoped BigOperators

/-- Single atomic-add event emitted by PID `i` of `splitKAtomicAddKernel`. -/
def splitKEvent (outReg : RegionName) {n : Nat} (i : GridIndex (tokenGrid n)) : Trace :=
  [Stmt.atomicTraceEvent (Kernel.threadIdOf i) outReg 0 .real (some ((tokenOf i).val : ℝ))]

/-- Every program of `splitKAtomicAddKernel` completes and emits its stateful
atomic-add trace directly from `exec` (no `GridLaunchedAtomic` or `ExecFrame`). -/
theorem splitK_trace_of_initial (outReg : RegionName) {n : Nat} (s : BlockState)
    (i : GridIndex (tokenGrid n)) :
    ∃ final, Kernel.AtomicTraceStateful (splitKAtomicAddKernel outReg)
      (Kernel.threadIdOf i) (s.withGridIndex i) (splitKEvent outReg i) final := by
  let s₀ := s.withGridIndex i
  have hpid : s₀.pids 0 = (tokenOf i).val := withGridIndex_pids_zero s i
  let s1 := s₀.setReg "pid" .nat [] (Tile.scalar (dtype := .nat) (tokenOf i).val)
  have hevalVal :
      evalOp (Op.natToReal (Op.ref .nat [] "pid")) s1 =
        some (Tile.scalar (dtype := .real) (some ((tokenOf i).val : ℝ))) := by
    simp [s1, BlockState.setReg]
    rfl
  let s2 := s1.writeMemTyped .real outReg 0
    (NumericDType.real.add (s1.readMemValue .real outReg 0) (some ((tokenOf i).val : ℝ)))
  refine ⟨s2, ?_⟩
  unfold Kernel.AtomicTraceStateful splitKAtomicAddKernel
  dsimp only
  have h1 : Stmt.atomicTraceEvents (Kernel.threadIdOf i) s₀
      (Stmt.assign .nat [] "pid" (Op.programId 0)) = some [] := rfl
  have hs1 : stepStmt (Stmt.assign .nat [] "pid" (Op.programId 0)) s₀ = some s1 := by
    simp [stepStmt, hpid, s1, s₀]
  have h2 : Stmt.atomicTraceEvents (Kernel.threadIdOf i) s1
      (Stmt.atomicAdd NumericDType.real [] (MemAccess.region outReg (Op.constNat 0))
        (Op.natToReal (Op.ref .nat [] "pid")) MaskOpt.none) =
      some (splitKEvent outReg i) := by
    simp [Stmt.atomicTraceEvents, Stmt.evalMask, hevalVal,
      TileShape.allIndices, splitKEvent]
  have hs2 : stepStmt
      (Stmt.atomicAdd NumericDType.real [] (MemAccess.region outReg (Op.constNat 0))
        (Op.natToReal (Op.ref .nat [] "pid")) MaskOpt.none) s1 = some s2 := by
    simp [stepStmt, hevalVal, TileShape.allIndices, s2]
  have hnil : Kernel.AtomicTraceStatefulList (Kernel.threadIdOf i) [] s2 = some ([], s2) := rfl
  simpa using Kernel.AtomicTraceStatefulList_cons_some h1 hs1
    (Kernel.AtomicTraceStatefulList_cons_some h2 hs2 hnil)

theorem splitK_completes (outReg : RegionName) {n : Nat} (s : BlockState)
    (i : GridIndex (tokenGrid n)) :
    Nonempty (Kernel.ProgramRun (splitKAtomicAddKernel outReg) (tokenGrid n) s i) := by
  obtain ⟨final, htr⟩ := splitK_trace_of_initial outReg s i
  exact ⟨⟨splitKEvent outReg i, final, htr⟩⟩

theorem splitK_run_trace (outReg : RegionName) {n : Nat} (s : BlockState)
    (i : GridIndex (tokenGrid n))
    (run : Kernel.ProgramRun (splitKAtomicAddKernel outReg) (tokenGrid n) s i) :
    run.trace = splitKEvent outReg i := by
  obtain ⟨_, htr⟩ := splitK_trace_of_initial outReg s i
  have heq := run.h_trace.symm.trans htr
  exact congrArg Prod.fst (Option.some.inj heq)

/-- Public event-level statement for row 30 (`splitKAtomicAddKernel`):
every program completes, and for every permutation `sched` of all programs'
computed atomic events, `init + sched.atomicAddRealSum (outReg, 0)` equals
`init + ∑ j : Fin n, (j.val : ℝ)`. -/
theorem splitK_all_schedules (outReg : RegionName) (n : Nat) (s : BlockState) :
    (∀ i : GridIndex (tokenGrid n),
      Nonempty (Kernel.ProgramRun (splitKAtomicAddKernel outReg) (tokenGrid n) s i)) ∧
    ∀ (runs : (i : GridIndex (tokenGrid n)) →
        Kernel.ProgramRun (splitKAtomicAddKernel outReg) (tokenGrid n) s i)
      (sched : Trace), sched.Perm (allEvents runs) →
      s.readMem outReg 0 + sched.atomicAddRealSum (outReg, 0) =
        s.readMem outReg 0 + ∑ j : Fin n, (j.val : ℝ) := by
  refine ⟨fun i => splitK_completes outReg s i, fun runs sched hperm => ?_⟩
  congr 1
  rw [SumLemmas.atomicAddRealSum_perm hperm, allEvents_sum]
  apply Fintype.sum_equiv (gridEquiv n)
  intro i
  rw [splitK_run_trace outReg s i (runs i)]
  simp [splitKEvent, SumLemmas.atomicAddRealSum_single, gridEquiv, tokenOf]

/-- Non-vacuous concrete instance at `n = 3` (where `GridLaunchedAtomic` is
provably empty by #790): starting from `out[0] = 10`, all three programs
complete and every permutation of their events yields `10 + (0 + 1 + 2) = 13`. -/
theorem splitK_n3_nonzero :
    let s : BlockState := { (default : BlockState) with mem := fun _ _ => MemCell.real 10 }
    ∃ runs : (i : GridIndex (tokenGrid 3)) →
        Kernel.ProgramRun (splitKAtomicAddKernel "out") (tokenGrid 3) s i,
      ∀ sched : Trace, sched.Perm (allEvents runs) →
        s.readMem "out" 0 + sched.atomicAddRealSum ("out", 0) = 13 := by
  classical
  let s : BlockState := { (default : BlockState) with mem := fun _ _ => MemCell.real 10 }
  have h := splitK_all_schedules "out" 3 s
  let runs := fun i => Classical.choice (h.1 i)
  refine ⟨runs, fun sched hperm => ?_⟩
  rw [h.2 runs sched hperm]
  norm_num [s, BlockState.readMem, Fin.sum_univ_three]

/-- Negative check for row 30: dropping PID 2's event from the `n = 3` grid
gives `10 + (0 + 1) = 11 ≠ 13`. -/
theorem splitK_n3_drop_pid2_differs :
    let s : BlockState := { (default : BlockState) with mem := fun _ _ => MemCell.real 10 }
    ∀ runs : (i : GridIndex (tokenGrid 3)) →
        Kernel.ProgramRun (splitKAtomicAddKernel "out") (tokenGrid 3) s i,
      s.readMem "out" 0 +
        ((runs ((gridEquiv 3).symm 0)).trace ++ (runs ((gridEquiv 3).symm 1)).trace).atomicAddRealSum ("out", 0)
        ≠ 13 := by
  intro s runs
  rw [splitK_run_trace "out" s _ (runs _), splitK_run_trace "out" s _ (runs _),
    SumLemmas.atomicAddRealSum_append]
  norm_num [s, BlockState.readMem, splitKEvent, SumLemmas.atomicAddRealSum_single, tokenOf, gridEquiv]

/-! ## Row 31 algebraic core: order-sensitive `atomic_xchg` linearization (no `GridLaunchedRMW`) -/

/-- Algebraic core of row 31: order-sensitive `atomic_xchg` linearization of two
hand-built events via upstream `RMWTrace.applyLinearized_xchg_two`, without
`GridLaunchedRMW` or `h_no_ordinary`. Linearizing `[e1, e2]` yields `some second`
as final cell, while linearizing `[e2, e1]` yields `some first`. A kernel-level
row 31 (with an `atomic_xchg` kernel and computed RMW events) stays on demand. -/
theorem rmw_xchg_two_linearizations (cell : MemCellAddr) (old first second : MemCell) :
    let e1 : RMWEvent := { cell := cell, op := RMWOp.xchg, input := first }
    let e2 : RMWEvent := { cell := cell, op := RMWOp.xchg, input := second }
    Option.map Prod.fst (RMWTrace.applyLinearized old [e1, e2]) = some second ∧
    Option.map Prod.fst (RMWTrace.applyLinearized old [e2, e1]) = some first := by
  constructor
  · rw [RMWTrace.applyLinearized_xchg_two old first second cell]; rfl
  · rw [RMWTrace.applyLinearized_xchg_two old second first cell]; rfl

/-- Concrete non-vacuous instance & negative order-sensitivity check for the
row-31 algebraic core: starting from `old = .real 0` with `first = .real 7` and
`second = .real 11`, both linearizations succeed and produce distinct final
cells (`11 ≠ 7`). -/
theorem rmw_xchg_concrete_order_matters :
    let cell : MemCellAddr := ("out", 0)
    let e1 : RMWEvent := { cell := cell, op := RMWOp.xchg, input := MemCell.real 7 }
    let e2 : RMWEvent := { cell := cell, op := RMWOp.xchg, input := MemCell.real 11 }
    Option.map Prod.fst (RMWTrace.applyLinearized (MemCell.real 0) [e1, e2]) = some (MemCell.real 11) ∧
    Option.map Prod.fst (RMWTrace.applyLinearized (MemCell.real 0) [e2, e1]) = some (MemCell.real 7) ∧
    Option.map Prod.fst (RMWTrace.applyLinearized (MemCell.real 0) [e1, e2]) ≠
      Option.map Prod.fst (RMWTrace.applyLinearized (MemCell.real 0) [e2, e1]) := by
  have h := rmw_xchg_two_linearizations ("out", 0) (MemCell.real 0) (MemCell.real 7) (MemCell.real 11)
  refine ⟨h.1, h.2, ?_⟩
  rw [h.1, h.2]
  intro heq
  have h' := congrArg (fun o => o.bind (fun c => c.readAs .real)) heq
  simp [MemCell.real, MemCell.of, MemCell.readAs] at h'
  have h11 : (11 : ℝ) = 7 := Option.some.inj h'
  norm_num at h11

#axiomsClean splitK_all_schedules
#axiomsClean splitK_n3_nonzero
#axiomsClean splitK_n3_drop_pid2_differs
#axiomsClean rmw_xchg_two_linearizations
#axiomsClean rmw_xchg_concrete_order_matters
end VeriTile.Tests.GridAtomicEvents
