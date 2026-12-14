import tests.lean.GridComposition
import VeriTile.Equiv.AtomicEvents
import VeriTile.Meta.StatementAudit

/-! Event-level restatement of #790 F5 (manifest rows 30 and 31):
- Row 30 (`splitKAtomicAddKernel`): every program in the 1-D grid `tokenGrid n`
  (corresponding to the manifest row's 1-D `G1 n`) completes
  (`Nonempty (Kernel.ProgramRun ...)`), emits its statefully computed real
  atomic-add event, and every permutation `sched` of all programs' events
  accumulates `init + ∑ i : Fin n, i.val`. No `GridLaunchedAtomic` or
  `hNoOrdinaryWrite` appears. Demonstrated on a concrete `n = 3` nonzero
  instance (where `GridLaunchedAtomic` is provably empty by #790), with a
  negative check dropping PID 2's event.
- Row 31 (`rmwXchgKernel`, plus the algebraic core `rmw_xchg_two_linearizations`):
  a concrete 1-D `atomic_xchg` kernel that loads each program's payload from
  `inReg[pid]` and exchanges it into `outReg[0]`. Every program completes and
  emits its statefully computed `RMWEvent` via `Kernel.AtomicTraceStateful`,
  without `GridLaunchedRMW` or `h_no_ordinary`. Linearizing the computed RMW
  events via `RMWTrace.applyLinearized` recovers both the order-dependent final
  cell and the exact return-value chain across all permutations, demonstrated
  on a concrete `n = 2` nonzero instance (`7` and `11` into `0`) with negative
  checks for order sensitivity (`11 ≠ 7`) and dropping PID 1's event. -/

namespace VeriTile.Tests.GridAtomicEvents
open VeriTile.Triton VeriTile.Bench.Examples.GridComposition
open VeriTile.Equiv.AtomicEvents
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

/-! ## Row 31 kernel-level: concrete `atomic_xchg` kernel with computed RMW events -/

/-- Concrete 1-D `atomic_xchg` kernel for row 31: each program loads its real
payload from `inReg[pid]` and exchanges it into `outReg[0]`. -/
def rmwXchgKernel (inReg outReg : RegionName) : Kernel :=
  { inputs := [inReg]
    outputs := [outReg]
    body :=
      [ Stmt.assign .nat [] "pid" (Op.programId 0)
      , Stmt.assign .real [] "val"
          (Op.load .real (MemAccess.region inReg (Op.ref .nat [] "pid")) MaskOpt.none)
      , Stmt.atomicRMW .xchg .real [] (MemAccess.region outReg (Op.constNat 0))
          (Op.ref .real [] "val") none MaskOpt.none (some "old")
      ] }

/-- Computed single-cell `atomic_xchg` RMW event emitted by PID `i` of
`rmwXchgKernel`. -/
noncomputable def rmwXchgRawEvent (outReg : RegionName) (s : BlockState) (x : ℝ) : RMWEvent :=
  { cell := (outReg, 0)
    op := .xchg
    input := MemCell.real x
    observed := some (s.mem outReg 0)
    result := some (s.mem outReg 0) }

/-- Computed singleton trace emitted by PID `i` of `rmwXchgKernel`. -/
noncomputable def rmwXchgTrace (outReg : RegionName) (s : BlockState) (x : ℝ) {n : Nat}
    (i : GridIndex (tokenGrid n)) : Trace :=
  [Stmt.atomicRMWTraceEvent (Kernel.threadIdOf i) (rmwXchgRawEvent outReg s x)]

private theorem readMemValue_real_eq_some_readMem (s : BlockState) (r : RegionName) (off : Nat) :
    s.readMemValue .real r off = some (s.readMem r off) := by
  simp only [BlockState.readMemValue, BlockState.readMemAs, BlockState.readMem,
    FloatDType.toTileDType, FloatDType.ofReal, FloatDType.storeValue,
    FloatDType.toWithBot, FloatDType.ofWithBot]
  cases (s.mem r off).readAs .real with
  | none => rfl
  | some v =>
      cases v <;> rfl

/-- Every program of `rmwXchgKernel` completes and emits its statefully computed
`atomic_xchg` RMW event directly from physical input `inReg[pid]` (no
`GridLaunchedRMW` or `h_no_ordinary`). -/
theorem rmwXchg_trace_of_initial (inReg outReg : RegionName) {n : Nat}
    (inputs : Fin n → ℝ) (s : BlockState)
    (hIn : ∀ j : Fin n, s.readMem inReg j.val = inputs j)
    (i : GridIndex (tokenGrid n)) :
    ∃ final, Kernel.AtomicTraceStateful (rmwXchgKernel inReg outReg)
      (Kernel.threadIdOf i) (s.withGridIndex i)
      (rmwXchgTrace outReg s (inputs (tokenOf i)) i) final := by
  let s₀ := s.withGridIndex i
  have hpid : s₀.pids 0 = (tokenOf i).val := withGridIndex_pids_zero s i
  let s1 := s₀.setReg "pid" .nat [] (Tile.scalar (dtype := .nat) (tokenOf i).val)
  have hpidReg :
      evalOp (Op.ref .nat [] "pid") s1 = some (Tile.scalar (dtype := .nat) (tokenOf i).val) := by
    simp [s1, BlockState.setReg]
  have hValRead : s1.readMemValue .real inReg (tokenOf i).val = some (inputs (tokenOf i)) := by
    rw [readMemValue_real_eq_some_readMem]
    exact congrArg some (hIn (tokenOf i))
  have hevalLoad :
      evalOp (Op.load .real (MemAccess.region inReg (Op.ref .nat [] "pid")) MaskOpt.none) s1 =
        some (Tile.scalar (dtype := .real) (some (inputs (tokenOf i)))) := by
    simp only [evalOp, hpidReg, Option.bind_eq_bind, Option.bind_some, Region.cast]
    congr 1
    ext _
    exact hValRead
  let s2 := s1.setReg "val" .real [] (Tile.scalar (dtype := .real) (some (inputs (tokenOf i))))
  have hmem2 : s2.mem outReg 0 = s.mem outReg 0 := rfl
  have hevalVal :
      evalOp (Op.ref .real [] "val") s2 =
        some (Tile.scalar (dtype := .real) (some (inputs (tokenOf i)))) := by
    simp [s2, BlockState.setReg]
  have hrmwAt :
      s2.atomicRMWAt .xchg .real outReg 0 (some (inputs (tokenOf i))) none =
        some (s2.writeCell outReg 0 (MemCell.real (inputs (tokenOf i))),
          BlockState.rmwReturnedValue .real (rmwXchgRawEvent outReg s (inputs (tokenOf i))),
          rmwXchgRawEvent outReg s (inputs (tokenOf i))) := by
    simp [BlockState.atomicRMWAt, RMWOp.apply, RMWEvent.withObservedResult,
      rmwXchgRawEvent, hmem2, MemCell.real, MemCell.of]
  let s3 :=
    { (s2.writeCell outReg 0 (MemCell.real (inputs (tokenOf i)))).setReg "old" .real []
        (Tile.scalar (dtype := .real)
          (BlockState.rmwReturnedValue .real (rmwXchgRawEvent outReg s (inputs (tokenOf i)))))
      with pids := s2.pids }
  refine ⟨s3, ?_⟩
  unfold Kernel.AtomicTraceStateful rmwXchgKernel
  dsimp only
  have h1 : Stmt.atomicTraceEvents (Kernel.threadIdOf i) s₀
      (Stmt.assign .nat [] "pid" (Op.programId 0)) = some [] := rfl
  have hs1 : stepStmt (Stmt.assign .nat [] "pid" (Op.programId 0)) s₀ = some s1 := by
    simp [stepStmt, hpid, s1, s₀]
  have h2 : Stmt.atomicTraceEvents (Kernel.threadIdOf i) s1
      (Stmt.assign .real [] "val"
        (Op.load .real (MemAccess.region inReg (Op.ref .nat [] "pid")) MaskOpt.none)) = some [] := rfl
  have hs2 : stepStmt
      (Stmt.assign .real [] "val"
        (Op.load .real (MemAccess.region inReg (Op.ref .nat [] "pid")) MaskOpt.none)) s1 =
      some s2 := by
    simp [stepStmt, hevalLoad, s2]
  have h3 : Stmt.atomicTraceEvents (Kernel.threadIdOf i) s2
      (Stmt.atomicRMW .xchg .real [] (MemAccess.region outReg (Op.constNat 0))
        (Op.ref .real [] "val") none MaskOpt.none (some "old")) =
      some (rmwXchgTrace outReg s (inputs (tokenOf i)) i) := by
    have hconst := Stmt.atomicTraceEvents_atomicRMW_xchg_real_scalar_const
      (Kernel.threadIdOf i) s2 outReg (inputs (tokenOf i))
    simpa only [Stmt.atomicTraceEvents, hevalVal, evalOp, rmwXchgTrace, rmwXchgRawEvent, hmem2] using
      hconst
  have hs3 : stepStmt
      (Stmt.atomicRMW .xchg .real [] (MemAccess.region outReg (Op.constNat 0))
        (Op.ref .real [] "val") none MaskOpt.none (some "old")) s2 = some s3 := by
    simp [stepStmt, stepAtomicRMW, stepAtomicRMWRaw, rmwExtras, rmwActive, rmwDispatch,
      rmwCommit, hevalVal, TileShape.allIndices, foldAtomicRMWIndices, hrmwAt, s3,
      -Tile.scalar_eta, Tile.scalar]
  have hnil : Kernel.AtomicTraceStatefulList (Kernel.threadIdOf i) [] s3 = some ([], s3) := rfl
  simpa using Kernel.AtomicTraceStatefulList_cons_some h1 hs1
    (Kernel.AtomicTraceStatefulList_cons_some h2 hs2
      (Kernel.AtomicTraceStatefulList_cons_some h3 hs3 hnil))

theorem rmwXchg_completes (inReg outReg : RegionName) {n : Nat}
    (inputs : Fin n → ℝ) (s : BlockState)
    (hIn : ∀ j : Fin n, s.readMem inReg j.val = inputs j)
    (i : GridIndex (tokenGrid n)) :
    Nonempty (Kernel.ProgramRun (rmwXchgKernel inReg outReg) (tokenGrid n) s i) := by
  obtain ⟨final, htr⟩ := rmwXchg_trace_of_initial inReg outReg inputs s hIn i
  exact ⟨⟨rmwXchgTrace outReg s (inputs (tokenOf i)) i, final, htr⟩⟩

theorem rmwXchg_run_trace (inReg outReg : RegionName) {n : Nat}
    (inputs : Fin n → ℝ) (s : BlockState)
    (hIn : ∀ j : Fin n, s.readMem inReg j.val = inputs j)
    (i : GridIndex (tokenGrid n))
    (run : Kernel.ProgramRun (rmwXchgKernel inReg outReg) (tokenGrid n) s i) :
    run.trace = rmwXchgTrace outReg s (inputs (tokenOf i)) i := by
  obtain ⟨_, htr⟩ := rmwXchg_trace_of_initial inReg outReg inputs s hIn i
  have heq := run.h_trace.symm.trans htr
  exact congrArg Prod.fst (Option.some.inj heq)

private theorem rmwEventsAt_rmwXchgTrace (outReg : RegionName) (s : BlockState) (x : ℝ)
    {n : Nat} (i : GridIndex (tokenGrid n)) :
    (rmwXchgTrace outReg s x i).rmwEventsAt (outReg, 0) = [rmwXchgRawEvent outReg s x] := by
  simp [Trace.rmwEventsAt, rmwXchgTrace, TraceEvent.rmwEvent?, MemoryEvent.rmwEvent?,
    Stmt.atomicRMWTraceEvent, rmwXchgRawEvent]

private theorem applyLinearized_xchg_all (old : MemCell) :
    ∀ (evs : List RMWEvent), (∀ e ∈ evs, e.op = .xchg) →
      ∃ final linEvs,
        RMWTrace.applyLinearized old evs = some (final, linEvs) ∧
        linEvs.length = evs.length ∧
        (evs = [] → final = old) ∧
        (∀ hne : evs ≠ [], final = (evs.getLast hne).input ∧
          linEvs.head?.bind RMWEvent.result = some old) := by
  intro evs
  induction evs generalizing old with
  | nil =>
      intro _
      exact ⟨old, [], rfl, rfl, fun _ => rfl, fun hne => (hne rfl).elim⟩
  | cons e rest ih =>
      intro hop
      have he : e.op = .xchg := hop e List.mem_cons_self
      have hrest : ∀ e' ∈ rest, e'.op = .xchg := fun e' hm => hop e' (List.mem_cons_of_mem e hm)
      obtain ⟨final, linRest, hLin, hLen, hNil, hCons⟩ := ih e.input hrest
      have hStep : RMWOp.apply e.op old e = some (e.input, e.withObservedResult old) := by
        rw [he]; rfl
      refine ⟨final, e.withObservedResult old :: linRest, ?_, ?_, ?_, ?_⟩
      · exact RMWTrace.applyLinearized_cons old e.input final e (e.withObservedResult old)
          rest linRest hStep hLin
      · simp [hLen]
      · intro h; cases h
      · intro hne
        constructor
        · cases rest with
          | nil => simpa using hNil rfl
          | cons e2 rest2 =>
              have hne2 : e2 :: rest2 ≠ [] := List.cons_ne_nil _ _
              simpa [List.getLast_cons hne2] using (hCons hne2).1
        · simp [RMWEvent.withObservedResult]

/-- Public event-level statement for row 31 on a 2-program launch of
`rmwXchgKernel` from physical inputs (no `GridLaunchedRMW`, no `h_no_ordinary`):
both programs complete, each emits its computed `atomic_xchg` event from
`inReg[pid]`, linearizing `[0, 1]` yields final cell `inputs 1` with return
chain `[old, inputs 0]`, linearizing `[1, 0]` yields final cell `inputs 0` with
return chain `[old, inputs 1]`, and every permutation `sched` of `allEvents runs`
linearizes to one of those two final cells. -/
theorem rmwXchg_two_program_linearizations (inReg outReg : RegionName)
    (inputs : Fin 2 → ℝ) (s : BlockState)
    (hIn : ∀ j : Fin 2, s.readMem inReg j.val = inputs j) :
    (∀ i : GridIndex (tokenGrid 2),
      Nonempty (Kernel.ProgramRun (rmwXchgKernel inReg outReg) (tokenGrid 2) s i)) ∧
    ∀ runs : (i : GridIndex (tokenGrid 2)) →
        Kernel.ProgramRun (rmwXchgKernel inReg outReg) (tokenGrid 2) s i,
      let i0 := (gridEquiv 2).symm 0
      let i1 := (gridEquiv 2).symm 1
      let old := s.mem outReg 0
      (∃ lin01,
        RMWTrace.applyLinearized old
          (((runs i0).trace ++ (runs i1).trace).rmwEventsAt (outReg, 0)) =
          some (MemCell.real (inputs 1), lin01) ∧
        lin01.map RMWEvent.result = [some old, some (MemCell.real (inputs 0))]) ∧
      (∃ lin10,
        RMWTrace.applyLinearized old
          (((runs i1).trace ++ (runs i0).trace).rmwEventsAt (outReg, 0)) =
          some (MemCell.real (inputs 0), lin10) ∧
        lin10.map RMWEvent.result = [some old, some (MemCell.real (inputs 1))]) ∧
      ∀ sched : Trace, sched.Perm (allEvents runs) →
        ∃ final linEvs,
          RMWTrace.applyLinearized old (sched.rmwEventsAt (outReg, 0)) = some (final, linEvs) ∧
          (final = MemCell.real (inputs 0) ∨ final = MemCell.real (inputs 1)) ∧
          linEvs.length = 2 ∧
          linEvs.head?.bind RMWEvent.result = some old := by
  refine ⟨fun i => rmwXchg_completes inReg outReg inputs s hIn i, fun runs => ?_⟩
  let i0 := (gridEquiv 2).symm 0
  let i1 := (gridEquiv 2).symm 1
  have ht0 : (runs i0).trace = rmwXchgTrace outReg s (inputs 0) i0 := by
    simpa [i0, gridEquiv, tokenOf] using rmwXchg_run_trace inReg outReg inputs s hIn i0 (runs i0)
  have ht1 : (runs i1).trace = rmwXchgTrace outReg s (inputs 1) i1 := by
    simpa [i1, gridEquiv, tokenOf] using rmwXchg_run_trace inReg outReg inputs s hIn i1 (runs i1)
  have h01 :
      (((runs i0).trace ++ (runs i1).trace).rmwEventsAt (outReg, 0)) =
        [rmwXchgRawEvent outReg s (inputs 0), rmwXchgRawEvent outReg s (inputs 1)] := by
    rw [ht0, ht1, Trace.rmwEventsAt, List.filterMap_append]
    exact congrArg₂ List.append (rmwEventsAt_rmwXchgTrace outReg s (inputs 0) i0)
      (rmwEventsAt_rmwXchgTrace outReg s (inputs 1) i1)
  have h10 :
      (((runs i1).trace ++ (runs i0).trace).rmwEventsAt (outReg, 0)) =
        [rmwXchgRawEvent outReg s (inputs 1), rmwXchgRawEvent outReg s (inputs 0)] := by
    rw [ht0, ht1, Trace.rmwEventsAt, List.filterMap_append]
    exact congrArg₂ List.append (rmwEventsAt_rmwXchgTrace outReg s (inputs 1) i1)
      (rmwEventsAt_rmwXchgTrace outReg s (inputs 0) i0)
  refine ⟨?_, ?_, ?_⟩
  · refine ⟨[(rmwXchgRawEvent outReg s (inputs 0)).withObservedResult (s.mem outReg 0),
        (rmwXchgRawEvent outReg s (inputs 1)).withObservedResult (MemCell.real (inputs 0))],
      ?_, by simp [RMWEvent.withObservedResult]⟩
    rw [h01]
    simp [RMWTrace.applyLinearized, RMWOp.apply, rmwXchgRawEvent, RMWEvent.withObservedResult]
  · refine ⟨[(rmwXchgRawEvent outReg s (inputs 1)).withObservedResult (s.mem outReg 0),
        (rmwXchgRawEvent outReg s (inputs 0)).withObservedResult (MemCell.real (inputs 1))],
      ?_, by simp [RMWEvent.withObservedResult]⟩
    rw [h10]
    simp [RMWTrace.applyLinearized, RMWOp.apply, rmwXchgRawEvent, RMWEvent.withObservedResult]
  · intro sched hperm
    have hRmwPerm :
        (sched.rmwEventsAt (outReg, 0)).Perm ((allEvents runs).rmwEventsAt (outReg, 0)) :=
      hperm.filterMap _
    have hAllEq :
        ∀ e ∈ (allEvents runs).rmwEventsAt (outReg, 0),
          e.op = .xchg ∧ (e.input = MemCell.real (inputs 0) ∨ e.input = MemCell.real (inputs 1)) := by
      intro e he
      simp only [Trace.rmwEventsAt, allEvents, List.mem_filterMap, List.mem_flatMap,
        Finset.mem_toList, Finset.mem_univ, true_and] at he
      rcases he with ⟨ev, ⟨idx, hev⟩, hmap⟩
      rw [rmwXchg_run_trace inReg outReg inputs s hIn idx (runs idx)] at hev
      simp [rmwXchgTrace] at hev
      subst hev
      simp [TraceEvent.rmwEvent?, MemoryEvent.rmwEvent?, Stmt.atomicRMWTraceEvent,
        rmwXchgRawEvent] at hmap
      subst hmap
      refine ⟨rfl, ?_⟩
      have hfin : tokenOf idx = 0 ∨ tokenOf idx = 1 := by
        have hlt : (tokenOf idx).val < 2 := (tokenOf idx).isLt
        have h01 : (tokenOf idx).val = 0 ∨ (tokenOf idx).val = 1 := by omega
        rcases h01 with h0 | h1
        · exact Or.inl (Fin.ext h0)
        · exact Or.inr (Fin.ext h1)
      rcases hfin with h0 | h1
      · exact Or.inl (by simp [h0])
      · exact Or.inr (by simp [h1])
    have hAllLen : ((allEvents runs).rmwEventsAt (outReg, 0)).length = 2 := by
      have hmapLen :
          ((allEvents runs).rmwEventsAt (outReg, 0)).length =
            ∑ i : GridIndex (tokenGrid 2), ((runs i).trace.rmwEventsAt (outReg, 0)).length := by
        unfold Trace.rmwEventsAt allEvents
        rw [List.filterMap_flatMap]
        have hlen : ∀ {α β : Type} (l : List α) (f : α → List β),
            (l.flatMap f).length = (l.map (fun a => (f a).length)).sum := by
          intro α β l f
          induction l with
          | nil => rfl
          | cons a l ih => simp [List.flatMap_cons, ih]
        rw [hlen, Finset.sum_map_toList]
      rw [hmapLen]
      have hEach : ∀ i : GridIndex (tokenGrid 2),
          ((runs i).trace.rmwEventsAt (outReg, 0)).length = 1 := by
        intro i
        rw [rmwXchg_run_trace inReg outReg inputs s hIn i (runs i), rmwEventsAt_rmwXchgTrace]
        rfl
      simp [hEach]
      have hCard : Fintype.card (GridIndex (tokenGrid 2)) = 2 := by
        rw [Fintype.card_congr (gridEquiv 2), Fintype.card_fin]
      exact hCard
    have hLen : (sched.rmwEventsAt (outReg, 0)).length = 2 := hRmwPerm.length_eq.trans hAllLen
    have hne : sched.rmwEventsAt (outReg, 0) ≠ [] := by
      intro hempty; rw [hempty] at hLen; cases hLen
    have hOp : ∀ e ∈ sched.rmwEventsAt (outReg, 0), e.op = .xchg := fun e hm =>
      (hAllEq e (hRmwPerm.subset hm)).1
    obtain ⟨final, linEvs, hLin, hLinLen, _, hLast⟩ :=
      applyLinearized_xchg_all (s.mem outReg 0) (sched.rmwEventsAt (outReg, 0)) hOp
    obtain ⟨hFinalLast, hHead⟩ := hLast hne
    have hLastMem : (sched.rmwEventsAt (outReg, 0)).getLast hne ∈
        (allEvents runs).rmwEventsAt (outReg, 0) :=
      hRmwPerm.subset (List.getLast_mem hne)
    exact ⟨final, linEvs, hLin, hFinalLast ▸ (hAllEq _ hLastMem).2, hLinLen.trans hLen, hHead⟩

/-- General `n`-program event-level statement for `rmwXchgKernel` (`0 < n`):
every program completes and for every permutation `sched` of `allEvents runs`,
`RMWTrace.applyLinearized` succeeds with final cell `MemCell.real (inputs j)`
for some `j : Fin n`, `n` linearized events, and initial return value `s.mem outReg 0`. -/
theorem rmwXchg_all_schedules (inReg outReg : RegionName) (n : Nat) (hn : 0 < n)
    (inputs : Fin n → ℝ) (s : BlockState)
    (hIn : ∀ j : Fin n, s.readMem inReg j.val = inputs j) :
    (∀ i : GridIndex (tokenGrid n),
      Nonempty (Kernel.ProgramRun (rmwXchgKernel inReg outReg) (tokenGrid n) s i)) ∧
    ∀ (runs : (i : GridIndex (tokenGrid n)) →
        Kernel.ProgramRun (rmwXchgKernel inReg outReg) (tokenGrid n) s i)
      (sched : Trace), sched.Perm (allEvents runs) →
      ∃ (j : Fin n) (linEvs : List RMWEvent),
        RMWTrace.applyLinearized (s.mem outReg 0) (sched.rmwEventsAt (outReg, 0)) =
          some (MemCell.real (inputs j), linEvs) ∧
        linEvs.length = n ∧
        linEvs.head?.bind RMWEvent.result = some (s.mem outReg 0) := by
  refine ⟨fun i => rmwXchg_completes inReg outReg inputs s hIn i, fun runs sched hperm => ?_⟩
  have hRmwPerm :
      (sched.rmwEventsAt (outReg, 0)).Perm ((allEvents runs).rmwEventsAt (outReg, 0)) :=
    hperm.filterMap _
  have hAllEq :
      ∀ e ∈ (allEvents runs).rmwEventsAt (outReg, 0),
        e.op = .xchg ∧ ∃ j : Fin n, e.input = MemCell.real (inputs j) := by
    intro e he
    simp only [Trace.rmwEventsAt, allEvents, List.mem_filterMap, List.mem_flatMap,
      Finset.mem_toList, Finset.mem_univ, true_and] at he
    rcases he with ⟨ev, ⟨idx, hev⟩, hmap⟩
    rw [rmwXchg_run_trace inReg outReg inputs s hIn idx (runs idx)] at hev
    simp [rmwXchgTrace] at hev
    subst hev
    simp [TraceEvent.rmwEvent?, MemoryEvent.rmwEvent?, Stmt.atomicRMWTraceEvent,
      rmwXchgRawEvent] at hmap
    subst hmap
    exact ⟨rfl, tokenOf idx, rfl⟩
  have hAllLen : ((allEvents runs).rmwEventsAt (outReg, 0)).length = n := by
    have hmapLen :
        ((allEvents runs).rmwEventsAt (outReg, 0)).length =
          ∑ i : GridIndex (tokenGrid n), ((runs i).trace.rmwEventsAt (outReg, 0)).length := by
      unfold Trace.rmwEventsAt allEvents
      rw [List.filterMap_flatMap]
      have hlen : ∀ {α β : Type} (l : List α) (f : α → List β),
          (l.flatMap f).length = (l.map (fun a => (f a).length)).sum := by
        intro α β l f
        induction l with
        | nil => rfl
        | cons a l ih => simp [List.flatMap_cons, ih]
      rw [hlen, Finset.sum_map_toList]
    rw [hmapLen]
    have hEach : ∀ i : GridIndex (tokenGrid n),
        ((runs i).trace.rmwEventsAt (outReg, 0)).length = 1 := by
      intro i
      rw [rmwXchg_run_trace inReg outReg inputs s hIn i (runs i), rmwEventsAt_rmwXchgTrace]
      rfl
    simp [hEach]
    rw [Fintype.card_congr (gridEquiv n), Fintype.card_fin]
  have hLen : (sched.rmwEventsAt (outReg, 0)).length = n := hRmwPerm.length_eq.trans hAllLen
  have hne : sched.rmwEventsAt (outReg, 0) ≠ [] := by
    intro hempty; rw [hempty] at hLen; simp at hLen; omega
  have hOp : ∀ e ∈ sched.rmwEventsAt (outReg, 0), e.op = .xchg := fun e hm =>
    (hAllEq e (hRmwPerm.subset hm)).1
  obtain ⟨final, linEvs, hLin, hLinLen, _, hLast⟩ :=
    applyLinearized_xchg_all (s.mem outReg 0) (sched.rmwEventsAt (outReg, 0)) hOp
  obtain ⟨hFinalLast, hHead⟩ := hLast hne
  have hLastMem : (sched.rmwEventsAt (outReg, 0)).getLast hne ∈
      (allEvents runs).rmwEventsAt (outReg, 0) :=
    hRmwPerm.subset (List.getLast_mem hne)
  obtain ⟨j, hj⟩ := (hAllEq _ hLastMem).2
  exact ⟨j, linEvs, by rw [← hj, ← hFinalLast]; exact hLin, hLinLen.trans hLen, hHead⟩

/-- Nonzero concrete input state for row 31 (`in[0] = 7`, `in[1] = 11`,
`out[0] = 0`). -/
def rmwXchgSampleState : BlockState :=
  { (default : BlockState) with
    mem := fun r off =>
      if r = "in" then MemCell.real (if off = 0 then 7 else 11)
      else MemCell.real 0 }

def rmwXchgSampleInputs : Fin 2 → ℝ := fun j => if j.val = 0 then 7 else 11

theorem rmwXchgSample_inputs :
    ∀ j : Fin 2, rmwXchgSampleState.readMem "in" j.val = rmwXchgSampleInputs j := by
  intro j
  fin_cases j <;> rfl

/-- Concrete non-vacuous nonzero instance for row 31 (`rmwXchgKernel` at `n = 2`):
both programs complete from physical memory (`in[0] = 7`, `in[1] = 11`, `out[0] = 0`),
linearizing `[0, 1]` produces final cell `11` with return values `[0, 7]`, and
linearizing `[1, 0]` produces final cell `7` with return values `[0, 11]`. -/
theorem rmwXchg_n2_nonzero :
    ∃ runs : (i : GridIndex (tokenGrid 2)) →
        Kernel.ProgramRun (rmwXchgKernel "in" "out") (tokenGrid 2) rmwXchgSampleState i,
      let i0 := (gridEquiv 2).symm 0
      let i1 := (gridEquiv 2).symm 1
      (∃ lin01,
        RMWTrace.applyLinearized (MemCell.real 0)
          (((runs i0).trace ++ (runs i1).trace).rmwEventsAt ("out", 0)) =
          some (MemCell.real 11, lin01) ∧
        lin01.map RMWEvent.result = [some (MemCell.real 0), some (MemCell.real 7)]) ∧
      (∃ lin10,
        RMWTrace.applyLinearized (MemCell.real 0)
          (((runs i1).trace ++ (runs i0).trace).rmwEventsAt ("out", 0)) =
          some (MemCell.real 7, lin10) ∧
        lin10.map RMWEvent.result = [some (MemCell.real 0), some (MemCell.real 11)]) := by
  classical
  have h := rmwXchg_two_program_linearizations "in" "out" rmwXchgSampleInputs
    rmwXchgSampleState rmwXchgSample_inputs
  let runs := fun i => Classical.choice (h.1 i)
  have hruns := h.2 runs
  refine ⟨runs, ?_, ?_⟩
  · simpa [rmwXchgSampleState, rmwXchgSampleInputs] using hruns.1
  · simpa [rmwXchgSampleState, rmwXchgSampleInputs] using hruns.2.1

/-- Negative check 1 for row 31 (order sensitivity of computed kernel events):
reversing the linearization order of the two programs' computed traces changes
the observed final cell (`11 ≠ 7`). -/
theorem rmwXchg_n2_order_matters
    (runs : (i : GridIndex (tokenGrid 2)) →
      Kernel.ProgramRun (rmwXchgKernel "in" "out") (tokenGrid 2) rmwXchgSampleState i) :
    let i0 := (gridEquiv 2).symm 0
    let i1 := (gridEquiv 2).symm 1
    Option.map Prod.fst (RMWTrace.applyLinearized (MemCell.real 0)
        (((runs i0).trace ++ (runs i1).trace).rmwEventsAt ("out", 0))) ≠
      Option.map Prod.fst (RMWTrace.applyLinearized (MemCell.real 0)
        (((runs i1).trace ++ (runs i0).trace).rmwEventsAt ("out", 0))) := by
  have h := (rmwXchg_two_program_linearizations "in" "out" rmwXchgSampleInputs
    rmwXchgSampleState rmwXchgSample_inputs).2 runs
  obtain ⟨lin01, h01, _⟩ := h.1
  obtain ⟨lin10, h10, _⟩ := h.2.1
  change Option.map Prod.fst _ ≠ Option.map Prod.fst _
  have h01' : RMWTrace.applyLinearized (MemCell.real 0)
      (((runs ((gridEquiv 2).symm 0)).trace ++ (runs ((gridEquiv 2).symm 1)).trace).rmwEventsAt ("out", 0)) =
      some (MemCell.real 11, lin01) := by
    simpa [rmwXchgSampleState, rmwXchgSampleInputs] using h01
  have h10' : RMWTrace.applyLinearized (MemCell.real 0)
      (((runs ((gridEquiv 2).symm 1)).trace ++ (runs ((gridEquiv 2).symm 0)).trace).rmwEventsAt ("out", 0)) =
      some (MemCell.real 7, lin10) := by
    simpa [rmwXchgSampleState, rmwXchgSampleInputs] using h10
  rw [h01', h10']
  intro heq
  have h' := congrArg (fun o => o.bind (fun c => c.readAs .real)) heq
  simp [MemCell.real, MemCell.of, MemCell.readAs] at h'
  have h11 : (11 : ℝ) = 7 := Option.some.inj h'
  norm_num at h11

/-- Negative check 2 for row 31 (dropped event): dropping PID 1's computed
trace leaves final cell `7 ≠ 11`. -/
theorem rmwXchg_n2_drop_pid1_differs
    (runs : (i : GridIndex (tokenGrid 2)) →
      Kernel.ProgramRun (rmwXchgKernel "in" "out") (tokenGrid 2) rmwXchgSampleState i) :
    Option.map Prod.fst (RMWTrace.applyLinearized (MemCell.real 0)
        ((runs ((gridEquiv 2).symm 0)).trace.rmwEventsAt ("out", 0))) ≠
      some (MemCell.real 11) := by
  have ht0 := rmwXchg_run_trace "in" "out" rmwXchgSampleInputs rmwXchgSampleState
    rmwXchgSample_inputs ((gridEquiv 2).symm 0) (runs ((gridEquiv 2).symm 0))
  rw [ht0, rmwEventsAt_rmwXchgTrace]
  simp only [RMWTrace.applyLinearized, RMWOp.apply, rmwXchgRawEvent, RMWEvent.withObservedResult,
    rmwXchgSampleInputs, tokenOf, gridEquiv]
  intro heq
  have h' := congrArg (fun o => o.bind (fun c => c.readAs .real)) heq
  simp [MemCell.real, MemCell.of, MemCell.readAs] at h'
  have h7 : (7 : ℝ) = 11 := Option.some.inj h'
  norm_num at h7

#axiomsClean splitK_all_schedules
#axiomsClean splitK_n3_nonzero
#axiomsClean splitK_n3_drop_pid2_differs
#axiomsClean rmw_xchg_two_linearizations
#axiomsClean rmw_xchg_concrete_order_matters
#axiomsClean rmwXchg_trace_of_initial
#axiomsClean rmwXchg_two_program_linearizations
#axiomsClean rmwXchg_all_schedules
#axiomsClean rmwXchg_n2_nonzero
#axiomsClean rmwXchg_n2_order_matters
#axiomsClean rmwXchg_n2_drop_pid1_differs
end VeriTile.Tests.GridAtomicEvents
