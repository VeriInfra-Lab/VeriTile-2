import bench.nanogpt.attention.triton.Backward.MaskedEvents
import bench.nanogpt.attention.triton.Backward.BoundaryInputEvents
import bench.nanogpt.attention.triton.Backward.ScoreVariantConcreteEvents
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! #1971 / #1286 item 3 close-out bridge: maps every generic FA-1 backward
event-level theorem (manifest rows 122–126, 147, 148, 150, 152, 154) to its
matching concrete kernel and concrete owner `dK`/`dV` readback theorem.

For each generic theorem:
- Row 147 (`NonCausalEvents.generic_masked_backward_all_schedules`) is
  instantiated with `MaskedEvents.kernel` (#1673) and discharges `hBlock`,
  `hDKBlock`, `hDVBlock`, and `hPreserve` from `MaskedEvents.run_trace`,
  `MaskedEvents.events_sum`, and `MaskedEvents.masked_correct`.
- Rows 148, 150, 152, 154 (`BoundaryEvents.generic_*_backward_all_schedules`)
  are instantiated with the four concrete boundary kernels and discharge
  `hBlock`, `hDKBlock`, `hDVBlock`, and `hPreserve` from
  `BoundaryInputEvents.*_prefix_exec` and `BoundaryInputEvents.*_input_correct`
  (#1957).
- Rows 122–126 (`ScoreVariantEvents.*_backward_all_schedules`) are instantiated
  with the five concrete score-variant kernels and discharge `hBlock`,
  `hDKBlock`, `hDVBlock`, and `hPreserve` from
  `ScoreVariantConcreteEvents.*_run_trace`, `scoreVariantEvents_sum`, and
  `ScoreVariantConcreteEvents.*_correct` (#1958).

All corollaries are checked with `#axiomsClean` and `#guard_msgs`-pinned
`#print_trust_assumptions` (`none`), with nonzero concrete client instances in
`tests/lean/BackwardGenericConcreteBridge.lean`. -/

namespace VeriTile.Bench.NanoGPT.Attention.GenericConcreteBridge

open VeriTile.Triton VeriTile.Examples VeriTile.Examples.FA1Backward VeriTile.Examples.FA1Score
open VeriTile.Equiv.AtomicEvents
open VeriTile.Bench.NanoGPT.Attention.CausalEvents (Regions Tensors Inputs rowOff blockOff distinct)
open scoped BigOperators

/-! ## Private masked-event sum helpers for boundary rows 148, 150, 152, 154 -/

private theorem masked_events_sum {M C : Nat} (tid : ThreadId) (dQReg : RegionName)
    (mask : TileIndex [M, C] → Bool) (val : TileIndex [M, C] → ℝ)
    (hZero : ∀ a, mask a = Bool.false → val a = 0) (a : TileIndex [M, C]) :
    Trace.atomicAddRealSum
      ((TileShape.allIndices [M, C]).filterMap fun i =>
        if mask i then
          some (Stmt.atomicTraceEvent tid dQReg (rowOff i) .real (some (val i)))
        else none)
      (dQReg, rowOff a) = val a := by
  classical
  let ev := fun b => Stmt.atomicTraceEvent tid dQReg (rowOff b) .real (some (val b))
  have inj : Function.Injective (rowOff (M := M) (D := C)) :=
    Offset.rowMajor2D_inj 0 C (le_refl C)
  have h := SumLemmas.atomicAddRealSum_filterMap (TileShape.allIndices [M, C])
    (fun b => mask b = Bool.true) ev (dQReg, rowOff a)
  rw [h]
  simp only [ev, SumLemmas.atomicAddRealSum_single, Prod.mk.injEq, true_and, inj.eq_iff]
  let all : Finset (TileIndex [M, C]) :=
    ⟨TileShape.allIndices [M, C], TileShape.allIndices_nodup _⟩
  have hAll : a ∈ all := TileShape.mem_allIndices _ _
  change (∑ b ∈ all, if mask b = Bool.true then (if b = a then val b else 0) else 0) = val a
  have hsum : (∑ b ∈ all, if mask b = Bool.true then (if b = a then val b else 0) else 0) =
      (∑ b ∈ all, if b = a then (if mask a = Bool.true then val a else 0) else 0) := by
    apply Finset.sum_congr rfl
    intro b _
    by_cases hba : b = a
    · subst hba; simp
    · simp [hba]
  rw [hsum]
  simp only [Finset.sum_ite_eq', hAll, ↓reduceIte]
  cases hm : mask a
  · simp [hZero a hm]
  · simp

private theorem dQBoundary_zero_of_oob {S_q D M B N : Nat}
    (qStart : Nat) (Q : TileIndex [S_q, D] → ℝ) (K V : TileIndex [B * N, D] → ℝ)
    (dO : TileIndex [S_q, D] → ℝ) (LSE : Fin S_q → ℝ) (scale : ℝ) (block : Fin N)
    (a : TileIndex [M, D]) (hoob : decide (qStart * M + a.1.val < S_q) = Bool.false) :
    dQBlockContributionBoundary qStart Q K V dO LSE scale block a = 0 := by
  have hnot : ¬ (qStart * M + a.1.val < S_q) := by simpa using hoob
  simp [dQBlockContributionBoundary, dQBlockContributionMasked, dSMasked, probabilityMasked,
    queryBoundaryVisible, hnot]

private theorem dQCausalBoundary_zero_of_oob {S_q D M B N : Nat}
    (qStart : Nat) (Q : TileIndex [S_q, D] → ℝ) (K V : TileIndex [B * N, D] → ℝ)
    (dO : TileIndex [S_q, D] → ℝ) (LSE : Fin S_q → ℝ) (scale : ℝ) (block : Fin N)
    (a : TileIndex [M, D]) (hoob : decide (qStart * M + a.1.val < S_q) = Bool.false) :
    dQBlockContributionCausalBoundary qStart Q K V dO LSE scale block a = 0 := by
  have hnot : ¬ (qStart * M + a.1.val < S_q) := by simpa using hoob
  simp [dQBlockContributionCausalBoundary, dQBlockContributionMasked, dSMasked, probabilityMasked,
    queryBoundaryCausalVisible, hnot]

private theorem dQBoundaryD_zero_of_oob {S_q D Bd M B N : Nat}
    (qStart : Nat) (Q : TileIndex [S_q, D] → ℝ) (K V : TileIndex [B * N, D] → ℝ)
    (dO : TileIndex [S_q, D] → ℝ) (LSE : Fin S_q → ℝ) (scale : ℝ) (block : Fin N)
    (a : TileIndex [M, Bd])
    (hoob : decide (qStart * M + a.1.val < S_q ∧ a.2.1.val < D) = Bool.false) :
    dQBlockContributionBoundaryD qStart Q K V dO LSE scale block a = 0 := by
  by_cases hq : qStart * M + a.1.val < S_q
  · have hd : ¬ (a.2.1.val < D) := by
      intro hd
      have : decide (qStart * M + a.1.val < S_q ∧ a.2.1.val < D) = Bool.true := by simp [hq, hd]
      rw [this] at hoob; cases hoob
    simp [dQBlockContributionBoundaryD, dQBlockContributionBoundary, dQBlockContributionMasked,
      Examples.padHeadD, hd]
  · simp [dQBlockContributionBoundaryD, dQBlockContributionBoundary, dQBlockContributionMasked,
      dSMasked, probabilityMasked, queryBoundaryVisible, hq]

private theorem dQCausalBoundaryD_zero_of_oob {S_q D Bd M B N : Nat}
    (qStart : Nat) (Q : TileIndex [S_q, D] → ℝ) (K V : TileIndex [B * N, D] → ℝ)
    (dO : TileIndex [S_q, D] → ℝ) (LSE : Fin S_q → ℝ) (scale : ℝ) (block : Fin N)
    (a : TileIndex [M, Bd])
    (hoob : decide (qStart * M + a.1.val < S_q ∧ a.2.1.val < D) = Bool.false) :
    dQBlockContributionCausalBoundaryD qStart Q K V dO LSE scale block a = 0 := by
  by_cases hq : qStart * M + a.1.val < S_q
  · have hd : ¬ (a.2.1.val < D) := by
      intro hd
      have : decide (qStart * M + a.1.val < S_q ∧ a.2.1.val < D) = Bool.true := by simp [hq, hd]
      rw [this] at hoob; cases hoob
    simp [dQBlockContributionCausalBoundaryD, dQBlockContributionCausalBoundary,
      dQBlockContributionMasked, Examples.padHeadD, hd]
  · simp [dQBlockContributionCausalBoundaryD, dQBlockContributionCausalBoundary,
      dQBlockContributionMasked, dSMasked, probabilityMasked, queryBoundaryCausalVisible, hq]

/-! ## Row 147: Generic masked backward -> concrete masked kernel (#1673) -/

/-- Row 147 bridge corollary: instantiates
`NonCausalEvents.generic_masked_backward_all_schedules` with the concrete
masked kernel `MaskedEvents.kernel` (#1673) and discharges `hBlock`,
`hDKBlock`, `hDVBlock`, and `hPreserve` from `MaskedEvents.run_trace`,
`MaskedEvents.events_sum`, and `MaskedEvents.masked_correct`. -/
theorem row147_masked_generic_bridge
    {M D B N : Nat} (r : MaskedEvents.MaskedRegions)
    (visible : Fin M → Fin (B * N) → Bool) (x : Tensors M D B N) (s : BlockState)
    (inputs : MaskedEvents.MaskedInputs r visible x s) (apart : r.distinct)
    (zero : ∀ a : TileIndex [M, D], s.readMem r.base.dQ (rowOff a) = 0) :
    (∀ i : GridIndex (tokenGrid N),
      Nonempty (Kernel.ProgramRun (MaskedEvents.kernel r x) (tokenGrid N) s i)) ∧
    ∀ runs : (i : GridIndex (tokenGrid N)) →
        Kernel.ProgramRun (MaskedEvents.kernel r x) (tokenGrid N) s i,
      let bw := attentionBackwardRealMasked visible x.q x.k x.v x.dO x.lse x.scale
      (∀ sched : Trace, sched.Perm (allEvents runs) → ∀ a : TileIndex [M, D],
        s.readMem r.base.dQ (rowOff a) + sched.atomicAddRealSum (r.base.dQ, rowOff a) = bw.dQ a) ∧
      (∀ (i : GridIndex (tokenGrid N)) (a : TileIndex [B, D]),
        let b := tokenOf i
        let addr := blockOff B D b.val a
        let row := StreamingAccumulator.blockIndex B N b.val b.isLt a.1
        (runs i).final.readMem r.base.dK addr = bw.dK (row, a.2.1, PUnit.unit) ∧
        (runs i).final.readMem r.base.dV addr = bw.dV (row, a.2.1, PUnit.unit) ∧
        ∀ j : GridIndex (tokenGrid N), j ≠ i →
          (runs j).final.mem r.base.dK addr = s.mem r.base.dK addr ∧
          (runs j).final.mem r.base.dV addr = s.mem r.base.dV addr) := by
  have hConcrete := MaskedEvents.masked_correct r visible x s inputs apart zero
  refine ⟨hConcrete.1, fun runs => ?_⟩
  have hDKV := (hConcrete.2 runs).2.1
  exact NonCausalEvents.generic_masked_backward_all_schedules
    (dQReg := r.base.dQ) (dKReg := r.base.dK) (dVReg := r.base.dV)
    visible x runs zero
    (fun i a => by rw [MaskedEvents.run_trace r visible x s i inputs, MaskedEvents.events_sum])
    (fun i a => (hDKV i a).1)
    (fun i a => (hDKV i a).2.1)
    (fun i j a hne => (hDKV i a).2.2 j hne)

/-! ## Rows 148, 150, 152, 154: Generic boundary backward -> concrete boundary kernels (#1957) -/

/-- Row 148 bridge corollary: instantiates
`BoundaryEvents.generic_boundary_backward_all_schedules` with the concrete
boundary kernel `fa1BackwardAtomicDQBoundaryKernel` and discharges `hBlock`,
`hDKBlock`, `hDVBlock`, and `hPreserve` from
`BoundaryInputEvents.boundary_prefix_exec` and
`BoundaryInputEvents.boundary_input_correct` (#1957). -/
theorem row148_boundary_generic_bridge
    {S_q D M B N : Nat} (r : Regions) (qStart : Nat) (scale : ℝ) (s : BlockState)
    (Q : TileIndex [S_q, D] → ℝ) (K V : TileIndex [B * N, D] → ℝ)
    (dO : TileIndex [S_q, D] → ℝ) (LSE : Fin S_q → ℝ)
    (inputs : BoundaryInputEvents.BoundaryInputs r Q K V dO LSE s)
    (apart : distinct r)
    (zero : ∀ a : TileIndex [M, D], s.readMem r.dQ (rowOff a) = 0) :
    let k := (fa1BackwardAtomicDQBoundaryKernel r.q r.k r.v r.dO r.lse r.dQ r.dK r.dV
      S_q M D B N qStart scale).toAlgKernel
    let bw := attentionBackwardRealBoundary (M := M) qStart Q K V dO LSE scale
    (∀ i : GridIndex (tokenGrid N), Nonempty (Kernel.ProgramRun k (tokenGrid N) s i)) ∧
    ∀ runs : (i : GridIndex (tokenGrid N)) → Kernel.ProgramRun k (tokenGrid N) s i,
      (∀ sched : Trace, sched.Perm (allEvents runs) → ∀ a : TileIndex [M, D],
        s.readMem r.dQ (rowOff a) + sched.atomicAddRealSum (r.dQ, rowOff a) = bw.dQ a) ∧
      (∀ (i : GridIndex (tokenGrid N)) (a : TileIndex [B, D]),
        let b := tokenOf i
        let addr := blockOff B D b.val a
        let row := StreamingAccumulator.blockIndex B N b.val b.isLt a.1
        (runs i).final.readMem r.dK addr = bw.dK (row, a.2.1, PUnit.unit) ∧
        (runs i).final.readMem r.dV addr = bw.dV (row, a.2.1, PUnit.unit) ∧
        ∀ j : GridIndex (tokenGrid N), j ≠ i →
          (runs j).final.mem r.dK addr = s.mem r.dK addr ∧
          (runs j).final.mem r.dV addr = s.mem r.dV addr) := by
  intro k bw
  have hConcrete := BoundaryInputEvents.boundary_input_correct (M := M) r qStart scale s
    Q K V dO LSE inputs apart zero
  refine ⟨hConcrete.1, fun runs => ?_⟩
  have hDKV := (hConcrete.2 runs).2.1
  refine BoundaryEvents.generic_boundary_backward_all_schedules
    (dQReg := r.dQ) (dKReg := r.dK) (dVReg := r.dV)
    qStart scale Q K V dO LSE runs zero ?_
    (fun i a => (hDKV i a).1)
    (fun i a => (hDKV i a).2.1)
    (fun i j a hne => (hDKV i a).2.2 j hne)
  intro i a
  obtain ⟨pre, hSnap⟩ := BoundaryInputEvents.boundary_prefix_exec (M := M) r qStart scale
    Q K V dO LSE (s.withGridIndex i) (tokenOf i) (withGridIndex_pids_zero s i)
    ⟨inputs.q, inputs.k, inputs.v, inputs.dO, inputs.lse⟩
  have hTail : stepStmts (k.body.drop 36) pre = some (runs i).final := by
    have hExec := (runs i).h_exec
    change stepStmts k.body (s.withGridIndex i) = some (runs i).final at hExec
    rw [← List.take_append_drop 36 k.body, stepStmts.append_some hSnap.hStep] at hExec
    exact hExec
  have hTr := fa1BackwardAtomicDQBoundaryKernel_statefulTrace_blockContribution
    r.q r.k r.v r.dO r.lse r.dQ r.dK r.dV scale (Kernel.threadIdOf i)
    (s.withGridIndex i) pre (runs i).final Q K V dO LSE qStart (tokenOf i)
    hSnap.hStep hSnap.hPtrs hSnap.hVal hSnap.hMask hTail
  have hEq : (runs i).trace = _ :=
    congrArg Prod.fst (Option.some.inj ((runs i).h_trace.symm.trans hTr))
  rw [hEq]
  exact masked_events_sum (Kernel.threadIdOf i) r.dQ
    (fun idx => decide (qStart * M + idx.1.val < S_q))
    (dQBlockContributionBoundary qStart Q K V dO LSE scale (tokenOf i))
    (dQBoundary_zero_of_oob qStart Q K V dO LSE scale (tokenOf i)) a

/-- Row 150 bridge corollary: instantiates
`BoundaryEvents.generic_causalBoundary_backward_all_schedules` with the
concrete causal-boundary kernel `fa1BackwardAtomicDQCausalBoundaryKernel` and
discharges `hBlock`, `hDKBlock`, `hDVBlock`, and `hPreserve` from
`BoundaryInputEvents.causalBoundary_prefix_exec` and
`BoundaryInputEvents.causalBoundary_input_correct` (#1957). -/
theorem row150_causalBoundary_generic_bridge
    {S_q D M B N : Nat} (r : Regions) (qStart : Nat) (scale : ℝ) (s : BlockState)
    (Q : TileIndex [S_q, D] → ℝ) (K V : TileIndex [B * N, D] → ℝ)
    (dO : TileIndex [S_q, D] → ℝ) (LSE : Fin S_q → ℝ)
    (inputs : BoundaryInputEvents.BoundaryInputs r Q K V dO LSE s)
    (apart : distinct r)
    (zero : ∀ a : TileIndex [M, D], s.readMem r.dQ (rowOff a) = 0) :
    let k := (fa1BackwardAtomicDQCausalBoundaryKernel r.q r.k r.v r.dO r.lse r.dQ r.dK r.dV
      S_q M D B N qStart scale).toAlgKernel
    let bw := attentionBackwardRealCausalBoundary (M := M) qStart Q K V dO LSE scale
    (∀ i : GridIndex (tokenGrid N), Nonempty (Kernel.ProgramRun k (tokenGrid N) s i)) ∧
    ∀ runs : (i : GridIndex (tokenGrid N)) → Kernel.ProgramRun k (tokenGrid N) s i,
      (∀ sched : Trace, sched.Perm (allEvents runs) → ∀ a : TileIndex [M, D],
        s.readMem r.dQ (rowOff a) + sched.atomicAddRealSum (r.dQ, rowOff a) = bw.dQ a) ∧
      (∀ (i : GridIndex (tokenGrid N)) (a : TileIndex [B, D]),
        let b := tokenOf i
        let addr := blockOff B D b.val a
        let row := StreamingAccumulator.blockIndex B N b.val b.isLt a.1
        (runs i).final.readMem r.dK addr = bw.dK (row, a.2.1, PUnit.unit) ∧
        (runs i).final.readMem r.dV addr = bw.dV (row, a.2.1, PUnit.unit) ∧
        ∀ j : GridIndex (tokenGrid N), j ≠ i →
          (runs j).final.mem r.dK addr = s.mem r.dK addr ∧
          (runs j).final.mem r.dV addr = s.mem r.dV addr) := by
  intro k bw
  have hConcrete := BoundaryInputEvents.causalBoundary_input_correct (M := M) r qStart scale s
    Q K V dO LSE inputs apart zero
  refine ⟨hConcrete.1, fun runs => ?_⟩
  have hDKV := (hConcrete.2 runs).2.1
  refine BoundaryEvents.generic_causalBoundary_backward_all_schedules
    (dQReg := r.dQ) (dKReg := r.dK) (dVReg := r.dV)
    qStart scale Q K V dO LSE runs zero ?_
    (fun i a => (hDKV i a).1)
    (fun i a => (hDKV i a).2.1)
    (fun i j a hne => (hDKV i a).2.2 j hne)
  intro i a
  obtain ⟨pre, hSnap⟩ := BoundaryInputEvents.causalBoundary_prefix_exec (M := M) r qStart scale
    Q K V dO LSE (s.withGridIndex i) (tokenOf i) (withGridIndex_pids_zero s i)
    ⟨inputs.q, inputs.k, inputs.v, inputs.dO, inputs.lse⟩
  have hTail : stepStmts (k.body.drop 40) pre = some (runs i).final := by
    have hExec := (runs i).h_exec
    change stepStmts k.body (s.withGridIndex i) = some (runs i).final at hExec
    rw [← List.take_append_drop 40 k.body, stepStmts.append_some hSnap.hStep] at hExec
    exact hExec
  have hTr := fa1BackwardAtomicDQCausalBoundaryKernel_statefulTrace_blockContribution
    r.q r.k r.v r.dO r.lse r.dQ r.dK r.dV scale (Kernel.threadIdOf i)
    (s.withGridIndex i) pre (runs i).final Q K V dO LSE qStart (tokenOf i)
    hSnap.hStep hSnap.hPtrs hSnap.hVal hSnap.hMask hTail
  have hEq : (runs i).trace = _ :=
    congrArg Prod.fst (Option.some.inj ((runs i).h_trace.symm.trans hTr))
  rw [hEq]
  exact masked_events_sum (Kernel.threadIdOf i) r.dQ
    (fun idx => decide (qStart * M + idx.1.val < S_q))
    (dQBlockContributionCausalBoundary qStart Q K V dO LSE scale (tokenOf i))
    (dQCausalBoundary_zero_of_oob qStart Q K V dO LSE scale (tokenOf i)) a

/-- Row 152 bridge corollary: instantiates
`BoundaryEvents.generic_boundaryD_backward_all_schedules` with the concrete
boundary-D kernel `fa1BackwardAtomicDQBoundaryDKernel` and discharges `hBlock`,
`hDKBlock`, `hDVBlock`, and `hPreserve` from
`BoundaryInputEvents.boundaryD_prefix_exec` and
`BoundaryInputEvents.boundaryD_input_correct` (#1957). -/
theorem row152_boundaryD_generic_bridge
    {S_q D Bd M B N : Nat} (r : Regions) (qStart : Nat) (scale : ℝ) (s : BlockState)
    (Q : TileIndex [S_q, D] → ℝ) (K V : TileIndex [B * N, D] → ℝ)
    (dO : TileIndex [S_q, D] → ℝ) (LSE : Fin S_q → ℝ)
    (inputs : BoundaryInputEvents.BoundaryInputs r Q K V dO LSE s)
    (apart : distinct r)
    (zero : ∀ a : TileIndex [M, Bd], s.readMem r.dQ (rowOff a) = 0) :
    let k := (fa1BackwardAtomicDQBoundaryDKernel r.q r.k r.v r.dO r.lse r.dQ r.dK r.dV
      S_q M D Bd B N qStart scale).toAlgKernel
    let bw := attentionBackwardRealBoundaryD (M := M) (Bd := Bd) qStart Q K V dO LSE scale
    (∀ i : GridIndex (tokenGrid N), Nonempty (Kernel.ProgramRun k (tokenGrid N) s i)) ∧
    ∀ runs : (i : GridIndex (tokenGrid N)) → Kernel.ProgramRun k (tokenGrid N) s i,
      (∀ sched : Trace, sched.Perm (allEvents runs) → ∀ a : TileIndex [M, Bd],
        s.readMem r.dQ (rowOff a) + sched.atomicAddRealSum (r.dQ, rowOff a) = bw.dQ a) ∧
      (∀ (i : GridIndex (tokenGrid N)) (a : TileIndex [B, Bd]),
        let b := tokenOf i
        let addr := blockOff B Bd b.val a
        let row := StreamingAccumulator.blockIndex B N b.val b.isLt a.1
        (runs i).final.readMem r.dK addr = bw.dK (row, a.2.1, PUnit.unit) ∧
        (runs i).final.readMem r.dV addr = bw.dV (row, a.2.1, PUnit.unit) ∧
        ∀ j : GridIndex (tokenGrid N), j ≠ i →
          (runs j).final.mem r.dK addr = s.mem r.dK addr ∧
          (runs j).final.mem r.dV addr = s.mem r.dV addr) := by
  intro k bw
  have hConcrete := BoundaryInputEvents.boundaryD_input_correct (M := M) (Bd := Bd) r qStart scale s
    Q K V dO LSE inputs apart zero
  refine ⟨hConcrete.1, fun runs => ?_⟩
  have hDKV := (hConcrete.2 runs).2.1
  refine BoundaryEvents.generic_boundaryD_backward_all_schedules
    (dQReg := r.dQ) (dKReg := r.dK) (dVReg := r.dV)
    qStart scale Q K V dO LSE runs zero ?_
    (fun i a => (hDKV i a).1)
    (fun i a => (hDKV i a).2.1)
    (fun i j a hne => (hDKV i a).2.2 j hne)
  intro i a
  obtain ⟨pre, hSnap⟩ := BoundaryInputEvents.boundaryD_prefix_exec (Bd := Bd) (M := M) r qStart
    scale Q K V dO LSE (s.withGridIndex i) (tokenOf i) (withGridIndex_pids_zero s i)
    ⟨inputs.q, inputs.k, inputs.v, inputs.dO, inputs.lse⟩
  have hTail : stepStmts (k.body.drop 40) pre = some (runs i).final := by
    have hExec := (runs i).h_exec
    change stepStmts k.body (s.withGridIndex i) = some (runs i).final at hExec
    rw [← List.take_append_drop 40 k.body, stepStmts.append_some hSnap.hStep] at hExec
    exact hExec
  have hTr := fa1BackwardAtomicDQBoundaryDKernel_statefulTrace_blockContribution
    r.q r.k r.v r.dO r.lse r.dQ r.dK r.dV scale (Kernel.threadIdOf i)
    (s.withGridIndex i) pre (runs i).final Q K V dO LSE qStart (tokenOf i)
    hSnap.hStep hSnap.hPtrs hSnap.hVal hSnap.hMask hTail
  have hEq : (runs i).trace = _ :=
    congrArg Prod.fst (Option.some.inj ((runs i).h_trace.symm.trans hTr))
  rw [hEq]
  exact masked_events_sum (Kernel.threadIdOf i) r.dQ
    (fun idx => decide (qStart * M + idx.1.val < S_q ∧ idx.2.1.val < D))
    (dQBlockContributionBoundaryD qStart Q K V dO LSE scale (tokenOf i))
    (dQBoundaryD_zero_of_oob qStart Q K V dO LSE scale (tokenOf i)) a

/-- Row 154 bridge corollary: instantiates
`BoundaryEvents.generic_causalBoundaryD_backward_all_schedules` with the
concrete causal-boundary-D kernel `fa1BackwardAtomicDQCausalBoundaryDKernel`
and discharges `hBlock`, `hDKBlock`, `hDVBlock`, and `hPreserve` from
`BoundaryInputEvents.causalBoundaryD_prefix_exec` and
`BoundaryInputEvents.causalBoundaryD_input_correct` (#1957). -/
theorem row154_causalBoundaryD_generic_bridge
    {S_q D Bd M B N : Nat} (r : Regions) (qStart : Nat) (scale : ℝ) (s : BlockState)
    (Q : TileIndex [S_q, D] → ℝ) (K V : TileIndex [B * N, D] → ℝ)
    (dO : TileIndex [S_q, D] → ℝ) (LSE : Fin S_q → ℝ)
    (inputs : BoundaryInputEvents.BoundaryInputs r Q K V dO LSE s)
    (apart : distinct r)
    (zero : ∀ a : TileIndex [M, Bd], s.readMem r.dQ (rowOff a) = 0) :
    let k := (fa1BackwardAtomicDQCausalBoundaryDKernel r.q r.k r.v r.dO r.lse r.dQ r.dK r.dV
      S_q M D Bd B N qStart scale).toAlgKernel
    let bw := attentionBackwardRealCausalBoundaryD (M := M) (Bd := Bd) qStart Q K V dO LSE scale
    (∀ i : GridIndex (tokenGrid N), Nonempty (Kernel.ProgramRun k (tokenGrid N) s i)) ∧
    ∀ runs : (i : GridIndex (tokenGrid N)) → Kernel.ProgramRun k (tokenGrid N) s i,
      (∀ sched : Trace, sched.Perm (allEvents runs) → ∀ a : TileIndex [M, Bd],
        s.readMem r.dQ (rowOff a) + sched.atomicAddRealSum (r.dQ, rowOff a) = bw.dQ a) ∧
      (∀ (i : GridIndex (tokenGrid N)) (a : TileIndex [B, Bd]),
        let b := tokenOf i
        let addr := blockOff B Bd b.val a
        let row := StreamingAccumulator.blockIndex B N b.val b.isLt a.1
        (runs i).final.readMem r.dK addr = bw.dK (row, a.2.1, PUnit.unit) ∧
        (runs i).final.readMem r.dV addr = bw.dV (row, a.2.1, PUnit.unit) ∧
        ∀ j : GridIndex (tokenGrid N), j ≠ i →
          (runs j).final.mem r.dK addr = s.mem r.dK addr ∧
          (runs j).final.mem r.dV addr = s.mem r.dV addr) := by
  intro k bw
  have hConcrete := BoundaryInputEvents.causalBoundaryD_input_correct (M := M) (Bd := Bd) r
    qStart scale s Q K V dO LSE inputs apart zero
  refine ⟨hConcrete.1, fun runs => ?_⟩
  have hDKV := (hConcrete.2 runs).2.1
  refine BoundaryEvents.generic_causalBoundaryD_backward_all_schedules
    (dQReg := r.dQ) (dKReg := r.dK) (dVReg := r.dV)
    qStart scale Q K V dO LSE runs zero ?_
    (fun i a => (hDKV i a).1)
    (fun i a => (hDKV i a).2.1)
    (fun i j a hne => (hDKV i a).2.2 j hne)
  intro i a
  obtain ⟨pre, hSnap⟩ := BoundaryInputEvents.causalBoundaryD_prefix_exec (Bd := Bd) (M := M) r
    qStart scale Q K V dO LSE (s.withGridIndex i) (tokenOf i) (withGridIndex_pids_zero s i)
    ⟨inputs.q, inputs.k, inputs.v, inputs.dO, inputs.lse⟩
  have hTail : stepStmts (k.body.drop 44) pre = some (runs i).final := by
    have hExec := (runs i).h_exec
    change stepStmts k.body (s.withGridIndex i) = some (runs i).final at hExec
    rw [← List.take_append_drop 44 k.body, stepStmts.append_some hSnap.hStep] at hExec
    exact hExec
  have hTr := fa1BackwardAtomicDQCausalBoundaryDKernel_statefulTrace_blockContribution
    r.q r.k r.v r.dO r.lse r.dQ r.dK r.dV scale (Kernel.threadIdOf i)
    (s.withGridIndex i) pre (runs i).final Q K V dO LSE qStart (tokenOf i)
    hSnap.hStep hSnap.hPtrs hSnap.hVal hSnap.hMask hTail
  have hEq : (runs i).trace = _ :=
    congrArg Prod.fst (Option.some.inj ((runs i).h_trace.symm.trans hTr))
  rw [hEq]
  exact masked_events_sum (Kernel.threadIdOf i) r.dQ
    (fun idx => decide (qStart * M + idx.1.val < S_q ∧ idx.2.1.val < D))
    (dQBlockContributionCausalBoundaryD qStart Q K V dO LSE scale (tokenOf i))
    (dQCausalBoundaryD_zero_of_oob qStart Q K V dO LSE scale (tokenOf i)) a

/-! ## Rows 122–126: Generic score-variant backward -> concrete score-variant kernels (#1958) -/

/-- Row 122 bridge corollary: instantiates
`ScoreVariantEvents.scoreVariant_backward_all_schedules` with the concrete
general score-variant kernel `ScoreVariantConcreteEvents.scoreVariantKernel`
and discharges `hBlock`, `hDKBlock`, `hDVBlock`, and `hPreserve` from
`ScoreVariantConcreteEvents.scoreVariant_run_trace`, `scoreVariantEvents_sum`,
and `ScoreVariantConcreteEvents.scoreVariant_correct` (#1958). -/
theorem row122_scoreVariant_generic_bridge
    {M D B N : Nat} (r : ScoreVariantConcreteEvents.ScoreVariantRegions)
    (visible : Fin M → Fin (B * N) → Bool)
    (score scoreGrad : Fin M → Fin (B * N) → ℝ)
    (x : Tensors M D B N) (s : BlockState)
    (inputs : ScoreVariantConcreteEvents.ScoreVariantInputs r visible score scoreGrad x s)
    (apart : r.distinct)
    (zero : ∀ a : TileIndex [M, D], s.readMem r.base.dQ (rowOff a) = 0) :
    (∀ i : GridIndex (tokenGrid N),
      Nonempty (Kernel.ProgramRun (ScoreVariantConcreteEvents.scoreVariantKernel r x)
        (tokenGrid N) s i)) ∧
    ∀ runs : (i : GridIndex (tokenGrid N)) →
        Kernel.ProgramRun (ScoreVariantConcreteEvents.scoreVariantKernel r x) (tokenGrid N) s i,
      let bw := attentionBackwardRealScoreVariant visible score scoreGrad
        x.q x.k x.v x.dO x.lse x.scale
      (∀ sched : Trace, sched.Perm (allEvents runs) → ∀ a : TileIndex [M, D],
        s.readMem r.base.dQ (rowOff a) + sched.atomicAddRealSum (r.base.dQ, rowOff a) = bw.dQ a) ∧
      (∀ (i : GridIndex (tokenGrid N)) (a : TileIndex [B, D]),
        let b := tokenOf i
        let addr := blockOff B D b.val a
        let row := StreamingAccumulator.blockIndex B N b.val b.isLt a.1
        (runs i).final.readMem r.base.dK addr = bw.dK (row, a.2.1, PUnit.unit) ∧
        (runs i).final.readMem r.base.dV addr = bw.dV (row, a.2.1, PUnit.unit) ∧
        ∀ j : GridIndex (tokenGrid N), j ≠ i →
          (runs j).final.mem r.base.dK addr = s.mem r.base.dK addr ∧
          (runs j).final.mem r.base.dV addr = s.mem r.base.dV addr) := by
  have hConcrete := ScoreVariantConcreteEvents.scoreVariant_correct r visible score scoreGrad
    x s inputs apart zero
  refine ⟨hConcrete.1, fun runs => ?_⟩
  have hDKV := (hConcrete.2 runs).2.1
  exact ScoreVariantEvents.scoreVariant_backward_all_schedules
    (dQReg := r.base.dQ) (dKReg := r.base.dK) (dVReg := r.base.dV)
    visible score scoreGrad x runs zero
    (fun i a => by
      rw [ScoreVariantConcreteEvents.scoreVariant_run_trace r visible score scoreGrad x s i inputs,
        ScoreVariantConcreteEvents.scoreVariantEvents_sum])
    (fun i a => (hDKV i a).1)
    (fun i a => (hDKV i a).2.1)
    (fun i j a hne => (hDKV i a).2.2 j hne)

/-- Row 123 bridge corollary: instantiates
`ScoreVariantEvents.alibi_backward_all_schedules` with the concrete ALiBi
kernel `ScoreVariantConcreteEvents.alibiKernel` and discharges `hBlock`,
`hDKBlock`, `hDVBlock`, and `hPreserve` from
`ScoreVariantConcreteEvents.alibi_run_trace`, `scoreVariantEvents_sum`, and
`ScoreVariantConcreteEvents.alibi_correct` (#1958). -/
theorem row123_alibi_generic_bridge
    {M D B N : Nat} (r : Regions) (qStart : Nat) (slope : ℝ)
    (x : Tensors M D B N) (s : BlockState)
    (inputs : Inputs r x s) (apart : distinct r)
    (zero : ∀ a : TileIndex [M, D], s.readMem r.dQ (rowOff a) = 0) :
    (∀ i : GridIndex (tokenGrid N),
      Nonempty (Kernel.ProgramRun (ScoreVariantConcreteEvents.alibiKernel r qStart slope x)
        (tokenGrid N) s i)) ∧
    ∀ runs : (i : GridIndex (tokenGrid N)) →
        Kernel.ProgramRun (ScoreVariantConcreteEvents.alibiKernel r qStart slope x)
          (tokenGrid N) s i,
      let bw := attentionBackwardRealAlibi qStart slope x.q x.k x.v x.dO x.lse x.scale
      (∀ sched : Trace, sched.Perm (allEvents runs) → ∀ a : TileIndex [M, D],
        s.readMem r.dQ (rowOff a) + sched.atomicAddRealSum (r.dQ, rowOff a) = bw.dQ a) ∧
      (∀ (i : GridIndex (tokenGrid N)) (a : TileIndex [B, D]),
        let b := tokenOf i
        let addr := blockOff B D b.val a
        let row := StreamingAccumulator.blockIndex B N b.val b.isLt a.1
        (runs i).final.readMem r.dK addr = bw.dK (row, a.2.1, PUnit.unit) ∧
        (runs i).final.readMem r.dV addr = bw.dV (row, a.2.1, PUnit.unit) ∧
        ∀ j : GridIndex (tokenGrid N), j ≠ i →
          (runs j).final.mem r.dK addr = s.mem r.dK addr ∧
          (runs j).final.mem r.dV addr = s.mem r.dV addr) := by
  have hConcrete := ScoreVariantConcreteEvents.alibi_correct r qStart slope x s inputs apart zero
  refine ⟨hConcrete.1, fun runs => ?_⟩
  have hDKV := (hConcrete.2 runs).2.1
  exact ScoreVariantEvents.alibi_backward_all_schedules
    (dQReg := r.dQ) (dKReg := r.dK) (dVReg := r.dV)
    qStart slope x runs zero
    (fun i a => by
      rw [ScoreVariantConcreteEvents.alibi_run_trace r qStart slope x s i inputs,
        ScoreVariantConcreteEvents.scoreVariantEvents_sum])
    (fun i a => (hDKV i a).1)
    (fun i a => (hDKV i a).2.1)
    (fun i j a hne => (hDKV i a).2.2 j hne)

/-- Row 124 bridge corollary: instantiates
`ScoreVariantEvents.slidingWindow_backward_all_schedules` with the concrete
sliding-window kernel `ScoreVariantConcreteEvents.slidingWindowKernel` and
discharges `hBlock`, `hDKBlock`, `hDVBlock`, and `hPreserve` from
`ScoreVariantConcreteEvents.slidingWindow_run_trace`, `scoreVariantEvents_sum`,
and `ScoreVariantConcreteEvents.slidingWindow_correct` (#1958). -/
theorem row124_slidingWindow_generic_bridge
    {M D B N : Nat} (r : Regions) (qStart window : Nat)
    (x : Tensors M D B N) (s : BlockState)
    (inputs : Inputs r x s) (apart : distinct r)
    (zero : ∀ a : TileIndex [M, D], s.readMem r.dQ (rowOff a) = 0) :
    (∀ i : GridIndex (tokenGrid N),
      Nonempty (Kernel.ProgramRun
        (ScoreVariantConcreteEvents.slidingWindowKernel r qStart window x) (tokenGrid N) s i)) ∧
    ∀ runs : (i : GridIndex (tokenGrid N)) →
        Kernel.ProgramRun (ScoreVariantConcreteEvents.slidingWindowKernel r qStart window x)
          (tokenGrid N) s i,
      let bw := attentionBackwardRealSlidingWindow qStart window x.q x.k x.v x.dO x.lse x.scale
      (∀ sched : Trace, sched.Perm (allEvents runs) → ∀ a : TileIndex [M, D],
        s.readMem r.dQ (rowOff a) + sched.atomicAddRealSum (r.dQ, rowOff a) = bw.dQ a) ∧
      (∀ (i : GridIndex (tokenGrid N)) (a : TileIndex [B, D]),
        let b := tokenOf i
        let addr := blockOff B D b.val a
        let row := StreamingAccumulator.blockIndex B N b.val b.isLt a.1
        (runs i).final.readMem r.dK addr = bw.dK (row, a.2.1, PUnit.unit) ∧
        (runs i).final.readMem r.dV addr = bw.dV (row, a.2.1, PUnit.unit) ∧
        ∀ j : GridIndex (tokenGrid N), j ≠ i →
          (runs j).final.mem r.dK addr = s.mem r.dK addr ∧
          (runs j).final.mem r.dV addr = s.mem r.dV addr) := by
  have hConcrete := ScoreVariantConcreteEvents.slidingWindow_correct r qStart window
    x s inputs apart zero
  refine ⟨hConcrete.1, fun runs => ?_⟩
  have hDKV := (hConcrete.2 runs).2.1
  exact ScoreVariantEvents.slidingWindow_backward_all_schedules
    (dQReg := r.dQ) (dKReg := r.dK) (dVReg := r.dV)
    qStart window x runs zero
    (fun i a => by
      rw [ScoreVariantConcreteEvents.slidingWindow_run_trace r qStart window x s i inputs,
        ScoreVariantConcreteEvents.scoreVariantEvents_sum])
    (fun i a => (hDKV i a).1)
    (fun i a => (hDKV i a).2.1)
    (fun i j a hne => (hDKV i a).2.2 j hne)

/-- Row 125 bridge corollary: instantiates
`ScoreVariantEvents.softcap_backward_all_schedules` with the concrete softcap
kernel `ScoreVariantConcreteEvents.softcapKernel` and discharges `hBlock`,
`hDKBlock`, `hDVBlock`, and `hPreserve` from
`ScoreVariantConcreteEvents.softcap_run_trace`, `scoreVariantEvents_sum`, and
`ScoreVariantConcreteEvents.softcap_correct` (#1958). -/
theorem row125_softcap_generic_bridge
    {M D B N : Nat} (r : Regions) (softcap : ℝ)
    (x : Tensors M D B N) (s : BlockState)
    (inputs : Inputs r x s) (apart : distinct r)
    (zero : ∀ a : TileIndex [M, D], s.readMem r.dQ (rowOff a) = 0) :
    (∀ i : GridIndex (tokenGrid N),
      Nonempty (Kernel.ProgramRun (ScoreVariantConcreteEvents.softcapKernel r softcap x)
        (tokenGrid N) s i)) ∧
    ∀ runs : (i : GridIndex (tokenGrid N)) →
        Kernel.ProgramRun (ScoreVariantConcreteEvents.softcapKernel r softcap x)
          (tokenGrid N) s i,
      let bw := attentionBackwardRealSoftcap softcap x.q x.k x.v x.dO x.lse x.scale
      (∀ sched : Trace, sched.Perm (allEvents runs) → ∀ a : TileIndex [M, D],
        s.readMem r.dQ (rowOff a) + sched.atomicAddRealSum (r.dQ, rowOff a) = bw.dQ a) ∧
      (∀ (i : GridIndex (tokenGrid N)) (a : TileIndex [B, D]),
        let b := tokenOf i
        let addr := blockOff B D b.val a
        let row := StreamingAccumulator.blockIndex B N b.val b.isLt a.1
        (runs i).final.readMem r.dK addr = bw.dK (row, a.2.1, PUnit.unit) ∧
        (runs i).final.readMem r.dV addr = bw.dV (row, a.2.1, PUnit.unit) ∧
        ∀ j : GridIndex (tokenGrid N), j ≠ i →
          (runs j).final.mem r.dK addr = s.mem r.dK addr ∧
          (runs j).final.mem r.dV addr = s.mem r.dV addr) := by
  have hConcrete := ScoreVariantConcreteEvents.softcap_correct r softcap x s inputs apart zero
  refine ⟨hConcrete.1, fun runs => ?_⟩
  have hDKV := (hConcrete.2 runs).2.1
  exact ScoreVariantEvents.softcap_backward_all_schedules
    (dQReg := r.dQ) (dKReg := r.dK) (dVReg := r.dV)
    softcap x runs zero
    (fun i a => by
      rw [ScoreVariantConcreteEvents.softcap_run_trace r softcap x s i inputs,
        ScoreVariantConcreteEvents.scoreVariantEvents_sum])
    (fun i a => (hDKV i a).1)
    (fun i a => (hDKV i a).2.1)
    (fun i j a hne => (hDKV i a).2.2 j hne)

/-- Row 126 bridge corollary: instantiates
`ScoreVariantEvents.alibiSlidingSoftcap_backward_all_schedules` with the
concrete combined kernel `ScoreVariantConcreteEvents.alibiSlidingSoftcapKernel`
and discharges `hBlock`, `hDKBlock`, `hDVBlock`, and `hPreserve` from
`ScoreVariantConcreteEvents.alibiSlidingSoftcap_run_trace`,
`scoreVariantEvents_sum`, and
`ScoreVariantConcreteEvents.alibiSlidingSoftcap_correct` (#1958). -/
theorem row126_alibiSlidingSoftcap_generic_bridge
    {M D B N : Nat} (r : Regions) (qStart window : Nat) (slope softcap : ℝ)
    (x : Tensors M D B N) (s : BlockState)
    (inputs : Inputs r x s) (apart : distinct r)
    (zero : ∀ a : TileIndex [M, D], s.readMem r.dQ (rowOff a) = 0) :
    (∀ i : GridIndex (tokenGrid N),
      Nonempty (Kernel.ProgramRun
        (ScoreVariantConcreteEvents.alibiSlidingSoftcapKernel r qStart window slope softcap x)
        (tokenGrid N) s i)) ∧
    ∀ runs : (i : GridIndex (tokenGrid N)) →
        Kernel.ProgramRun
          (ScoreVariantConcreteEvents.alibiSlidingSoftcapKernel r qStart window slope softcap x)
          (tokenGrid N) s i,
      let bw := attentionBackwardRealAlibiSlidingSoftcap qStart window slope softcap
        x.q x.k x.v x.dO x.lse x.scale
      (∀ sched : Trace, sched.Perm (allEvents runs) → ∀ a : TileIndex [M, D],
        s.readMem r.dQ (rowOff a) + sched.atomicAddRealSum (r.dQ, rowOff a) = bw.dQ a) ∧
      (∀ (i : GridIndex (tokenGrid N)) (a : TileIndex [B, D]),
        let b := tokenOf i
        let addr := blockOff B D b.val a
        let row := StreamingAccumulator.blockIndex B N b.val b.isLt a.1
        (runs i).final.readMem r.dK addr = bw.dK (row, a.2.1, PUnit.unit) ∧
        (runs i).final.readMem r.dV addr = bw.dV (row, a.2.1, PUnit.unit) ∧
        ∀ j : GridIndex (tokenGrid N), j ≠ i →
          (runs j).final.mem r.dK addr = s.mem r.dK addr ∧
          (runs j).final.mem r.dV addr = s.mem r.dV addr) := by
  have hConcrete := ScoreVariantConcreteEvents.alibiSlidingSoftcap_correct r qStart window
    slope softcap x s inputs apart zero
  refine ⟨hConcrete.1, fun runs => ?_⟩
  have hDKV := (hConcrete.2 runs).2.1
  exact ScoreVariantEvents.alibiSlidingSoftcap_backward_all_schedules
    (dQReg := r.dQ) (dKReg := r.dK) (dVReg := r.dV)
    qStart window slope softcap x runs zero
    (fun i a => by
      rw [ScoreVariantConcreteEvents.alibiSlidingSoftcap_run_trace r qStart window slope softcap
        x s i inputs, ScoreVariantConcreteEvents.scoreVariantEvents_sum])
    (fun i a => (hDKV i a).1)
    (fun i a => (hDKV i a).2.1)
    (fun i j a hne => (hDKV i a).2.2 j hne)

/-! ## Axiom and trust-assumption pins -/

#axiomsClean row147_masked_generic_bridge
#axiomsClean row148_boundary_generic_bridge
#axiomsClean row150_causalBoundary_generic_bridge
#axiomsClean row152_boundaryD_generic_bridge
#axiomsClean row154_causalBoundaryD_generic_bridge
#axiomsClean row122_scoreVariant_generic_bridge
#axiomsClean row123_alibi_generic_bridge
#axiomsClean row124_slidingWindow_generic_bridge
#axiomsClean row125_softcap_generic_bridge
#axiomsClean row126_alibiSlidingSoftcap_generic_bridge

/--
info: Trust assumptions used by row147_masked_generic_bridge:
  none
-/
#guard_msgs in #print_trust_assumptions row147_masked_generic_bridge
/--
info: Trust assumptions used by row148_boundary_generic_bridge:
  none
-/
#guard_msgs in #print_trust_assumptions row148_boundary_generic_bridge
/--
info: Trust assumptions used by row150_causalBoundary_generic_bridge:
  none
-/
#guard_msgs in #print_trust_assumptions row150_causalBoundary_generic_bridge
/--
info: Trust assumptions used by row152_boundaryD_generic_bridge:
  none
-/
#guard_msgs in #print_trust_assumptions row152_boundaryD_generic_bridge
/--
info: Trust assumptions used by row154_causalBoundaryD_generic_bridge:
  none
-/
#guard_msgs in #print_trust_assumptions row154_causalBoundaryD_generic_bridge
/--
info: Trust assumptions used by row122_scoreVariant_generic_bridge:
  none
-/
#guard_msgs in #print_trust_assumptions row122_scoreVariant_generic_bridge
/--
info: Trust assumptions used by row123_alibi_generic_bridge:
  none
-/
#guard_msgs in #print_trust_assumptions row123_alibi_generic_bridge
/--
info: Trust assumptions used by row124_slidingWindow_generic_bridge:
  none
-/
#guard_msgs in #print_trust_assumptions row124_slidingWindow_generic_bridge
/--
info: Trust assumptions used by row125_softcap_generic_bridge:
  none
-/
#guard_msgs in #print_trust_assumptions row125_softcap_generic_bridge
/--
info: Trust assumptions used by row126_alibiSlidingSoftcap_generic_bridge:
  none
-/
#guard_msgs in #print_trust_assumptions row126_alibiSlidingSoftcap_generic_bridge

end VeriTile.Bench.NanoGPT.Attention.GenericConcreteBridge
