import bench.nanogpt.attention.triton.Backward.NonCausalEvents
import VeriTile.Meta.StatementAudit

/-! Event-level restatements for the FA-1 boundary and boundary-D backward
grid-launched surfaces (#790 Q1(b), F2: manifest rows 148–155).

Covers:
- Generic event-level backward theorems for rows 148, 150, 152, 154 (for a
  generic kernel `k`, only the `dQ` composition has event-level content; the
  `dK`/`dV` conjuncts are per-program hypotheses passed through);
- Concrete owner/tail-factored register-level event theorems for all four
  concrete boundary kernels (rows 149, 151, 153, 155), proving completion,
  exact `dQ` accumulation under every permutation of computed atomic events,
  `dK`/`dV` owner readback, and byte-for-byte peer preservation without
  `GridLaunchedAtomic`, `hNoOrdinaryWrite`, or `hAtomicContrib`;
- Concrete non-vacuous nonzero satisfying instances executing all statements
  from physical memory for all four concrete kernels:
  - row 149 (`boundary_nonzero_instance`, `S_q = 1, M = 2, D = 1, Bk = 1, N = 2, qStart = 0`)
    plus a negative check (`boundary_skip_last_block`);
  - row 151 (`causalBoundary_nonzero_instance`, `S_q = 1, M = 2, D = 1, Bk = 1, N = 2, qStart = 0`);
  - row 153 (`boundaryD_nonzero_instance`, `S_q = 1, M = 2, D = 1, Bd = 2, Bk = 1, N = 2, qStart = 0`,
    exercising `Bd > D` head-dimension tail padding);
  - row 155 (`causalBoundaryD_nonzero_instance`, `S_q = 1, M = 2, D = 1, Bd = 2, Bk = 1, N = 2, qStart = 0`,
    exercising both causal/query masking and `Bd > D` head-dimension tail padding). -/

namespace VeriTile.Bench.NanoGPT.Attention.BoundaryEvents

open VeriTile.Triton VeriTile.Examples VeriTile.Examples.FA1Backward
open VeriTile.Equiv.AtomicEvents
open VeriTile.Bench.NanoGPT.Attention.CausalEvents (Regions Tensors rowOff blockOff writes unique_block)
open scoped BigOperators

/-! ## Generic event-level full backward theorems (rows 148, 150, 152, 154) -/

/-- Generic event-level boundary backward composition (row 148; for a generic
kernel `k`, only `dQ` has event-level content and `dK`/`dV` are per-program
hypotheses passed through). -/
theorem generic_boundary_backward_all_schedules
    {S_q D M B N : Nat} {k : Kernel} {dQReg dKReg dVReg : RegionName} {s : BlockState}
    (qStart : Nat) (scale : ℝ)
    (Q : TileIndex [S_q, D] → ℝ) (K V : TileIndex [B * N, D] → ℝ)
    (dO : TileIndex [S_q, D] → ℝ) (LSE : Fin S_q → ℝ)
    (runs : (i : GridIndex (tokenGrid N)) → Kernel.ProgramRun k (tokenGrid N) s i)
    (zero : ∀ a : TileIndex [M, D], s.readMem dQReg (rowOff a) = 0)
    (hBlock : ∀ (i : GridIndex (tokenGrid N)) (a : TileIndex [M, D]),
      (runs i).trace.atomicAddRealSum (dQReg, rowOff a) =
        dQBlockContributionBoundary qStart Q K V dO LSE scale (tokenOf i) a)
    (hDKBlock : ∀ (i : GridIndex (tokenGrid N)) (a : TileIndex [B, D]),
      let b := tokenOf i
      (runs i).final.readMem dKReg (blockOff B D b.val a) =
        (attentionBackwardRealBoundary (M := M) qStart Q K V dO LSE scale).dK
          (StreamingAccumulator.blockIndex B N b.val b.isLt a.1, a.2.1, PUnit.unit))
    (hDVBlock : ∀ (i : GridIndex (tokenGrid N)) (a : TileIndex [B, D]),
      let b := tokenOf i
      (runs i).final.readMem dVReg (blockOff B D b.val a) =
        (attentionBackwardRealBoundary (M := M) qStart Q K V dO LSE scale).dV
          (StreamingAccumulator.blockIndex B N b.val b.isLt a.1, a.2.1, PUnit.unit))
    (hPreserve : ∀ (i j : GridIndex (tokenGrid N)) (a : TileIndex [B, D]), j ≠ i →
      let b := tokenOf i
      let addr := blockOff B D b.val a
      (runs j).final.mem dKReg addr = s.mem dKReg addr ∧
      (runs j).final.mem dVReg addr = s.mem dVReg addr) :
    let bw := attentionBackwardRealBoundary (M := M) qStart Q K V dO LSE scale
    (∀ sched : Trace, sched.Perm (allEvents runs) → ∀ a : TileIndex [M, D],
      s.readMem dQReg (rowOff a) + sched.atomicAddRealSum (dQReg, rowOff a) = bw.dQ a) ∧
    (∀ (i : GridIndex (tokenGrid N)) (a : TileIndex [B, D]),
      let b := tokenOf i
      let addr := blockOff B D b.val a
      let row := StreamingAccumulator.blockIndex B N b.val b.isLt a.1
      (runs i).final.readMem dKReg addr = bw.dK (row, a.2.1, PUnit.unit) ∧
      (runs i).final.readMem dVReg addr = bw.dV (row, a.2.1, PUnit.unit) ∧
      ∀ j : GridIndex (tokenGrid N), j ≠ i →
        (runs j).final.mem dKReg addr = s.mem dKReg addr ∧
        (runs j).final.mem dVReg addr = s.mem dVReg addr) := by
  let x : Tensors M D B N :=
    ⟨boundaryQBlock qStart Q, K, V, boundaryDOBlock qStart dO, boundaryLSEBlock qStart LSE, scale⟩
  simpa [attentionBackwardRealBoundary, dQBlockContributionBoundary, x] using
    NonCausalEvents.generic_masked_backward_all_schedules
      (dQReg := dQReg) (dKReg := dKReg) (dVReg := dVReg)
      (queryBoundaryVisible (S_q := S_q) (S_k := B * N) (M := M) qStart)
      x runs zero hBlock hDKBlock hDVBlock hPreserve

/-- Generic event-level causal-boundary backward composition (row 150; for a
generic kernel `k`, only `dQ` has event-level content and `dK`/`dV` are
per-program hypotheses passed through). -/
theorem generic_causalBoundary_backward_all_schedules
    {S_q D M B N : Nat} {k : Kernel} {dQReg dKReg dVReg : RegionName} {s : BlockState}
    (qStart : Nat) (scale : ℝ)
    (Q : TileIndex [S_q, D] → ℝ) (K V : TileIndex [B * N, D] → ℝ)
    (dO : TileIndex [S_q, D] → ℝ) (LSE : Fin S_q → ℝ)
    (runs : (i : GridIndex (tokenGrid N)) → Kernel.ProgramRun k (tokenGrid N) s i)
    (zero : ∀ a : TileIndex [M, D], s.readMem dQReg (rowOff a) = 0)
    (hBlock : ∀ (i : GridIndex (tokenGrid N)) (a : TileIndex [M, D]),
      (runs i).trace.atomicAddRealSum (dQReg, rowOff a) =
        dQBlockContributionCausalBoundary qStart Q K V dO LSE scale (tokenOf i) a)
    (hDKBlock : ∀ (i : GridIndex (tokenGrid N)) (a : TileIndex [B, D]),
      let b := tokenOf i
      (runs i).final.readMem dKReg (blockOff B D b.val a) =
        (attentionBackwardRealCausalBoundary (M := M) qStart Q K V dO LSE scale).dK
          (StreamingAccumulator.blockIndex B N b.val b.isLt a.1, a.2.1, PUnit.unit))
    (hDVBlock : ∀ (i : GridIndex (tokenGrid N)) (a : TileIndex [B, D]),
      let b := tokenOf i
      (runs i).final.readMem dVReg (blockOff B D b.val a) =
        (attentionBackwardRealCausalBoundary (M := M) qStart Q K V dO LSE scale).dV
          (StreamingAccumulator.blockIndex B N b.val b.isLt a.1, a.2.1, PUnit.unit))
    (hPreserve : ∀ (i j : GridIndex (tokenGrid N)) (a : TileIndex [B, D]), j ≠ i →
      let b := tokenOf i
      let addr := blockOff B D b.val a
      (runs j).final.mem dKReg addr = s.mem dKReg addr ∧
      (runs j).final.mem dVReg addr = s.mem dVReg addr) :
    let bw := attentionBackwardRealCausalBoundary (M := M) qStart Q K V dO LSE scale
    (∀ sched : Trace, sched.Perm (allEvents runs) → ∀ a : TileIndex [M, D],
      s.readMem dQReg (rowOff a) + sched.atomicAddRealSum (dQReg, rowOff a) = bw.dQ a) ∧
    (∀ (i : GridIndex (tokenGrid N)) (a : TileIndex [B, D]),
      let b := tokenOf i
      let addr := blockOff B D b.val a
      let row := StreamingAccumulator.blockIndex B N b.val b.isLt a.1
      (runs i).final.readMem dKReg addr = bw.dK (row, a.2.1, PUnit.unit) ∧
      (runs i).final.readMem dVReg addr = bw.dV (row, a.2.1, PUnit.unit) ∧
      ∀ j : GridIndex (tokenGrid N), j ≠ i →
        (runs j).final.mem dKReg addr = s.mem dKReg addr ∧
        (runs j).final.mem dVReg addr = s.mem dVReg addr) := by
  let x : Tensors M D B N :=
    ⟨boundaryQBlock qStart Q, K, V, boundaryDOBlock qStart dO, boundaryLSEBlock qStart LSE, scale⟩
  simpa [attentionBackwardRealCausalBoundary, dQBlockContributionCausalBoundary, x] using
    NonCausalEvents.generic_masked_backward_all_schedules
      (dQReg := dQReg) (dKReg := dKReg) (dVReg := dVReg)
      (queryBoundaryCausalVisible (S_q := S_q) (S_k := B * N) (M := M) qStart)
      x runs zero hBlock hDKBlock hDVBlock hPreserve

/-- Generic event-level boundary D-tail backward composition (row 152; for a
generic kernel `k`, only `dQ` has event-level content and `dK`/`dV` are
per-program hypotheses passed through). -/
theorem generic_boundaryD_backward_all_schedules
    {S_q D Bd M B N : Nat} {k : Kernel} {dQReg dKReg dVReg : RegionName} {s : BlockState}
    (qStart : Nat) (scale : ℝ)
    (Q : TileIndex [S_q, D] → ℝ) (K V : TileIndex [B * N, D] → ℝ)
    (dO : TileIndex [S_q, D] → ℝ) (LSE : Fin S_q → ℝ)
    (runs : (i : GridIndex (tokenGrid N)) → Kernel.ProgramRun k (tokenGrid N) s i)
    (zero : ∀ a : TileIndex [M, Bd], s.readMem dQReg (rowOff a) = 0)
    (hBlock : ∀ (i : GridIndex (tokenGrid N)) (a : TileIndex [M, Bd]),
      (runs i).trace.atomicAddRealSum (dQReg, rowOff a) =
        dQBlockContributionBoundaryD qStart Q K V dO LSE scale (tokenOf i) a)
    (hDKBlock : ∀ (i : GridIndex (tokenGrid N)) (a : TileIndex [B, Bd]),
      let b := tokenOf i
      (runs i).final.readMem dKReg (blockOff B Bd b.val a) =
        (attentionBackwardRealBoundaryD (M := M) (Bd := Bd) qStart Q K V dO LSE scale).dK
          (StreamingAccumulator.blockIndex B N b.val b.isLt a.1, a.2.1, PUnit.unit))
    (hDVBlock : ∀ (i : GridIndex (tokenGrid N)) (a : TileIndex [B, Bd]),
      let b := tokenOf i
      (runs i).final.readMem dVReg (blockOff B Bd b.val a) =
        (attentionBackwardRealBoundaryD (M := M) (Bd := Bd) qStart Q K V dO LSE scale).dV
          (StreamingAccumulator.blockIndex B N b.val b.isLt a.1, a.2.1, PUnit.unit))
    (hPreserve : ∀ (i j : GridIndex (tokenGrid N)) (a : TileIndex [B, Bd]), j ≠ i →
      let b := tokenOf i
      let addr := blockOff B Bd b.val a
      (runs j).final.mem dKReg addr = s.mem dKReg addr ∧
      (runs j).final.mem dVReg addr = s.mem dVReg addr) :
    let bw := attentionBackwardRealBoundaryD (M := M) (Bd := Bd) qStart Q K V dO LSE scale
    (∀ sched : Trace, sched.Perm (allEvents runs) → ∀ a : TileIndex [M, Bd],
      s.readMem dQReg (rowOff a) + sched.atomicAddRealSum (dQReg, rowOff a) = bw.dQ a) ∧
    (∀ (i : GridIndex (tokenGrid N)) (a : TileIndex [B, Bd]),
      let b := tokenOf i
      let addr := blockOff B Bd b.val a
      let row := StreamingAccumulator.blockIndex B N b.val b.isLt a.1
      (runs i).final.readMem dKReg addr = bw.dK (row, a.2.1, PUnit.unit) ∧
      (runs i).final.readMem dVReg addr = bw.dV (row, a.2.1, PUnit.unit) ∧
      ∀ j : GridIndex (tokenGrid N), j ≠ i →
        (runs j).final.mem dKReg addr = s.mem dKReg addr ∧
        (runs j).final.mem dVReg addr = s.mem dVReg addr) := by
  simpa [attentionBackwardRealBoundaryD, dQBlockContributionBoundaryD] using
    generic_boundary_backward_all_schedules
      (dQReg := dQReg) (dKReg := dKReg) (dVReg := dVReg)
      (qStart := qStart) (scale := scale)
      (Q := Examples.padHeadD (Bd := Bd) Q) (K := Examples.padHeadD (Bd := Bd) K)
      (V := Examples.padHeadD (Bd := Bd) V) (dO := Examples.padHeadD (Bd := Bd) dO) (LSE := LSE)
      runs zero hBlock hDKBlock hDVBlock hPreserve

/-- Generic event-level causal-boundary D-tail backward composition (row 154;
for a generic kernel `k`, only `dQ` has event-level content and `dK`/`dV` are
per-program hypotheses passed through). -/
theorem generic_causalBoundaryD_backward_all_schedules
    {S_q D Bd M B N : Nat} {k : Kernel} {dQReg dKReg dVReg : RegionName} {s : BlockState}
    (qStart : Nat) (scale : ℝ)
    (Q : TileIndex [S_q, D] → ℝ) (K V : TileIndex [B * N, D] → ℝ)
    (dO : TileIndex [S_q, D] → ℝ) (LSE : Fin S_q → ℝ)
    (runs : (i : GridIndex (tokenGrid N)) → Kernel.ProgramRun k (tokenGrid N) s i)
    (zero : ∀ a : TileIndex [M, Bd], s.readMem dQReg (rowOff a) = 0)
    (hBlock : ∀ (i : GridIndex (tokenGrid N)) (a : TileIndex [M, Bd]),
      (runs i).trace.atomicAddRealSum (dQReg, rowOff a) =
        dQBlockContributionCausalBoundaryD qStart Q K V dO LSE scale (tokenOf i) a)
    (hDKBlock : ∀ (i : GridIndex (tokenGrid N)) (a : TileIndex [B, Bd]),
      let b := tokenOf i
      (runs i).final.readMem dKReg (blockOff B Bd b.val a) =
        (attentionBackwardRealCausalBoundaryD (M := M) (Bd := Bd) qStart Q K V dO LSE scale).dK
          (StreamingAccumulator.blockIndex B N b.val b.isLt a.1, a.2.1, PUnit.unit))
    (hDVBlock : ∀ (i : GridIndex (tokenGrid N)) (a : TileIndex [B, Bd]),
      let b := tokenOf i
      (runs i).final.readMem dVReg (blockOff B Bd b.val a) =
        (attentionBackwardRealCausalBoundaryD (M := M) (Bd := Bd) qStart Q K V dO LSE scale).dV
          (StreamingAccumulator.blockIndex B N b.val b.isLt a.1, a.2.1, PUnit.unit))
    (hPreserve : ∀ (i j : GridIndex (tokenGrid N)) (a : TileIndex [B, Bd]), j ≠ i →
      let b := tokenOf i
      let addr := blockOff B Bd b.val a
      (runs j).final.mem dKReg addr = s.mem dKReg addr ∧
      (runs j).final.mem dVReg addr = s.mem dVReg addr) :
    let bw := attentionBackwardRealCausalBoundaryD (M := M) (Bd := Bd) qStart Q K V dO LSE scale
    (∀ sched : Trace, sched.Perm (allEvents runs) → ∀ a : TileIndex [M, Bd],
      s.readMem dQReg (rowOff a) + sched.atomicAddRealSum (dQReg, rowOff a) = bw.dQ a) ∧
    (∀ (i : GridIndex (tokenGrid N)) (a : TileIndex [B, Bd]),
      let b := tokenOf i
      let addr := blockOff B Bd b.val a
      let row := StreamingAccumulator.blockIndex B N b.val b.isLt a.1
      (runs i).final.readMem dKReg addr = bw.dK (row, a.2.1, PUnit.unit) ∧
      (runs i).final.readMem dVReg addr = bw.dV (row, a.2.1, PUnit.unit) ∧
      ∀ j : GridIndex (tokenGrid N), j ≠ i →
        (runs j).final.mem dKReg addr = s.mem dKReg addr ∧
        (runs j).final.mem dVReg addr = s.mem dVReg addr) := by
  simpa [attentionBackwardRealCausalBoundaryD, dQBlockContributionCausalBoundaryD] using
    generic_causalBoundary_backward_all_schedules
      (dQReg := dQReg) (dKReg := dKReg) (dVReg := dVReg)
      (qStart := qStart) (scale := scale)
      (Q := Examples.padHeadD (Bd := Bd) Q) (K := Examples.padHeadD (Bd := Bd) K)
      (V := Examples.padHeadD (Bd := Bd) V) (dO := Examples.padHeadD (Bd := Bd) dO) (LSE := LSE)
      runs zero hBlock hDKBlock hDVBlock hPreserve

/-! ## Shared tail helpers for the four concrete boundary kernels -/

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
      intro hd; have : decide (qStart * M + a.1.val < S_q ∧ a.2.1.val < D) = Bool.true := by simp [hq, hd]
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
      intro hd; have : decide (qStart * M + a.1.val < S_q ∧ a.2.1.val < D) = Bool.true := by simp [hq, hd]
      rw [this] at hoob; cases hoob
    simp [dQBlockContributionCausalBoundaryD, dQBlockContributionCausalBoundary,
      dQBlockContributionMasked, Examples.padHeadD, hd]
  · simp [dQBlockContributionCausalBoundaryD, dQBlockContributionCausalBoundary,
      dQBlockContributionMasked, dSMasked, probabilityMasked, queryBoundaryCausalVisible, hq]

private theorem tail_step_exists {M C B : Nat}
    (dQReg dKReg dVReg : RegionName) (kPtrName vPtrName : RegName)
    (sPre : BlockState)
    {ptrs : Tile .nat [M, C]} {mask : Tile .bool [M, C]} {val : Tile .real [M, C]}
    {ptrsK ptrsV : Tile .nat [B, C]} {valK valV : Tile .real [B, C]}
    (hPtrs : sPre.regs .nat [M, C] "dq_ptrs" = some ptrs)
    (hMask : sPre.regs .bool [M, C] "qd_mask" = some mask)
    (hVal : sPre.regs .real [M, C] "dQ_part" = some val)
    (hPtrsK : sPre.regs .nat [B, C] kPtrName = some ptrsK)
    (hPtrsV : sPre.regs .nat [B, C] vPtrName = some ptrsV)
    (hValK : sPre.regs .real [B, C] "dK_block" = some valK)
    (hValV : sPre.regs .real [B, C] "dV_block" = some valV) :
    ∃ final,
      stepStmts
        [ Stmt.atomicAdd NumericDType.real [M, C]
            (MemAccess.region dQReg (Op.ref .nat [M, C] "dq_ptrs"))
            (Op.ref .real [M, C] "dQ_part")
            (MaskOpt.mask (Op.ref .bool [M, C] "qd_mask")),
          Stmt.store .real [B, C]
            (MemAccess.region dKReg (Op.ref .nat [B, C] kPtrName))
            (Op.ref .real [B, C] "dK_block") MaskOpt.none,
          Stmt.store .real [B, C]
            (MemAccess.region dVReg (Op.ref .nat [B, C] vPtrName))
            (Op.ref .real [B, C] "dV_block") MaskOpt.none ]
        sPre = some final := by
  have h1 : ∃ s1, stepStmt (Stmt.atomicAdd NumericDType.real [M, C]
      (MemAccess.region dQReg (Op.ref .nat [M, C] "dq_ptrs"))
      (Op.ref .real [M, C] "dQ_part")
      (MaskOpt.mask (Op.ref .bool [M, C] "qd_mask"))) sPre = some s1 := by
    simp [stepStmt, hPtrs, hVal, hMask]
  obtain ⟨s1, hs1⟩ := h1
  have h2 : ∃ s2, stepStmt (Stmt.store .real [B, C]
      (MemAccess.region dKReg (Op.ref .nat [B, C] kPtrName))
      (Op.ref .real [B, C] "dK_block") MaskOpt.none) s1 = some s2 := by
    have hpK := (stepStmt_atomicAdd_regs .real hs1 .nat [B, C] kPtrName).trans hPtrsK
    have hvK := (stepStmt_atomicAdd_regs .real hs1 .real [B, C] "dK_block").trans hValK
    simp [stepStmt, hpK, hvK]
  obtain ⟨s2, hs2⟩ := h2
  have h3 : ∃ s3, stepStmt (Stmt.store .real [B, C]
      (MemAccess.region dVReg (Op.ref .nat [B, C] vPtrName))
      (Op.ref .real [B, C] "dV_block") MaskOpt.none) s2 = some s3 := by
    have hreg2 := TraceProofs.store_regs _ _ _ _ _ hs2
    have hpV : s2.regs .nat [B, C] vPtrName = some ptrsV := by
      rw [hreg2]; exact (stepStmt_atomicAdd_regs .real hs1 .nat [B, C] vPtrName).trans hPtrsV
    have hvV : s2.regs .real [B, C] "dV_block" = some valV := by
      rw [hreg2]; exact (stepStmt_atomicAdd_regs .real hs1 .real [B, C] "dV_block").trans hValV
    simp [stepStmt, hpV, hvV]
  obtain ⟨s3, hs3⟩ := h3
  exact ⟨s3, by simp [stepStmts, hs1, hs2, hs3]⟩

private theorem tail_write_frame {M C B : Nat}
    (r : Regions) (kPtrName vPtrName : RegName) (blockIdx : Nat)
    (sPre final : BlockState)
    (hPtrsK : sPre.regs .nat [B, C] kPtrName =
      some (⟨Offset.rowMajor2D (rows := B) (cols := C) (blockIdx * B * C) C⟩ : Tile .nat [B, C]))
    (hPtrsV : sPre.regs .nat [B, C] vPtrName =
      some (⟨Offset.rowMajor2D (rows := B) (cols := C) (blockIdx * B * C) C⟩ : Tile .nat [B, C]))
    (hTail :
      stepStmts
        [ Stmt.atomicAdd NumericDType.real [M, C]
            (MemAccess.region r.dQ (Op.ref .nat [M, C] "dq_ptrs"))
            (Op.ref .real [M, C] "dQ_part")
            (MaskOpt.mask (Op.ref .bool [M, C] "qd_mask")),
          Stmt.store .real [B, C]
            (MemAccess.region r.dK (Op.ref .nat [B, C] kPtrName))
            (Op.ref .real [B, C] "dK_block") MaskOpt.none,
          Stmt.store .real [B, C]
            (MemAccess.region r.dV (Op.ref .nat [B, C] vPtrName))
            (Op.ref .real [B, C] "dV_block") MaskOpt.none ]
        sPre = some final) :
    BlockState.WriteWithin (writes r B C blockIdx) sPre final := by
  obtain ⟨s1, atomic, tail⟩ := TraceProofs.cons_inv hTail
  obtain ⟨s2, storeK, tail⟩ := TraceProofs.cons_inv tail
  obtain ⟨s3, storeV, done⟩ := TraceProofs.cons_inv tail
  simp at done; subst s3
  let P := writes r B C blockIdx
  have frameQ : BlockState.WriteWithin P sPre s1 :=
    stepStmt_atomicAdd_writeWithin atomic (fun _ _ _ _ _ _ => Or.inl rfl)
  have k₁ := (stepStmt_atomicAdd_regs .real atomic .nat [B, C] kPtrName).trans hPtrsK
  have v₁ := (stepStmt_atomicAdd_regs .real atomic .nat [B, C] vPtrName).trans hPtrsV
  have v₂ := TraceProofs.store_regs _ _ _ _ _ storeK
  have frameK : BlockState.WriteWithin P s1 s2 := by
    apply stepStmt_store_writeWithin storeK
    intro offsets off j
    simp only [evalOp] at off; rw [k₁] at off; cases off
    exact Or.inr ⟨Or.inl rfl, j, rfl⟩
  have frameV : BlockState.WriteWithin P s2 final := by
    apply stepStmt_store_writeWithin storeV
    intro offsets off j
    simp only [evalOp] at off; rw [v₂, v₁] at off; cases off
    exact Or.inr ⟨Or.inr rfl, j, rfl⟩
  exact BlockState.writeWithin_trans frameQ (BlockState.writeWithin_trans frameK frameV)

/-! ## Concrete event-level owner/tail-factored boundary theorems (rows 149, 151, 153, 155) -/

/-- Concrete event-level query-boundary backward correctness (row 149) for
`fa1BackwardAtomicDQBoundaryKernel`. Replaces the vacuous
`fa1BackwardAtomicDQBoundaryKernel_gridLaunched_backward_correct_of_owner_tail`
without `GridLaunchedAtomic`, `hNoOrdinaryDQ`, or `hAtomicContrib`. -/
theorem boundary_kernel_correct
    {S_q D M B N : Nat} (r : Regions) (qStart : Nat) (scale : ℝ) (s : BlockState)
    (Q : TileIndex [S_q, D] → ℝ) (K V : TileIndex [B * N, D] → ℝ)
    (dO : TileIndex [S_q, D] → ℝ) (LSE : Fin S_q → ℝ)
    (sPre : Fin N → BlockState)
    (hPre : ∀ i : GridIndex (tokenGrid N),
      stepStmts
        ((fa1BackwardAtomicDQBoundaryKernel r.q r.k r.v r.dO r.lse r.dQ r.dK r.dV
          S_q M D B N qStart scale).toAlgKernel.body.take 36)
        (s.withGridIndex i) = some (sPre (tokenOf i)))
    (hPtrs : ∀ b : Fin N, (sPre b).regs .nat [M, D] "dq_ptrs" =
      some (⟨Offset.rowMajor2D (rows := M) (cols := D) 0 D⟩ : Tile .nat [M, D]))
    (hMask : ∀ b : Fin N, (sPre b).regs .bool [M, D] "qd_mask" =
      some ({ data := fun idx : TileIndex [M, D] => decide (qStart * M + idx.1.val < S_q) } : Tile .bool [M, D]))
    (hVal : ∀ b : Fin N, (sPre b).regs .real [M, D] "dQ_part" =
      some (Tile.ofReal (dQBlockContributionBoundary qStart Q K V dO LSE scale b)))
    (hPtrsK : ∀ b : Fin N, (sPre b).regs .nat [B, D] "k_block_ptrs" =
      some (⟨Offset.rowMajor2D (rows := B) (cols := D) (b.val * B * D) D⟩ : Tile .nat [B, D]))
    (hPtrsV : ∀ b : Fin N, (sPre b).regs .nat [B, D] "v_block_ptrs" =
      some (⟨Offset.rowMajor2D (rows := B) (cols := D) (b.val * B * D) D⟩ : Tile .nat [B, D]))
    (hValK : ∀ b : Fin N, (sPre b).regs .real [B, D] "dK_block" =
      some (Tile.ofReal fun idx : TileIndex [B, D] =>
        (attentionBackwardRealBoundary (M := M) qStart Q K V dO LSE scale).dK
          (StreamingAccumulator.blockIndex B N b.val b.isLt idx.1, idx.2.1, PUnit.unit)))
    (hValV : ∀ b : Fin N, (sPre b).regs .real [B, D] "dV_block" =
      some (Tile.ofReal fun idx : TileIndex [B, D] =>
        (attentionBackwardRealBoundary (M := M) qStart Q K V dO LSE scale).dV
          (StreamingAccumulator.blockIndex B N b.val b.isLt idx.1, idx.2.1, PUnit.unit)))
    (hDQK : r.dK ≠ r.dQ) (hDQV : r.dV ≠ r.dQ) (hdKdV : r.dK ≠ r.dV)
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
  have hDrop : k.body.drop 36 = _ :=
    fa1BackwardAtomicDQBoundaryKernel_drop36 r.q r.k r.v r.dO r.lse r.dQ r.dK r.dV
      S_q M D B N qStart scale
  have hTailRun : ∀ (i : GridIndex (tokenGrid N)) (run : Kernel.ProgramRun k (tokenGrid N) s i),
      stepStmts (k.body.drop 36) (sPre (tokenOf i)) = some run.final := by
    intro i run
    have hExec := run.h_exec
    change stepStmts k.body (s.withGridIndex i) = some run.final at hExec
    rw [← List.take_append_drop 36 k.body, stepStmts.append_some (hPre i)] at hExec
    exact hExec
  refine ⟨fun i => ?_, fun runs => ?_⟩
  · obtain ⟨final, hTail⟩ := tail_step_exists r.dQ r.dK r.dV "k_block_ptrs" "v_block_ptrs"
      (sPre (tokenOf i)) (hPtrs _) (hMask _) (hVal _) (hPtrsK _) (hPtrsV _) (hValK _) (hValV _)
    have hTail' : stepStmts (k.body.drop 36) (sPre (tokenOf i)) = some final := by
      rw [hDrop]; exact hTail
    have hTr := fa1BackwardAtomicDQBoundaryKernel_statefulTrace_blockContribution
      r.q r.k r.v r.dO r.lse r.dQ r.dK r.dV scale (Kernel.threadIdOf i)
      (s.withGridIndex i) (sPre (tokenOf i)) final Q K V dO LSE qStart (tokenOf i)
      (hPre i) (hPtrs _) (hVal _) (hMask _) hTail'
    exact ⟨⟨_, final, hTr⟩⟩
  · apply generic_boundary_backward_all_schedules qStart scale Q K V dO LSE runs zero
    · intro i a
      have hTr := fa1BackwardAtomicDQBoundaryKernel_statefulTrace_blockContribution
        r.q r.k r.v r.dO r.lse r.dQ r.dK r.dV scale (Kernel.threadIdOf i)
        (s.withGridIndex i) (sPre (tokenOf i)) (runs i).final Q K V dO LSE qStart (tokenOf i)
        (hPre i) (hPtrs _) (hVal _) (hMask _) (hTailRun i (runs i))
      have hEq : (runs i).trace = _ := congrArg Prod.fst (Option.some.inj ((runs i).h_trace.symm.trans hTr))
      rw [hEq]
      exact masked_events_sum (Kernel.threadIdOf i) r.dQ
        (fun idx => decide (qStart * M + idx.1.val < S_q))
        (dQBlockContributionBoundary qStart Q K V dO LSE scale (tokenOf i))
        (dQBoundary_zero_of_oob qStart Q K V dO LSE scale (tokenOf i)) a
    · intro i a
      have hRB := (fa1BackwardAtomicDQBoundaryKernel_tailStores_readback_from_preAtomic
        r.q r.k r.v r.dO r.lse r.dQ r.dK r.dV scale (sPre (tokenOf i)) (runs i).final
        Q K V dO LSE qStart (tokenOf i) (hPtrs _) (hMask _) (hVal _) (hPtrsK _) (hPtrsV _)
        (hValK _) (hValV _) (hTailRun i (runs i)) hdKdV).1 a
      simpa [observeTileAt, blockOff] using hRB
    · intro i a
      have hRB := (fa1BackwardAtomicDQBoundaryKernel_tailStores_readback_from_preAtomic
        r.q r.k r.v r.dO r.lse r.dQ r.dK r.dV scale (sPre (tokenOf i)) (runs i).final
        Q K V dO LSE qStart (tokenOf i) (hPtrs _) (hMask _) (hVal _) (hPtrsK _) (hPtrsV _)
        (hValK _) (hValV _) (hTailRun i (runs i)) hdKdV).2 a
      simpa [observeTileAt, blockOff] using hRB
    · intro i j a hne
      have hPreMem : (sPre (tokenOf j)).mem = (s.withGridIndex j).mem :=
        storeFree_stepStmts_mem _ _ _
          (by simp [fa1BackwardAtomicDQBoundaryKernel, storeFree]) (hPre j)
      have hTail' := hTailRun j (runs j)
      rw [hDrop] at hTail'
      have hFrame := tail_write_frame r "k_block_ptrs" "v_block_ptrs" (tokenOf j).val
        (sPre (tokenOf j)) (runs j).final (hPtrsK _) (hPtrsV _) hTail'
      have hDiff : tokenOf j ≠ tokenOf i := fun e => hne ((gridEquiv N).injective e)
      have hNotIn : ∀ reg, reg ≠ r.dQ → ¬ writes r B D (tokenOf j).val (reg, blockOff B D (tokenOf i).val a) := by
        intro reg hreg
        rintro (h1 | ⟨_, b, same⟩)
        · exact hreg h1
        · exact hDiff (Fin.ext (unique_block (B := B) (D := D) a b same).symm)
      constructor
      · have := hFrame r.dK (blockOff B D (tokenOf i).val a) (hNotIn r.dK hDQK)
        rw [hPreMem] at this; exact this.symm
      · have := hFrame r.dV (blockOff B D (tokenOf i).val a) (hNotIn r.dV hDQV)
        rw [hPreMem] at this; exact this.symm

/-- Concrete event-level causal query-boundary backward correctness (row 151)
for `fa1BackwardAtomicDQCausalBoundaryKernel`. -/
theorem causalBoundary_kernel_correct
    {S_q D M B N : Nat} (r : Regions) (qStart : Nat) (scale : ℝ) (s : BlockState)
    (Q : TileIndex [S_q, D] → ℝ) (K V : TileIndex [B * N, D] → ℝ)
    (dO : TileIndex [S_q, D] → ℝ) (LSE : Fin S_q → ℝ)
    (sPre : Fin N → BlockState)
    (hPre : ∀ i : GridIndex (tokenGrid N),
      stepStmts
        ((fa1BackwardAtomicDQCausalBoundaryKernel r.q r.k r.v r.dO r.lse r.dQ r.dK r.dV
          S_q M D B N qStart scale).toAlgKernel.body.take 40)
        (s.withGridIndex i) = some (sPre (tokenOf i)))
    (hPtrs : ∀ b : Fin N, (sPre b).regs .nat [M, D] "dq_ptrs" =
      some (⟨Offset.rowMajor2D (rows := M) (cols := D) 0 D⟩ : Tile .nat [M, D]))
    (hMask : ∀ b : Fin N, (sPre b).regs .bool [M, D] "qd_mask" =
      some ({ data := fun idx : TileIndex [M, D] => decide (qStart * M + idx.1.val < S_q) } : Tile .bool [M, D]))
    (hVal : ∀ b : Fin N, (sPre b).regs .real [M, D] "dQ_part" =
      some (Tile.ofReal (dQBlockContributionCausalBoundary qStart Q K V dO LSE scale b)))
    (hPtrsK : ∀ b : Fin N, (sPre b).regs .nat [B, D] "k_block_ptrs" =
      some (⟨Offset.rowMajor2D (rows := B) (cols := D) (b.val * B * D) D⟩ : Tile .nat [B, D]))
    (hPtrsV : ∀ b : Fin N, (sPre b).regs .nat [B, D] "v_block_ptrs" =
      some (⟨Offset.rowMajor2D (rows := B) (cols := D) (b.val * B * D) D⟩ : Tile .nat [B, D]))
    (hValK : ∀ b : Fin N, (sPre b).regs .real [B, D] "dK_block" =
      some (Tile.ofReal fun idx : TileIndex [B, D] =>
        (attentionBackwardRealCausalBoundary (M := M) qStart Q K V dO LSE scale).dK
          (StreamingAccumulator.blockIndex B N b.val b.isLt idx.1, idx.2.1, PUnit.unit)))
    (hValV : ∀ b : Fin N, (sPre b).regs .real [B, D] "dV_block" =
      some (Tile.ofReal fun idx : TileIndex [B, D] =>
        (attentionBackwardRealCausalBoundary (M := M) qStart Q K V dO LSE scale).dV
          (StreamingAccumulator.blockIndex B N b.val b.isLt idx.1, idx.2.1, PUnit.unit)))
    (hDQK : r.dK ≠ r.dQ) (hDQV : r.dV ≠ r.dQ) (hdKdV : r.dK ≠ r.dV)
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
  have hDrop : k.body.drop 40 = _ :=
    fa1BackwardAtomicDQCausalBoundaryKernel_drop40 r.q r.k r.v r.dO r.lse r.dQ r.dK r.dV
      S_q M D B N qStart scale
  have hTailRun : ∀ (i : GridIndex (tokenGrid N)) (run : Kernel.ProgramRun k (tokenGrid N) s i),
      stepStmts (k.body.drop 40) (sPre (tokenOf i)) = some run.final := by
    intro i run
    have hExec := run.h_exec
    change stepStmts k.body (s.withGridIndex i) = some run.final at hExec
    rw [← List.take_append_drop 40 k.body, stepStmts.append_some (hPre i)] at hExec
    exact hExec
  refine ⟨fun i => ?_, fun runs => ?_⟩
  · obtain ⟨final, hTail⟩ := tail_step_exists r.dQ r.dK r.dV "k_block_ptrs" "v_block_ptrs"
      (sPre (tokenOf i)) (hPtrs _) (hMask _) (hVal _) (hPtrsK _) (hPtrsV _) (hValK _) (hValV _)
    have hTail' : stepStmts (k.body.drop 40) (sPre (tokenOf i)) = some final := by
      rw [hDrop]; exact hTail
    have hTr := fa1BackwardAtomicDQCausalBoundaryKernel_statefulTrace_blockContribution
      r.q r.k r.v r.dO r.lse r.dQ r.dK r.dV scale (Kernel.threadIdOf i)
      (s.withGridIndex i) (sPre (tokenOf i)) final Q K V dO LSE qStart (tokenOf i)
      (hPre i) (hPtrs _) (hVal _) (hMask _) hTail'
    exact ⟨⟨_, final, hTr⟩⟩
  · apply generic_causalBoundary_backward_all_schedules qStart scale Q K V dO LSE runs zero
    · intro i a
      have hTr := fa1BackwardAtomicDQCausalBoundaryKernel_statefulTrace_blockContribution
        r.q r.k r.v r.dO r.lse r.dQ r.dK r.dV scale (Kernel.threadIdOf i)
        (s.withGridIndex i) (sPre (tokenOf i)) (runs i).final Q K V dO LSE qStart (tokenOf i)
        (hPre i) (hPtrs _) (hVal _) (hMask _) (hTailRun i (runs i))
      have hEq : (runs i).trace = _ := congrArg Prod.fst (Option.some.inj ((runs i).h_trace.symm.trans hTr))
      rw [hEq]
      exact masked_events_sum (Kernel.threadIdOf i) r.dQ
        (fun idx => decide (qStart * M + idx.1.val < S_q))
        (dQBlockContributionCausalBoundary qStart Q K V dO LSE scale (tokenOf i))
        (dQCausalBoundary_zero_of_oob qStart Q K V dO LSE scale (tokenOf i)) a
    · intro i a
      have hRB := (fa1BackwardAtomicDQCausalBoundaryKernel_tailStores_readback_from_preAtomic
        r.q r.k r.v r.dO r.lse r.dQ r.dK r.dV scale (sPre (tokenOf i)) (runs i).final
        Q K V dO LSE qStart (tokenOf i) (hPtrs _) (hMask _) (hVal _) (hPtrsK _) (hPtrsV _)
        (hValK _) (hValV _) (hTailRun i (runs i)) hdKdV).1 a
      simpa [observeTileAt, blockOff] using hRB
    · intro i a
      have hRB := (fa1BackwardAtomicDQCausalBoundaryKernel_tailStores_readback_from_preAtomic
        r.q r.k r.v r.dO r.lse r.dQ r.dK r.dV scale (sPre (tokenOf i)) (runs i).final
        Q K V dO LSE qStart (tokenOf i) (hPtrs _) (hMask _) (hVal _) (hPtrsK _) (hPtrsV _)
        (hValK _) (hValV _) (hTailRun i (runs i)) hdKdV).2 a
      simpa [observeTileAt, blockOff] using hRB
    · intro i j a hne
      have hPreMem : (sPre (tokenOf j)).mem = (s.withGridIndex j).mem :=
        storeFree_stepStmts_mem _ _ _
          (by simp [fa1BackwardAtomicDQCausalBoundaryKernel, storeFree]) (hPre j)
      have hTail' := hTailRun j (runs j)
      rw [hDrop] at hTail'
      have hFrame := tail_write_frame r "k_block_ptrs" "v_block_ptrs" (tokenOf j).val
        (sPre (tokenOf j)) (runs j).final (hPtrsK _) (hPtrsV _) hTail'
      have hDiff : tokenOf j ≠ tokenOf i := fun e => hne ((gridEquiv N).injective e)
      have hNotIn : ∀ reg, reg ≠ r.dQ → ¬ writes r B D (tokenOf j).val (reg, blockOff B D (tokenOf i).val a) := by
        intro reg hreg
        rintro (h1 | ⟨_, b, same⟩)
        · exact hreg h1
        · exact hDiff (Fin.ext (unique_block (B := B) (D := D) a b same).symm)
      constructor
      · have := hFrame r.dK (blockOff B D (tokenOf i).val a) (hNotIn r.dK hDQK)
        rw [hPreMem] at this; exact this.symm
      · have := hFrame r.dV (blockOff B D (tokenOf i).val a) (hNotIn r.dV hDQV)
        rw [hPreMem] at this; exact this.symm

/-- Concrete event-level query-boundary D-tail backward correctness (row 153)
for `fa1BackwardAtomicDQBoundaryDKernel`. -/
theorem boundaryD_kernel_correct
    {S_q D Bd M B N : Nat} (r : Regions) (qStart : Nat) (scale : ℝ) (s : BlockState)
    (Q : TileIndex [S_q, D] → ℝ) (K V : TileIndex [B * N, D] → ℝ)
    (dO : TileIndex [S_q, D] → ℝ) (LSE : Fin S_q → ℝ)
    (sPre : Fin N → BlockState)
    (hPre : ∀ i : GridIndex (tokenGrid N),
      stepStmts
        ((fa1BackwardAtomicDQBoundaryDKernel r.q r.k r.v r.dO r.lse r.dQ r.dK r.dV
          S_q M D Bd B N qStart scale).toAlgKernel.body.take 40)
        (s.withGridIndex i) = some (sPre (tokenOf i)))
    (hPtrs : ∀ b : Fin N, (sPre b).regs .nat [M, Bd] "dq_ptrs" =
      some (⟨Offset.rowMajor2D (rows := M) (cols := Bd) 0 Bd⟩ : Tile .nat [M, Bd]))
    (hMask : ∀ b : Fin N, (sPre b).regs .bool [M, Bd] "qd_mask" =
      some ({ data := fun idx : TileIndex [M, Bd] =>
        decide (qStart * M + idx.1.val < S_q ∧ idx.2.1.val < D) } : Tile .bool [M, Bd]))
    (hVal : ∀ b : Fin N, (sPre b).regs .real [M, Bd] "dQ_part" =
      some (Tile.ofReal (dQBlockContributionBoundaryD qStart Q K V dO LSE scale b)))
    (hPtrsK : ∀ b : Fin N, (sPre b).regs .nat [B, Bd] "k_block_out" =
      some (⟨Offset.rowMajor2D (rows := B) (cols := Bd) (b.val * B * Bd) Bd⟩ : Tile .nat [B, Bd]))
    (hPtrsV : ∀ b : Fin N, (sPre b).regs .nat [B, Bd] "v_block_out" =
      some (⟨Offset.rowMajor2D (rows := B) (cols := Bd) (b.val * B * Bd) Bd⟩ : Tile .nat [B, Bd]))
    (hValK : ∀ b : Fin N, (sPre b).regs .real [B, Bd] "dK_block" =
      some (Tile.ofReal fun idx : TileIndex [B, Bd] =>
        (attentionBackwardRealBoundaryD (M := M) (Bd := Bd) qStart Q K V dO LSE scale).dK
          (StreamingAccumulator.blockIndex B N b.val b.isLt idx.1, idx.2.1, PUnit.unit)))
    (hValV : ∀ b : Fin N, (sPre b).regs .real [B, Bd] "dV_block" =
      some (Tile.ofReal fun idx : TileIndex [B, Bd] =>
        (attentionBackwardRealBoundaryD (M := M) (Bd := Bd) qStart Q K V dO LSE scale).dV
          (StreamingAccumulator.blockIndex B N b.val b.isLt idx.1, idx.2.1, PUnit.unit)))
    (hDQK : r.dK ≠ r.dQ) (hDQV : r.dV ≠ r.dQ) (hdKdV : r.dK ≠ r.dV)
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
  have hDrop : k.body.drop 40 = _ :=
    fa1BackwardAtomicDQBoundaryDKernel_drop40 r.q r.k r.v r.dO r.lse r.dQ r.dK r.dV
      S_q M D Bd B N qStart scale
  have hTailRun : ∀ (i : GridIndex (tokenGrid N)) (run : Kernel.ProgramRun k (tokenGrid N) s i),
      stepStmts (k.body.drop 40) (sPre (tokenOf i)) = some run.final := by
    intro i run
    have hExec := run.h_exec
    change stepStmts k.body (s.withGridIndex i) = some run.final at hExec
    rw [← List.take_append_drop 40 k.body, stepStmts.append_some (hPre i)] at hExec
    exact hExec
  refine ⟨fun i => ?_, fun runs => ?_⟩
  · obtain ⟨final, hTail⟩ := tail_step_exists r.dQ r.dK r.dV "k_block_out" "v_block_out"
      (sPre (tokenOf i)) (hPtrs _) (hMask _) (hVal _) (hPtrsK _) (hPtrsV _) (hValK _) (hValV _)
    have hTail' : stepStmts (k.body.drop 40) (sPre (tokenOf i)) = some final := by
      rw [hDrop]; exact hTail
    have hTr := fa1BackwardAtomicDQBoundaryDKernel_statefulTrace_blockContribution
      r.q r.k r.v r.dO r.lse r.dQ r.dK r.dV scale (Kernel.threadIdOf i)
      (s.withGridIndex i) (sPre (tokenOf i)) final Q K V dO LSE qStart (tokenOf i)
      (hPre i) (hPtrs _) (hVal _) (hMask _) hTail'
    exact ⟨⟨_, final, hTr⟩⟩
  · apply generic_boundaryD_backward_all_schedules qStart scale Q K V dO LSE runs zero
    · intro i a
      have hTr := fa1BackwardAtomicDQBoundaryDKernel_statefulTrace_blockContribution
        r.q r.k r.v r.dO r.lse r.dQ r.dK r.dV scale (Kernel.threadIdOf i)
        (s.withGridIndex i) (sPre (tokenOf i)) (runs i).final Q K V dO LSE qStart (tokenOf i)
        (hPre i) (hPtrs _) (hVal _) (hMask _) (hTailRun i (runs i))
      have hEq : (runs i).trace = _ := congrArg Prod.fst (Option.some.inj ((runs i).h_trace.symm.trans hTr))
      rw [hEq]
      exact masked_events_sum (Kernel.threadIdOf i) r.dQ
        (fun idx => decide (qStart * M + idx.1.val < S_q ∧ idx.2.1.val < D))
        (dQBlockContributionBoundaryD qStart Q K V dO LSE scale (tokenOf i))
        (dQBoundaryD_zero_of_oob qStart Q K V dO LSE scale (tokenOf i)) a
    · intro i a
      have hRB := (fa1BackwardAtomicDQBoundaryDKernel_tailStores_readback_from_preAtomic
        r.q r.k r.v r.dO r.lse r.dQ r.dK r.dV scale (sPre (tokenOf i)) (runs i).final
        Q K V dO LSE qStart (tokenOf i) (hPtrs _) (hMask _) (hVal _) (hPtrsK _) (hPtrsV _)
        (hValK _) (hValV _) (hTailRun i (runs i)) hdKdV).1 a
      simpa [observeTileAt, blockOff] using hRB
    · intro i a
      have hRB := (fa1BackwardAtomicDQBoundaryDKernel_tailStores_readback_from_preAtomic
        r.q r.k r.v r.dO r.lse r.dQ r.dK r.dV scale (sPre (tokenOf i)) (runs i).final
        Q K V dO LSE qStart (tokenOf i) (hPtrs _) (hMask _) (hVal _) (hPtrsK _) (hPtrsV _)
        (hValK _) (hValV _) (hTailRun i (runs i)) hdKdV).2 a
      simpa [observeTileAt, blockOff] using hRB
    · intro i j a hne
      have hPreMem : (sPre (tokenOf j)).mem = (s.withGridIndex j).mem :=
        storeFree_stepStmts_mem _ _ _
          (by simp [fa1BackwardAtomicDQBoundaryDKernel, storeFree]) (hPre j)
      have hTail' := hTailRun j (runs j)
      rw [hDrop] at hTail'
      have hFrame := tail_write_frame r "k_block_out" "v_block_out" (tokenOf j).val
        (sPre (tokenOf j)) (runs j).final (hPtrsK _) (hPtrsV _) hTail'
      have hDiff : tokenOf j ≠ tokenOf i := fun e => hne ((gridEquiv N).injective e)
      have hNotIn : ∀ reg, reg ≠ r.dQ → ¬ writes r B Bd (tokenOf j).val (reg, blockOff B Bd (tokenOf i).val a) := by
        intro reg hreg
        rintro (h1 | ⟨_, b, same⟩)
        · exact hreg h1
        · exact hDiff (Fin.ext (unique_block (B := B) (D := Bd) a b same).symm)
      constructor
      · have := hFrame r.dK (blockOff B Bd (tokenOf i).val a) (hNotIn r.dK hDQK)
        rw [hPreMem] at this; exact this.symm
      · have := hFrame r.dV (blockOff B Bd (tokenOf i).val a) (hNotIn r.dV hDQV)
        rw [hPreMem] at this; exact this.symm

/-- Concrete event-level causal query-boundary D-tail backward correctness
(row 155) for `fa1BackwardAtomicDQCausalBoundaryDKernel`. -/
theorem causalBoundaryD_kernel_correct
    {S_q D Bd M B N : Nat} (r : Regions) (qStart : Nat) (scale : ℝ) (s : BlockState)
    (Q : TileIndex [S_q, D] → ℝ) (K V : TileIndex [B * N, D] → ℝ)
    (dO : TileIndex [S_q, D] → ℝ) (LSE : Fin S_q → ℝ)
    (sPre : Fin N → BlockState)
    (hPre : ∀ i : GridIndex (tokenGrid N),
      stepStmts
        ((fa1BackwardAtomicDQCausalBoundaryDKernel r.q r.k r.v r.dO r.lse r.dQ r.dK r.dV
          S_q M D Bd B N qStart scale).toAlgKernel.body.take 44)
        (s.withGridIndex i) = some (sPre (tokenOf i)))
    (hPtrs : ∀ b : Fin N, (sPre b).regs .nat [M, Bd] "dq_ptrs" =
      some (⟨Offset.rowMajor2D (rows := M) (cols := Bd) 0 Bd⟩ : Tile .nat [M, Bd]))
    (hMask : ∀ b : Fin N, (sPre b).regs .bool [M, Bd] "qd_mask" =
      some ({ data := fun idx : TileIndex [M, Bd] =>
        decide (qStart * M + idx.1.val < S_q ∧ idx.2.1.val < D) } : Tile .bool [M, Bd]))
    (hVal : ∀ b : Fin N, (sPre b).regs .real [M, Bd] "dQ_part" =
      some (Tile.ofReal (dQBlockContributionCausalBoundaryD qStart Q K V dO LSE scale b)))
    (hPtrsK : ∀ b : Fin N, (sPre b).regs .nat [B, Bd] "k_block_out" =
      some (⟨Offset.rowMajor2D (rows := B) (cols := Bd) (b.val * B * Bd) Bd⟩ : Tile .nat [B, Bd]))
    (hPtrsV : ∀ b : Fin N, (sPre b).regs .nat [B, Bd] "v_block_out" =
      some (⟨Offset.rowMajor2D (rows := B) (cols := Bd) (b.val * B * Bd) Bd⟩ : Tile .nat [B, Bd]))
    (hValK : ∀ b : Fin N, (sPre b).regs .real [B, Bd] "dK_block" =
      some (Tile.ofReal fun idx : TileIndex [B, Bd] =>
        (attentionBackwardRealCausalBoundaryD (M := M) (Bd := Bd) qStart Q K V dO LSE scale).dK
          (StreamingAccumulator.blockIndex B N b.val b.isLt idx.1, idx.2.1, PUnit.unit)))
    (hValV : ∀ b : Fin N, (sPre b).regs .real [B, Bd] "dV_block" =
      some (Tile.ofReal fun idx : TileIndex [B, Bd] =>
        (attentionBackwardRealCausalBoundaryD (M := M) (Bd := Bd) qStart Q K V dO LSE scale).dV
          (StreamingAccumulator.blockIndex B N b.val b.isLt idx.1, idx.2.1, PUnit.unit)))
    (hDQK : r.dK ≠ r.dQ) (hDQV : r.dV ≠ r.dQ) (hdKdV : r.dK ≠ r.dV)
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
  have hDrop : k.body.drop 44 = _ :=
    fa1BackwardAtomicDQCausalBoundaryDKernel_drop44 r.q r.k r.v r.dO r.lse r.dQ r.dK r.dV
      S_q M D Bd B N qStart scale
  have hTailRun : ∀ (i : GridIndex (tokenGrid N)) (run : Kernel.ProgramRun k (tokenGrid N) s i),
      stepStmts (k.body.drop 44) (sPre (tokenOf i)) = some run.final := by
    intro i run
    have hExec := run.h_exec
    change stepStmts k.body (s.withGridIndex i) = some run.final at hExec
    rw [← List.take_append_drop 44 k.body, stepStmts.append_some (hPre i)] at hExec
    exact hExec
  refine ⟨fun i => ?_, fun runs => ?_⟩
  · obtain ⟨final, hTail⟩ := tail_step_exists r.dQ r.dK r.dV "k_block_out" "v_block_out"
      (sPre (tokenOf i)) (hPtrs _) (hMask _) (hVal _) (hPtrsK _) (hPtrsV _) (hValK _) (hValV _)
    have hTail' : stepStmts (k.body.drop 44) (sPre (tokenOf i)) = some final := by
      rw [hDrop]; exact hTail
    have hTr := fa1BackwardAtomicDQCausalBoundaryDKernel_statefulTrace_blockContribution
      r.q r.k r.v r.dO r.lse r.dQ r.dK r.dV scale (Kernel.threadIdOf i)
      (s.withGridIndex i) (sPre (tokenOf i)) final Q K V dO LSE qStart (tokenOf i)
      (hPre i) (hPtrs _) (hVal _) (hMask _) hTail'
    exact ⟨⟨_, final, hTr⟩⟩
  · apply generic_causalBoundaryD_backward_all_schedules qStart scale Q K V dO LSE runs zero
    · intro i a
      have hTr := fa1BackwardAtomicDQCausalBoundaryDKernel_statefulTrace_blockContribution
        r.q r.k r.v r.dO r.lse r.dQ r.dK r.dV scale (Kernel.threadIdOf i)
        (s.withGridIndex i) (sPre (tokenOf i)) (runs i).final Q K V dO LSE qStart (tokenOf i)
        (hPre i) (hPtrs _) (hVal _) (hMask _) (hTailRun i (runs i))
      have hEq : (runs i).trace = _ := congrArg Prod.fst (Option.some.inj ((runs i).h_trace.symm.trans hTr))
      rw [hEq]
      exact masked_events_sum (Kernel.threadIdOf i) r.dQ
        (fun idx => decide (qStart * M + idx.1.val < S_q ∧ idx.2.1.val < D))
        (dQBlockContributionCausalBoundaryD qStart Q K V dO LSE scale (tokenOf i))
        (dQCausalBoundaryD_zero_of_oob qStart Q K V dO LSE scale (tokenOf i)) a
    · intro i a
      have hRB := (fa1BackwardAtomicDQCausalBoundaryDKernel_tailStores_readback_from_preAtomic
        r.q r.k r.v r.dO r.lse r.dQ r.dK r.dV scale (sPre (tokenOf i)) (runs i).final
        Q K V dO LSE qStart (tokenOf i) (hPtrs _) (hMask _) (hVal _) (hPtrsK _) (hPtrsV _)
        (hValK _) (hValV _) (hTailRun i (runs i)) hdKdV).1 a
      simpa [observeTileAt, blockOff] using hRB
    · intro i a
      have hRB := (fa1BackwardAtomicDQCausalBoundaryDKernel_tailStores_readback_from_preAtomic
        r.q r.k r.v r.dO r.lse r.dQ r.dK r.dV scale (sPre (tokenOf i)) (runs i).final
        Q K V dO LSE qStart (tokenOf i) (hPtrs _) (hMask _) (hVal _) (hPtrsK _) (hPtrsV _)
        (hValK _) (hValV _) (hTailRun i (runs i)) hdKdV).2 a
      simpa [observeTileAt, blockOff] using hRB
    · intro i j a hne
      have hPreMem : (sPre (tokenOf j)).mem = (s.withGridIndex j).mem :=
        storeFree_stepStmts_mem _ _ _
          (by simp [fa1BackwardAtomicDQCausalBoundaryDKernel, storeFree]) (hPre j)
      have hTail' := hTailRun j (runs j)
      rw [hDrop] at hTail'
      have hFrame := tail_write_frame r "k_block_out" "v_block_out" (tokenOf j).val
        (sPre (tokenOf j)) (runs j).final (hPtrsK _) (hPtrsV _) hTail'
      have hDiff : tokenOf j ≠ tokenOf i := fun e => hne ((gridEquiv N).injective e)
      have hNotIn : ∀ reg, reg ≠ r.dQ → ¬ writes r B Bd (tokenOf j).val (reg, blockOff B Bd (tokenOf i).val a) := by
        intro reg hreg
        rintro (h1 | ⟨_, b, same⟩)
        · exact hreg h1
        · exact hDiff (Fin.ext (unique_block (B := B) (D := Bd) a b same).symm)
      constructor
      · have := hFrame r.dK (blockOff B Bd (tokenOf i).val a) (hNotIn r.dK hDQK)
        rw [hPreMem] at this; exact this.symm
      · have := hFrame r.dV (blockOff B Bd (tokenOf i).val a) (hNotIn r.dV hDQV)
        rw [hPreMem] at this; exact this.symm

/-! ## Concrete non-vacuous nonzero boundary instance + negative check (row 149) -/

private def bRegions : Regions := ⟨"Q", "K", "V", "dO", "LSE", "dQ", "dK", "dV"⟩
private def bQ : TileIndex [1, 1] → ℝ := fun _ => 1
private def bKV : TileIndex [1 * 2, 1] → ℝ := fun a => if a.1.val = 0 then 0 else 1
private noncomputable def bLSE : Fin 1 → ℝ := fun _ => Real.log (1 + Real.exp 1)
private def bRow0 : TileIndex [2, 1] := (⟨0, by decide⟩, ⟨0, by decide⟩, PUnit.unit)
private def bRow1 : TileIndex [2, 1] := (⟨1, by decide⟩, ⟨0, by decide⟩, PUnit.unit)

private noncomputable def bInit : BlockState where
  mem r o :=
    if r = "Q" ∨ r = "dO" then MemCell.real 1
    else if r = "K" ∨ r = "V" then MemCell.real (if o = 0 then 0 else 1)
    else if r = "LSE" then MemCell.real (Real.log (1 + Real.exp 1))
    else MemCell.real 0
  regs _ _ _ := none
  pids _ := 0
  numPids _ := 1
  undef _ _ := 0

private noncomputable def bKernel : Kernel :=
  (fa1BackwardAtomicDQBoundaryKernel "Q" "K" "V" "dO" "LSE" "dQ" "dK" "dV"
    1 2 1 1 2 0 1).toAlgKernel

private theorem bInit_zero (a : TileIndex [2, 1]) : bInit.readMem "dQ" (rowOff a) = 0 := rfl

private noncomputable def bPreState (b : Fin 2) : BlockState :=
  (stepStmts (bKernel.body.take 36) (bInit.withGridIndex ((gridEquiv 2).symm b))).getD bInit

set_option maxHeartbeats 2000000 in
set_option linter.unusedSimpArgs false in
private theorem bPrefix_eval (b : Fin 2) :
    stepStmts (bKernel.body.take 36) (bInit.withGridIndex ((gridEquiv 2).symm b)) = some (bPreState b) ∧
    (bPreState b).regs .nat [2, 1] "dq_ptrs" =
      some (⟨Offset.rowMajor2D (rows := 2) (cols := 1) 0 1⟩ : Tile .nat [2, 1]) ∧
    (bPreState b).regs .bool [2, 1] "qd_mask" =
      some ({ data := fun idx : TileIndex [2, 1] => decide (0 * 2 + idx.1.val < 1) } : Tile .bool [2, 1]) ∧
    (bPreState b).regs .real [2, 1] "dQ_part" =
      some (Tile.ofReal (dQBlockContributionBoundary (M := 2) 0 bQ bKV bKV bQ bLSE 1 b)) ∧
    (bPreState b).regs .nat [1, 1] "k_block_ptrs" =
      some (⟨Offset.rowMajor2D (rows := 1) (cols := 1) (b.val * 1 * 1) 1⟩ : Tile .nat [1, 1]) ∧
    (bPreState b).regs .nat [1, 1] "v_block_ptrs" =
      some (⟨Offset.rowMajor2D (rows := 1) (cols := 1) (b.val * 1 * 1) 1⟩ : Tile .nat [1, 1]) ∧
    (bPreState b).regs .real [1, 1] "dK_block" =
      some (Tile.ofReal fun idx : TileIndex [1, 1] =>
        (attentionBackwardRealBoundary (M := 2) 0 bQ bKV bKV bQ bLSE 1).dK
          (StreamingAccumulator.blockIndex 1 2 b.val b.isLt idx.1, idx.2.1, PUnit.unit)) ∧
    (bPreState b).regs .real [1, 1] "dV_block" =
      some (Tile.ofReal fun idx : TileIndex [1, 1] =>
        (attentionBackwardRealBoundary (M := 2) 0 bQ bKV bKV bQ bLSE 1).dV
          (StreamingAccumulator.blockIndex 1 2 b.val b.isLt idx.1, idx.2.1, PUnit.unit)) := by
  have hpos : (0 : ℝ) < 1 + Real.exp 1 := by positivity
  have hexp_lse : Real.exp (Real.log (1 + Real.exp 1)) = 1 + Real.exp 1 := Real.exp_log hpos
  have hexp_sub0 : Real.exp (0 - Real.log (1 + Real.exp 1)) = 1 / (1 + Real.exp 1) := by
    rw [zero_sub, Real.exp_neg, hexp_lse, one_div]
  have hexp_sub1 : Real.exp (1 - Real.log (1 + Real.exp 1)) = Real.exp 1 / (1 + Real.exp 1) := by
    rw [Real.exp_sub, hexp_lse]
  have hsome_add : ∀ a b : ℝ,
      (@HAdd.hAdd (WithBot ℝ) (WithBot ℝ) (WithBot ℝ) _ (some a) (some b)) = some (a + b) :=
    fun _ _ => rfl
  have hnsmul : ∀ (n : ℕ) (a : ℝ),
      (@HSMul.hSMul ℕ (WithBot ℝ) (WithBot ℝ) _ n (some a)) = some (n • a) := by
    intro n a
    change n • ((a : ℝ) : WithBot ℝ) = ((n • a : ℝ) : WithBot ℝ)
    exact (WithBot.coe_nsmul a n).symm
  have hite_wb : ∀ {p : Prop} [Decidable p] (a b : ℝ),
      (@ite (WithBot ℝ) p _ (some a) (some b)) = some (if p then a else b) := by
    intro p _ a b; split_ifs <;> rfl
  have hite_opt : ∀ {p : Prop} [Decidable p] (a b : ℝ),
      (@ite (Option ℝ) p _ (some a) (some b)) = some (if p then a else b) := by
    intro p _ a b; split_ifs <;> rfl
  fin_cases b
  all_goals
    simp [bPreState, bKernel, fa1BackwardAtomicDQBoundaryKernel, ComputeKernel.toAlgKernel,
      bInit, BlockState.withGridIndex, gridEquiv, tokenGrid, GridIndex.toPids, stepStmts, stepStmt,
      evalOp, Option.bind, BlockState.setReg, BlockState.readMem,
      Offset.rowMajor2D, Offset.strided, TileShape.dropInsertedIndex, TileShape.insertAxisIndex,
      NumericDType.add, NumericDType.mul, NumericDType.sub, Tile.bop, Tile.uop,
      Tile.dot, Tile.transpose, Tile.expandDim, Tile.reduceSumDrop, Tile.ofReal,
      Tile.vec, -Tile.scalar_eta, Tile.scalar]
    repeat unfold evalOp
    simp [Option.bind, BlockState.setReg, BlockState.readMem, GridIndex.toPids,
      Offset.rowMajor2D, Offset.strided, TileShape.dropInsertedIndex, TileShape.insertAxisIndex,
      NumericDType.add, NumericDType.mul, NumericDType.sub, Tile.bop, Tile.uop,
      Tile.dot, Tile.transpose, Tile.expandDim, Tile.reduceSumDrop, Tile.ofReal,
      Tile.vec, -Tile.scalar_eta, Tile.scalar]
    refine ⟨?_, ?_, ?_, ?_⟩
    · funext ⟨i, j, ⟨⟩⟩; fin_cases i <;> fin_cases j <;> rfl
    · funext ⟨i, j, ⟨⟩⟩
      fin_cases i <;> fin_cases j <;>
        (simp [dQBlockContributionBoundary, dQBlockContributionMasked, dSMasked,
          rowCorrectionMasked, probabilityMasked, probability, dP, StreamingAccumulator.scaledScore,
          queryBoundaryVisible, boundaryQBlock, boundaryDOBlock, boundaryLSEBlock,
          StreamingAccumulator.blockIndex, bQ, bKV, bLSE,
          WithBot.realExp, Option.map₂, Option.map, hite_wb, hite_opt,
          WithBot.sum_someTerm_eq_some, hsome_add, hnsmul, Fin.sum_univ_two,
          hexp_sub0, hexp_sub1];
         try (left; exact (Fin.sum_univ_two _).trans (by simp [hexp_sub1])))
    · funext ⟨i, j, ⟨⟩⟩
      fin_cases i; fin_cases j
      simp [attentionBackwardRealBoundary, attentionBackwardRealMasked, dSMasked,
        rowCorrectionMasked, probabilityMasked, probability, dP, StreamingAccumulator.scaledScore,
        queryBoundaryVisible, boundaryQBlock, boundaryDOBlock, boundaryLSEBlock,
        StreamingAccumulator.blockIndex, bQ, bKV, bLSE,
        WithBot.realExp, Option.map₂, Option.map, hite_wb, hite_opt,
        WithBot.sum_someTerm_eq_some, hsome_add, hnsmul, Fin.sum_univ_two,
        hexp_sub0, hexp_sub1]
      try (congr 1; congr 1; congr 1; exact (Fin.sum_univ_two _).trans (by simp [hexp_sub1]))
    · funext ⟨i, j, ⟨⟩⟩
      fin_cases i; fin_cases j
      simp [attentionBackwardRealBoundary, attentionBackwardRealMasked, dSMasked,
        rowCorrectionMasked, probabilityMasked, probability, dP, StreamingAccumulator.scaledScore,
        queryBoundaryVisible, boundaryQBlock, boundaryDOBlock, boundaryLSEBlock,
        StreamingAccumulator.blockIndex, bQ, bKV, bLSE,
        WithBot.realExp, Option.map₂, Option.map, hite_wb, hite_opt,
        WithBot.sum_someTerm_eq_some, hsome_add, hnsmul, Fin.sum_univ_two,
        hexp_sub0, hexp_sub1]

/-- Non-vacuous nonzero boundary instance (`S_q = 1, M = 2, D = 1, Bk = 1,
N = 2, qStart = 0`) executing all 39 statements of
`fa1BackwardAtomicDQBoundaryKernel` from `bInit`: active row 0 accumulates the
strictly positive gradient `exp 1 / (1 + exp 1)^2`, while out-of-bounds row 1
is masked to `0`. -/
theorem boundary_nonzero_instance :
    ∃ runs : (i : GridIndex (tokenGrid 2)) → Kernel.ProgramRun bKernel (tokenGrid 2) bInit i,
      0 < (allEvents runs).atomicAddRealSum ("dQ", rowOff bRow0) ∧
      (∀ tr : Trace, tr.Perm (allEvents runs) →
        tr.atomicAddRealSum ("dQ", rowOff bRow0) = Real.exp 1 / (1 + Real.exp 1) ^ 2 ∧
        tr.atomicAddRealSum ("dQ", rowOff bRow1) = 0) := by
  classical
  have hPre : ∀ i : GridIndex (tokenGrid 2),
      stepStmts (bKernel.body.take 36) (bInit.withGridIndex i) = some (bPreState (tokenOf i)) := by
    intro i
    have hi : (gridEquiv 2).symm (tokenOf i) = i := (gridEquiv 2).symm_apply_apply i
    simpa [hi] using (bPrefix_eval (tokenOf i)).1
  have hMain := boundary_kernel_correct bRegions 0 1 bInit bQ bKV bKV bQ bLSE bPreState
    hPre (fun b => (bPrefix_eval b).2.1) (fun b => (bPrefix_eval b).2.2.1)
    (fun b => (bPrefix_eval b).2.2.2.1) (fun b => (bPrefix_eval b).2.2.2.2.1)
    (fun b => (bPrefix_eval b).2.2.2.2.2.1) (fun b => (bPrefix_eval b).2.2.2.2.2.2.1)
    (fun b => (bPrefix_eval b).2.2.2.2.2.2.2)
    (by decide) (by decide) (by decide) bInit_zero
  let runs := fun i => Classical.choice (hMain.1 i)
  have hpos : (0 : ℝ) < 1 + Real.exp 1 := by positivity
  have hexp_sub0 : Real.exp (0 - Real.log (1 + Real.exp 1)) = 1 / (1 + Real.exp 1) := by
    rw [zero_sub, Real.exp_neg, Real.exp_log hpos, one_div]
  have hexp_sub1 : Real.exp (1 - Real.log (1 + Real.exp 1)) = Real.exp 1 / (1 + Real.exp 1) := by
    rw [Real.exp_sub, Real.exp_log hpos]
  have hRow0Eq : (attentionBackwardRealBoundary (M := 2) 0 bQ bKV bKV bQ bLSE 1).dQ bRow0 =
      Real.exp 1 / (1 + Real.exp 1) ^ 2 := by
    simp [attentionBackwardRealBoundary, attentionBackwardRealMasked, dSMasked,
      rowCorrectionMasked, probabilityMasked, probability, dP, StreamingAccumulator.scaledScore,
      queryBoundaryVisible, boundaryQBlock, boundaryDOBlock, boundaryLSEBlock,
      bQ, bKV, bLSE, bRow0, Fin.sum_univ_two, hexp_sub1]
    field_simp; ring
  have hRow1Eq : (attentionBackwardRealBoundary (M := 2) 0 bQ bKV bKV bQ bLSE 1).dQ bRow1 = 0 := by
    simp [attentionBackwardRealBoundary, attentionBackwardRealMasked, dSMasked,
      probabilityMasked, queryBoundaryVisible, bRow1]
  refine ⟨runs, ?_, fun tr hperm => ?_⟩
  · have h0 := (hMain.2 runs).1 (allEvents runs) (List.Perm.refl _) bRow0
    have hz : bInit.readMem bRegions.dQ (rowOff bRow0) = 0 := bInit_zero bRow0
    rw [hz, zero_add, hRow0Eq] at h0
    change 0 < (allEvents runs).atomicAddRealSum (bRegions.dQ, rowOff bRow0)
    rw [h0]; positivity
  · have h0 := (hMain.2 runs).1 tr hperm bRow0
    have h1 := (hMain.2 runs).1 tr hperm bRow1
    dsimp only [bRegions] at h0 h1
    rw [bInit_zero bRow0, zero_add, hRow0Eq] at h0
    rw [bInit_zero bRow1, zero_add, hRow1Eq] at h1
    exact ⟨h0, h1⟩

/-- Negative check for row 149: dropping KV block 1's events from the concrete
boundary instance leaves `0 ≠ exp 1 / (1 + exp 1)^2` at active row 0. -/
theorem boundary_skip_last_block
    (runs : (i : GridIndex (tokenGrid 2)) → Kernel.ProgramRun bKernel (tokenGrid 2) bInit i) :
    (runs ((gridEquiv 2).symm 0)).trace.atomicAddRealSum ("dQ", rowOff bRow0) = 0 ∧
    (runs ((gridEquiv 2).symm 1)).trace.atomicAddRealSum ("dQ", rowOff bRow0) =
      Real.exp 1 / (1 + Real.exp 1) ^ 2 := by
  have hBlockSum : ∀ b : Fin 2,
      (runs ((gridEquiv 2).symm b)).trace.atomicAddRealSum ("dQ", rowOff bRow0) =
        dQBlockContributionBoundary (M := 2) 0 bQ bKV bKV bQ bLSE 1 b bRow0 := by
    intro b
    let i := (gridEquiv 2).symm b
    have hExec := (runs i).h_exec
    change stepStmts bKernel.body (bInit.withGridIndex i) = some (runs i).final at hExec
    rw [← List.take_append_drop 36 bKernel.body, stepStmts.append_some (bPrefix_eval b).1] at hExec
    have hTr := fa1BackwardAtomicDQBoundaryKernel_statefulTrace_blockContribution
      "Q" "K" "V" "dO" "LSE" "dQ" "dK" "dV" 1 (Kernel.threadIdOf i)
      (bInit.withGridIndex i) (bPreState b) (runs i).final bQ bKV bKV bQ bLSE 0 b
      (bPrefix_eval b).1 (bPrefix_eval b).2.1 (bPrefix_eval b).2.2.2.1 (bPrefix_eval b).2.2.1 hExec
    have hEq : (runs i).trace =
        ((TileShape.allIndices [2, 1]).filterMap fun idx =>
          if decide (0 * 2 + idx.1.val < 1) then
            some (Stmt.atomicTraceEvent (Kernel.threadIdOf i) "dQ" (rowOff idx) .real
              (some (dQBlockContributionBoundary (M := 2) 0 bQ bKV bKV bQ bLSE 1 b idx)))
          else none) :=
      congrArg Prod.fst (Option.some.inj ((runs i).h_trace.symm.trans hTr))
    change (runs i).trace.atomicAddRealSum ("dQ", rowOff bRow0) = _
    rw [hEq]
    exact masked_events_sum (Kernel.threadIdOf i) "dQ"
      (fun idx => decide (0 * 2 + idx.1.val < 1))
      (dQBlockContributionBoundary (M := 2) 0 bQ bKV bKV bQ bLSE 1 b)
      (dQBoundary_zero_of_oob 0 bQ bKV bKV bQ bLSE 1 b) bRow0
  have hpos : (0 : ℝ) < 1 + Real.exp 1 := by positivity
  have hexp_sub0 : Real.exp (0 - Real.log (1 + Real.exp 1)) = 1 / (1 + Real.exp 1) := by
    rw [zero_sub, Real.exp_neg, Real.exp_log hpos, one_div]
  have hexp_sub1 : Real.exp (1 - Real.log (1 + Real.exp 1)) = Real.exp 1 / (1 + Real.exp 1) := by
    rw [Real.exp_sub, Real.exp_log hpos]
  constructor
  · rw [hBlockSum 0]
    simp [dQBlockContributionBoundary, dQBlockContributionMasked, dSMasked,
      probabilityMasked, queryBoundaryVisible, StreamingAccumulator.blockIndex, bKV, bRow0]
  · rw [hBlockSum 1]
    simp [dQBlockContributionBoundary, dQBlockContributionMasked, dSMasked,
      rowCorrectionMasked, probabilityMasked, probability, dP, StreamingAccumulator.scaledScore,
      queryBoundaryVisible, boundaryQBlock, boundaryDOBlock, boundaryLSEBlock,
      StreamingAccumulator.blockIndex, bQ, bKV, bLSE, bRow0, Fin.sum_univ_two, hexp_sub1]
    field_simp; ring

/-! ## Concrete nonzero satisfying instances for rows 151, 153 (`Bd > D`), 155 (`Bd > D`) -/

private def onesQ : TileIndex [1, 1] → ℝ := fun _ => 1
private def onesKV : TileIndex [1 * 2, 1] → ℝ := fun _ => 1
private def zeroLSE : Fin 1 → ℝ := fun _ => 0

private def onesInit : BlockState where
  mem r _ :=
    if r = "Q" ∨ r = "K" ∨ r = "V" ∨ r = "dO" then MemCell.real 1
    else MemCell.real 0
  regs _ _ _ := none
  pids _ := 0
  numPids _ := 1
  undef _ _ := 0

private theorem onesInit_zero {C : Nat} (a : TileIndex [2, C]) :
    onesInit.readMem "dQ" (rowOff a) = 0 := rfl

private noncomputable def cbKernel : Kernel :=
  (fa1BackwardAtomicDQCausalBoundaryKernel "Q" "K" "V" "dO" "LSE" "dQ" "dK" "dV"
    1 2 1 1 2 0 1).toAlgKernel

private noncomputable def cbPreState (b : Fin 2) : BlockState :=
  (stepStmts (cbKernel.body.take 40) (onesInit.withGridIndex ((gridEquiv 2).symm b))).getD onesInit

set_option maxHeartbeats 2000000 in
set_option linter.unusedSimpArgs false in
private theorem cbPrefix_eval (b : Fin 2) :
    stepStmts (cbKernel.body.take 40) (onesInit.withGridIndex ((gridEquiv 2).symm b)) = some (cbPreState b) ∧
    (cbPreState b).regs .nat [2, 1] "dq_ptrs" =
      some (⟨Offset.rowMajor2D (rows := 2) (cols := 1) 0 1⟩ : Tile .nat [2, 1]) ∧
    (cbPreState b).regs .bool [2, 1] "qd_mask" =
      some ({ data := fun idx : TileIndex [2, 1] => decide (0 * 2 + idx.1.val < 1) } : Tile .bool [2, 1]) ∧
    (cbPreState b).regs .real [2, 1] "dQ_part" =
      some (Tile.ofReal (dQBlockContributionCausalBoundary (M := 2) 0 onesQ onesKV onesKV onesQ zeroLSE 1 b)) ∧
    (cbPreState b).regs .nat [1, 1] "k_block_ptrs" =
      some (⟨Offset.rowMajor2D (rows := 1) (cols := 1) (b.val * 1 * 1) 1⟩ : Tile .nat [1, 1]) ∧
    (cbPreState b).regs .nat [1, 1] "v_block_ptrs" =
      some (⟨Offset.rowMajor2D (rows := 1) (cols := 1) (b.val * 1 * 1) 1⟩ : Tile .nat [1, 1]) ∧
    (cbPreState b).regs .real [1, 1] "dK_block" =
      some (Tile.ofReal fun idx : TileIndex [1, 1] =>
        (attentionBackwardRealCausalBoundary (M := 2) 0 onesQ onesKV onesKV onesQ zeroLSE 1).dK
          (StreamingAccumulator.blockIndex 1 2 b.val b.isLt idx.1, idx.2.1, PUnit.unit)) ∧
    (cbPreState b).regs .real [1, 1] "dV_block" =
      some (Tile.ofReal fun idx : TileIndex [1, 1] =>
        (attentionBackwardRealCausalBoundary (M := 2) 0 onesQ onesKV onesKV onesQ zeroLSE 1).dV
          (StreamingAccumulator.blockIndex 1 2 b.val b.isLt idx.1, idx.2.1, PUnit.unit)) := by
  have hsome_add : ∀ a b : ℝ,
      (@HAdd.hAdd (WithBot ℝ) (WithBot ℝ) (WithBot ℝ) _ (some a) (some b)) = some (a + b) :=
    fun _ _ => rfl
  have hnsmul : ∀ (n : ℕ) (a : ℝ),
      (@HSMul.hSMul ℕ (WithBot ℝ) (WithBot ℝ) _ n (some a)) = some (n • a) := by
    intro n a
    change n • ((a : ℝ) : WithBot ℝ) = ((n • a : ℝ) : WithBot ℝ)
    exact (WithBot.coe_nsmul a n).symm
  have hite_wb : ∀ {p : Prop} [Decidable p] (a b : ℝ),
      (@ite (WithBot ℝ) p _ (some a) (some b)) = some (if p then a else b) := by
    intro p _ a b; split_ifs <;> rfl
  have hite_opt : ∀ {p : Prop} [Decidable p] (a b : ℝ),
      (@ite (Option ℝ) p _ (some a) (some b)) = some (if p then a else b) := by
    intro p _ a b; split_ifs <;> rfl
  have hzero : (0.0 : ℝ) = 0 := by norm_num
  fin_cases b
  all_goals
    simp [cbPreState, cbKernel, fa1BackwardAtomicDQCausalBoundaryKernel, ComputeKernel.toAlgKernel,
      onesInit, BlockState.withGridIndex, gridEquiv, tokenGrid, GridIndex.toPids, stepStmts, stepStmt,
      evalOp, Option.bind, BlockState.setReg, BlockState.readMem,
      Offset.rowMajor2D, Offset.strided, TileShape.dropInsertedIndex, TileShape.insertAxisIndex,
      NumericDType.add, NumericDType.mul, NumericDType.sub, Tile.bop, Tile.uop,
      Tile.dot, Tile.transpose, Tile.expandDim, Tile.reduceSumDrop, Tile.ofReal,
      Tile.vec, -Tile.scalar_eta, Tile.scalar]
    repeat unfold evalOp
    simp [Option.bind, BlockState.setReg, BlockState.readMem, GridIndex.toPids,
      Offset.rowMajor2D, Offset.strided, TileShape.dropInsertedIndex, TileShape.insertAxisIndex,
      NumericDType.add, NumericDType.mul, NumericDType.sub, Tile.bop, Tile.uop,
      Tile.dot, Tile.transpose, Tile.expandDim, Tile.reduceSumDrop, Tile.ofReal,
      Tile.vec, -Tile.scalar_eta, Tile.scalar]
    refine ⟨?_, ?_, ?_, ?_⟩
    · funext ⟨i, j, ⟨⟩⟩; fin_cases i <;> fin_cases j <;> rfl
    · funext ⟨i, j, ⟨⟩⟩
      fin_cases i <;> fin_cases j <;>
        (simp [dQBlockContributionCausalBoundary, dQBlockContributionMasked, dSMasked,
          rowCorrectionMasked, probabilityMasked, probability, dP, StreamingAccumulator.scaledScore,
          queryBoundaryCausalVisible, boundaryQBlock, boundaryDOBlock, boundaryLSEBlock,
          StreamingAccumulator.blockIndex, onesQ, onesKV, zeroLSE,
          WithBot.realExp, Option.map₂, Option.map, hite_wb, hite_opt,
          WithBot.sum_someTerm_eq_some, hsome_add, hnsmul, Fin.sum_univ_two, hzero];
         try (exact (Fin.sum_univ_two _).trans (by simp [hzero])))
    · funext ⟨i, j, ⟨⟩⟩
      fin_cases i; fin_cases j
      simp [attentionBackwardRealCausalBoundary, attentionBackwardRealMasked, dSMasked,
        rowCorrectionMasked, probabilityMasked, probability, dP, StreamingAccumulator.scaledScore,
        queryBoundaryCausalVisible, boundaryQBlock, boundaryDOBlock, boundaryLSEBlock,
        StreamingAccumulator.blockIndex, onesQ, onesKV, zeroLSE,
        WithBot.realExp, Option.map₂, Option.map, hite_wb, hite_opt,
        WithBot.sum_someTerm_eq_some, hsome_add, hnsmul, Fin.sum_univ_two, hzero]
      try (congr 1; congr 1; congr 1; exact (Fin.sum_univ_two _).trans (by simp [hzero]))
    · funext ⟨i, j, ⟨⟩⟩
      fin_cases i; fin_cases j
      simp [attentionBackwardRealCausalBoundary, attentionBackwardRealMasked, dSMasked,
        rowCorrectionMasked, probabilityMasked, probability, dP, StreamingAccumulator.scaledScore,
        queryBoundaryCausalVisible, boundaryQBlock, boundaryDOBlock, boundaryLSEBlock,
        StreamingAccumulator.blockIndex, onesQ, onesKV, zeroLSE,
        WithBot.realExp, Option.map₂, Option.map, hite_wb, hite_opt,
        WithBot.sum_someTerm_eq_some, hsome_add, hnsmul, Fin.sum_univ_two, hzero]

/-- Non-vacuous nonzero causal-boundary instance (row 151: `S_q = 1, M = 2,
D = 1, Bk = 1, N = 2, qStart = 0`, `Q = K = V = dO = 1, LSE = 0`) executing all
43 statements of `fa1BackwardAtomicDQCausalBoundaryKernel`: active row 0
accumulates `exp 1 * (1 - exp 1) ≠ 0`, while out-of-bounds row 1 is masked to `0`. -/
theorem causalBoundary_nonzero_instance :
    ∃ runs : (i : GridIndex (tokenGrid 2)) → Kernel.ProgramRun cbKernel (tokenGrid 2) onesInit i,
      (allEvents runs).atomicAddRealSum ("dQ", rowOff bRow0) ≠ 0 ∧
      (∀ tr : Trace, tr.Perm (allEvents runs) →
        tr.atomicAddRealSum ("dQ", rowOff bRow0) = Real.exp 1 * (1 - Real.exp 1) ∧
        tr.atomicAddRealSum ("dQ", rowOff bRow1) = 0) := by
  classical
  have hPre : ∀ i : GridIndex (tokenGrid 2),
      stepStmts (cbKernel.body.take 40) (onesInit.withGridIndex i) = some (cbPreState (tokenOf i)) := by
    intro i
    have hi : (gridEquiv 2).symm (tokenOf i) = i := (gridEquiv 2).symm_apply_apply i
    simpa [hi] using (cbPrefix_eval (tokenOf i)).1
  have hMain := causalBoundary_kernel_correct bRegions 0 1 onesInit onesQ onesKV onesKV onesQ zeroLSE
    cbPreState hPre (fun b => (cbPrefix_eval b).2.1) (fun b => (cbPrefix_eval b).2.2.1)
    (fun b => (cbPrefix_eval b).2.2.2.1) (fun b => (cbPrefix_eval b).2.2.2.2.1)
    (fun b => (cbPrefix_eval b).2.2.2.2.2.1) (fun b => (cbPrefix_eval b).2.2.2.2.2.2.1)
    (fun b => (cbPrefix_eval b).2.2.2.2.2.2.2)
    (by decide) (by decide) (by decide) onesInit_zero
  let runs := fun i => Classical.choice (hMain.1 i)
  have hRow0Eq : (attentionBackwardRealCausalBoundary (M := 2) 0 onesQ onesKV onesKV onesQ zeroLSE 1).dQ bRow0 =
      Real.exp 1 * (1 - Real.exp 1) := by
    simp [attentionBackwardRealCausalBoundary, attentionBackwardRealMasked, dSMasked,
      rowCorrectionMasked, probabilityMasked, probability, dP, StreamingAccumulator.scaledScore,
      queryBoundaryCausalVisible, boundaryQBlock, boundaryDOBlock, boundaryLSEBlock,
      onesQ, onesKV, zeroLSE, bRow0, Fin.sum_univ_two]
  have hRow1Eq : (attentionBackwardRealCausalBoundary (M := 2) 0 onesQ onesKV onesKV onesQ zeroLSE 1).dQ bRow1 = 0 := by
    simp [attentionBackwardRealCausalBoundary, attentionBackwardRealMasked, dSMasked,
      probabilityMasked, queryBoundaryCausalVisible, bRow1]
  have hne : Real.exp 1 * (1 - Real.exp 1) ≠ 0 := by
    have hgt : (1 : ℝ) < Real.exp 1 := Real.one_lt_exp_iff.mpr one_pos
    nlinarith
  refine ⟨runs, ?_, fun tr hperm => ?_⟩
  · have h0 := (hMain.2 runs).1 (allEvents runs) (List.Perm.refl _) bRow0
    dsimp only [bRegions] at h0
    rw [onesInit_zero bRow0, zero_add, hRow0Eq] at h0
    exact fun hz => hne (h0.symm.trans hz)
  · have h0 := (hMain.2 runs).1 tr hperm bRow0
    have h1 := (hMain.2 runs).1 tr hperm bRow1
    dsimp only [bRegions] at h0 h1
    rw [onesInit_zero bRow0, zero_add, hRow0Eq] at h0
    rw [onesInit_zero bRow1, zero_add, hRow1Eq] at h1
    exact ⟨h0, h1⟩

private def bdCell00 : TileIndex [2, 2] := (⟨0, by decide⟩, ⟨0, by decide⟩, PUnit.unit)
private def bdCell01 : TileIndex [2, 2] := (⟨0, by decide⟩, ⟨1, by decide⟩, PUnit.unit)
private def bdCell10 : TileIndex [2, 2] := (⟨1, by decide⟩, ⟨0, by decide⟩, PUnit.unit)
private def bdCell11 : TileIndex [2, 2] := (⟨1, by decide⟩, ⟨1, by decide⟩, PUnit.unit)

private noncomputable def bdKernel : Kernel :=
  (fa1BackwardAtomicDQBoundaryDKernel "Q" "K" "V" "dO" "LSE" "dQ" "dK" "dV"
    1 2 1 2 1 2 0 1).toAlgKernel

private noncomputable def bdPreState (b : Fin 2) : BlockState :=
  (stepStmts (bdKernel.body.take 40) (onesInit.withGridIndex ((gridEquiv 2).symm b))).getD onesInit

set_option maxHeartbeats 2000000 in
set_option linter.unusedSimpArgs false in
private theorem bdPrefix_eval (b : Fin 2) :
    stepStmts (bdKernel.body.take 40) (onesInit.withGridIndex ((gridEquiv 2).symm b)) = some (bdPreState b) ∧
    (bdPreState b).regs .nat [2, 2] "dq_ptrs" =
      some (⟨Offset.rowMajor2D (rows := 2) (cols := 2) 0 2⟩ : Tile .nat [2, 2]) ∧
    (bdPreState b).regs .bool [2, 2] "qd_mask" =
      some ({ data := fun idx : TileIndex [2, 2] => decide (0 * 2 + idx.1.val < 1 ∧ idx.2.1.val < 1) } :
        Tile .bool [2, 2]) ∧
    (bdPreState b).regs .real [2, 2] "dQ_part" =
      some (Tile.ofReal (dQBlockContributionBoundaryD (M := 2) (Bd := 2) 0 onesQ onesKV onesKV onesQ zeroLSE 1 b)) ∧
    (bdPreState b).regs .nat [1, 2] "k_block_out" =
      some (⟨Offset.rowMajor2D (rows := 1) (cols := 2) (b.val * 1 * 2) 2⟩ : Tile .nat [1, 2]) ∧
    (bdPreState b).regs .nat [1, 2] "v_block_out" =
      some (⟨Offset.rowMajor2D (rows := 1) (cols := 2) (b.val * 1 * 2) 2⟩ : Tile .nat [1, 2]) ∧
    (bdPreState b).regs .real [1, 2] "dK_block" =
      some (Tile.ofReal fun idx : TileIndex [1, 2] =>
        (attentionBackwardRealBoundaryD (M := 2) (Bd := 2) 0 onesQ onesKV onesKV onesQ zeroLSE 1).dK
          (StreamingAccumulator.blockIndex 1 2 b.val b.isLt idx.1, idx.2.1, PUnit.unit)) ∧
    (bdPreState b).regs .real [1, 2] "dV_block" =
      some (Tile.ofReal fun idx : TileIndex [1, 2] =>
        (attentionBackwardRealBoundaryD (M := 2) (Bd := 2) 0 onesQ onesKV onesKV onesQ zeroLSE 1).dV
          (StreamingAccumulator.blockIndex 1 2 b.val b.isLt idx.1, idx.2.1, PUnit.unit)) := by
  have hsome_add : ∀ a b : ℝ,
      (@HAdd.hAdd (WithBot ℝ) (WithBot ℝ) (WithBot ℝ) _ (some a) (some b)) = some (a + b) :=
    fun _ _ => rfl
  have hnsmul : ∀ (n : ℕ) (a : ℝ),
      (@HSMul.hSMul ℕ (WithBot ℝ) (WithBot ℝ) _ n (some a)) = some (n • a) := by
    intro n a
    change n • ((a : ℝ) : WithBot ℝ) = ((n • a : ℝ) : WithBot ℝ)
    exact (WithBot.coe_nsmul a n).symm
  have hite_wb : ∀ {p : Prop} [Decidable p] (a b : ℝ),
      (@ite (WithBot ℝ) p _ (some a) (some b)) = some (if p then a else b) := by
    intro p _ a b; split_ifs <;> rfl
  have hite_opt : ∀ {p : Prop} [Decidable p] (a b : ℝ),
      (@ite (Option ℝ) p _ (some a) (some b)) = some (if p then a else b) := by
    intro p _ a b; split_ifs <;> rfl
  fin_cases b
  all_goals
    simp [bdPreState, bdKernel, fa1BackwardAtomicDQBoundaryDKernel, ComputeKernel.toAlgKernel,
      onesInit, BlockState.withGridIndex, gridEquiv, tokenGrid, GridIndex.toPids, stepStmts, stepStmt,
      evalOp, Option.bind, BlockState.setReg, BlockState.readMem,
      Offset.rowMajor2D, Offset.strided, TileShape.dropInsertedIndex, TileShape.insertAxisIndex,
      NumericDType.add, NumericDType.mul, NumericDType.sub, Tile.bop, Tile.uop,
      Tile.dot, Tile.transpose, Tile.expandDim, Tile.reduceSumDrop, Tile.ofReal,
      Tile.vec, -Tile.scalar_eta, Tile.scalar]
    repeat unfold evalOp
    simp [Option.bind, BlockState.setReg, BlockState.readMem, GridIndex.toPids,
      Offset.rowMajor2D, Offset.strided, TileShape.dropInsertedIndex, TileShape.insertAxisIndex,
      NumericDType.add, NumericDType.mul, NumericDType.sub, Tile.bop, Tile.uop,
      Tile.dot, Tile.transpose, Tile.expandDim, Tile.reduceSumDrop, Tile.ofReal,
      Tile.vec, -Tile.scalar_eta, Tile.scalar]
    refine ⟨?_, ?_, ?_, ?_⟩
    · funext ⟨i, j, ⟨⟩⟩; fin_cases i <;> fin_cases j <;> rfl
    · funext ⟨i, j, ⟨⟩⟩
      fin_cases i <;> fin_cases j <;>
        (simp [dQBlockContributionBoundaryD, dQBlockContributionBoundary, dQBlockContributionMasked,
          dSMasked, rowCorrectionMasked, probabilityMasked, probability, dP,
          StreamingAccumulator.scaledScore, queryBoundaryVisible, boundaryQBlock, boundaryDOBlock,
          boundaryLSEBlock, Examples.padHeadD, StreamingAccumulator.blockIndex, onesQ, onesKV, zeroLSE,
          WithBot.realExp, Option.map₂, Option.map, hite_wb, hite_opt,
          WithBot.sum_someTerm_eq_some, hsome_add, hnsmul, Fin.sum_univ_two];
         try (exact (Fin.sum_univ_two _).trans (by simp; ring)))
    · funext ⟨i, j, ⟨⟩⟩
      fin_cases i; fin_cases j <;>
        (simp [attentionBackwardRealBoundaryD, attentionBackwardRealBoundary,
          attentionBackwardRealMasked, dSMasked, rowCorrectionMasked, probabilityMasked, probability,
          dP, StreamingAccumulator.scaledScore, queryBoundaryVisible, boundaryQBlock, boundaryDOBlock,
          boundaryLSEBlock, Examples.padHeadD, StreamingAccumulator.blockIndex, onesQ, onesKV, zeroLSE,
          WithBot.realExp, Option.map₂, Option.map, hite_wb, hite_opt,
          WithBot.sum_someTerm_eq_some, hsome_add, hnsmul, Fin.sum_univ_two];
         try (congr 1; congr 1; congr 1; exact (Fin.sum_univ_two _).trans (by simp; ring)))
    · funext ⟨i, j, ⟨⟩⟩
      fin_cases i; fin_cases j <;>
        simp [attentionBackwardRealBoundaryD, attentionBackwardRealBoundary,
          attentionBackwardRealMasked, dSMasked, rowCorrectionMasked, probabilityMasked, probability,
          dP, StreamingAccumulator.scaledScore, queryBoundaryVisible, boundaryQBlock, boundaryDOBlock,
          boundaryLSEBlock, Examples.padHeadD, StreamingAccumulator.blockIndex, onesQ, onesKV, zeroLSE,
          WithBot.realExp, Option.map₂, Option.map, hite_wb, hite_opt,
          WithBot.sum_someTerm_eq_some, hsome_add, hnsmul, Fin.sum_univ_two]

/-- Non-vacuous nonzero boundary D-tail instance with `Bd = 2 > D = 1` (row 153:
`S_q = 1, M = 2, D = 1, Bd = 2, Bk = 1, N = 2, qStart = 0`, `Q = K = V = dO = 1, LSE = 0`)
executing all 43 statements of `fa1BackwardAtomicDQBoundaryDKernel`: active cell `(0, 0)`
accumulates `2 * exp 1 * (1 - 2 * exp 1) ≠ 0`, while the D-tail padded column `(0, 1)`
and out-of-bounds query row `(1, 0), (1, 1)` are all masked to `0`. -/
theorem boundaryD_nonzero_instance :
    ∃ runs : (i : GridIndex (tokenGrid 2)) → Kernel.ProgramRun bdKernel (tokenGrid 2) onesInit i,
      (allEvents runs).atomicAddRealSum ("dQ", rowOff bdCell00) ≠ 0 ∧
      (∀ tr : Trace, tr.Perm (allEvents runs) →
        tr.atomicAddRealSum ("dQ", rowOff bdCell00) = 2 * Real.exp 1 * (1 - 2 * Real.exp 1) ∧
        tr.atomicAddRealSum ("dQ", rowOff bdCell01) = 0 ∧
        tr.atomicAddRealSum ("dQ", rowOff bdCell10) = 0 ∧
        tr.atomicAddRealSum ("dQ", rowOff bdCell11) = 0) := by
  classical
  have hPre : ∀ i : GridIndex (tokenGrid 2),
      stepStmts (bdKernel.body.take 40) (onesInit.withGridIndex i) = some (bdPreState (tokenOf i)) := by
    intro i
    have hi : (gridEquiv 2).symm (tokenOf i) = i := (gridEquiv 2).symm_apply_apply i
    simpa [hi] using (bdPrefix_eval (tokenOf i)).1
  have hMain := boundaryD_kernel_correct (Bd := 2) bRegions 0 1 onesInit onesQ onesKV onesKV onesQ
    zeroLSE bdPreState hPre (fun b => (bdPrefix_eval b).2.1) (fun b => (bdPrefix_eval b).2.2.1)
    (fun b => (bdPrefix_eval b).2.2.2.1) (fun b => (bdPrefix_eval b).2.2.2.2.1)
    (fun b => (bdPrefix_eval b).2.2.2.2.2.1) (fun b => (bdPrefix_eval b).2.2.2.2.2.2.1)
    (fun b => (bdPrefix_eval b).2.2.2.2.2.2.2)
    (by decide) (by decide) (by decide) onesInit_zero
  let runs := fun i => Classical.choice (hMain.1 i)
  have h00Eq : (attentionBackwardRealBoundaryD (M := 2) (Bd := 2) 0 onesQ onesKV onesKV onesQ zeroLSE 1).dQ bdCell00 =
      2 * Real.exp 1 * (1 - 2 * Real.exp 1) := by
    simp [attentionBackwardRealBoundaryD, attentionBackwardRealBoundary, attentionBackwardRealMasked,
      dSMasked, rowCorrectionMasked, probabilityMasked, probability, dP,
      StreamingAccumulator.scaledScore, queryBoundaryVisible, boundaryQBlock, boundaryDOBlock,
      boundaryLSEBlock, Examples.padHeadD, onesQ, onesKV, zeroLSE, bdCell00]
    ring
  have h01Eq : (attentionBackwardRealBoundaryD (M := 2) (Bd := 2) 0 onesQ onesKV onesKV onesQ zeroLSE 1).dQ bdCell01 = 0 := by
    simp [attentionBackwardRealBoundaryD, attentionBackwardRealBoundary, attentionBackwardRealMasked,
      Examples.padHeadD, bdCell01]
  have h10Eq : (attentionBackwardRealBoundaryD (M := 2) (Bd := 2) 0 onesQ onesKV onesKV onesQ zeroLSE 1).dQ bdCell10 = 0 := by
    simp [attentionBackwardRealBoundaryD, attentionBackwardRealBoundary, attentionBackwardRealMasked,
      dSMasked, probabilityMasked, queryBoundaryVisible, bdCell10]
  have h11Eq : (attentionBackwardRealBoundaryD (M := 2) (Bd := 2) 0 onesQ onesKV onesKV onesQ zeroLSE 1).dQ bdCell11 = 0 := by
    simp [attentionBackwardRealBoundaryD, attentionBackwardRealBoundary, attentionBackwardRealMasked,
      Examples.padHeadD, bdCell11]
  have hne : 2 * Real.exp 1 * (1 - 2 * Real.exp 1) ≠ 0 := by
    have hgt : (1 : ℝ) < Real.exp 1 := Real.one_lt_exp_iff.mpr one_pos
    nlinarith
  refine ⟨runs, ?_, fun tr hperm => ?_⟩
  · have h0 := (hMain.2 runs).1 (allEvents runs) (List.Perm.refl _) bdCell00
    dsimp only [bRegions] at h0
    rw [onesInit_zero bdCell00, zero_add, h00Eq] at h0
    exact fun hz => hne (h0.symm.trans hz)
  · have h00 := (hMain.2 runs).1 tr hperm bdCell00
    have h01 := (hMain.2 runs).1 tr hperm bdCell01
    have h10 := (hMain.2 runs).1 tr hperm bdCell10
    have h11 := (hMain.2 runs).1 tr hperm bdCell11
    dsimp only [bRegions] at h00 h01 h10 h11
    rw [onesInit_zero bdCell00, zero_add, h00Eq] at h00
    rw [onesInit_zero bdCell01, zero_add, h01Eq] at h01
    rw [onesInit_zero bdCell10, zero_add, h10Eq] at h10
    rw [onesInit_zero bdCell11, zero_add, h11Eq] at h11
    exact ⟨h00, h01, h10, h11⟩

private noncomputable def cbdKernel : Kernel :=
  (fa1BackwardAtomicDQCausalBoundaryDKernel "Q" "K" "V" "dO" "LSE" "dQ" "dK" "dV"
    1 2 1 2 1 2 0 1).toAlgKernel

private noncomputable def cbdPreState (b : Fin 2) : BlockState :=
  (stepStmts (cbdKernel.body.take 44) (onesInit.withGridIndex ((gridEquiv 2).symm b))).getD onesInit

set_option maxHeartbeats 2000000 in
set_option linter.unusedSimpArgs false in
private theorem cbdPrefix_eval (b : Fin 2) :
    stepStmts (cbdKernel.body.take 44) (onesInit.withGridIndex ((gridEquiv 2).symm b)) = some (cbdPreState b) ∧
    (cbdPreState b).regs .nat [2, 2] "dq_ptrs" =
      some (⟨Offset.rowMajor2D (rows := 2) (cols := 2) 0 2⟩ : Tile .nat [2, 2]) ∧
    (cbdPreState b).regs .bool [2, 2] "qd_mask" =
      some ({ data := fun idx : TileIndex [2, 2] => decide (0 * 2 + idx.1.val < 1 ∧ idx.2.1.val < 1) } :
        Tile .bool [2, 2]) ∧
    (cbdPreState b).regs .real [2, 2] "dQ_part" =
      some (Tile.ofReal (dQBlockContributionCausalBoundaryD (M := 2) (Bd := 2) 0 onesQ onesKV onesKV onesQ zeroLSE 1 b)) ∧
    (cbdPreState b).regs .nat [1, 2] "k_block_out" =
      some (⟨Offset.rowMajor2D (rows := 1) (cols := 2) (b.val * 1 * 2) 2⟩ : Tile .nat [1, 2]) ∧
    (cbdPreState b).regs .nat [1, 2] "v_block_out" =
      some (⟨Offset.rowMajor2D (rows := 1) (cols := 2) (b.val * 1 * 2) 2⟩ : Tile .nat [1, 2]) ∧
    (cbdPreState b).regs .real [1, 2] "dK_block" =
      some (Tile.ofReal fun idx : TileIndex [1, 2] =>
        (attentionBackwardRealCausalBoundaryD (M := 2) (Bd := 2) 0 onesQ onesKV onesKV onesQ zeroLSE 1).dK
          (StreamingAccumulator.blockIndex 1 2 b.val b.isLt idx.1, idx.2.1, PUnit.unit)) ∧
    (cbdPreState b).regs .real [1, 2] "dV_block" =
      some (Tile.ofReal fun idx : TileIndex [1, 2] =>
        (attentionBackwardRealCausalBoundaryD (M := 2) (Bd := 2) 0 onesQ onesKV onesKV onesQ zeroLSE 1).dV
          (StreamingAccumulator.blockIndex 1 2 b.val b.isLt idx.1, idx.2.1, PUnit.unit)) := by
  have hsome_add : ∀ a b : ℝ,
      (@HAdd.hAdd (WithBot ℝ) (WithBot ℝ) (WithBot ℝ) _ (some a) (some b)) = some (a + b) :=
    fun _ _ => rfl
  have hnsmul : ∀ (n : ℕ) (a : ℝ),
      (@HSMul.hSMul ℕ (WithBot ℝ) (WithBot ℝ) _ n (some a)) = some (n • a) := by
    intro n a
    change n • ((a : ℝ) : WithBot ℝ) = ((n • a : ℝ) : WithBot ℝ)
    exact (WithBot.coe_nsmul a n).symm
  have hite_wb : ∀ {p : Prop} [Decidable p] (a b : ℝ),
      (@ite (WithBot ℝ) p _ (some a) (some b)) = some (if p then a else b) := by
    intro p _ a b; split_ifs <;> rfl
  have hite_opt : ∀ {p : Prop} [Decidable p] (a b : ℝ),
      (@ite (Option ℝ) p _ (some a) (some b)) = some (if p then a else b) := by
    intro p _ a b; split_ifs <;> rfl
  have hzero : (0.0 : ℝ) = 0 := by norm_num
  fin_cases b
  all_goals
    simp [cbdPreState, cbdKernel, fa1BackwardAtomicDQCausalBoundaryDKernel, ComputeKernel.toAlgKernel,
      onesInit, BlockState.withGridIndex, gridEquiv, tokenGrid, GridIndex.toPids, stepStmts, stepStmt,
      evalOp, Option.bind, BlockState.setReg, BlockState.readMem,
      Offset.rowMajor2D, Offset.strided, TileShape.dropInsertedIndex, TileShape.insertAxisIndex,
      NumericDType.add, NumericDType.mul, NumericDType.sub, Tile.bop, Tile.uop,
      Tile.dot, Tile.transpose, Tile.expandDim, Tile.reduceSumDrop, Tile.ofReal,
      Tile.vec, -Tile.scalar_eta, Tile.scalar]
    repeat unfold evalOp
    simp [Option.bind, BlockState.setReg, BlockState.readMem, GridIndex.toPids,
      Offset.rowMajor2D, Offset.strided, TileShape.dropInsertedIndex, TileShape.insertAxisIndex,
      NumericDType.add, NumericDType.mul, NumericDType.sub, Tile.bop, Tile.uop,
      Tile.dot, Tile.transpose, Tile.expandDim, Tile.reduceSumDrop, Tile.ofReal,
      Tile.vec, -Tile.scalar_eta, Tile.scalar]
    refine ⟨?_, ?_, ?_, ?_⟩
    · funext ⟨i, j, ⟨⟩⟩; fin_cases i <;> fin_cases j <;> rfl
    · funext ⟨i, j, ⟨⟩⟩
      fin_cases i <;> fin_cases j <;>
        (simp [dQBlockContributionCausalBoundaryD, dQBlockContributionCausalBoundary,
          dQBlockContributionMasked, dSMasked, rowCorrectionMasked, probabilityMasked, probability,
          dP, StreamingAccumulator.scaledScore, queryBoundaryCausalVisible, boundaryQBlock,
          boundaryDOBlock, boundaryLSEBlock, Examples.padHeadD, StreamingAccumulator.blockIndex,
          onesQ, onesKV, zeroLSE, WithBot.realExp, Option.map₂, Option.map, hite_wb, hite_opt,
          WithBot.sum_someTerm_eq_some, hsome_add, hnsmul, Fin.sum_univ_two, hzero];
         try (exact (Fin.sum_univ_two _).trans (by simp [hzero])))
    · funext ⟨i, j, ⟨⟩⟩
      fin_cases i; fin_cases j <;>
        (simp [attentionBackwardRealCausalBoundaryD, attentionBackwardRealCausalBoundary,
          attentionBackwardRealMasked, dSMasked, rowCorrectionMasked, probabilityMasked, probability,
          dP, StreamingAccumulator.scaledScore, queryBoundaryCausalVisible, boundaryQBlock,
          boundaryDOBlock, boundaryLSEBlock, Examples.padHeadD, StreamingAccumulator.blockIndex,
          onesQ, onesKV, zeroLSE, WithBot.realExp, Option.map₂, Option.map, hite_wb, hite_opt,
          WithBot.sum_someTerm_eq_some, hsome_add, hnsmul, Fin.sum_univ_two, hzero];
         try (congr 1; congr 1; congr 1; exact (Fin.sum_univ_two _).trans (by simp [hzero])))
    · funext ⟨i, j, ⟨⟩⟩
      fin_cases i; fin_cases j <;>
        simp [attentionBackwardRealCausalBoundaryD, attentionBackwardRealCausalBoundary,
          attentionBackwardRealMasked, dSMasked, rowCorrectionMasked, probabilityMasked, probability,
          dP, StreamingAccumulator.scaledScore, queryBoundaryCausalVisible, boundaryQBlock,
          boundaryDOBlock, boundaryLSEBlock, Examples.padHeadD, StreamingAccumulator.blockIndex,
          onesQ, onesKV, zeroLSE, WithBot.realExp, Option.map₂, Option.map, hite_wb, hite_opt,
          WithBot.sum_someTerm_eq_some, hsome_add, hnsmul, Fin.sum_univ_two, hzero]

/-- Non-vacuous nonzero causal-boundary D-tail instance with `Bd = 2 > D = 1`
(row 155: `S_q = 1, M = 2, D = 1, Bd = 2, Bk = 1, N = 2, qStart = 0`,
`Q = K = V = dO = 1, LSE = 0`) executing all 47 statements of
`fa1BackwardAtomicDQCausalBoundaryDKernel`: active cell `(0, 0)` accumulates
`exp 1 * (1 - exp 1) ≠ 0`, while the D-tail padded column `(0, 1)` and
out-of-bounds query row `(1, 0), (1, 1)` are all masked to `0`. -/
theorem causalBoundaryD_nonzero_instance :
    ∃ runs : (i : GridIndex (tokenGrid 2)) → Kernel.ProgramRun cbdKernel (tokenGrid 2) onesInit i,
      (allEvents runs).atomicAddRealSum ("dQ", rowOff bdCell00) ≠ 0 ∧
      (∀ tr : Trace, tr.Perm (allEvents runs) →
        tr.atomicAddRealSum ("dQ", rowOff bdCell00) = Real.exp 1 * (1 - Real.exp 1) ∧
        tr.atomicAddRealSum ("dQ", rowOff bdCell01) = 0 ∧
        tr.atomicAddRealSum ("dQ", rowOff bdCell10) = 0 ∧
        tr.atomicAddRealSum ("dQ", rowOff bdCell11) = 0) := by
  classical
  have hPre : ∀ i : GridIndex (tokenGrid 2),
      stepStmts (cbdKernel.body.take 44) (onesInit.withGridIndex i) = some (cbdPreState (tokenOf i)) := by
    intro i
    have hi : (gridEquiv 2).symm (tokenOf i) = i := (gridEquiv 2).symm_apply_apply i
    simpa [hi] using (cbdPrefix_eval (tokenOf i)).1
  have hMain := causalBoundaryD_kernel_correct (Bd := 2) bRegions 0 1 onesInit onesQ onesKV onesKV
    onesQ zeroLSE cbdPreState hPre (fun b => (cbdPrefix_eval b).2.1) (fun b => (cbdPrefix_eval b).2.2.1)
    (fun b => (cbdPrefix_eval b).2.2.2.1) (fun b => (cbdPrefix_eval b).2.2.2.2.1)
    (fun b => (cbdPrefix_eval b).2.2.2.2.2.1) (fun b => (cbdPrefix_eval b).2.2.2.2.2.2.1)
    (fun b => (cbdPrefix_eval b).2.2.2.2.2.2.2)
    (by decide) (by decide) (by decide) onesInit_zero
  let runs := fun i => Classical.choice (hMain.1 i)
  have h00Eq : (attentionBackwardRealCausalBoundaryD (M := 2) (Bd := 2) 0 onesQ onesKV onesKV onesQ zeroLSE 1).dQ bdCell00 =
      Real.exp 1 * (1 - Real.exp 1) := by
    simp [attentionBackwardRealCausalBoundaryD, attentionBackwardRealCausalBoundary,
      attentionBackwardRealMasked, dSMasked, rowCorrectionMasked, probabilityMasked, probability,
      dP, StreamingAccumulator.scaledScore, queryBoundaryCausalVisible, boundaryQBlock,
      boundaryDOBlock, boundaryLSEBlock, Examples.padHeadD, onesQ, onesKV, zeroLSE, bdCell00,
      Fin.sum_univ_two]
  have h01Eq : (attentionBackwardRealCausalBoundaryD (M := 2) (Bd := 2) 0 onesQ onesKV onesKV onesQ zeroLSE 1).dQ bdCell01 = 0 := by
    simp [attentionBackwardRealCausalBoundaryD, attentionBackwardRealCausalBoundary,
      attentionBackwardRealMasked, Examples.padHeadD, bdCell01]
  have h10Eq : (attentionBackwardRealCausalBoundaryD (M := 2) (Bd := 2) 0 onesQ onesKV onesKV onesQ zeroLSE 1).dQ bdCell10 = 0 := by
    simp [attentionBackwardRealCausalBoundaryD, attentionBackwardRealCausalBoundary,
      attentionBackwardRealMasked, dSMasked, probabilityMasked, queryBoundaryCausalVisible, bdCell10]
  have h11Eq : (attentionBackwardRealCausalBoundaryD (M := 2) (Bd := 2) 0 onesQ onesKV onesKV onesQ zeroLSE 1).dQ bdCell11 = 0 := by
    simp [attentionBackwardRealCausalBoundaryD, attentionBackwardRealCausalBoundary,
      attentionBackwardRealMasked, Examples.padHeadD, bdCell11]
  have hne : Real.exp 1 * (1 - Real.exp 1) ≠ 0 := by
    have hgt : (1 : ℝ) < Real.exp 1 := Real.one_lt_exp_iff.mpr one_pos
    nlinarith
  refine ⟨runs, ?_, fun tr hperm => ?_⟩
  · have h0 := (hMain.2 runs).1 (allEvents runs) (List.Perm.refl _) bdCell00
    dsimp only [bRegions] at h0
    rw [onesInit_zero bdCell00, zero_add, h00Eq] at h0
    exact fun hz => hne (h0.symm.trans hz)
  · have h00 := (hMain.2 runs).1 tr hperm bdCell00
    have h01 := (hMain.2 runs).1 tr hperm bdCell01
    have h10 := (hMain.2 runs).1 tr hperm bdCell10
    have h11 := (hMain.2 runs).1 tr hperm bdCell11
    dsimp only [bRegions] at h00 h01 h10 h11
    rw [onesInit_zero bdCell00, zero_add, h00Eq] at h00
    rw [onesInit_zero bdCell01, zero_add, h01Eq] at h01
    rw [onesInit_zero bdCell10, zero_add, h10Eq] at h10
    rw [onesInit_zero bdCell11, zero_add, h11Eq] at h11
    exact ⟨h00, h01, h10, h11⟩

#axiomsClean generic_boundary_backward_all_schedules
#axiomsClean generic_causalBoundary_backward_all_schedules
#axiomsClean generic_boundaryD_backward_all_schedules
#axiomsClean generic_causalBoundaryD_backward_all_schedules
#axiomsClean boundary_kernel_correct
#axiomsClean causalBoundary_kernel_correct
#axiomsClean boundaryD_kernel_correct
#axiomsClean causalBoundaryD_kernel_correct
#axiomsClean boundary_nonzero_instance
#axiomsClean boundary_skip_last_block
#axiomsClean causalBoundary_nonzero_instance
#axiomsClean boundaryD_nonzero_instance
#axiomsClean causalBoundaryD_nonzero_instance

end VeriTile.Bench.NanoGPT.Attention.BoundaryEvents
