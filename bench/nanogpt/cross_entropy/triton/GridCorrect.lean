import VeriTile.Meta.StatementAudit
import VeriTile.Triton.Launch.Composition
import VeriTile.Triton.Memory.AlgorithmProgramIO
import bench.nanogpt.cross_entropy.triton.RowKernels

/-! Whole-grid (`Kernel.GridLaunchedOrdinary`) and multi-stage
(`AlgorithmExecution`) real-semantics correctness for the nanoGPT cross-entropy
Triton kernels (`cross_entropy.py`, #214 PR 2).

All main theorems assume `TargetsValid V ignore_index targets` and state
explicit bounds `0 < V`, `V ≤ BLOCK_V`, and `N ≤ CHUNKS * TILE`. Both active
batches (`0 < activeCount`) and all-ignored batches (`activeCount = 0`) are
stated and proved explicitly.

Includes committed non-degenerate instances for GPT-2 vocabulary size
`V = 50257` (`BLOCK_V = 65536`), a non-uniform mixed active/ignored batch, and
an all-ignored batch, plus negative witnesses for `BLOCK_V < V` truncation,
wrong `ignore_index = -100`, and dividing by `N` instead of `activeCount`. -/

namespace VeriTile.Bench.NanoGPT.CrossEntropy

open VeriTile.Triton
open scoped BigOperators

noncomputable section

private def firstAxis (n : Nat) : Fin (Grid.mk [n]).rank := ⟨0, Nat.zero_lt_one⟩

private def gridIdx (n : Nat) (p : Fin n) : GridIndex ⟨[n]⟩ := fun ax => by
  obtain ⟨a, ha⟩ := ax
  have h : a < 1 := ha
  obtain rfl : a = 0 := by omega
  exact p

private theorem gridIdx_firstAxis (n : Nat) (p : Fin n) :
    gridIdx n p (firstAxis n) = p := rfl

private theorem gridIndex_eq_of_firstAxis {n : Nat} {p q : GridIndex ⟨[n]⟩}
    (h : (p (firstAxis n)).val = (q (firstAxis n)).val) : p = q := by
  funext ax
  obtain ⟨a, ha⟩ := ax
  have hlt : a < 1 := ha
  obtain rfl : a = 0 := by omega
  exact Fin.ext h

private theorem withGridIndex_pids0 {n : Nat} (s : BlockState) (idx : GridIndex ⟨[n]⟩) :
    (s.withGridIndex idx).pids 0 = (idx (firstAxis n)).val := by
  simpa using BlockState.withGridIndex_pids_in_rank s idx (firstAxis n)

private theorem readMem_congr {s t : BlockState} {r : RegionName} {o : Nat}
    (h : s.mem r o = t.mem r o) : s.readMem r o = t.readMem r o := by
  simp only [BlockState.readMem, h]

private theorem readMemValue_int_of {s : BlockState} {r : RegionName} {o : Nat} {v : Int}
    (h : s.mem r o = MemCell.of .int v) : s.readMemValue .int r o = v := by
  simp only [BlockState.readMemValue, BlockState.readMemTyped, h]
  rfl

private theorem readMemValue_congr {s t : BlockState} {r : RegionName} {o : Nat}
    (h : s.mem r o = t.mem r o) : s.readMemValue .int r o = t.readMemValue .int r o := by
  simp only [BlockState.readMemValue, BlockState.readMemTyped, h]

private theorem distinct_row_col {V : Nat} (hV : 0 < V) {r₁ r₂ : Nat} (hne : r₁ ≠ r₂)
    (c₁ c₂ : Fin V) : r₁ * V + c₁.val ≠ r₂ * V + c₂.val := by
  intro h
  apply hne
  have hd := congrArg (· / V) h
  simpa [Nat.mul_comm _ V, Nat.mul_add_div hV, Nat.div_eq_of_lt c₁.isLt,
    Nat.div_eq_of_lt c₂.isLt] using hd

private theorem activeCount_eq_sum_indicator {N : Nat} (ignore_index : Int)
    (targets : Targets N) :
    (∑ i : Fin N, (if targets i ≠ ignore_index then (1 : ℝ) else 0)) =
      (activeCount ignore_index targets : ℝ) := by
  unfold activeCount
  rw [Finset.sum_boole]

/-! ### Stage 1 whole-grid correctness (`GridLaunchedOrdinary`) -/

/-- Whole-grid correctness of Stage 1 (`rowFwdAlg`) on grid `[N]` under
`TargetsValid V ignore_index targets`, `0 < V`, and `V ≤ BLOCK_V`.
An ordinary disjoint launch exists, and every ordinary grid launch writes
`maskedRowLoss` to `RowLoss[i]` and the `{0, 1}` active indicator to
`Active[i]` for every `i : Fin N`, preserving all other memory cells. -/
theorem rowFwd_grid_launched_ordinary
    (logitsReg targetsReg rowLossReg activeReg : RegionName)
    (hRLAct : rowLossReg ≠ activeReg)
    (ignore_index : Int) {N V BLOCK_V : Nat} (hV : 0 < V) (hVB : V ≤ BLOCK_V)
    (s : BlockState)
    (hvalid : TargetsValid V ignore_index (fun i : Fin N => s.readMemValue .int targetsReg i.val)) :
    let logits : Logits N V := fun i c => s.readMem logitsReg (i.val * V + c.val)
    let targets : Targets N := fun i => s.readMemValue .int targetsReg i.val
    (∃ final, Nonempty (Kernel.GridLaunchedOrdinary
      (rowFwdAlg logitsReg targetsReg rowLossReg activeReg ignore_index V BLOCK_V) ⟨[N]⟩ s final)) ∧
    ∀ sFinal, Kernel.GridLaunchedOrdinary
      (rowFwdAlg logitsReg targetsReg rowLossReg activeReg ignore_index V BLOCK_V) ⟨[N]⟩ s sFinal →
        (∀ i : Fin N, sFinal.mem rowLossReg i.val =
          MemCell.real (maskedRowLoss ignore_index (logits i) (targets i))) ∧
        (∀ i : Fin N, sFinal.mem activeReg i.val =
          MemCell.real (if targets i ≠ ignore_index then 1 else 0)) ∧
        (∀ r o, (r ≠ rowLossReg ∨ N ≤ o) → (r ≠ activeReg ∨ N ≤ o) → sFinal.mem r o = s.mem r o) := by
  classical
  dsimp only
  let grid : Grid := ⟨[N]⟩
  let logits : Logits N V := fun i c => s.readMem logitsReg (i.val * V + c.val)
  let targets : Targets N := fun i => s.readMemValue .int targetsReg i.val
  have hrun : ∀ idx : GridIndex grid,
      ∃ t, exec (rowFwdAlg logitsReg targetsReg rowLossReg activeReg ignore_index V BLOCK_V)
          (s.withGridIndex idx) = some t ∧
        t.mem rowLossReg (idx (firstAxis N)).val =
          MemCell.real (maskedRowLoss ignore_index (logits (idx (firstAxis N))) (targets (idx (firstAxis N)))) ∧
        t.mem activeReg (idx (firstAxis N)).val =
          MemCell.real (if targets (idx (firstAxis N)) ≠ ignore_index then 1 else 0) ∧
        ∀ r o, (r ≠ rowLossReg ∨ o ≠ (idx (firstAxis N)).val) →
          (r ≠ activeReg ∨ o ≠ (idx (firstAxis N)).val) → t.mem r o = s.mem r o := by
    intro idx
    have hpid := withGridIndex_pids0 s idx
    have hv : (s.withGridIndex idx).readMemValue .int targetsReg ((s.withGridIndex idx).pids 0) ≠ ignore_index →
        0 ≤ (s.withGridIndex idx).readMemValue .int targetsReg ((s.withGridIndex idx).pids 0) ∧
        (s.withGridIndex idx).readMemValue .int targetsReg ((s.withGridIndex idx).pids 0) < V := by
      simpa only [hpid, BlockState.withGridIndex, BlockState.readMemValue] using hvalid (idx (firstAxis N))
    obtain ⟨t, hExec, hRL, hAct, hFrame⟩ :=
      rowFwd_exec logitsReg targetsReg rowLossReg activeReg hRLAct ignore_index hV hVB (s.withGridIndex idx) hv
    refine ⟨t, hExec, ?_, ?_, ?_⟩
    · simpa only [hpid, logits, targets, BlockState.withGridIndex, BlockState.readMem,
        BlockState.readMemValue] using hRL
    · simpa only [hpid, targets, BlockState.withGridIndex, BlockState.readMemValue] using hAct
    · intro r o h1 h2
      exact hFrame r o (by simpa only [hpid] using h1) (by simpa only [hpid] using h2)
  let frames : Kernel.GridFrames
      (rowFwdAlg logitsReg targetsReg rowLossReg activeReg ignore_index V BLOCK_V) grid s := fun idx => {
    final := (hrun idx).choose
    h_exec := (hrun idx).choose_spec.1
    writes := fun addr =>
      addr = (rowLossReg, (idx (firstAxis N)).val) ∨ addr = (activeReg, (idx (firstAxis N)).val)
    h_writeWithin := by
      intro r o hnot
      have h1 : r ≠ rowLossReg ∨ o ≠ (idx (firstAxis N)).val := by
        by_contra h; push Not at h; exact hnot (Or.inl (Prod.ext h.1 h.2))
      have h2 : r ≠ activeReg ∨ o ≠ (idx (firstAxis N)).val := by
        by_contra h; push Not at h; exact hnot (Or.inr (Prod.ext h.1 h.2))
      exact ((hrun idx).choose_spec.2.2.2 r o h1 h2).symm }
  have hdisjoint : Kernel.GridWritesDisjoint frames := by
    intro p q hne addr hp hq
    rcases hp with rfl | rfl <;> rcases hq with hq | hq
    · exact hne (gridIndex_eq_of_firstAxis (congrArg Prod.snd hq))
    · exact hRLAct (congrArg Prod.fst hq)
    · exact hRLAct (congrArg Prod.fst hq).symm
    · exact hne (gridIndex_eq_of_firstAxis (congrArg Prod.snd hq))
  refine ⟨⟨Kernel.mergeFrames grid s frames, ⟨⟨frames, hdisjoint, rfl⟩⟩⟩, ?_⟩
  intro sFinal hLaunch
  have hDet : ∀ m : GridIndex grid,
      (hLaunch.frames m).final.mem rowLossReg (m (firstAxis N)).val =
        MemCell.real (maskedRowLoss ignore_index (logits (m (firstAxis N))) (targets (m (firstAxis N)))) ∧
      (hLaunch.frames m).final.mem activeReg (m (firstAxis N)).val =
        MemCell.real (if targets (m (firstAxis N)) ≠ ignore_index then 1 else 0) ∧
      ∀ r o, (r ≠ rowLossReg ∨ o ≠ (m (firstAxis N)).val) →
        (r ≠ activeReg ∨ o ≠ (m (firstAxis N)).val) →
        (hLaunch.frames m).final.mem r o = s.mem r o := by
    intro m
    obtain ⟨t, hExec, h1, h2, h3⟩ := hrun m
    have h := (hLaunch.frames m).h_exec
    rw [hExec, Option.some.injEq] at h
    rw [← h]
    exact ⟨h1, h2, h3⟩
  refine ⟨?_, ?_, ?_⟩
  · intro i
    let idx := gridIdx N i
    have hval : (hLaunch.frames idx).final.mem rowLossReg i.val =
        MemCell.real (maskedRowLoss ignore_index (logits i) (targets i)) := by
      simpa only [idx, gridIdx_firstAxis] using (hDet idx).1
    by_cases hw : (hLaunch.frames idx).writes (rowLossReg, i.val)
    · rw [hLaunch.observeOrdinaryCell idx rowLossReg i.val hw, hval]
    · have hs : s.mem rowLossReg i.val =
          MemCell.real (maskedRowLoss ignore_index (logits i) (targets i)) := by
        rw [← hval]
        exact (Kernel.execFrame_mem_eq_initial_of_not_writes idx (hLaunch.frames idx)
          rowLossReg i.val hw).symm
      by_cases hfp : Kernel.GridWriteFootprint hLaunch.frames (rowLossReg, i.val)
      · obtain ⟨m, hm⟩ := hfp
        have hmi : m ≠ idx := fun h => hw (h ▸ hm)
        have hne : i.val ≠ (m (firstAxis N)).val := fun h =>
          hmi (gridIndex_eq_of_firstAxis h.symm)
        rw [hLaunch.observeOrdinaryCell m rowLossReg i.val hm,
          (hDet m).2.2 rowLossReg i.val (Or.inr hne) (Or.inl hRLAct), hs]
      · rw [hLaunch.observeUnwrittenCell rowLossReg i.val hfp, hs]
  · intro i
    let idx := gridIdx N i
    have hval : (hLaunch.frames idx).final.mem activeReg i.val =
        MemCell.real (if targets i ≠ ignore_index then 1 else 0) := by
      simpa only [idx, gridIdx_firstAxis] using (hDet idx).2.1
    by_cases hw : (hLaunch.frames idx).writes (activeReg, i.val)
    · rw [hLaunch.observeOrdinaryCell idx activeReg i.val hw, hval]
    · have hs : s.mem activeReg i.val =
          MemCell.real (if targets i ≠ ignore_index then 1 else 0) := by
        rw [← hval]
        exact (Kernel.execFrame_mem_eq_initial_of_not_writes idx (hLaunch.frames idx)
          activeReg i.val hw).symm
      by_cases hfp : Kernel.GridWriteFootprint hLaunch.frames (activeReg, i.val)
      · obtain ⟨m, hm⟩ := hfp
        have hmi : m ≠ idx := fun h => hw (h ▸ hm)
        have hne : i.val ≠ (m (firstAxis N)).val := fun h =>
          hmi (gridIndex_eq_of_firstAxis h.symm)
        rw [hLaunch.observeOrdinaryCell m activeReg i.val hm,
          (hDet m).2.2 activeReg i.val (Or.inl hRLAct.symm) (Or.inr hne), hs]
      · rw [hLaunch.observeUnwrittenCell activeReg i.val hfp, hs]
  · intro r o h1 h2
    by_cases hfp : Kernel.GridWriteFootprint hLaunch.frames (r, o)
    · obtain ⟨m, hm⟩ := hfp
      rw [hLaunch.observeOrdinaryCell m r o hm]
      have hlt : (m (firstAxis N)).val < N := (m (firstAxis N)).isLt
      exact (hDet m).2.2 r o (h1.imp_right fun h => by omega) (h2.imp_right fun h => by omega)
    · exact hLaunch.observeUnwrittenCell r o hfp

/-! ### Stage 2 whole-grid correctness (`GridLaunchedOrdinary`) -/

/-- Whole-grid correctness of Stage 2 (`meanAlg`) on single-block grid `[1]`
when `N ≤ CHUNKS * TILE`. Writes `OutCount[0] = ∑ Active[i]` and
`Out[0] = (∑ RowLoss[i]) / (∑ Active[i])`, preserving all other memory cells. -/
theorem mean_grid_launched_ordinary
    (RowLoss Active Out OutCount : RegionName) (hSep : Out ≠ OutCount)
    {N TILE CHUNKS : Nat} (hcover : N ≤ CHUNKS * TILE) (s : BlockState) :
    (∃ final, Nonempty (Kernel.GridLaunchedOrdinary
      (meanAlg RowLoss Active Out OutCount N TILE CHUNKS) ⟨[1]⟩ s final)) ∧
    ∀ sFinal, Kernel.GridLaunchedOrdinary
      (meanAlg RowLoss Active Out OutCount N TILE CHUNKS) ⟨[1]⟩ s sFinal →
        sFinal.mem OutCount 0 = MemCell.real (∑ i : Fin N, s.readMem Active i.val) ∧
        sFinal.mem Out 0 = MemCell.real ((∑ i : Fin N, s.readMem RowLoss i.val) /
          (∑ i : Fin N, s.readMem Active i.val)) ∧
        ∀ r o, (r ≠ Out ∨ o ≠ 0) → (r ≠ OutCount ∨ o ≠ 0) → sFinal.mem r o = s.mem r o := by
  classical
  let grid : Grid := ⟨[1]⟩
  have hrun : ∀ idx : GridIndex grid,
      ∃ t, exec (meanAlg RowLoss Active Out OutCount N TILE CHUNKS) (s.withGridIndex idx) = some t ∧
        t.mem OutCount 0 = MemCell.real (∑ i : Fin N, s.readMem Active i.val) ∧
        t.mem Out 0 = MemCell.real ((∑ i : Fin N, s.readMem RowLoss i.val) /
          (∑ i : Fin N, s.readMem Active i.val)) ∧
        ∀ r o, (r ≠ Out ∨ o ≠ 0) → (r ≠ OutCount ∨ o ≠ 0) → t.mem r o = s.mem r o := by
    intro idx
    simpa only [BlockState.withGridIndex, BlockState.readMem] using
      mean_exec RowLoss Active Out OutCount hSep hcover (s.withGridIndex idx)
  let frames : Kernel.GridFrames
      (meanAlg RowLoss Active Out OutCount N TILE CHUNKS) grid s := fun idx => {
    final := (hrun idx).choose
    h_exec := (hrun idx).choose_spec.1
    writes := fun addr => addr = (Out, 0) ∨ addr = (OutCount, 0)
    h_writeWithin := by
      intro r o hnot
      have h1 : r ≠ Out ∨ o ≠ 0 := by
        by_contra h; push Not at h; exact hnot (Or.inl (Prod.ext h.1 h.2))
      have h2 : r ≠ OutCount ∨ o ≠ 0 := by
        by_contra h; push Not at h; exact hnot (Or.inr (Prod.ext h.1 h.2))
      exact ((hrun idx).choose_spec.2.2.2 r o h1 h2).symm }
  have hdisjoint : Kernel.GridWritesDisjoint frames := by
    intro p q hne
    exfalso
    apply hne
    apply gridIndex_eq_of_firstAxis
    have hp : (p (firstAxis 1)).val < 1 := (p (firstAxis 1)).isLt
    have hq : (q (firstAxis 1)).val < 1 := (q (firstAxis 1)).isLt
    omega
  refine ⟨⟨Kernel.mergeFrames grid s frames, ⟨⟨frames, hdisjoint, rfl⟩⟩⟩, ?_⟩
  intro sFinal hLaunch
  let idx0 := gridIdx 1 ⟨0, Nat.zero_lt_one⟩
  have huniq : ∀ m : GridIndex grid, m = idx0 := by
    intro m
    apply gridIndex_eq_of_firstAxis
    have hm : (m (firstAxis 1)).val < 1 := (m (firstAxis 1)).isLt
    change (m (firstAxis 1)).val = 0
    omega
  have hDet :
      (hLaunch.frames idx0).final.mem OutCount 0 =
        MemCell.real (∑ i : Fin N, s.readMem Active i.val) ∧
      (hLaunch.frames idx0).final.mem Out 0 =
        MemCell.real ((∑ i : Fin N, s.readMem RowLoss i.val) /
          (∑ i : Fin N, s.readMem Active i.val)) ∧
      ∀ r o, (r ≠ Out ∨ o ≠ 0) → (r ≠ OutCount ∨ o ≠ 0) →
        (hLaunch.frames idx0).final.mem r o = s.mem r o := by
    obtain ⟨t, hExec, h1, h2, h3⟩ := hrun idx0
    have h := (hLaunch.frames idx0).h_exec
    rw [hExec, Option.some.injEq] at h
    rw [← h]
    exact ⟨h1, h2, h3⟩
  refine ⟨?_, ?_, ?_⟩
  · by_cases hw : (hLaunch.frames idx0).writes (OutCount, 0)
    · rw [hLaunch.observeOrdinaryCell idx0 OutCount 0 hw, hDet.1]
    · have hs : s.mem OutCount 0 = MemCell.real (∑ i : Fin N, s.readMem Active i.val) := by
        rw [← hDet.1]
        exact (Kernel.execFrame_mem_eq_initial_of_not_writes idx0 (hLaunch.frames idx0)
          OutCount 0 hw).symm
      have hfp : ¬ Kernel.GridWriteFootprint hLaunch.frames (OutCount, 0) := by
        rintro ⟨m, hm⟩; exact hw (huniq m ▸ hm)
      rw [hLaunch.observeUnwrittenCell OutCount 0 hfp, hs]
  · by_cases hw : (hLaunch.frames idx0).writes (Out, 0)
    · rw [hLaunch.observeOrdinaryCell idx0 Out 0 hw, hDet.2.1]
    · have hs : s.mem Out 0 = MemCell.real ((∑ i : Fin N, s.readMem RowLoss i.val) /
          (∑ i : Fin N, s.readMem Active i.val)) := by
        rw [← hDet.2.1]
        exact (Kernel.execFrame_mem_eq_initial_of_not_writes idx0 (hLaunch.frames idx0)
          Out 0 hw).symm
      have hfp : ¬ Kernel.GridWriteFootprint hLaunch.frames (Out, 0) := by
        rintro ⟨m, hm⟩; exact hw (huniq m ▸ hm)
      rw [hLaunch.observeUnwrittenCell Out 0 hfp, hs]
  · intro r o h1 h2
    by_cases hfp : Kernel.GridWriteFootprint hLaunch.frames (r, o)
    · obtain ⟨m, hm⟩ := hfp
      rw [huniq m] at hm
      rw [hLaunch.observeOrdinaryCell idx0 r o hm]
      exact hDet.2.2 r o h1 h2
    · exact hLaunch.observeUnwrittenCell r o hfp

/-! ### Backward whole-grid correctness (`GridLaunchedOrdinary`) -/

/-- Whole-grid correctness of the backward kernel (`bwdAlg`) on grid `[N]`
under `TargetsValid V ignore_index targets`, `0 < V`, `V ≤ BLOCK_V`, and
`0 ≤ s.readMem ActiveCount 0`. Writes each `DLogits[i * V + c]` and preserves
all other memory cells. -/
theorem bwd_grid_launched_ordinary
    (logitsReg targetsReg dLossReg activeCountReg dLogitsReg : RegionName)
    (ignore_index : Int) {N V BLOCK_V : Nat} (hV : 0 < V) (hVB : V ≤ BLOCK_V)
    (s : BlockState)
    (hvalid : TargetsValid V ignore_index (fun i : Fin N => s.readMemValue .int targetsReg i.val))
    (hcntNN : 0 ≤ s.readMem activeCountReg 0) :
    let logits : Logits N V := fun i c => s.readMem logitsReg (i.val * V + c.val)
    let targets : Targets N := fun i => s.readMemValue .int targetsReg i.val
    let dLoss : ℝ := s.readMem dLossReg 0
    let cnt : ℝ := s.readMem activeCountReg 0
    (∃ final, Nonempty (Kernel.GridLaunchedOrdinary
      (bwdAlg logitsReg targetsReg dLossReg activeCountReg dLogitsReg ignore_index V BLOCK_V) ⟨[N]⟩ s final)) ∧
    ∀ sFinal, Kernel.GridLaunchedOrdinary
      (bwdAlg logitsReg targetsReg dLossReg activeCountReg dLogitsReg ignore_index V BLOCK_V) ⟨[N]⟩ s sFinal →
        (∀ (i : Fin N) (c : Fin V), sFinal.mem dLogitsReg (i.val * V + c.val) = MemCell.real
          (if cnt = 0 then 0
           else match targetIndex? V ignore_index (targets i) with
             | none => 0
             | some k => dLoss * rowGrad (logits i) k c / cnt)) ∧
        (∀ r o, (r ≠ dLogitsReg ∨ N * V ≤ o) → sFinal.mem r o = s.mem r o) := by
  classical
  dsimp only
  let grid : Grid := ⟨[N]⟩
  let logits : Logits N V := fun i c => s.readMem logitsReg (i.val * V + c.val)
  let targets : Targets N := fun i => s.readMemValue .int targetsReg i.val
  let dLoss : ℝ := s.readMem dLossReg 0
  let cnt : ℝ := s.readMem activeCountReg 0
  have hrun : ∀ idx : GridIndex grid,
      ∃ t, exec (bwdAlg logitsReg targetsReg dLossReg activeCountReg dLogitsReg ignore_index V BLOCK_V)
          (s.withGridIndex idx) = some t ∧
        (∀ c : Fin V, t.mem dLogitsReg ((idx (firstAxis N)).val * V + c.val) = MemCell.real
          (if cnt = 0 then 0
           else match targetIndex? V ignore_index (targets (idx (firstAxis N))) with
             | none => 0
             | some k => dLoss * rowGrad (logits (idx (firstAxis N))) k c / cnt)) ∧
        ∀ r o, (r ≠ dLogitsReg ∨ ∀ c : Fin V, o ≠ (idx (firstAxis N)).val * V + c.val) →
          t.mem r o = s.mem r o := by
    intro idx
    have hpid := withGridIndex_pids0 s idx
    have hv : (s.withGridIndex idx).readMemValue .int targetsReg ((s.withGridIndex idx).pids 0) ≠ ignore_index →
        0 ≤ (s.withGridIndex idx).readMemValue .int targetsReg ((s.withGridIndex idx).pids 0) ∧
        (s.withGridIndex idx).readMemValue .int targetsReg ((s.withGridIndex idx).pids 0) < V := by
      simpa only [hpid, BlockState.withGridIndex, BlockState.readMemValue] using hvalid (idx (firstAxis N))
    obtain ⟨t, hExec, hVal, hFrame⟩ :=
      bwd_exec logitsReg targetsReg dLossReg activeCountReg dLogitsReg ignore_index hV hVB (s.withGridIndex idx) hv hcntNN
    refine ⟨t, hExec, ?_, ?_⟩
    · intro c
      simpa only [hpid, logits, targets, dLoss, cnt, BlockState.withGridIndex,
        BlockState.readMem, BlockState.readMemValue] using hVal c
    · intro r o hmiss
      exact hFrame r o (by simpa only [hpid] using hmiss)
  let frames : Kernel.GridFrames
      (bwdAlg logitsReg targetsReg dLossReg activeCountReg dLogitsReg ignore_index V BLOCK_V) grid s := fun idx => {
    final := (hrun idx).choose
    h_exec := (hrun idx).choose_spec.1
    writes := fun addr =>
      addr.1 = dLogitsReg ∧ ∃ c : Fin V, addr.2 = (idx (firstAxis N)).val * V + c.val
    h_writeWithin := by
      intro r o hnot
      have hmiss : r ≠ dLogitsReg ∨ ∀ c : Fin V, o ≠ (idx (firstAxis N)).val * V + c.val := by
        by_contra h
        push Not at h
        exact hnot ⟨h.1, h.2⟩
      exact ((hrun idx).choose_spec.2.2 r o hmiss).symm }
  have hdisjoint : Kernel.GridWritesDisjoint frames := by
    intro p q hne addr ⟨_, c₁, h₁⟩ ⟨_, c₂, h₂⟩
    exact distinct_row_col hV (fun heq => hne (gridIndex_eq_of_firstAxis heq)) c₁ c₂ (h₁.symm.trans h₂)
  refine ⟨⟨Kernel.mergeFrames grid s frames, ⟨⟨frames, hdisjoint, rfl⟩⟩⟩, ?_⟩
  intro sFinal hLaunch
  have hDet : ∀ m : GridIndex grid,
      (∀ c : Fin V, (hLaunch.frames m).final.mem dLogitsReg ((m (firstAxis N)).val * V + c.val) =
        MemCell.real
          (if cnt = 0 then 0
           else match targetIndex? V ignore_index (targets (m (firstAxis N))) with
             | none => 0
             | some k => dLoss * rowGrad (logits (m (firstAxis N))) k c / cnt)) ∧
      ∀ r o, (r ≠ dLogitsReg ∨ ∀ c : Fin V, o ≠ (m (firstAxis N)).val * V + c.val) →
        (hLaunch.frames m).final.mem r o = s.mem r o := by
    intro m
    obtain ⟨t, hExec, h1, h2⟩ := hrun m
    have h := (hLaunch.frames m).h_exec
    rw [hExec, Option.some.injEq] at h
    rw [← h]
    exact ⟨h1, h2⟩
  refine ⟨?_, ?_⟩
  · intro i c
    let idx := gridIdx N i
    have hval : (hLaunch.frames idx).final.mem dLogitsReg (i.val * V + c.val) =
        MemCell.real
          (if cnt = 0 then 0
           else match targetIndex? V ignore_index (targets i) with
             | none => 0
             | some k => dLoss * rowGrad (logits i) k c / cnt) := by
      simpa only [idx, gridIdx_firstAxis] using (hDet idx).1 c
    by_cases hw : (hLaunch.frames idx).writes (dLogitsReg, i.val * V + c.val)
    · rw [hLaunch.observeOrdinaryCell idx dLogitsReg (i.val * V + c.val) hw, hval]
    · have hs : s.mem dLogitsReg (i.val * V + c.val) =
          MemCell.real
            (if cnt = 0 then 0
             else match targetIndex? V ignore_index (targets i) with
               | none => 0
               | some k => dLoss * rowGrad (logits i) k c / cnt) := by
        rw [← hval]
        exact (Kernel.execFrame_mem_eq_initial_of_not_writes idx (hLaunch.frames idx)
          dLogitsReg (i.val * V + c.val) hw).symm
      by_cases hfp : Kernel.GridWriteFootprint hLaunch.frames (dLogitsReg, i.val * V + c.val)
      · obtain ⟨m, hm⟩ := hfp
        have hmi : m ≠ idx := fun h => hw (h ▸ hm)
        have hne : i.val ≠ (m (firstAxis N)).val := fun h =>
          hmi (gridIndex_eq_of_firstAxis h.symm)
        rw [hLaunch.observeOrdinaryCell m dLogitsReg (i.val * V + c.val) hm,
          (hDet m).2 dLogitsReg (i.val * V + c.val)
            (Or.inr fun c' => distinct_row_col hV hne c c'), hs]
      · rw [hLaunch.observeUnwrittenCell dLogitsReg (i.val * V + c.val) hfp, hs]
  · intro r o hout
    by_cases hfp : Kernel.GridWriteFootprint hLaunch.frames (r, o)
    · obtain ⟨m, hm⟩ := hfp
      rw [hLaunch.observeOrdinaryCell m r o hm]
      apply (hDet m).2 r o
      rcases hout with hr | hge
      · exact Or.inl hr
      · refine Or.inr fun c => ?_
        have hmLt : (m (firstAxis N)).val < N := (m (firstAxis N)).isLt
        have hmul : (m (firstAxis N)).val * V + c.val < N * V := by
          calc (m (firstAxis N)).val * V + c.val
              < (m (firstAxis N)).val * V + V := Nat.add_lt_add_left c.isLt _
            _ = ((m (firstAxis N)).val + 1) * V := by rw [Nat.succ_mul]
            _ ≤ N * V := Nat.mul_le_mul_right V hmLt
        omega
    · exact hLaunch.observeUnwrittenCell r o hfp

/-! ### Multi-stage composition (`AlgorithmExecution`) -/

/-- Separate logical buffer allocations for the two-stage forward and backward
cross-entropy launches. -/
inductive CrossEntropyBuffer where
  | logits
  | targets
  | rowLoss
  | active
  | out
  | outCount
  | dLoss
  | dLogits
  deriving DecidableEq

@[simp] private theorem except_ok_bind {α β ε : Type _} (a : α)
    (f : α → Except ε β) :
    (Except.ok a : Except ε α) >>= f = f a := rfl

/-- Checked `AlgorithmSource` views of the three dtype-erased cross-entropy kernels. -/
theorem rowFwd_projection (logitsReg targetsReg rowLossReg activeReg : RegionName)
    (ignore_index : Int) (V BLOCK_V : Nat) :
    (Source.cross_entropy_row_fwd_kernel logitsReg targetsReg rowLossReg activeReg
      ignore_index V BLOCK_V).eraseDType.toAlgorithm? =
      .ok (rowFwdAlg logitsReg targetsReg rowLossReg activeReg ignore_index V BLOCK_V) := by
  simp [Source.cross_entropy_row_fwd_kernel, rowFwdAlg, ComputeKernel.eraseDType,
    ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?, ComputeKernel.fromKernelBody,
    ComputeStmt.toAlgorithm?, ComputeStmt.listToAlgorithm?,
    ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?, ComputeDType.eraseDType,
    Kernel.eraseDType, Stmt.eraseDTypeList, Stmt.eraseDType,
    Op.eraseDType, VeriTile.Triton.eraseDType, NumericDType.eraseDType,
    MemAccess.eraseDType.eq_def, MaskOpt.eraseDType.eq_def]

theorem mean_projection (rowLossReg activeReg outReg outCountReg : RegionName)
    (N TILE CHUNKS : Nat) :
    (Source.cross_entropy_mean_kernel rowLossReg activeReg outReg outCountReg
      (N : Int) TILE CHUNKS).eraseDType.toAlgorithm? =
      .ok (meanAlg rowLossReg activeReg outReg outCountReg N TILE CHUNKS) := by
  simp [Source.cross_entropy_mean_kernel, meanAlg, ComputeKernel.eraseDType,
    ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?, ComputeKernel.fromKernelBody,
    ComputeStmt.toAlgorithm?, ComputeStmt.listToAlgorithm?,
    ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?, ComputeDType.eraseDType,
    Kernel.eraseDType, Stmt.eraseDTypeList, Stmt.eraseDType,
    Op.eraseDType, VeriTile.Triton.eraseDType, NumericDType.eraseDType,
    MemAccess.eraseDType.eq_def, MaskOpt.eraseDType.eq_def]

theorem bwd_projection (logitsReg targetsReg dLossReg activeCountReg dLogitsReg : RegionName)
    (ignore_index : Int) (V BLOCK_V : Nat) :
    (Source.cross_entropy_bwd_kernel logitsReg targetsReg dLossReg activeCountReg
      dLogitsReg ignore_index V BLOCK_V).eraseDType.toAlgorithm? =
      .ok (bwdAlg logitsReg targetsReg dLossReg activeCountReg dLogitsReg ignore_index V BLOCK_V) := by
  simp [Source.cross_entropy_bwd_kernel, bwdAlg, ComputeKernel.eraseDType,
    ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?, ComputeKernel.fromKernelBody,
    ComputeStmt.toAlgorithm?, ComputeStmt.listToAlgorithm?,
    ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?, ComputeDType.eraseDType,
    Kernel.eraseDType, Stmt.eraseDTypeList, Stmt.eraseDType,
    Op.eraseDType, VeriTile.Triton.eraseDType, NumericDType.eraseDType,
    MemAccess.eraseDType.eq_def, MaskOpt.eraseDType.eq_def]

abbrev rowFwdSource (logitsReg targetsReg rowLossReg activeReg : RegionName)
    (ignore_index : Int) (V BLOCK_V : Nat) : AlgorithmSource where
  kernel := (Source.cross_entropy_row_fwd_kernel logitsReg targetsReg rowLossReg activeReg
    ignore_index V BLOCK_V).eraseDType
  projection := rowFwd_projection logitsReg targetsReg rowLossReg activeReg ignore_index V BLOCK_V

abbrev meanSource (rowLossReg activeReg outReg outCountReg : RegionName)
    (N TILE CHUNKS : Nat) : AlgorithmSource where
  kernel := (Source.cross_entropy_mean_kernel rowLossReg activeReg outReg outCountReg
    (N : Int) TILE CHUNKS).eraseDType
  projection := mean_projection rowLossReg activeReg outReg outCountReg N TILE CHUNKS

abbrev bwdSource (logitsReg targetsReg dLossReg activeCountReg dLogitsReg : RegionName)
    (ignore_index : Int) (V BLOCK_V : Nat) : AlgorithmSource where
  kernel := (Source.cross_entropy_bwd_kernel logitsReg targetsReg dLossReg activeCountReg
    dLogitsReg ignore_index V BLOCK_V).eraseDType
  projection := bwd_projection logitsReg targetsReg dLossReg activeCountReg dLogitsReg ignore_index V BLOCK_V

/-- Two-stage forward launch schedule: Stage 1 (`rowFwdSource` on `[N]`) followed
by Stage 2 (`meanSource` on `[1]`). -/
def forwardStages (regions : CrossEntropyBuffer → RegionName)
    (ignore_index : Int) (N V BLOCK_V TILE CHUNKS : Nat) : List AlgorithmStage :=
  [ .ordinary (rowFwdSource (regions .logits) (regions .targets) (regions .rowLoss)
      (regions .active) ignore_index V BLOCK_V) ⟨[N]⟩,
    .ordinary (meanSource (regions .rowLoss) (regions .active) (regions .out)
      (regions .outCount) N TILE CHUNKS) ⟨[1]⟩ ]

/-- Full forward-plus-backward launch schedule: Stage 1 (`rowFwdSource` on `[N]`),
Stage 2 (`meanSource` on `[1]`), and Backward (`bwdSource` on `[N]`) consuming the
`outCount` produced by Stage 2. -/
def fullStages (regions : CrossEntropyBuffer → RegionName)
    (ignore_index : Int) (N V BLOCK_V TILE CHUNKS : Nat) : List AlgorithmStage :=
  forwardStages regions ignore_index N V BLOCK_V TILE CHUNKS ++
    [ .ordinary (bwdSource (regions .logits) (regions .targets) (regions .dLoss)
        (regions .outCount) (regions .dLogits) ignore_index V BLOCK_V) ⟨[N]⟩ ]

/-- Two-stage forward real-semantics correctness for active batches
(`0 < activeCount ignore_index targets`) over `AlgorithmExecution`, assuming
`TargetsValid V ignore_index targets`, `0 < V`, `V ≤ BLOCK_V`, and
`N ≤ CHUNKS * TILE`. -/
theorem crossEntropy_forward_ordinary_correct
    (regions : CrossEntropyBuffer → RegionName) (hInj : Function.Injective regions)
    (ignore_index : Int) {N V BLOCK_V TILE CHUNKS : Nat}
    (hV : 0 < V) (hVB : V ≤ BLOCK_V) (hcover : N ≤ CHUNKS * TILE)
    (s : BlockState)
    (hvalid : TargetsValid V ignore_index
      (fun i : Fin N => s.readMemValue .int (regions .targets) i.val))
    (hpos : 0 < activeCount ignore_index
      (fun i : Fin N => s.readMemValue .int (regions .targets) i.val)) :
    let logits : Logits N V := fun i c => s.readMem (regions .logits) (i.val * V + c.val)
    let targets : Targets N := fun i => s.readMemValue .int (regions .targets) i.val
    (∃ final, Nonempty (AlgorithmExecution
      (forwardStages regions ignore_index N V BLOCK_V TILE CHUNKS) s final)) ∧
    ∀ final, AlgorithmExecution
      (forwardStages regions ignore_index N V BLOCK_V TILE CHUNKS) s final →
        final.readMem (regions .outCount) 0 = (activeCount ignore_index targets : ℝ) ∧
        forwardWith ignore_index logits targets = some (final.readMem (regions .out) 0) ∧
        ∀ r o, (r ≠ regions .rowLoss ∨ N ≤ o) → (r ≠ regions .active ∨ N ≤ o) →
          (r ≠ regions .out ∨ o ≠ 0) → (r ≠ regions .outCount ∨ o ≠ 0) →
          final.mem r o = s.mem r o := by
  dsimp only
  let logits : Logits N V := fun i c => s.readMem (regions .logits) (i.val * V + c.val)
  let targets : Targets N := fun i => s.readMemValue .int (regions .targets) i.val
  have hRLAct : regions .rowLoss ≠ regions .active := fun h => by cases hInj h
  have hOutSep : regions .out ≠ regions .outCount := fun h => by cases hInj h
  obtain ⟨⟨s1, ⟨hL1⟩⟩, hAll1⟩ :=
    rowFwd_grid_launched_ordinary (regions .logits) (regions .targets)
      (regions .rowLoss) (regions .active) hRLAct ignore_index hV hVB s hvalid
  obtain ⟨⟨s2, ⟨hL2⟩⟩, _⟩ :=
    mean_grid_launched_ordinary (regions .rowLoss) (regions .active)
      (regions .out) (regions .outCount) hOutSep hcover s1
  refine ⟨⟨s2, ⟨.cons ⟨hL1⟩ (.cons ⟨hL2⟩ (.nil s2))⟩⟩, ?_⟩
  intro final hTrace
  cases hTrace with
  | @cons _ _ _ mid1 _ hS1 hRest =>
    cases hRest with
    | cons hS2 hNil =>
      cases hNil
      rcases hS1 with ⟨hOrd1⟩
      rcases hS2 with ⟨hOrd2⟩
      obtain ⟨hRL, hAct, hFrame1⟩ := hAll1 mid1 hOrd1
      obtain ⟨_, hAll2⟩ :=
        mean_grid_launched_ordinary (regions .rowLoss) (regions .active)
          (regions .out) (regions .outCount) hOutSep hcover mid1
      obtain ⟨hOutCnt, hOut, hFrame2⟩ := hAll2 final hOrd2
      have hSumAct : (∑ i : Fin N, mid1.readMem (regions .active) i.val) =
          (activeCount ignore_index targets : ℝ) := by
        have hact' : ∀ i : Fin N, mid1.readMem (regions .active) i.val =
            (if targets i ≠ ignore_index then (1 : ℝ) else 0) := fun i => by
          simp [BlockState.readMem, hAct i]; rfl
        calc (∑ i : Fin N, mid1.readMem (regions .active) i.val)
            = ∑ i : Fin N, (if targets i ≠ ignore_index then (1 : ℝ) else 0) :=
              Finset.sum_congr rfl fun i _ => hact' i
          _ = (activeCount ignore_index targets : ℝ) := activeCount_eq_sum_indicator ignore_index targets
      have hSumLoss : (∑ i : Fin N, mid1.readMem (regions .rowLoss) i.val) =
          ∑ i : Fin N, maskedRowLoss ignore_index (logits i) (targets i) := by
        refine Finset.sum_congr rfl fun i _ => ?_
        simp [BlockState.readMem, hRL i]; rfl
      refine ⟨?_, ?_, ?_⟩
      · simp only [BlockState.readMem, hOutCnt]
        exact hSumAct
      · change 0 < activeCount ignore_index targets at hpos
        change forwardWith ignore_index logits targets = some (final.readMem (regions .out) 0)
        have hOutR : final.readMem (regions .out) 0 =
            (∑ i : Fin N, mid1.readMem (regions .rowLoss) i.val) /
              (∑ i : Fin N, mid1.readMem (regions .active) i.val) := by
          simp only [BlockState.readMem, hOut]; rfl
        rw [hOutR, hSumLoss, hSumAct]
        simp [forwardWith, Nat.ne_of_gt hpos]
      · intro r o h1 h2 h3 h4
        exact (hFrame2 r o h3 h4).trans (hFrame1 r o h1 h2)

/-- Explicit all-ignored batch theorem (`activeCount ignore_index targets = 0`)
for the two-stage forward schedule: an execution exists, every execution writes
`OutCount[0] = 0` matching `forwardWith = none`, and exterior memory is
preserved. -/
theorem crossEntropy_forward_allIgnored_ordinary_correct
    (regions : CrossEntropyBuffer → RegionName) (hInj : Function.Injective regions)
    (ignore_index : Int) {N V BLOCK_V TILE CHUNKS : Nat}
    (hV : 0 < V) (hVB : V ≤ BLOCK_V) (hcover : N ≤ CHUNKS * TILE)
    (s : BlockState)
    (hvalid : TargetsValid V ignore_index
      (fun i : Fin N => s.readMemValue .int (regions .targets) i.val))
    (hzero : activeCount ignore_index
      (fun i : Fin N => s.readMemValue .int (regions .targets) i.val) = 0) :
    let logits : Logits N V := fun i c => s.readMem (regions .logits) (i.val * V + c.val)
    let targets : Targets N := fun i => s.readMemValue .int (regions .targets) i.val
    (∃ final, Nonempty (AlgorithmExecution
      (forwardStages regions ignore_index N V BLOCK_V TILE CHUNKS) s final)) ∧
    ∀ final, AlgorithmExecution
      (forwardStages regions ignore_index N V BLOCK_V TILE CHUNKS) s final →
        final.readMem (regions .outCount) 0 = 0 ∧
        forwardWith ignore_index logits targets = none ∧
        ∀ r o, (r ≠ regions .rowLoss ∨ N ≤ o) → (r ≠ regions .active ∨ N ≤ o) →
          (r ≠ regions .out ∨ o ≠ 0) → (r ≠ regions .outCount ∨ o ≠ 0) →
          final.mem r o = s.mem r o := by
  dsimp only
  let logits : Logits N V := fun i c => s.readMem (regions .logits) (i.val * V + c.val)
  let targets : Targets N := fun i => s.readMemValue .int (regions .targets) i.val
  have hRLAct : regions .rowLoss ≠ regions .active := fun h => by cases hInj h
  have hOutSep : regions .out ≠ regions .outCount := fun h => by cases hInj h
  obtain ⟨⟨s1, ⟨hL1⟩⟩, hAll1⟩ :=
    rowFwd_grid_launched_ordinary (regions .logits) (regions .targets)
      (regions .rowLoss) (regions .active) hRLAct ignore_index hV hVB s hvalid
  obtain ⟨⟨s2, ⟨hL2⟩⟩, _⟩ :=
    mean_grid_launched_ordinary (regions .rowLoss) (regions .active)
      (regions .out) (regions .outCount) hOutSep hcover s1
  refine ⟨⟨s2, ⟨.cons ⟨hL1⟩ (.cons ⟨hL2⟩ (.nil s2))⟩⟩, ?_⟩
  intro final hTrace
  cases hTrace with
  | @cons _ _ _ mid1 _ hS1 hRest =>
    cases hRest with
    | cons hS2 hNil =>
      cases hNil
      rcases hS1 with ⟨hOrd1⟩
      rcases hS2 with ⟨hOrd2⟩
      obtain ⟨_, hAct, hFrame1⟩ := hAll1 mid1 hOrd1
      obtain ⟨_, hAll2⟩ :=
        mean_grid_launched_ordinary (regions .rowLoss) (regions .active)
          (regions .out) (regions .outCount) hOutSep hcover mid1
      obtain ⟨hOutCnt, _, hFrame2⟩ := hAll2 final hOrd2
      have hSumAct : (∑ i : Fin N, mid1.readMem (regions .active) i.val) = 0 := by
        have hact' : ∀ i : Fin N, mid1.readMem (regions .active) i.val =
            (if targets i ≠ ignore_index then (1 : ℝ) else 0) := fun i => by
          simp [BlockState.readMem, hAct i]; rfl
        calc (∑ i : Fin N, mid1.readMem (regions .active) i.val)
            = ∑ i : Fin N, (if targets i ≠ ignore_index then (1 : ℝ) else 0) :=
              Finset.sum_congr rfl fun i _ => hact' i
          _ = (activeCount ignore_index targets : ℝ) := activeCount_eq_sum_indicator ignore_index targets
          _ = 0 := by rw [hzero]; norm_num
      refine ⟨?_, ?_, ?_⟩
      · simp only [BlockState.readMem, hOutCnt]
        exact hSumAct
      · simp [forwardWith, hzero]
      · intro r o h1 h2 h3 h4
        exact (hFrame2 r o h3 h4).trans (hFrame1 r o h1 h2)

/-- Full forward-plus-backward real-semantics correctness over
`AlgorithmExecution` for both active and all-ignored batches, assuming
`TargetsValid V ignore_index targets`, `0 < V`, `V ≤ BLOCK_V`, and
`N ≤ CHUNKS * TILE`. -/
theorem crossEntropy_full_ordinary_correct
    (regions : CrossEntropyBuffer → RegionName) (hInj : Function.Injective regions)
    (ignore_index : Int) {N V BLOCK_V TILE CHUNKS : Nat}
    (hV : 0 < V) (hVB : V ≤ BLOCK_V) (hcover : N ≤ CHUNKS * TILE)
    (s : BlockState)
    (hvalid : TargetsValid V ignore_index
      (fun i : Fin N => s.readMemValue .int (regions .targets) i.val)) :
    let logits : Logits N V := fun i c => s.readMem (regions .logits) (i.val * V + c.val)
    let targets : Targets N := fun i => s.readMemValue .int (regions .targets) i.val
    let dLoss : ℝ := s.readMem (regions .dLoss) 0
    (∃ final, Nonempty (AlgorithmExecution
      (fullStages regions ignore_index N V BLOCK_V TILE CHUNKS) s final)) ∧
    ∀ final, AlgorithmExecution
      (fullStages regions ignore_index N V BLOCK_V TILE CHUNKS) s final →
        final.readMem (regions .outCount) 0 = (activeCount ignore_index targets : ℝ) ∧
        (0 < activeCount ignore_index targets →
          forwardWith ignore_index logits targets = some (final.readMem (regions .out) 0)) ∧
        (activeCount ignore_index targets = 0 →
          forwardWith ignore_index logits targets = none ∧
          ∀ (i : Fin N) (c : Fin V), final.readMem (regions .dLogits) (i.val * V + c.val) = 0) ∧
        (∀ (i : Fin N) (c : Fin V), final.readMem (regions .dLogits) (i.val * V + c.val) =
          backwardWith ignore_index logits targets dLoss i c) ∧
        ∀ r o, (r ≠ regions .rowLoss ∨ N ≤ o) → (r ≠ regions .active ∨ N ≤ o) →
          (r ≠ regions .out ∨ o ≠ 0) → (r ≠ regions .outCount ∨ o ≠ 0) →
          (r ≠ regions .dLogits ∨ N * V ≤ o) →
          final.mem r o = s.mem r o := by
  dsimp only
  let logits : Logits N V := fun i c => s.readMem (regions .logits) (i.val * V + c.val)
  let targets : Targets N := fun i => s.readMemValue .int (regions .targets) i.val
  let dLoss : ℝ := s.readMem (regions .dLoss) 0
  have hRLAct : regions .rowLoss ≠ regions .active := fun h => by cases hInj h
  have hOutSep : regions .out ≠ regions .outCount := fun h => by cases hInj h
  have hTgtSep1 : regions .targets ≠ regions .rowLoss := fun h => by cases hInj h
  have hTgtSep2 : regions .targets ≠ regions .active := fun h => by cases hInj h
  have hTgtSep3 : regions .targets ≠ regions .out := fun h => by cases hInj h
  have hTgtSep4 : regions .targets ≠ regions .outCount := fun h => by cases hInj h
  have hLogSep1 : regions .logits ≠ regions .rowLoss := fun h => by cases hInj h
  have hLogSep2 : regions .logits ≠ regions .active := fun h => by cases hInj h
  have hLogSep3 : regions .logits ≠ regions .out := fun h => by cases hInj h
  have hLogSep4 : regions .logits ≠ regions .outCount := fun h => by cases hInj h
  have hDLossSep1 : regions .dLoss ≠ regions .rowLoss := fun h => by cases hInj h
  have hDLossSep2 : regions .dLoss ≠ regions .active := fun h => by cases hInj h
  have hDLossSep3 : regions .dLoss ≠ regions .out := fun h => by cases hInj h
  have hDLossSep4 : regions .dLoss ≠ regions .outCount := fun h => by cases hInj h
  have hOutDL : regions .out ≠ regions .dLogits := fun h => by cases hInj h
  have hOutCntDL : regions .outCount ≠ regions .dLogits := fun h => by cases hInj h
  -- Existence witness
  obtain ⟨⟨s1, ⟨hL1⟩⟩, hAll1⟩ :=
    rowFwd_grid_launched_ordinary (regions .logits) (regions .targets)
      (regions .rowLoss) (regions .active) hRLAct ignore_index hV hVB s hvalid
  obtain ⟨_, hAct1, hF1⟩ := hAll1 s1 hL1
  obtain ⟨⟨s2, ⟨hL2⟩⟩, hAll2⟩ :=
    mean_grid_launched_ordinary (regions .rowLoss) (regions .active)
      (regions .out) (regions .outCount) hOutSep hcover s1
  obtain ⟨hOutCnt2, _, hF2⟩ := hAll2 s2 hL2
  have hTgtEq2 : ∀ i : Fin N, s2.readMemValue .int (regions .targets) i.val = targets i := fun i =>
    readMemValue_congr ((hF2 (regions .targets) i.val (Or.inl hTgtSep3) (Or.inl hTgtSep4)).trans
      (hF1 (regions .targets) i.val (Or.inl hTgtSep1) (Or.inl hTgtSep2)))
  have hValid2 : TargetsValid V ignore_index
      (fun i : Fin N => s2.readMemValue .int (regions .targets) i.val) := by
    intro i; dsimp only; rw [hTgtEq2 i]; exact hvalid i
  have hCntEq2 : s2.readMem (regions .outCount) 0 = (activeCount ignore_index targets : ℝ) := by
    simp only [BlockState.readMem, hOutCnt2]
    have hact1' : ∀ i : Fin N, s1.readMem (regions .active) i.val =
        (if targets i ≠ ignore_index then (1 : ℝ) else 0) := fun i => by
      simp [BlockState.readMem, hAct1 i]; rfl
    calc (∑ i : Fin N, s1.readMem (regions .active) i.val)
        = ∑ i : Fin N, (if targets i ≠ ignore_index then (1 : ℝ) else 0) :=
          Finset.sum_congr rfl fun i _ => hact1' i
      _ = (activeCount ignore_index targets : ℝ) := activeCount_eq_sum_indicator ignore_index targets
  have hCntNN2 : 0 ≤ s2.readMem (regions .outCount) 0 := by
    rw [hCntEq2]; exact Nat.cast_nonneg _
  obtain ⟨⟨s3, ⟨hL3⟩⟩, _⟩ :=
    bwd_grid_launched_ordinary (regions .logits) (regions .targets)
      (regions .dLoss) (regions .outCount) (regions .dLogits) ignore_index hV hVB s2 hValid2 hCntNN2
  have hExist : AlgorithmExecution (fullStages regions ignore_index N V BLOCK_V TILE CHUNKS) s s3 := by
    unfold fullStages forwardStages
    exact .cons ⟨hL1⟩ (.cons ⟨hL2⟩ (.cons ⟨hL3⟩ (.nil s3)))
  refine ⟨⟨s3, ⟨hExist⟩⟩, ?_⟩
  intro final hTrace
  unfold fullStages forwardStages at hTrace
  cases hTrace with
  | @cons _ _ _ mid1 _ hS1 hRest1 =>
    cases hRest1 with
    | @cons _ _ _ mid2 _ hS2 hRest2 =>
      cases hRest2 with
      | cons hS3 hNil =>
        cases hNil
        rcases hS1 with ⟨hOrd1⟩
        rcases hS2 with ⟨hOrd2⟩
        rcases hS3 with ⟨hOrd3⟩
        obtain ⟨hRL, hAct, hFrame1⟩ := hAll1 mid1 hOrd1
        obtain ⟨_, hAll2'⟩ :=
          mean_grid_launched_ordinary (regions .rowLoss) (regions .active)
            (regions .out) (regions .outCount) hOutSep hcover mid1
        obtain ⟨hOutCnt, hOut, hFrame2⟩ := hAll2' mid2 hOrd2
        have hSumAct : (∑ i : Fin N, mid1.readMem (regions .active) i.val) =
            (activeCount ignore_index targets : ℝ) := by
          have hact' : ∀ i : Fin N, mid1.readMem (regions .active) i.val =
              (if targets i ≠ ignore_index then (1 : ℝ) else 0) := fun i => by
            simp [BlockState.readMem, hAct i]; rfl
          calc (∑ i : Fin N, mid1.readMem (regions .active) i.val)
              = ∑ i : Fin N, (if targets i ≠ ignore_index then (1 : ℝ) else 0) :=
                Finset.sum_congr rfl fun i _ => hact' i
            _ = (activeCount ignore_index targets : ℝ) := activeCount_eq_sum_indicator ignore_index targets
        have hSumLoss : (∑ i : Fin N, mid1.readMem (regions .rowLoss) i.val) =
            ∑ i : Fin N, maskedRowLoss ignore_index (logits i) (targets i) := by
          refine Finset.sum_congr rfl fun i _ => ?_
          simp [BlockState.readMem, hRL i]; rfl
        have hCntMid : mid2.readMem (regions .outCount) 0 =
            (activeCount ignore_index targets : ℝ) := by
          simp only [BlockState.readMem, hOutCnt]; exact hSumAct
        have hCntNNMid : 0 ≤ mid2.readMem (regions .outCount) 0 := by
          rw [hCntMid]; exact Nat.cast_nonneg _
        have hTgtMid : ∀ i : Fin N,
            mid2.readMemValue .int (regions .targets) i.val = targets i := fun i =>
          readMemValue_congr ((hFrame2 (regions .targets) i.val (Or.inl hTgtSep3) (Or.inl hTgtSep4)).trans
            (hFrame1 (regions .targets) i.val (Or.inl hTgtSep1) (Or.inl hTgtSep2)))
        have hLogMid : ∀ (i : Fin N) (c : Fin V),
            mid2.readMem (regions .logits) (i.val * V + c.val) = logits i c := fun i c =>
          readMem_congr ((hFrame2 (regions .logits) (i.val * V + c.val)
              (Or.inl hLogSep3) (Or.inl hLogSep4)).trans
            (hFrame1 (regions .logits) (i.val * V + c.val) (Or.inl hLogSep1) (Or.inl hLogSep2)))
        have hDLossMid : mid2.readMem (regions .dLoss) 0 = dLoss :=
          readMem_congr ((hFrame2 (regions .dLoss) 0 (Or.inl hDLossSep3) (Or.inl hDLossSep4)).trans
            (hFrame1 (regions .dLoss) 0 (Or.inl hDLossSep1) (Or.inl hDLossSep2)))
        have hValidMid : TargetsValid V ignore_index
            (fun i : Fin N => mid2.readMemValue .int (regions .targets) i.val) := by
          intro i; dsimp only; rw [hTgtMid i]; exact hvalid i
        obtain ⟨_, hAll3⟩ :=
          bwd_grid_launched_ordinary (regions .logits) (regions .targets)
            (regions .dLoss) (regions .outCount) (regions .dLogits)
            ignore_index hV hVB mid2 hValidMid hCntNNMid
        obtain ⟨hDLog, hFrame3⟩ := hAll3 final hOrd3
        have hBwd : ∀ (i : Fin N) (c : Fin V),
            final.readMem (regions .dLogits) (i.val * V + c.val) =
              backwardWith ignore_index logits targets dLoss i c := by
          intro i c
          have hDLogR : final.readMem (regions .dLogits) (i.val * V + c.val) =
              if mid2.readMem (regions .outCount) 0 = 0 then 0
              else
                match targetIndex? V ignore_index (mid2.readMemValue .int (regions .targets) i.val) with
                | none => 0
                | some k =>
                  mid2.readMem (regions .dLoss) 0 *
                    rowGrad (fun j : Fin V => mid2.readMem (regions .logits) (i.val * V + j.val)) k c /
                    mid2.readMem (regions .outCount) 0 := by
            simp only [BlockState.readMem, hDLog i c]; rfl
          have hLrow : (fun j : Fin V => mid2.readMem (regions .logits) (i.val * V + j.val)) =
              logits i := funext (hLogMid i)
          rw [hDLogR, backwardWith, hCntMid, hTgtMid i, hDLossMid, hLrow]
          by_cases h0 : activeCount ignore_index targets = 0
          · simp [h0]
          · have h0R : (activeCount ignore_index targets : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr h0
            simp only [h0, h0R, ↓reduceIte]
            rfl
        refine ⟨?_, ?_, ?_, hBwd, ?_⟩
        · rw [readMem_congr (hFrame3 (regions .outCount) 0 (Or.inl hOutCntDL))]
          exact hCntMid
        · intro hpos
          change 0 < activeCount ignore_index targets at hpos
          change forwardWith ignore_index logits targets = some (final.readMem (regions .out) 0)
          rw [readMem_congr (hFrame3 (regions .out) 0 (Or.inl hOutDL))]
          have hOutR : mid2.readMem (regions .out) 0 =
              (∑ i : Fin N, mid1.readMem (regions .rowLoss) i.val) /
                (∑ i : Fin N, mid1.readMem (regions .active) i.val) := by
            simp only [BlockState.readMem, hOut]; rfl
          rw [hOutR, hSumLoss, hSumAct]
          simp [forwardWith, Nat.ne_of_gt hpos]
        · intro hzero
          change activeCount ignore_index targets = 0 at hzero
          refine ⟨by change forwardWith ignore_index logits targets = none; simp [forwardWith, hzero], fun i c => ?_⟩
          rw [hBwd i c]
          simp [backwardWith, hzero]
        · intro r o h1 h2 h3 h4 h5
          exact (hFrame3 r o h5).trans ((hFrame2 r o h3 h4).trans (hFrame1 r o h1 h2))

/-- nanoGPT specialization (`ignoreIndex = -1`) tying `fullStages` directly to
`Spec.forward` and `Spec.backward`. -/
theorem crossEntropy_nanoGPT_ordinary_correct
    (regions : CrossEntropyBuffer → RegionName) (hInj : Function.Injective regions)
    {N V BLOCK_V TILE CHUNKS : Nat}
    (hV : 0 < V) (hVB : V ≤ BLOCK_V) (hcover : N ≤ CHUNKS * TILE)
    (s : BlockState)
    (hvalid : TargetsValid V ignoreIndex
      (fun i : Fin N => s.readMemValue .int (regions .targets) i.val)) :
    let logits : Logits N V := fun i c => s.readMem (regions .logits) (i.val * V + c.val)
    let targets : Targets N := fun i => s.readMemValue .int (regions .targets) i.val
    let dLoss : ℝ := s.readMem (regions .dLoss) 0
    (∃ final, Nonempty (AlgorithmExecution
      (fullStages regions ignoreIndex N V BLOCK_V TILE CHUNKS) s final)) ∧
    ∀ final, AlgorithmExecution
      (fullStages regions ignoreIndex N V BLOCK_V TILE CHUNKS) s final →
        final.readMem (regions .outCount) 0 = (activeCount ignoreIndex targets : ℝ) ∧
        (0 < activeCount ignoreIndex targets →
          forward logits targets = some (final.readMem (regions .out) 0)) ∧
        (activeCount ignoreIndex targets = 0 →
          forward logits targets = none ∧
          ∀ (i : Fin N) (c : Fin V), final.readMem (regions .dLogits) (i.val * V + c.val) = 0) ∧
        (∀ (i : Fin N) (c : Fin V), final.readMem (regions .dLogits) (i.val * V + c.val) =
          backward logits targets dLoss i c) ∧
        ∀ r o, (r ≠ regions .rowLoss ∨ N ≤ o) → (r ≠ regions .active ∨ N ≤ o) →
          (r ≠ regions .out ∨ o ≠ 0) → (r ≠ regions .outCount ∨ o ≠ 0) →
          (r ≠ regions .dLogits ∨ N * V ≤ o) →
          final.mem r o = s.mem r o :=
  crossEntropy_full_ordinary_correct regions hInj ignoreIndex hV hVB hcover s hvalid

/-! ### Committed concrete non-degenerate instances -/

private def mkState (mem : RegionName → Nat → MemCell) : BlockState :=
  { mem := mem
    regs := fun _ _ _ => none
    pids := fun _ => 0
    undef := fun _ _ => 0
    numPids := fun _ => 1 }

private def stdRegions : CrossEntropyBuffer → RegionName
  | .logits => ⟨"logits"⟩
  | .targets => ⟨"targets"⟩
  | .rowLoss => ⟨"row_loss"⟩
  | .active => ⟨"active"⟩
  | .out => ⟨"out"⟩
  | .outCount => ⟨"out_count"⟩
  | .dLoss => ⟨"d_loss"⟩
  | .dLogits => ⟨"d_logits"⟩

private theorem stdRegions_injective : Function.Injective stdRegions := by
  intro a b h
  cases a <;> cases b <;> first | rfl | (simp [stdRegions] at h)

/-- Committed concrete GPT-2 vocabulary instance (`V = 50257`, `BLOCK_V = 65536`,
`N = 2`, `ignoreIndex = -1`): row 0 has active target `50256` (`V - 1`, the
last valid GPT-2 token id), row 1 is ignored (`-1`), and an exterior sentinel
cell `("ext", 0) = 77` is preserved across the full forward+backward schedule. -/
private def gpt2Init : BlockState :=
  mkState fun r o =>
    if r = "logits" ∧ o = 0 then MemCell.real 2
    else if r = "logits" ∧ o = 50256 then MemCell.real 3
    else if r = "targets" ∧ o = 0 then MemCell.of .int 50256
    else if r = "targets" ∧ o = 1 then MemCell.of .int (-1)
    else if r = "d_loss" ∧ o = 0 then MemCell.real 1
    else if r = "ext" ∧ o = 0 then MemCell.real 77
    else MemCell.real 0

theorem gpt2_50257_full_ordinary_instance :
    (∃ final, Nonempty (AlgorithmExecution
      (fullStages stdRegions ignoreIndex 2 50257 65536 4 1) gpt2Init final)) ∧
    ∀ final, AlgorithmExecution
      (fullStages stdRegions ignoreIndex 2 50257 65536 4 1) gpt2Init final →
        final.readMem "out_count" 0 = 1 ∧
        forward (N := 2) (V := 50257)
          (fun i c => gpt2Init.readMem "logits" (i.val * 50257 + c.val))
          (fun i => gpt2Init.readMemValue .int "targets" i.val) =
          some (final.readMem "out" 0) ∧
        final.readMem "d_logits" (1 * 50257 + 0) = 0 ∧
        final.readMem "ext" 0 = 77 := by
  have ht0 : gpt2Init.readMemValue .int "targets" 0 = 50256 :=
    readMemValue_int_of (by simp [gpt2Init, mkState])
  have ht1 : gpt2Init.readMemValue .int "targets" 1 = -1 :=
    readMemValue_int_of (by simp [gpt2Init, mkState])
  have hvalid : TargetsValid 50257 ignoreIndex
      (fun i : Fin 2 => gpt2Init.readMemValue .int (stdRegions .targets) i.val) := by
    intro i hne
    fin_cases i
    · change 0 ≤ gpt2Init.readMemValue .int "targets" 0 ∧ gpt2Init.readMemValue .int "targets" 0 < (50257 : Nat)
      rw [ht0]; decide
    · exfalso; apply hne
      change gpt2Init.readMemValue .int "targets" 1 = ignoreIndex
      rw [ht1]; rfl
  have hact : activeCount ignoreIndex
      (fun i : Fin 2 => gpt2Init.readMemValue .int (stdRegions .targets) i.val) = 1 := by
    unfold activeCount
    have hf : (Finset.univ.filter fun i : Fin 2 =>
        gpt2Init.readMemValue .int (stdRegions .targets) i.val ≠ ignoreIndex) = {⟨0, by decide⟩} := by
      ext i; fin_cases i
      · simp [stdRegions, ht0, ignoreIndex]
      · simp [stdRegions, ht1, ignoreIndex]
    rw [hf, Finset.card_singleton]
  obtain ⟨hex, hall⟩ :=
    crossEntropy_nanoGPT_ordinary_correct stdRegions stdRegions_injective
      (N := 2) (V := 50257) (BLOCK_V := 65536) (TILE := 4) (CHUNKS := 1)
      (by decide) (by decide) (by decide) gpt2Init hvalid
  refine ⟨hex, fun final hTrace => ?_⟩
  obtain ⟨hCnt, hFwd, _, hBwd, hFrame⟩ := hall final hTrace
  refine ⟨?_, ?_, ?_, ?_⟩
  · change final.readMem (stdRegions .outCount) 0 = 1
    rw [hCnt, hact]; norm_num
  · exact hFwd (by omega)
  · have hb : final.readMem "d_logits" (1 * 50257 + 0) =
        backward (N := 2) (V := 50257)
          (fun i c => gpt2Init.readMem "logits" (i.val * 50257 + c.val))
          (fun i => gpt2Init.readMemValue .int "targets" i.val)
          (gpt2Init.readMem "d_loss" 0) ⟨1, by decide⟩ ⟨0, by decide⟩ :=
      hBwd ⟨1, by decide⟩ ⟨0, by decide⟩
    rw [hb]
    simp [backward, backwardWith, targetIndex?, ht1, ignoreIndex]
  · have hf := hFrame "ext" 0 (Or.inl (by decide)) (Or.inl (by decide))
      (Or.inl (by decide)) (Or.inl (by decide)) (Or.inl (by decide))
    rw [readMem_congr hf]
    simp [gpt2Init, mkState, BlockState.readMem]

/-- Non-uniform mixed active/ignored instance (`N = 3`, `V = 3`, `BLOCK_V = 4`,
`TILE = 2`, `CHUNKS = 2`, targets `[2, -1, 0]`): exercises multi-chunk Stage 2
reduction (`2` chunks of width `2` covering `N = 3`), mixed active/ignored
masking (`activeCount = 2`), non-uniform logits, and exterior frame. -/
private def mixedInit : BlockState :=
  mkState fun r o =>
    if r = "logits" ∧ o = 0 then MemCell.real 1
    else if r = "logits" ∧ o = 1 then MemCell.real 2
    else if r = "logits" ∧ o = 2 then MemCell.real 3
    else if r = "logits" ∧ o = 6 then MemCell.real 4
    else if r = "logits" ∧ o = 7 then MemCell.real 1
    else if r = "logits" ∧ o = 8 then MemCell.real 0
    else if r = "targets" ∧ o = 0 then MemCell.of .int 2
    else if r = "targets" ∧ o = 1 then MemCell.of .int (-1)
    else if r = "targets" ∧ o = 2 then MemCell.of .int 0
    else if r = "d_loss" ∧ o = 0 then MemCell.real 2
    else if r = "ext" ∧ o = 0 then MemCell.real 55
    else MemCell.real 0

theorem mixed_batch_full_ordinary_instance :
    (∃ final, Nonempty (AlgorithmExecution
      (fullStages stdRegions ignoreIndex 3 3 4 2 2) mixedInit final)) ∧
    ∀ final, AlgorithmExecution
      (fullStages stdRegions ignoreIndex 3 3 4 2 2) mixedInit final →
        final.readMem "out_count" 0 = 2 ∧
        forward (N := 3) (V := 3)
          (fun i c => mixedInit.readMem "logits" (i.val * 3 + c.val))
          (fun i => mixedInit.readMemValue .int "targets" i.val) =
          some (final.readMem "out" 0) ∧
        final.readMem "d_logits" (1 * 3 + 0) = 0 ∧
        final.readMem "ext" 0 = 55 := by
  have ht0 : mixedInit.readMemValue .int "targets" 0 = 2 :=
    readMemValue_int_of (by simp [mixedInit, mkState])
  have ht1 : mixedInit.readMemValue .int "targets" 1 = -1 :=
    readMemValue_int_of (by simp [mixedInit, mkState])
  have ht2 : mixedInit.readMemValue .int "targets" 2 = 0 :=
    readMemValue_int_of (by simp [mixedInit, mkState])
  have hvalid : TargetsValid 3 ignoreIndex
      (fun i : Fin 3 => mixedInit.readMemValue .int (stdRegions .targets) i.val) := by
    intro i hne
    fin_cases i
    · change 0 ≤ mixedInit.readMemValue .int "targets" 0 ∧ mixedInit.readMemValue .int "targets" 0 < (3 : Nat)
      rw [ht0]; decide
    · exfalso; apply hne
      change mixedInit.readMemValue .int "targets" 1 = ignoreIndex
      rw [ht1]; rfl
    · change 0 ≤ mixedInit.readMemValue .int "targets" 2 ∧ mixedInit.readMemValue .int "targets" 2 < (3 : Nat)
      rw [ht2]; decide
  have hact : activeCount ignoreIndex
      (fun i : Fin 3 => mixedInit.readMemValue .int (stdRegions .targets) i.val) = 2 := by
    unfold activeCount
    have hf : (Finset.univ.filter fun i : Fin 3 =>
        mixedInit.readMemValue .int (stdRegions .targets) i.val ≠ ignoreIndex) =
        {⟨0, by decide⟩, ⟨2, by decide⟩} := by
      ext i; fin_cases i
      · simp [stdRegions, ht0, ignoreIndex]
      · simp [stdRegions, ht1, ignoreIndex]
      · simp [stdRegions, ht2, ignoreIndex]
    rw [hf]
    decide
  obtain ⟨hex, hall⟩ :=
    crossEntropy_nanoGPT_ordinary_correct stdRegions stdRegions_injective
      (N := 3) (V := 3) (BLOCK_V := 4) (TILE := 2) (CHUNKS := 2)
      (by decide) (by decide) (by decide) mixedInit hvalid
  refine ⟨hex, fun final hTrace => ?_⟩
  obtain ⟨hCnt, hFwd, _, hBwd, hFrame⟩ := hall final hTrace
  refine ⟨?_, ?_, ?_, ?_⟩
  · change final.readMem (stdRegions .outCount) 0 = 2
    rw [hCnt, hact]; norm_num
  · exact hFwd (by omega)
  · have hb : final.readMem "d_logits" (1 * 3 + 0) =
        backward (N := 3) (V := 3)
          (fun i c => mixedInit.readMem "logits" (i.val * 3 + c.val))
          (fun i => mixedInit.readMemValue .int "targets" i.val)
          (mixedInit.readMem "d_loss" 0) ⟨1, by decide⟩ ⟨0, by decide⟩ :=
      hBwd ⟨1, by decide⟩ ⟨0, by decide⟩
    rw [hb]
    simp [backward, backwardWith, targetIndex?, ht1, ignoreIndex]
  · have hf := hFrame "ext" 0 (Or.inl (by decide)) (Or.inl (by decide))
      (Or.inl (by decide)) (Or.inl (by decide)) (Or.inl (by decide))
    rw [readMem_congr hf]
    simp [mixedInit, mkState, BlockState.readMem]

/-- Committed all-ignored batch instance (`N = 2`, `V = 3`, `BLOCK_V = 4`,
targets `[-1, -1]`): `OutCount[0] = 0`, `forward = none`, every `DLogits` cell
is `0`, and exterior sentinel is preserved. -/
private def allIgnoredInit : BlockState :=
  mkState fun r o =>
    if r = "targets" ∧ (o = 0 ∨ o = 1) then MemCell.of .int (-1)
    else if r = "d_loss" ∧ o = 0 then MemCell.real 1
    else if r = "d_logits" ∧ o = 0 then MemCell.real 99
    else if r = "ext" ∧ o = 0 then MemCell.real 42
    else MemCell.real 0

theorem all_ignored_full_ordinary_instance :
    (∃ final, Nonempty (AlgorithmExecution
      (fullStages stdRegions ignoreIndex 2 3 4 4 1) allIgnoredInit final)) ∧
    ∀ final, AlgorithmExecution
      (fullStages stdRegions ignoreIndex 2 3 4 4 1) allIgnoredInit final →
        final.readMem "out_count" 0 = 0 ∧
        forward (N := 2) (V := 3)
          (fun i c => allIgnoredInit.readMem "logits" (i.val * 3 + c.val))
          (fun i => allIgnoredInit.readMemValue .int "targets" i.val) = none ∧
        (∀ (i : Fin 2) (c : Fin 3), final.readMem "d_logits" (i.val * 3 + c.val) = 0) ∧
        final.readMem "ext" 0 = 42 := by
  have ht0 : allIgnoredInit.readMemValue .int "targets" 0 = -1 :=
    readMemValue_int_of (by simp [allIgnoredInit, mkState])
  have ht1 : allIgnoredInit.readMemValue .int "targets" 1 = -1 :=
    readMemValue_int_of (by simp [allIgnoredInit, mkState])
  have hvalid : TargetsValid 3 ignoreIndex
      (fun i : Fin 2 => allIgnoredInit.readMemValue .int (stdRegions .targets) i.val) := by
    intro i hne
    exfalso; apply hne
    fin_cases i
    · change allIgnoredInit.readMemValue .int "targets" 0 = ignoreIndex; rw [ht0]; rfl
    · change allIgnoredInit.readMemValue .int "targets" 1 = ignoreIndex; rw [ht1]; rfl
  have hzero : activeCount ignoreIndex
      (fun i : Fin 2 => allIgnoredInit.readMemValue .int (stdRegions .targets) i.val) = 0 := by
    rw [activeCount_eq_zero_iff]
    intro i
    fin_cases i
    · change allIgnoredInit.readMemValue .int "targets" 0 = ignoreIndex; rw [ht0]; rfl
    · change allIgnoredInit.readMemValue .int "targets" 1 = ignoreIndex; rw [ht1]; rfl
  obtain ⟨hex, hall⟩ :=
    crossEntropy_nanoGPT_ordinary_correct stdRegions stdRegions_injective
      (N := 2) (V := 3) (BLOCK_V := 4) (TILE := 4) (CHUNKS := 1)
      (by decide) (by decide) (by decide) allIgnoredInit hvalid
  refine ⟨hex, fun final hTrace => ?_⟩
  obtain ⟨hCnt, _, hZero, _, hFrame⟩ := hall final hTrace
  obtain ⟨hNone, hDLog⟩ := hZero hzero
  refine ⟨?_, hNone, hDLog, ?_⟩
  · change final.readMem (stdRegions .outCount) 0 = 0
    rw [hCnt, hzero]; norm_num
  · have hf := hFrame "ext" 0 (Or.inl (by decide)) (Or.inl (by decide))
      (Or.inl (by decide)) (Or.inl (by decide)) (Or.inl (by decide))
    rw [readMem_congr hf]
    simp [allIgnoredInit, mkState, BlockState.readMem]

/-! ### Committed negative witnesses -/

/-- Negative witness 1 (`BLOCK_V < V` truncation): running `bwdAlg` with
`BLOCK_V = 2` on a `V = 3` problem never covers column `2`, leaving sentinel
`DLogits[2] = 99` untouched instead of writing the true gradient. -/
theorem neg_truncation_block_lt_vocab :
    let s : BlockState := mkState fun r o =>
      if r = "targets" ∧ o = 0 then MemCell.of .int 0
      else if r = "d_loss" ∧ o = 0 then MemCell.real 1
      else if r = "out_count" ∧ o = 0 then MemCell.real 1
      else if r = "d_logits" ∧ o = 2 then MemCell.real 99
      else MemCell.real 0
    ∃ F, exec (bwdAlg "logits" "targets" "d_loss" "out_count" "d_logits" (-1) 2 2) s = some F ∧
      F.readMem "d_logits" 2 = 99 ∧
      F.readMem "d_logits" 2 ≠ backward (N := 1) (V := 3)
        (fun _ _ => 0) (fun _ => 0) 1 ⟨0, by decide⟩ ⟨2, by decide⟩ := by
  dsimp only
  let s : BlockState := mkState fun r o =>
    if r = "targets" ∧ o = 0 then MemCell.of .int 0
    else if r = "d_loss" ∧ o = 0 then MemCell.real 1
    else if r = "out_count" ∧ o = 0 then MemCell.real 1
    else if r = "d_logits" ∧ o = 2 then MemCell.real 99
    else MemCell.real 0
  have ht0 : s.readMemValue .int "targets" 0 = 0 :=
    readMemValue_int_of (by simp [s, mkState])
  have hv : s.readMemValue .int "targets" (s.pids 0) ≠ (-1) →
      0 ≤ s.readMemValue .int "targets" (s.pids 0) ∧ s.readMemValue .int "targets" (s.pids 0) < (2 : Nat) := by
    intro _; change 0 ≤ s.readMemValue .int "targets" 0 ∧ s.readMemValue .int "targets" 0 < (2 : Nat)
    rw [ht0]; decide
  have hnn : 0 ≤ s.readMem "out_count" 0 := by
    simp [s, mkState, BlockState.readMem]
  obtain ⟨F, hExec, _, hFrame⟩ :=
    bwd_exec "logits" "targets" "d_loss" "out_count" "d_logits" (-1) (V := 2) (BLOCK_V := 2)
      (by decide) (by decide) s hv hnn
  have h2 : F.mem "d_logits" 2 = s.mem "d_logits" 2 :=
    hFrame "d_logits" 2 (Or.inr fun j => by
      have hj : j.val < 2 := j.isLt
      change (2 : Nat) ≠ 0 * 2 + j.val; omega)
  refine ⟨F, hExec, ?_, ?_⟩
  · rw [readMem_congr h2]
    simp [s, mkState, BlockState.readMem]
  · rw [readMem_congr h2]
    have h99 : s.readMem "d_logits" 2 = 99 := by simp [s, mkState, BlockState.readMem]
    rw [h99]
    have hgrad : backward (N := 1) (V := 3) (fun _ _ => 0) (fun _ => 0) 1
        ⟨0, by decide⟩ ⟨2, by decide⟩ = 1 / 3 := by
      have hact1 : activeCount ignoreIndex (fun _ : Fin 1 => (0 : Int)) = 1 := by
        unfold activeCount; decide
      have hidx0 : targetIndex? 3 ignoreIndex 0 = some ⟨0, by decide⟩ := by
        simp [targetIndex?, ignoreIndex]
      have hsum : sumExp (fun _ : Fin 3 => (0 : ℝ)) = 3 := by
        simp [sumExp]
      simp only [backward, backwardWith, hact1, hidx0, rowGrad, softmax, hsum]
      norm_num
    rw [hgrad]
    norm_num

/-- Negative witness 2 (wrong `ignore_index = -100` vs nanoGPT `-1`): running
`rowFwdAlg` with `ignore_index = -100` on a row with target `-1` marks it
active (`Active[0] = 1`), disagreeing with nanoGPT's `ignoreIndex = -1`
(`Active[0] = 0`). -/
theorem neg_wrong_ignore_index_minus_100 :
    let s : BlockState := mkState fun r o =>
      if r = "targets" ∧ o = 0 then MemCell.of .int (-1)
      else MemCell.real 0
    ∃ F, exec (rowFwdAlg "logits" "targets" "row_loss" "active" (-100) 2 2) s = some F ∧
      F.readMem "active" 0 = 1 ∧
      ∃ Fgood, exec (rowFwdAlg "logits" "targets" "row_loss" "active" (-1) 2 2) s = some Fgood ∧
        Fgood.readMem "active" 0 = 0 := by
  dsimp only
  let s : BlockState := mkState fun r o =>
    if r = "targets" ∧ o = 0 then MemCell.of .int (-1)
    else MemCell.real 0
  have ht0 : s.readMemValue .int "targets" 0 = -1 :=
    readMemValue_int_of (by simp [s, mkState])
  obtain ⟨F, hE, hA⟩ :=
    rowFwd_active_exec "logits" "targets" "row_loss" "active" (-100) (V := 2) (BLOCK_V := 2)
      (by decide) (by decide) s
  obtain ⟨Fg, hEg, hAg⟩ :=
    rowFwd_active_exec "logits" "targets" "row_loss" "active" (-1) (V := 2) (BLOCK_V := 2)
      (by decide) (by decide) s
  refine ⟨F, hE, ?_, Fg, hEg, ?_⟩
  · have hA0 : F.mem "active" 0 = MemCell.real (if s.readMemValue .int "targets" 0 ≠ -100 then 1 else 0) := hA
    simp [BlockState.readMem, hA0, ht0]
  · have hAg0 : Fg.mem "active" 0 = MemCell.real (if s.readMemValue .int "targets" 0 ≠ -1 then 1 else 0) := hAg
    simp [BlockState.readMem, hAg0, ht0]

/-- Negative witness 3 (dividing by total `N` instead of `activeCount`): on a
2-row batch with 1 active row and 1 ignored row, dividing the row-loss sum by
`N = 2` yields half the true `forward` loss (`log 2 / 2 ≠ log 2`). -/
theorem neg_unmasked_denominator_disagrees :
    let logits : Logits 2 2 := fun _ _ => 0
    let targets : Targets 2 := fun i => if i.val = 0 then 0 else -1
    forward logits targets = some (Real.log 2) ∧
    (∑ i : Fin 2, maskedRowLoss ignoreIndex (logits i) (targets i)) / (2 : ℝ) ≠ Real.log 2 := by
  dsimp only
  let logits : Logits 2 2 := fun _ _ => 0
  let targets : Targets 2 := fun i => if i.val = 0 then 0 else -1
  have hact : activeCount ignoreIndex targets = 1 := by
    unfold activeCount targets ignoreIndex; decide
  have hsum : (∑ i : Fin 2, maskedRowLoss ignoreIndex (logits i) (targets i)) = Real.log 2 := by
    rw [Fin.sum_univ_two]
    have h0 : targetIndex? 2 ignoreIndex (targets 0) = some ⟨0, by decide⟩ := by
      simp [targetIndex?, targets, ignoreIndex]
    have h1 : targetIndex? 2 ignoreIndex (targets 1) = none := by
      simp [targetIndex?, targets, ignoreIndex]
    have hlse : logSumExp (logits 0) = Real.log 2 := by
      simp [logSumExp, sumExp, logits]
    simp [maskedRowLoss, h0, h1, rowLoss, hlse, logits]
  have hlog2 : 0 < Real.log 2 := Real.log_pos (by norm_num)
  refine ⟨?_, ?_⟩
  · change forwardWith ignoreIndex logits targets = some (Real.log 2)
    unfold forwardWith
    rw [hact, hsum]
    norm_num
  · rw [hsum]
    linarith

#axiomsClean rowFwd_grid_launched_ordinary
#axiomsClean mean_grid_launched_ordinary
#axiomsClean bwd_grid_launched_ordinary
#axiomsClean crossEntropy_forward_ordinary_correct
#axiomsClean crossEntropy_forward_allIgnored_ordinary_correct
#axiomsClean crossEntropy_full_ordinary_correct
#axiomsClean crossEntropy_nanoGPT_ordinary_correct
#axiomsClean gpt2_50257_full_ordinary_instance
#axiomsClean mixed_batch_full_ordinary_instance
#axiomsClean all_ignored_full_ordinary_instance
#axiomsClean neg_truncation_block_lt_vocab
#axiomsClean neg_wrong_ignore_index_minus_100
#axiomsClean neg_unmasked_denominator_disagrees

end

end VeriTile.Bench.NanoGPT.CrossEntropy
