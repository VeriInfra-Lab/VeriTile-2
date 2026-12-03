import VeriTile.Meta.StatementAudit
import bench.nanogpt.gelu.triton.Kernels
import VeriTile.Triton.Launch.Composition

/-! Grid-level real-semantics correctness for exact-erf GELU forward and
backward (#901). Each 1D program `j : Fin n` owns output cell `(OUT, j)` or
`(DX, j)` and writes no other cell. An ordinary launch exists, and every
ordinary grid launch (`Kernel.GridLaunchedOrdinary`) ends with the exact
real-semantics outputs on `0..n-1` and preserves every cell outside that slice. -/
namespace VeriTile.Bench.NanoGPT.GELU.Triton
open VeriTile.Triton

private def firstAxis (n : Nat) : Fin (Grid.mk [n]).rank := ⟨0, Nat.zero_lt_one⟩

private def gridIdx (n : Nat) (j : Fin n) : GridIndex ⟨[n]⟩ := fun ax => by
  obtain ⟨a, ha⟩ := ax
  have h : a < 1 := ha
  obtain rfl : a = 0 := by omega
  exact j

private theorem gridIdx_firstAxis (n : Nat) (j : Fin n) :
    gridIdx n j (firstAxis n) = j := rfl

private theorem gridIndex_eq_of_firstAxis {n : Nat} {p q : GridIndex ⟨[n]⟩}
    (h : (p (firstAxis n)).val = (q (firstAxis n)).val) : p = q := by
  funext ax
  obtain ⟨a, ha⟩ := ax
  have hlt : a < 1 := ha
  obtain rfl : a = 0 := by omega
  exact Fin.ext h

private theorem withGridIndex_readMemValue {n : Nat} (s : BlockState) (idx : GridIndex ⟨[n]⟩)
    (d : TileDType) (r : RegionName) (i : Nat) :
    (s.withGridIndex idx).readMemValue d r i = s.readMemValue d r i := rfl

private theorem grid_of_pointwise_write (k : ComputeKernel) (out : RegionName) (n : Nat)
    (s : BlockState) (vals : Fin n → ℝ)
    (hstep : ∀ j : Fin n,
      ∃ t, exec k.toAlgKernel (s.withGridIndex (gridIdx n j)) = some t ∧
        t.mem = ((s.withGridIndex (gridIdx n j)).writeMemTyped .real out j.val (some (vals j))).mem) :
    (∃ final, Nonempty (Kernel.GridLaunchedOrdinary k.toAlgKernel ⟨[n]⟩ s final)) ∧
    ∀ sFinal, Kernel.GridLaunchedOrdinary k.toAlgKernel ⟨[n]⟩ s sFinal →
      (∀ j : Fin n, sFinal.mem out j.val = MemCell.of .real (some (vals j))) ∧
      (∀ j : Fin n, sFinal.readMemValue .real out j.val = some (vals j)) ∧
      (∀ r i, (r ≠ out ∨ n ≤ i) → sFinal.mem r i = s.mem r i) := by
  classical
  let grid : Grid := ⟨[n]⟩
  have hrun : ∀ idx : GridIndex grid,
      ∃ t, exec k.toAlgKernel (s.withGridIndex idx) = some t ∧
        t.mem = ((s.withGridIndex idx).writeMemTyped .real out
          (idx (firstAxis n)).val (some (vals (idx (firstAxis n))))).mem := by
    intro idx
    have heq : gridIdx n (idx (firstAxis n)) = idx :=
      gridIndex_eq_of_firstAxis rfl
    simpa only [heq] using hstep (idx (firstAxis n))
  let frames : Kernel.GridFrames k.toAlgKernel grid s := fun idx => {
    final := (hrun idx).choose
    h_exec := (hrun idx).choose_spec.1
    writes := fun a => a = (out, (idx (firstAxis n)).val)
    h_writeWithin := by
      intro r i hnot
      rw [(hrun idx).choose_spec.2]
      have hne : r ≠ out ∨ i ≠ (idx (firstAxis n)).val := by
        by_contra h
        push Not at h
        exact hnot (Prod.ext h.1 h.2)
      rcases hne with hr | hi
      · simp [BlockState.writeMemTyped, BlockState.writeMemAs, hr]
      · simp [BlockState.writeMemTyped, BlockState.writeMemAs, hi] }
  have disjoint : Kernel.GridWritesDisjoint frames := by
    intro p q hne addr hp hq
    exact hne (gridIndex_eq_of_firstAxis (congrArg Prod.snd (hp.symm.trans hq)))
  refine ⟨⟨Kernel.mergeFrames grid s frames, ⟨⟨frames, disjoint, rfl⟩⟩⟩, ?_⟩
  intro sFinal hLaunch
  have hFinal_mem : ∀ m : GridIndex grid,
      (hLaunch.frames m).final.mem = ((s.withGridIndex m).writeMemTyped .real out
        (m (firstAxis n)).val (some (vals (m (firstAxis n))))).mem := by
    intro m
    obtain ⟨t, hEx, hMem⟩ := hrun m
    have h := (hLaunch.frames m).h_exec
    rw [hEx, Option.some.injEq] at h
    rw [← h, hMem]
  have hFinal_other : ∀ (m : GridIndex grid) (r : RegionName) (i : Nat),
      (r ≠ out ∨ i ≠ (m (firstAxis n)).val) → (hLaunch.frames m).final.mem r i = s.mem r i := by
    intro m r i hne
    rw [hFinal_mem m]
    rcases hne with hr | hi
    · simp [BlockState.writeMemTyped, BlockState.writeMemAs, hr]
    · simp [BlockState.writeMemTyped, BlockState.writeMemAs, hi]
  have hcell_eq : ∀ j : Fin n, sFinal.mem out j.val = MemCell.of .real (some (vals j)) := by
    intro j
    let idx := gridIdx n j
    have hidx_val : (hLaunch.frames idx).final.mem out j.val = MemCell.of .real (some (vals j)) := by
      rw [hFinal_mem idx]
      simp [idx, gridIdx_firstAxis, BlockState.writeMemTyped, BlockState.writeMemAs]
    by_cases hw : (hLaunch.frames idx).writes (out, j.val)
    · rw [hLaunch.observeOrdinaryCell idx out j.val hw, hidx_val]
    · have hs : s.mem out j.val = MemCell.of .real (some (vals j)) := by
        rw [← hidx_val]
        exact (Kernel.execFrame_mem_eq_initial_of_not_writes idx (hLaunch.frames idx) out j.val hw).symm
      by_cases hfp : Kernel.GridWriteFootprint hLaunch.frames (out, j.val)
      · obtain ⟨m, hm⟩ := hfp
        have hmi : m ≠ idx := fun h => hw (h ▸ hm)
        have hne : j.val ≠ (m (firstAxis n)).val := fun h =>
          hmi (gridIndex_eq_of_firstAxis h.symm)
        rw [hLaunch.observeOrdinaryCell m out j.val hm,
          hFinal_other m out j.val (Or.inr hne), hs]
      · rw [hLaunch.observeUnwrittenCell out j.val hfp, hs]
  refine ⟨hcell_eq, ?_, ?_⟩
  · intro j
    rw [BlockState.readMemValue_real]
    congr 1
    unfold BlockState.readMem
    rw [hcell_eq j]
    simp [MemCell.readAs, MemCell.of]
  · intro r i hout
    by_cases hfp : Kernel.GridWriteFootprint hLaunch.frames (r, i)
    · obtain ⟨m, hm⟩ := hfp
      rw [hLaunch.observeOrdinaryCell m r i hm]
      apply hFinal_other m r i
      rcases hout with hr | hi
      · exact Or.inl hr
      · exact Or.inr (Nat.ne_of_gt (lt_of_lt_of_le (m (firstAxis n)).isLt hi))
    · exact hLaunch.observeUnwrittenCell r i hfp

/-- Whole-grid real-semantics correctness for exact-erf GELU forward over a 1D
launch of `n` programs. An ordinary launch exists, and every ordinary grid
launch (`Kernel.GridLaunchedOrdinary`) ends with `out[j] = forward (xs j)` (as
a tagged real cell and via `readMemValue .real`) for every `j < n`, and leaves
every cell outside `out[0..n-1]` unchanged. -/
theorem forward_grid (x out : RegionName) (n : Nat) (s : BlockState) (xs : Fin n → ℝ)
    (hx : ∀ j : Fin n, s.readMemValue .real x j.val = some (xs j)) :
    (∃ final, Nonempty (Kernel.GridLaunchedOrdinary (Source.gelu_forward x out).toAlgKernel
        ⟨[n]⟩ s final)) ∧
    ∀ sFinal, Kernel.GridLaunchedOrdinary (Source.gelu_forward x out).toAlgKernel
        ⟨[n]⟩ s sFinal →
      (∀ j : Fin n, sFinal.mem out j.val = MemCell.of .real (some (forward (xs j)))) ∧
      (∀ j : Fin n, sFinal.readMemValue .real out j.val = some (forward (xs j))) ∧
      (∀ r i, (r ≠ out ∨ n ≤ i) → sFinal.mem r i = s.mem r i) := by
  apply grid_of_pointwise_write (Source.gelu_forward x out) out n s (fun j => forward (xs j))
  intro j
  have hpid : (s.withGridIndex (gridIdx n j)).pids 0 = j.val :=
    BlockState.withGridIndex_pids_in_rank s (gridIdx n j) (firstAxis n)
  have hxj : (s.withGridIndex (gridIdx n j)).readMemValue .real x
      ((s.withGridIndex (gridIdx n j)).pids 0) = some (xs j) := by
    rw [hpid, withGridIndex_readMemValue]
    exact hx j
  simpa only [hpid] using forward_exec x out (s.withGridIndex (gridIdx n j)) (xs j) hxj

/-- Whole-grid real-semantics correctness for exact-erf GELU backward over a 1D
launch of `n` programs. An ordinary launch exists, and every ordinary grid
launch (`Kernel.GridLaunchedOrdinary`) ends with `dx[j] = backward (xs j) (dys j)`
(as a tagged real cell and via `readMemValue .real`) for every `j < n`, and
leaves every cell outside `dx[0..n-1]` unchanged. -/
theorem backward_grid (x dy dx : RegionName) (n : Nat) (s : BlockState) (xs dys : Fin n → ℝ)
    (hx : ∀ j : Fin n, s.readMemValue .real x j.val = some (xs j))
    (hdy : ∀ j : Fin n, s.readMemValue .real dy j.val = some (dys j)) :
    (∃ final, Nonempty (Kernel.GridLaunchedOrdinary (Source.gelu_backward x dy dx).toAlgKernel
        ⟨[n]⟩ s final)) ∧
    ∀ sFinal, Kernel.GridLaunchedOrdinary (Source.gelu_backward x dy dx).toAlgKernel
        ⟨[n]⟩ s sFinal →
      (∀ j : Fin n, sFinal.mem dx j.val = MemCell.of .real (some (backward (xs j) (dys j)))) ∧
      (∀ j : Fin n, sFinal.readMemValue .real dx j.val = some (backward (xs j) (dys j))) ∧
      (∀ r i, (r ≠ dx ∨ n ≤ i) → sFinal.mem r i = s.mem r i) := by
  apply grid_of_pointwise_write (Source.gelu_backward x dy dx) dx n s
    (fun j => backward (xs j) (dys j))
  intro j
  have hpid : (s.withGridIndex (gridIdx n j)).pids 0 = j.val :=
    BlockState.withGridIndex_pids_in_rank s (gridIdx n j) (firstAxis n)
  have hxj : (s.withGridIndex (gridIdx n j)).readMemValue .real x
      ((s.withGridIndex (gridIdx n j)).pids 0) = some (xs j) := by
    rw [hpid, withGridIndex_readMemValue]
    exact hx j
  have hdyj : (s.withGridIndex (gridIdx n j)).readMemValue .real dy
      ((s.withGridIndex (gridIdx n j)).pids 0) = some (dys j) := by
    rw [hpid, withGridIndex_readMemValue]
    exact hdy j
  simpa only [hpid] using
    backward_exec x dy dx (s.withGridIndex (gridIdx n j)) (xs j) (dys j) hxj hdyj

#axiomsClean forward_grid
#axiomsClean backward_grid

end VeriTile.Bench.NanoGPT.GELU.Triton
