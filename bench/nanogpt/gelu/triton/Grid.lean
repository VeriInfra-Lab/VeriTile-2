import VeriTile.Meta.StatementAudit
import bench.nanogpt.gelu.triton.Kernels
import VeriTile.Triton.Launch.Composition

/-! Grid-level real-semantics correctness for exact-erf GELU forward and
backward (#901). Each 1D program `j : Fin n` owns output cell `(OUT, j)` or
`(DX, j)` and writes no other cell, so `Kernel.GridLaunchedOrdinary` merges all
`n` programs into one final physical memory with full framing outside the
written slice. -/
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
    ∃ final, Nonempty (Kernel.GridLaunchedOrdinary k.toAlgKernel ⟨[n]⟩ s final) ∧
      (∀ j : Fin n, final.mem out j.val = MemCell.of .real (some (vals j))) ∧
      (∀ j : Fin n, final.readMemValue .real out j.val = some (vals j)) ∧
      (∀ r i, (r ≠ out ∨ n ≤ i) → final.mem r i = s.mem r i) := by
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
  let final := Kernel.mergeFrames grid s frames
  have launched : Kernel.GridLaunchedOrdinary k.toAlgKernel grid s final :=
    ⟨frames, disjoint, rfl⟩
  have hcell_eq : ∀ j : Fin n, final.mem out j.val = MemCell.of .real (some (vals j)) := by
    intro j
    let idx := gridIdx n j
    have hmem : final.mem out j.val = (frames idx).final.mem out j.val :=
      Kernel.mergeFrames_mem_written disjoint idx out j.val rfl
    have hcell : (frames idx).final.mem out j.val =
        ((s.withGridIndex idx).writeMemTyped .real out j.val (some (vals j))).mem out j.val :=
      congrFun (congrFun (hrun idx).choose_spec.2 out) j.val
    rw [hmem, hcell]
    simp [BlockState.writeMemTyped, BlockState.writeMemAs, BlockState.writeMem]
  refine ⟨final, ⟨launched⟩, hcell_eq, ?_, ?_⟩
  · intro j
    rw [BlockState.readMemValue_real]
    congr 1
    unfold BlockState.readMem
    rw [hcell_eq j]
    simp [MemCell.readAs, MemCell.of]
  · intro r i hout
    apply Kernel.mergeFrames_mem_unwritten
    rintro ⟨idx, hwrite⟩
    cases hwrite
    rcases hout with hr | hi
    · exact hr rfl
    · exact Nat.not_lt.mpr hi (idx (firstAxis n)).isLt

/-- Whole-grid real-semantics correctness for exact-erf GELU forward over a 1D
launch of `n` programs: every index `j < n` writes the typed real cell
`forward (xs j)` to `(out, j)` and every cell outside `out[0..n-1]` is unchanged. -/
theorem forward_grid (x out : RegionName) (n : Nat) (s : BlockState) (xs : Fin n → ℝ)
    (hx : ∀ j : Fin n, s.readMemValue .real x j.val = some (xs j)) :
    ∃ final, Nonempty (Kernel.GridLaunchedOrdinary (Source.gelu_forward x out).toAlgKernel
        ⟨[n]⟩ s final) ∧
      (∀ j : Fin n, final.mem out j.val = MemCell.of .real (some (forward (xs j)))) ∧
      (∀ j : Fin n, final.readMemValue .real out j.val = some (forward (xs j))) ∧
      (∀ r i, (r ≠ out ∨ n ≤ i) → final.mem r i = s.mem r i) := by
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
launch of `n` programs: every index `j < n` writes the typed real cell
`backward (xs j) (dys j)` to `(dx, j)` and every cell outside `dx[0..n-1]` is unchanged. -/
theorem backward_grid (x dy dx : RegionName) (n : Nat) (s : BlockState) (xs dys : Fin n → ℝ)
    (hx : ∀ j : Fin n, s.readMemValue .real x j.val = some (xs j))
    (hdy : ∀ j : Fin n, s.readMemValue .real dy j.val = some (dys j)) :
    ∃ final, Nonempty (Kernel.GridLaunchedOrdinary (Source.gelu_backward x dy dx).toAlgKernel
        ⟨[n]⟩ s final) ∧
      (∀ j : Fin n, final.mem dx j.val = MemCell.of .real (some (backward (xs j) (dys j)))) ∧
      (∀ j : Fin n, final.readMemValue .real dx j.val = some (backward (xs j) (dys j))) ∧
      (∀ r i, (r ≠ dx ∨ n ≤ i) → final.mem r i = s.mem r i) := by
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
