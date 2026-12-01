/-
tests/lean/GridAtomicVacuity

Regression for #790. `ExecFrame` frames one program's whole run, including its
own atomics, so a cell that the program's atomic changes lies in that frame's
write footprint. `GridLaunchedAtomic.observeAtomicCell` needs the same cell
outside the grid footprint. For the repo's split-K smoke kernel with at least
two programs, the launch witness and `hNoOrdinaryWrite` of row 30
(`splitKAtomicAdd_launched_sum`) therefore cannot hold together.

If this file stops compiling because the contradiction is gone, the relation
was repaired: revisit the #790 annotations in `scripts/kernel-manifest.tsv`.
-/

import tests.lean.GridComposition

namespace VeriTile.Bench.Examples.GridAtomicVacuity

open VeriTile.Triton
open VeriTile.Bench.Examples.GridComposition

/-- Any cell that program `idx`'s own framed run changes is in the grid write
footprint, for every launch witness. -/
theorem atomic_change_forces_footprint
    {k : Kernel} {g : Grid} {s sFinal : BlockState}
    (h : Kernel.GridLaunchedAtomic k g s sFinal)
    (idx : GridIndex g) (r : RegionName) (o : Nat)
    (hne : (h.frames idx).final.mem r o ≠ s.mem r o) :
    Kernel.GridWriteFootprint h.frames (r, o) := by
  refine Classical.byContradiction fun hnot => hne ?_
  have hw : ¬ (h.frames idx).writes (r, o) := fun hw => hnot ⟨idx, hw⟩
  exact (h.frames idx).mem_eq_of_not_written hw

-- Same term as the private `Grid1` of `tests.lean.GridComposition`; the final
-- `example` checks that row 30 accepts it.
abbrev G1 (n : Nat) : Grid := { dims := [n] }

def g1Index {n : Nat} (i : Fin n) : GridIndex (G1 n) :=
  fun axis => match axis with
    | ⟨0, _⟩ => i
    | ⟨_ + 1, h⟩ => absurd h (by simp [Grid.rank])

theorem g1Index_pid {n : Nat} (s : BlockState) (i : Fin n) :
    (s.withGridIndex (g1Index i)).pids 0 = i.val := by
  have h : (0 : Nat) < (G1 n).rank := by simp [Grid.rank]
  exact (BlockState.withGridIndex_pids_in_rank s (g1Index i) ⟨0, h⟩).trans rfl

/-- One run of `splitKAtomicAddKernel` adds its program id to the cell. -/
theorem splitK_exec_readMem (outReg : RegionName) (s f : BlockState)
    (h : exec (splitKAtomicAddKernel outReg) s = some f) :
    f.readMem outReg 0 = s.readMem outReg 0 + (s.pids 0 : ℝ) := by
  simp [exec, splitKAtomicAddKernel, stepStmts, stepStmt] at h
  subst h
  simp
  rfl

theorem splitK_changes (outReg : RegionName) (s f : BlockState)
    (h : exec (splitKAtomicAddKernel outReg) s = some f) (hp : s.pids 0 ≠ 0) :
    f.mem outReg 0 ≠ s.mem outReg 0 := by
  intro heq
  have h1 := splitK_exec_readMem outReg s f h
  have h2 : f.readMem outReg 0 = s.readMem outReg 0 := by
    simp [BlockState.readMem, heq]
  rw [h2] at h1
  have : (s.pids 0 : ℝ) = 0 := by linarith
  exact hp (by exact_mod_cast this)

/-- Row 30's launch witness and `hNoOrdinaryWrite` are jointly unsatisfiable
once the grid has at least two programs (program 1 adds 1 to the cell). -/
theorem splitK_hyps_unsat (outReg : RegionName) (n : Nat) (hn : 2 ≤ n)
    (s sFinal : BlockState)
    (hLaunch : Kernel.GridLaunchedAtomic (splitKAtomicAddKernel outReg) (G1 n) s sFinal)
    (hNoOrdinaryWrite : ¬ Kernel.GridWriteFootprint hLaunch.frames (outReg, 0)) :
    False := by
  let idx : GridIndex (G1 n) := g1Index ⟨1, hn⟩
  apply hNoOrdinaryWrite
  apply atomic_change_forces_footprint hLaunch idx
  exact splitK_changes outReg (s.withGridIndex idx) _ (hLaunch.frames idx).h_exec
    (by rw [g1Index_pid]; simp)

/-- The n = 2 instance. -/
theorem splitK_two_hyps_unsat (outReg : RegionName) (s sFinal : BlockState)
    (hLaunch : Kernel.GridLaunchedAtomic (splitKAtomicAddKernel outReg) (G1 2) s sFinal)
    (hNoOrdinaryWrite : ¬ Kernel.GridWriteFootprint hLaunch.frames (outReg, 0)) :
    False :=
  splitK_hyps_unsat outReg 2 le_rfl s sFinal hLaunch hNoOrdinaryWrite

-- Row 30's statement accepts this grid, so its hypotheses are the ones refuted above.
example (outReg : RegionName) (n : Nat) (s sFinal : BlockState)
    (hLaunch : Kernel.GridLaunchedAtomic (splitKAtomicAddKernel outReg) (G1 n) s sFinal)
    (contrib : GridIndex (G1 n) → ℝ)
    (h1 : ¬ Kernel.GridWriteFootprint hLaunch.frames (outReg, 0))
    (h2 : ∀ idx ∈ hLaunch.contributors,
        (hLaunch.runs idx).trace.atomicAddRealSum (outReg, 0) = contrib idx) :
    sFinal.readMem outReg 0 = s.readMem outReg 0 + hLaunch.contributors.sum contrib :=
  splitKAtomicAdd_launched_sum outReg n s sFinal hLaunch contrib h1 h2

#axiomsClean atomic_change_forces_footprint
#axiomsClean splitK_hyps_unsat
#axiomsClean splitK_two_hyps_unsat

end VeriTile.Bench.Examples.GridAtomicVacuity
