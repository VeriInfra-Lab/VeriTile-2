import bench.nanogpt.residual.triton.Correct
import VeriTile.Triton.Launch.Composition
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! Whole-grid real-semantics correctness of the reused `VectorAdd` Triton kernel
(`VeriTile.Bench.Examples.VectorAdd.Kernels.add_kernel`) over a 1D launch of
`numBlocks` blocks of size `B` (`⟨[numBlocks]⟩`), covering `numBlocks * B`
contiguous elements against `Spec.residualAdd` (K-N.15, #212).

Each program `p : Fin numBlocks` owns the disjoint output tile
`outReg[p * B .. p * B + B)` and writes no other cell. An ordinary grid launch
(`Kernel.GridLaunchedOrdinary`) exists, and every ordinary grid launch writes
exact tagged real cells `MemCell.of .real (some (residualAdd xs ys i))` for every
`i : Fin (numBlocks * B)` and preserves every cell outside `outReg[0 .. numBlocks * B)`.

Claim boundary: real-arithmetic semantics; IEEE-754 floating-point rounding bounds
are tracked separately (#1677–#1691). -/
namespace VeriTile.Bench.NanoGPT.Residual.Triton

open VeriTile VeriTile.Triton
open VeriTile.Bench.NanoGPT.Residual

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

private theorem withGridIndex_readMem {n : Nat} (s : BlockState) (idx : GridIndex ⟨[n]⟩)
    (r : RegionName) (i : Nat) : (s.withGridIndex idx).readMem r i = s.readMem r i := rfl

private theorem block_tile_disjoint {B : Nat} (hB : 0 < B) {p q : Nat}
    {j₁ j₂ : Fin B} (heq : p * B + j₁.val = q * B + j₂.val) : p = q := by
  have hdiv := congrArg (· / B) heq
  simpa [Nat.add_comm, Nat.add_mul_div_right _ _ hB, Nat.div_eq_of_lt j₁.isLt,
    Nat.div_eq_of_lt j₂.isLt] using hdiv

/-- **Headline (Triton whole-grid).** Over a 1D launch of `numBlocks` blocks of size `B`
(`0 < B`), the reused `VectorAdd` kernel (`add_kernel xReg yReg outReg B`) has an
ordinary grid launch (`Kernel.GridLaunchedOrdinary`), and every ordinary grid launch:
1. writes `outReg[i] = MemCell.of .real (some (residualAdd xs ys i))` for every
   `i : Fin (numBlocks * B)`,
2. reads back `sFinal.readMem outReg i = residualAdd xs ys i` for every
   `i : Fin (numBlocks * B)`, and
3. leaves every cell outside `outReg[0 .. numBlocks * B)` unchanged. -/
theorem residual_grid (xReg yReg outReg : RegionName)
    (numBlocks B : Nat) (hB : 0 < B) (s : BlockState)
    (xs ys : Fin (numBlocks * B) → ℝ)
    (hx : ∀ i : Fin (numBlocks * B), s.readMem xReg i.val = xs i)
    (hy : ∀ i : Fin (numBlocks * B), s.readMem yReg i.val = ys i) :
    (∃ final, Nonempty (Kernel.GridLaunchedOrdinary
        (residualKernel xReg yReg outReg B).toAlgKernel ⟨[numBlocks]⟩ s final)) ∧
    ∀ sFinal, Kernel.GridLaunchedOrdinary
        (residualKernel xReg yReg outReg B).toAlgKernel ⟨[numBlocks]⟩ s sFinal →
      (∀ i : Fin (numBlocks * B),
        sFinal.mem outReg i.val = MemCell.of .real (some (residualAdd xs ys i))) ∧
      (∀ i : Fin (numBlocks * B),
        sFinal.readMem outReg i.val = residualAdd xs ys i) ∧
      (∀ r o, (r ≠ outReg ∨ numBlocks * B ≤ o) → sFinal.mem r o = s.mem r o) := by
  classical
  let grid : Grid := ⟨[numBlocks]⟩
  let k := (residualKernel xReg yReg outReg B).toAlgKernel
  have htile_lt : ∀ (idx : GridIndex grid) (j : Fin B),
      (idx (firstAxis numBlocks)).val * B + j.val < numBlocks * B := by
    intro idx j
    have hp := (idx (firstAxis numBlocks)).isLt
    have hj := j.isLt
    have hmul : ((idx (firstAxis numBlocks)).val + 1) * B ≤ numBlocks * B :=
      Nat.mul_le_mul_right B hp
    rw [Nat.add_mul, Nat.one_mul] at hmul
    omega
  have hrun : ∀ idx : GridIndex grid,
      ∃ t, exec k (s.withGridIndex idx) = some t ∧
        (∀ j : Fin B,
          t.mem outReg ((idx (firstAxis numBlocks)).val * B + j.val) =
            MemCell.of .real (some (residualAdd xs ys
              ⟨(idx (firstAxis numBlocks)).val * B + j.val, htile_lt idx j⟩))) ∧
        (∀ r o, (r ≠ outReg ∨ ∀ j : Fin B, o ≠ (idx (firstAxis numBlocks)).val * B + j.val) →
          t.mem r o = s.mem r o) := by
    intro idx
    have hpid : (s.withGridIndex idx).pid = (idx (firstAxis numBlocks)).val :=
      BlockState.withGridIndex_pids_in_rank s idx (firstAxis numBlocks)
    let xBlk : Fin B → ℝ := fun j => xs ⟨(idx (firstAxis numBlocks)).val * B + j.val, htile_lt idx j⟩
    let yBlk : Fin B → ℝ := fun j => ys ⟨(idx (firstAxis numBlocks)).val * B + j.val, htile_lt idx j⟩
    obtain ⟨t, hEx, hMem, _, hFrame⟩ :=
      residual_block_run xReg yReg outReg B hB (s.withGridIndex idx) xBlk yBlk
        (fun j => by rw [hpid, withGridIndex_readMem]; exact hx ⟨(idx (firstAxis numBlocks)).val * B + j.val, htile_lt idx j⟩)
        (fun j => by rw [hpid, withGridIndex_readMem]; exact hy ⟨(idx (firstAxis numBlocks)).val * B + j.val, htile_lt idx j⟩)
    refine ⟨t, hEx, ?_, ?_⟩
    · intro j
      simpa [hpid, xBlk, yBlk, residualAdd, residualAddScalar] using hMem j
    · intro r o hcond
      have hcond' : r ≠ outReg ∨ ∀ j : Fin B, o ≠ (s.withGridIndex idx).pid * B + j.val := by
        simpa [hpid] using hcond
      simpa [BlockState.withGridIndex] using hFrame r o hcond'
  let frames : Kernel.GridFrames k grid s := fun idx => {
    final := (hrun idx).choose
    h_exec := (hrun idx).choose_spec.1
    writes := fun a => a.1 = outReg ∧ ∃ j : Fin B, a.2 = (idx (firstAxis numBlocks)).val * B + j.val
    h_writeWithin := by
      intro r o hnot
      refine Eq.symm ((hrun idx).choose_spec.2.2 r o ?_)
      by_cases hr : r = outReg
      · right
        intro j ho
        exact hnot ⟨hr, ⟨j, ho⟩⟩
      · exact Or.inl hr }
  have disjoint : Kernel.GridWritesDisjoint frames := by
    intro p q hne addr hp hq
    rcases hp with ⟨_, j₁, ho₁⟩
    rcases hq with ⟨_, j₂, ho₂⟩
    exact hne (gridIndex_eq_of_firstAxis (block_tile_disjoint hB (ho₁.symm.trans ho₂)))
  refine ⟨⟨Kernel.mergeFrames grid s frames, ⟨⟨frames, disjoint, rfl⟩⟩⟩, ?_⟩
  intro sFinal hLaunch
  have hFinal_eq : ∀ m : GridIndex grid, (hLaunch.frames m).final = (hrun m).choose := by
    intro m
    have h1 := (hLaunch.frames m).h_exec
    have h2 := (hrun m).choose_spec.1
    rw [h2, Option.some.injEq] at h1
    exact h1.symm
  have hFinal_tile : ∀ (m : GridIndex grid) (j : Fin B),
      (hLaunch.frames m).final.mem outReg ((m (firstAxis numBlocks)).val * B + j.val) =
        MemCell.of .real (some (residualAdd xs ys
          ⟨(m (firstAxis numBlocks)).val * B + j.val, htile_lt m j⟩)) := by
    intro m j
    rw [hFinal_eq m]
    exact (hrun m).choose_spec.2.1 j
  have hFinal_other : ∀ (m : GridIndex grid) (r : RegionName) (o : Nat),
      (r ≠ outReg ∨ ∀ j : Fin B, o ≠ (m (firstAxis numBlocks)).val * B + j.val) →
      (hLaunch.frames m).final.mem r o = s.mem r o := by
    intro m r o hcond
    rw [hFinal_eq m]
    exact (hrun m).choose_spec.2.2 r o hcond
  have hcell_eq : ∀ i : Fin (numBlocks * B),
      sFinal.mem outReg i.val = MemCell.of .real (some (residualAdd xs ys i)) := by
    intro i
    have hp_lt : i.val / B < numBlocks :=
      Nat.div_lt_of_lt_mul (Nat.lt_of_lt_of_eq i.isLt (Nat.mul_comm numBlocks B))
    let p : Fin numBlocks := ⟨i.val / B, hp_lt⟩
    let j : Fin B := ⟨i.val % B, Nat.mod_lt i.val hB⟩
    let idx : GridIndex grid := gridIdx numBlocks p
    have hdecomp : (idx (firstAxis numBlocks)).val * B + j.val = i.val := by
      simp only [idx, gridIdx_firstAxis, p, j]
      rw [Nat.mul_comm]
      exact Nat.div_add_mod i.val B
    have hidx_val : (hLaunch.frames idx).final.mem outReg i.val =
        MemCell.of .real (some (residualAdd xs ys i)) := by
      have h := hFinal_tile idx j
      have hfin : (⟨(idx (firstAxis numBlocks)).val * B + j.val, htile_lt idx j⟩ :
          Fin (numBlocks * B)) = i := Fin.ext hdecomp
      rw [hfin] at h
      simp only [hdecomp] at h
      exact h
    by_cases hw : (hLaunch.frames idx).writes (outReg, i.val)
    · rw [hLaunch.observeOrdinaryCell idx outReg i.val hw, hidx_val]
    · have hs : s.mem outReg i.val = MemCell.of .real (some (residualAdd xs ys i)) := by
        rw [← hidx_val]
        exact (Kernel.execFrame_mem_eq_initial_of_not_writes idx (hLaunch.frames idx) outReg i.val hw).symm
      by_cases hfp : Kernel.GridWriteFootprint hLaunch.frames (outReg, i.val)
      · obtain ⟨m, hm⟩ := hfp
        have hmi : m ≠ idx := fun h => hw (h ▸ hm)
        have hne : ∀ k : Fin B, i.val ≠ (m (firstAxis numBlocks)).val * B + k.val := by
          intro k hEq
          have hpq := block_tile_disjoint hB (hdecomp.trans hEq)
          exact hmi (gridIndex_eq_of_firstAxis hpq.symm)
        rw [hLaunch.observeOrdinaryCell m outReg i.val hm,
          hFinal_other m outReg i.val (Or.inr hne), hs]
      · rw [hLaunch.observeUnwrittenCell outReg i.val hfp, hs]
  refine ⟨hcell_eq, ?_, ?_⟩
  · intro i
    unfold BlockState.readMem
    rw [hcell_eq i]
    simp [MemCell.readAs, MemCell.of]
  · intro r o hout
    by_cases hfp : Kernel.GridWriteFootprint hLaunch.frames (r, o)
    · obtain ⟨m, hm⟩ := hfp
      rw [hLaunch.observeOrdinaryCell m r o hm]
      apply hFinal_other m r o
      rcases hout with hr | ho
      · exact Or.inl hr
      · right
        intro j hEq
        have hlt := htile_lt m j
        omega
    · exact hLaunch.observeUnwrittenCell r o hfp

/-- Whole-grid Triton corollary incorporating nanoGPT's `train.py` default `dropout(p = 0)`:
the reused `VectorAdd` grid implements `x + dropout(y, p = 0)` on every ordinary launch. -/
theorem residual_dropout_zero_grid (xReg yReg outReg : RegionName)
    (numBlocks B : Nat) (hB : 0 < B) (s : BlockState)
    (xs ys : Fin (numBlocks * B) → ℝ)
    (training : Bool) (u : Fin (numBlocks * B) → ℝ)
    (hu : ∀ i : Fin (numBlocks * B), 0 ≤ u i)
    (hx : ∀ i : Fin (numBlocks * B), s.readMem xReg i.val = xs i)
    (hy : ∀ i : Fin (numBlocks * B), s.readMem yReg i.val = ys i) :
    (∃ final, Nonempty (Kernel.GridLaunchedOrdinary
        (residualKernel xReg yReg outReg B).toAlgKernel ⟨[numBlocks]⟩ s final)) ∧
    ∀ sFinal, Kernel.GridLaunchedOrdinary
        (residualKernel xReg yReg outReg B).toAlgKernel ⟨[numBlocks]⟩ s sFinal →
      (∀ i : Fin (numBlocks * B),
        sFinal.mem outReg i.val = MemCell.of .real (some (residualAdd xs
          (dropout training trainDefaultDropoutP
            (fun j => bernoulliKeep trainDefaultDropoutP (u j)) ys) i))) ∧
      (∀ i : Fin (numBlocks * B),
        sFinal.readMem outReg i.val = residualAdd xs
          (dropout training trainDefaultDropoutP
            (fun j => bernoulliKeep trainDefaultDropoutP (u j)) ys) i) ∧
      (∀ r o, (r ≠ outReg ∨ numBlocks * B ≤ o) → sFinal.mem r o = s.mem r o) := by
  simpa only [residualAdd_dropout_zero training u hu xs ys] using
    residual_grid xReg yReg outReg numBlocks B hB s xs ys hx hy

#axiomsClean residual_grid
#axiomsClean residual_dropout_zero_grid
#print_trust_assumptions residual_grid

end VeriTile.Bench.NanoGPT.Residual.Triton
