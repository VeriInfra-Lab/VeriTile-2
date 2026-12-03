import VeriTile.Meta.StatementAudit
import bench.nanogpt.grad_clip.triton.RealCorrect

namespace VeriTile.Bench.NanoGPT.GradClip.Check

open TritonSource
open scoped BigOperators

noncomputable section

private abbrev singleton (x : ℝ) : Gradients (fun _ : Fin 1 => 1) := fun _ _ => x

private theorem singleton_norm (x : ℝ) (hx : 0 ≤ x) : globalNorm (singleton x) = x := by
  change Real.sqrt (∑ _t : Fin 1, ∑ _i : Fin 1, x ^ 2) = x
  simpa using Real.sqrt_sq hx

-- Check equality at the inclusive clamp boundary.
example : clipped (singleton (999999 / 1000000)) 1 = singleton (999999 / 1000000) := by
  apply unchanged_of_norm_add_epsilon_le
  rw [singleton_norm _ (by norm_num)]
  norm_num [epsilon]

-- A norm strictly below the maximum can still cause an actual nonzero
-- gradient element to shrink in the decided (tier A) epsilon band.
example : globalNorm (singleton (1999999 / 2000000)) < 1 ∧
    clipped (singleton (1999999 / 2000000)) 1 0 0 < singleton (1999999 / 2000000) 0 0 := by
  have hpos : 0 ≤ (1999999 / 2000000 : ℝ) := by norm_num
  have hn := singleton_norm _ hpos
  constructor
  · rw [hn]
    norm_num
  · change coefficient 1 (globalNorm (singleton (1999999 / 2000000))) *
        (1999999 / 2000000) < (1999999 / 2000000)
    rw [hn]
    norm_num [coefficient, epsilon]

-- Zero maximum and no present gradients remain well defined.
example : globalNorm (clipped (singleton 7) 0) = 0 :=
  le_antisymm (clipped_norm_le _ le_rfl) (globalNorm_nonneg _)

example (g : Gradients (fun _ : Fin 0 => 0)) : globalNorm g = 0 :=
  globalNorm_empty g

private def heterogeneousWidths : Fin 3 → Nat :=
  fun t => if t.val = 0 then 1 else if t.val = 1 then 0 else 2

private def heterogeneous : Gradients heterogeneousWidths :=
  fun t i => if t.val = 0 then 3 else if i.val = 0 then 4 else 0

-- Two nonempty gradients contribute to one sqrt, with the empty slot skipped.
example : globalNorm heterogeneous = 5 := by
  unfold globalNorm
  have h0 : tensorSumSquares (heterogeneous 0) = 9 := by
    change (∑ _i : Fin 1, (3 : ℝ) ^ 2) = 9
    norm_num
  have h1 : tensorSumSquares (heterogeneous 1) = 0 := by
    change (∑ i : Fin 0, (if i.val = 0 then 4 else 0 : ℝ) ^ 2) = 0
    simp
  have h2 : tensorSumSquares (heterogeneous 2) = 16 := by
    change (∑ i : Fin 2, (if i.val = 0 then 4 else 0 : ℝ) ^ 2) = 16
    norm_num [Fin.sum_univ_succ]
  have h : sumSquares heterogeneous = 5 ^ 2 := by
    rw [sumSquares, Fin.sum_univ_three, h0, h1, h2]
    norm_num
  rw [h, Real.sqrt_sq (by norm_num : (0 : ℝ) ≤ 5)]

private def mkState (mem : VeriTile.Triton.RegionName → Nat → VeriTile.Triton.MemCell) :
    VeriTile.Triton.BlockState :=
  { mem := mem
    regs := fun _ _ _ => none
    pids := fun _ => 0
    undef := fun _ _ => 0
    numPids := fun _ => 1 }

-- Concrete multi-CTA (gridSize = 2, block = 2, n = 3) non-degenerate instance of
-- `reduce_grid_launched_ordinary`: CTA 0 sums 3^2 + 4^2 = 25 into slot 1, CTA 1 sums
-- 12^2 + 0 = 144 into slot 2, and exterior sentinel cell `("ext", 0)` is unchanged.
private def reduceInit : VeriTile.Triton.BlockState :=
  mkState fun r o =>
    if r = "x" ∧ o = 0 then VeriTile.Triton.MemCell.real 3
    else if r = "x" ∧ o = 1 then VeriTile.Triton.MemCell.real 4
    else if r = "x" ∧ o = 2 then VeriTile.Triton.MemCell.real 12
    else if r = "ext" ∧ o = 0 then VeriTile.Triton.MemCell.real 77
    else VeriTile.Triton.MemCell.real 0

example :
    (∃ final, Nonempty (VeriTile.Triton.Kernel.GridLaunchedOrdinary
      (reduceMath "x" "partial" 3 2 1 Bool.true) ⟨[2]⟩ reduceInit final)) ∧
    ∀ sFinal, VeriTile.Triton.Kernel.GridLaunchedOrdinary
      (reduceMath "x" "partial" 3 2 1 Bool.true) ⟨[2]⟩ reduceInit sFinal →
        sFinal.readMem "partial" 1 = 25 ∧
        sFinal.readMem "partial" 2 = 144 ∧
        sFinal.readMem "ext" 0 = 77 := by
  obtain ⟨hex, hall⟩ := reduce_grid_launched_ordinary "x" "partial" 3 2 1 2 Bool.true reduceInit
  refine ⟨hex, fun sFinal hLaunch => ?_⟩
  obtain ⟨_, hRead, hFrame⟩ := hall sFinal hLaunch
  refine ⟨?_, ?_, ?_⟩
  · have h0 : sFinal.readMem "partial" 1 = tileSum (reduceInit.readMem "x") 3 2 0 Bool.true :=
      hRead ⟨0, by decide⟩
    rw [h0]
    norm_num [tileSum, Fin.sum_univ_two, reduceInit, mkState, VeriTile.Triton.BlockState.readMem]
  · have h1 : sFinal.readMem "partial" 2 = tileSum (reduceInit.readMem "x") 3 2 1 Bool.true :=
      hRead ⟨1, by decide⟩
    rw [h1]
    norm_num [tileSum, Fin.sum_univ_two, reduceInit, mkState, VeriTile.Triton.BlockState.readMem]
  · rw [readMem_congr (hFrame "ext" 0 (Or.inl (by decide)))]
    simp [reduceInit, mkState, VeriTile.Triton.BlockState.readMem]

-- Concrete multi-CTA (gridSize = 2, block = 2, n = 3) non-degenerate instance of
-- `scale_grid_launched_ordinary`: active lanes 0, 1, 2 scale by 1/2, masked padding
-- lane 3 and exterior sentinel remain unchanged.
private def scaleInit : VeriTile.Triton.BlockState :=
  mkState fun r o =>
    if r = "grad" ∧ o = 0 then VeriTile.Triton.MemCell.real 3
    else if r = "grad" ∧ o = 1 then VeriTile.Triton.MemCell.real 4
    else if r = "grad" ∧ o = 2 then VeriTile.Triton.MemCell.real 12
    else if r = "grad" ∧ o = 3 then VeriTile.Triton.MemCell.real 99
    else if r = "coeff" ∧ o = 0 then VeriTile.Triton.MemCell.real (1 / 2)
    else if r = "ext" ∧ o = 0 then VeriTile.Triton.MemCell.real 77
    else VeriTile.Triton.MemCell.real 0

example :
    (∃ final, Nonempty (VeriTile.Triton.Kernel.GridLaunchedOrdinary
      (scaleMath "grad" "coeff" 3 2) ⟨[2]⟩ scaleInit final)) ∧
    ∀ sFinal, VeriTile.Triton.Kernel.GridLaunchedOrdinary
      (scaleMath "grad" "coeff" 3 2) ⟨[2]⟩ scaleInit sFinal →
        sFinal.readMem "grad" 0 = 3 / 2 ∧
        sFinal.readMem "grad" 1 = 2 ∧
        sFinal.readMem "grad" 2 = 6 ∧
        sFinal.readMem "grad" 3 = 99 ∧
        sFinal.readMem "ext" 0 = 77 := by
  obtain ⟨hex, hall⟩ := scale_grid_launched_ordinary "grad" "coeff" 3 2 2 scaleInit
  refine ⟨hex, fun sFinal hLaunch => ?_⟩
  obtain ⟨_, hRead, hFrame⟩ := hall sFinal hLaunch
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · have h0 : sFinal.readMem "grad" 0 = scaleInit.readMem "coeff" 0 * scaleInit.readMem "grad" 0 :=
      hRead ⟨0, by decide⟩ ⟨0, by decide⟩ (by decide)
    rw [h0]
    simp [scaleInit, mkState, VeriTile.Triton.BlockState.readMem]
    norm_num
  · have h1 : sFinal.readMem "grad" 1 = scaleInit.readMem "coeff" 0 * scaleInit.readMem "grad" 1 :=
      hRead ⟨0, by decide⟩ ⟨1, by decide⟩ (by decide)
    rw [h1]
    simp [scaleInit, mkState, VeriTile.Triton.BlockState.readMem]
    norm_num
  · have h2 : sFinal.readMem "grad" 2 = scaleInit.readMem "coeff" 0 * scaleInit.readMem "grad" 2 :=
      hRead ⟨1, by decide⟩ ⟨0, by decide⟩ (by decide)
    rw [h2]
    simp [scaleInit, mkState, VeriTile.Triton.BlockState.readMem]
    norm_num
  · rw [readMem_congr (hFrame "grad" 3 (Or.inr fun p i hi => by omega))]
    simp [scaleInit, mkState, VeriTile.Triton.BlockState.readMem]
  · rw [readMem_congr (hFrame "ext" 0 (Or.inl (by decide)))]
    simp [scaleInit, mkState, VeriTile.Triton.BlockState.readMem]

-- Concrete multi-CTA, multi-stage instance of `clip_ordinary_correct` with 1 tensor
-- of length 3 and block = 2 (extra = 1): 2 first-pass CTAs -> 1 partial-reduction pass
-- -> 1 coefficient CTA -> 2 scale CTAs; pre-clip norm is 13 and exterior sentinel is unchanged.
private def clipRegions : Buffer 1 → VeriTile.Triton.RegionName
  | .grad _ => ⟨"g0"⟩
  | .scratch k => ⟨String.ofList (List.replicate (k + 3) 's')⟩
  | .norm => ⟨"n"⟩
  | .coeff => ⟨"c"⟩

private theorem clipRegions_injective : Function.Injective clipRegions := by
  intro a b h
  cases a <;> cases b
  · exact congrArg Buffer.grad (Subsingleton.elim _ _)
  · exfalso; have hlen := congrArg (fun r : VeriTile.Triton.RegionName => r.name.length) h
    simp [clipRegions] at hlen; change 2 = _ at hlen; omega
  · exfalso; simp [clipRegions] at h
  · exfalso; simp [clipRegions] at h
  · exfalso; have hlen := congrArg (fun r : VeriTile.Triton.RegionName => r.name.length) h
    simp [clipRegions] at hlen; change _ = 2 at hlen; omega
  · have hlen := congrArg (fun r : VeriTile.Triton.RegionName => r.name.length) h
    simp [clipRegions] at hlen
    exact congrArg Buffer.scratch hlen
  · exfalso; have hlen := congrArg (fun r : VeriTile.Triton.RegionName => r.name.length) h
    simp [clipRegions] at hlen; change _ = 1 at hlen; omega
  · exfalso; have hlen := congrArg (fun r : VeriTile.Triton.RegionName => r.name.length) h
    simp [clipRegions] at hlen; change _ = 1 at hlen; omega
  · exfalso; simp [clipRegions] at h
  · exfalso; have hlen := congrArg (fun r : VeriTile.Triton.RegionName => r.name.length) h
    simp [clipRegions] at hlen; change 1 = _ at hlen; omega
  · rfl
  · exfalso; simp [clipRegions] at h
  · exfalso; simp [clipRegions] at h
  · exfalso; have hlen := congrArg (fun r : VeriTile.Triton.RegionName => r.name.length) h
    simp [clipRegions] at hlen; change 1 = _ at hlen; omega
  · exfalso; simp [clipRegions] at h
  · rfl

private def clipVec : Gradients (fun _ : Fin 1 => 3) :=
  fun _ i => if i.val = 0 then 3 else if i.val = 1 then 4 else 12

private def clipInit : VeriTile.Triton.BlockState :=
  mkState fun r o =>
    if r = "g0" ∧ o = 0 then VeriTile.Triton.MemCell.real 3
    else if r = "g0" ∧ o = 1 then VeriTile.Triton.MemCell.real 4
    else if r = "g0" ∧ o = 2 then VeriTile.Triton.MemCell.real 12
    else if r = "z" ∧ o = 0 then VeriTile.Triton.MemCell.real 77
    else VeriTile.Triton.MemCell.real 0

example :
    (∃ final, Nonempty (VeriTile.Triton.AlgorithmExecution
      (clipStages clipRegions (fun _ => 3) 1 Nat.zero_lt_one 1) clipInit final)) ∧
    ∀ final, VeriTile.Triton.AlgorithmExecution
      (clipStages clipRegions (fun _ => 3) 1 Nat.zero_lt_one 1) clipInit final →
        final.readMem "n" 0 = 13 ∧
        final.readMem "g0" 2 = 12 * min 1 (1 / (13 + 1e-6)) ∧
        final.readMem "z" 0 = 77 := by
  have hInput : ∀ (t : Fin 1) (i : Fin 3),
      clipInit.readMem (clipRegions (.grad t)) i.val = clipVec t i := by
    intro t i
    fin_cases t; fin_cases i <;>
      simp [clipRegions, clipInit, mkState, clipVec, VeriTile.Triton.BlockState.readMem]
  have hNorm : globalNorm clipVec = 13 := by
    unfold globalNorm sumSquares tensorSumSquares
    have hs : (∑ _t : Fin 1, ∑ i : Fin 3, (clipVec _t i) ^ 2) = 13 ^ 2 := by
      simp [clipVec, Fin.sum_univ_three]
      norm_num
    rw [hs, Real.sqrt_sq (by norm_num : (0 : ℝ) ≤ 13)]
  obtain ⟨hex, hall⟩ :=
    clip_ordinary_correct clipVec clipRegions clipRegions_injective 1 Nat.zero_lt_one 1 clipInit hInput
  refine ⟨hex, fun final hTrace => ?_⟩
  obtain ⟨hClip, hNormRead, hFrame⟩ := hall final hTrace
  refine ⟨?_, ?_, ?_⟩
  · have hne : firstTileCount (fun _ : Fin 1 => 3) 1 (List.finRange 1) ≠ 0 := by decide
    simpa [clipRegions, hNorm] using hNormRead hne
  · have h2 : final.readMem "g0" 2 = clipped clipVec 1 0 ⟨2, by decide⟩ := hClip 0 ⟨2, by decide⟩
    rw [h2]
    unfold clipped coefficient epsilon
    rw [hNorm]
    simp only [clipVec]
    norm_num
  · have hF := hFrame "z" 0
      (fun k h => by
        have hlen := congrArg (fun r : VeriTile.Triton.RegionName => r.name.length) h
        simp [clipRegions] at hlen; change 1 = _ at hlen; omega)
      (by decide) (by decide)
      (fun t => Or.inl (by simp [clipRegions]))
    rw [readMem_congr hF]
    simp [clipInit, mkState, VeriTile.Triton.BlockState.readMem]

#axiomsClean globalNorm_eq_normOfNorms
#axiomsClean unchanged_of_norm_add_epsilon_le
#axiomsClean clipped_norm_le
#axiomsClean reduce_projection
#axiomsClean coefficient_projection
#axiomsClean scale_projection
#axiomsClean reduce_grid_launched_ordinary
#axiomsClean reduce_grid_agrees_ordinary
#axiomsClean reduce_span_launched_ordinary
#axiomsClean scale_grid_launched_ordinary
#axiomsClean scale_grid_agrees_ordinary
#axiomsClean scale_span_launched_ordinary
#axiomsClean coefficient_grid_launched_ordinary
#axiomsClean coefficient_grid_agrees_ordinary
#axiomsClean clip_correct
#axiomsClean clip_ordinary_agrees_runClip
#axiomsClean clip_ordinary_correct

end

end VeriTile.Bench.NanoGPT.GradClip.Check
