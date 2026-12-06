import bench.nanogpt.layernorm.triton.Check

/-! Sign-off witnesses and independent refutation for `#201` (nanoGPT Triton
LayerNorm forward with optional bias and backward).

Provides named `#axiomsClean` witness theorems invoking each of the 13 candidate
theorems in `#201`'s sign-off package. Only 7 were signed (by the user on 2026-12-05, decision
bz, #1151): `fusedForward_correct`, `dropping_mean_fails`, `forwardStats_exec`,
`forward_exec`, `forward768_exec`, `backwardX_exec` and
`AffineExec.backward_affine_exec`; their witness rows are in
`documents/dist/FrozenWitnesses.tsv`. Also provides an
independent refutation attempt showing that dropping the saved-`rstd`
precondition (`hs`) in `backwardX_exec` refutes its conclusion.

### Free-parameter inventory of the 13 candidate headline statements (7 signed, listed above)
1. `fusedForward_correct`: `n stride : Nat`, `hWord : n < 2^64`.
2. `optionalForward_run`: `n stride : Nat`, `hWord : n < 2^64`, `s : BlockState`,
   `x w : Row n`, `bias : Option (Row n)`, `hx`, `hw`, `hb`.
3. `forwardGrid_correct`: `m n : Nat`, `hWord : n < 2^64`, `x : Fin m → Row n`,
   `w : Row n`, `bias : Option (Row n)`, `order : List (Fin m)`, `covers`, `s`,
   `hx`, `hw`, `hb`.
4. `maskedInputDerivative`: `n block : Nat`, `hn : 0 < n`, `covers : n ≤ block`,
   `x w dy h : Row n`, `bias : Option (Row n)`.
5. `inputGrad_correct`: `n : Nat`, `hn : 0 < n`, `x w dy h : Row n`,
   `bias : Option (Row n)`.
6. `weightGrad_correct`: `m n : Nat`, `x dy : Fin m → Row n`, `w : ℝ`,
   `b : Fin m → ℝ`, `i : Fin n`.
7. `biasGrad_correct`: `m n : Nat`, `dy : Fin m → Row n`, `y : Fin m → ℝ`,
   `i : Fin n`.
8. `dropping_mean_fails`: closed statement (witnessed by pairing it with
   `inputGrad = 0` on the constant 1-feature row).
9. `forwardStats_exec`: `n b : Nat`, `covers : n ≤ b`, `s : BlockState`, `bias : Bool`.
10. `forward_exec`: `n block : Nat`, `covers : n ≤ block`, `s : BlockState`,
    `bias : Bool`, `i : Fin n`.
11. `forward768_exec`: `s : BlockState`, `bias : Bool`, `i : Fin 768`.
12. `backwardX_exec`: `n block : Nat`, `covers : n ≤ block`, `s : BlockState`,
    `i : Fin n`, `hm`, `hs`.
13. `AffineExec.backward_affine_exec`: `m n tile chunks : Nat`,
    `cover : m ≤ chunks * tile`, `bias : Bool`, `s : BlockState`,
    `x dy : Fin m → Row n`, `i : Fin n`, `col`, `hx`, `hd`, `hm`, `hs`. -/

namespace VeriTile.Bench.NanoGPT.LayerNorm.Witness
open VeriTile.Triton VeriTile.Bench.NanoGPT.LayerNorm
open VeriTile.Bench.Examples.FusedLayerNormCorrect
open scoped VeriTile.Triton.KernelIO₃

noncomputable section

/-! ### Shared 2-row × 2-feature concrete non-degenerate fixture -/

def xRow0 : Row 2 := ![-1, 1]
def xRow1 : Row 2 := ![0, 4]
def xBatch : Fin 2 → Row 2 := ![xRow0, xRow1]
def wVec : Row 2 := ![2, 3]
def bVec : Row 2 := ![5, 7]
def dyRow0 : Row 2 := ![1, 2]
def dyRow1 : Row 2 := ![3, 5]
def dyBatch : Fin 2 → Row 2 := ![dyRow0, dyRow1]
def dir0 : Row 2 := ![1, 0]

private theorem mean_xRow0 : mean xRow0 = 0 := by
  simp [mean, xRow0, Fin.sum_univ_two]

private theorem variance_xRow0 : variance xRow0 = 1 := by
  simp [variance, mean, center, xRow0, Fin.sum_univ_two]

private theorem invStd_xRow0_pos : 0 < invStd xRow0 := by
  unfold invStd
  rw [variance_xRow0]
  unfold epsilon
  positivity

private theorem invStd_xRow0_sq_lt_one : (invStd xRow0) ^ 2 < 1 := by
  unfold invStd
  rw [variance_xRow0]
  unfold epsilon
  have hpos : (0 : ℝ) < 1 + 1 / 100000 := by norm_num
  rw [inv_pow, Real.sq_sqrt hpos.le]
  norm_num

private theorem mean_xRow1 : mean xRow1 = 2 := by
  simp [mean, xRow1, Fin.sum_univ_two]
  norm_num

private theorem variance_xRow1 : variance xRow1 = 4 := by
  simp [variance, mean, center, xRow1, Fin.sum_univ_two]
  norm_num

private theorem invStd_xRow1_pos : 0 < invStd xRow1 := by
  unfold invStd
  rw [variance_xRow1]
  unfold epsilon
  positivity

private theorem inputGrad_xRow0_neg : inputGrad xRow0 wVec dyRow0 0 < 0 := by
  have ha : 0 < invStd xRow0 := invStd_xRow0_pos
  have ha2 : (invStd xRow0) ^ 2 < 1 := invStd_xRow0_sq_lt_one
  have hval : inputGrad xRow0 wVec dyRow0 0 = (-2 + 2 * (invStd xRow0) ^ 2) * invStd xRow0 := by
    simp only [inputGrad, mean, normalized, center, xRow0, wVec, dyRow0,
      Fin.sum_univ_two, Fin.isValue, Matrix.cons_val_zero, Matrix.cons_val_one]
    ring
  rw [hval]
  nlinarith

def xRow3 : Row 3 := ![-1, 0, 1]
def wVec3 : Row 3 := ![1, 4, 2]
def bVec3 : Row 3 := ![3, 5, 7]
def dyRow3 : Row 3 := ![2, 2, 1]
def dir3 : Row 3 := ![0, 1, 0]

private theorem mean_xRow3 : mean xRow3 = 0 := by
  simp [mean, xRow3, Fin.sum_univ_three]

private theorem variance_xRow3 : variance xRow3 = 2 / 3 := by
  simp [variance, mean, center, xRow3, Fin.sum_univ_three]
  norm_num

private theorem one_lt_invStd_xRow3 : 1 < invStd xRow3 := by
  unfold invStd
  rw [variance_xRow3]
  unfold epsilon
  have hpos : (0 : ℝ) < 2 / 3 + 1 / 100000 := by norm_num
  have hlt1 : Real.sqrt (2 / 3 + 1 / 100000) < 1 := by
    rw [Real.sqrt_lt' (by norm_num)]
    norm_num
  exact one_lt_inv₀ (Real.sqrt_pos.mpr hpos) |>.mpr hlt1

private theorem inputGrad_xRow3_eq :
    inputGrad xRow3 wVec3 dyRow3 1 = 4 * invStd xRow3 := by
  simp [inputGrad, mean, normalized, center, xRow3, wVec3, dyRow3, Fin.sum_univ_three]
  left; norm_num

private theorem four_lt_inputGrad_xRow3 : 4 < inputGrad xRow3 wVec3 dyRow3 1 := by
  rw [inputGrad_xRow3_eq]
  linarith [one_lt_invStd_xRow3]

/-! ### 1. Spec.lean witnesses (`fusedForward_correct`, `optionalForward_run`, `forwardGrid_correct`) -/

private def optState (hasBias : Bool) : BlockState :=
  { (default : BlockState) with
    mem := fun r o =>
      if r = ("x" : RegionName) then
        if h : o < 2 then MemCell.real (xRow0 ⟨o, h⟩) else MemCell.real 0
      else if r = ("gamma" : RegionName) then
        if h : o < 2 then MemCell.real (wVec ⟨o, h⟩) else MemCell.real 0
      else if r = ("beta" : RegionName) then
        if h : o < 2 then MemCell.real (if hasBias then bVec ⟨o, h⟩ else 0) else MemCell.real 0
      else MemCell.real 99 }

private def fusedAlloc : FlatAlloc where
  flat := "flat"
  regions := ["x", "gamma", "beta", "y"]
  base := fun r =>
    if r = ("x" : RegionName) then 0
    else if r = ("gamma" : RegionName) then 2
    else if r = ("beta" : RegionName) then 4
    else if r = ("y" : RegionName) then 6
    else 8
  extent := fun r =>
    if r = ("x" : RegionName) ∨ r = ("gamma" : RegionName) ∨
       r = ("beta" : RegionName) ∨ r = ("y" : RegionName) then 2
    else 0

/-- Witness for `fusedForward_correct`: instantiates the `FusedLayerNorm`
contract (`Spec.Real (fusedIO 2 2 epsilon ⊨ …)`) on a concrete disjoint
`FlatAlloc` and `optState Bool.true` (`xRow0 = [-1, 1]`, `wVec = [2, 3]`,
`bVec = [5, 7]`), executes the flattened kernel, observes
`y[1] = 3 * invStd xRow0 + 7 > 7`, and checks input frame preservation. -/
theorem fusedForward_correct_witness :
    ∃ s',
      exec (fusedAlloc.flattenKernel (fusedIO 2 2 epsilon).kernel.toAlgKernel)
        (fusedAlloc.flattenState (optState Bool.true)) = some s' ∧
      s'.readMem "flat" 7 = 3 * invStd xRow0 + 7 ∧
      7 < s'.readMem "flat" 7 ∧
      s'.readMem "flat" 0 = -1 := by
  have hDisj : fusedAlloc.Disjoint := by
    intro r hr r' hr' hne
    simp only [fusedAlloc, List.mem_cons, List.not_mem_nil, or_false] at hr hr'
    rcases hr with rfl | rfl | rfl | rfl <;> rcases hr' with rfl | rfl | rfl | rfl <;>
      first | exact absurd rfl hne | simp [fusedAlloc]
  have hExt : ∀ r, r ∉ fusedAlloc.regions → fusedAlloc.extent r = 0 := by
    intro r hr
    simp only [fusedAlloc, List.mem_cons, List.not_mem_nil, or_false, not_or] at hr
    rcases hr with ⟨hx, hg, hb, hy⟩
    simp [fusedAlloc, hx, hg, hb, hy]
  have hx : ∀ j : Fin 2, (optState Bool.true).readMem "x" (0 * 2 + j.val) = xRow0 j := by
    intro j; fin_cases j <;> rfl
  have hw : ∀ j : Fin 2, (optState Bool.true).readMem "gamma" (0 + j.val) = wVec j := by
    intro j; fin_cases j <;> rfl
  have hb : ∀ j : Fin 2, (optState Bool.true).readMem "beta" (0 + j.val) = bVec j := by
    intro j; fin_cases j <;> rfl
  have hSpec := fusedForward_correct 2 2 (by decide)
  unfold Spec.Real KernelIO₃.Implements at hSpec
  obtain ⟨s', hExec, hOut, hFrame⟩ :=
    hSpec fusedAlloc hDisj rfl hExt 0
      (by simp [fusedIO, fusedAlloc]) (by simp [fusedIO, fusedAlloc])
      (by simp [fusedIO, fusedAlloc]) (by simp [fusedIO, fusedAlloc])
      (by simp [fusedIO])
      xRow0 wVec bVec (optState Bool.true) rfl rfl hx hw hb
  have hY1 : s'.readMem "flat" 7 = 3 * invStd xRow0 + 7 := by
    have h1 := hOut ⟨1, by decide⟩
    simp only [fusedIO, fusedAlloc, FlatAlloc.addr, Nat.zero_mul, Nat.zero_add,
      show (("y" : RegionName) = "x") = False by decide,
      show (("y" : RegionName) = "gamma") = False by decide,
      show (("y" : RegionName) = "beta") = False by decide,
      ↓reduceIte] at h1
    rw [h1]
    simp only [affine, normalized, center, mean_xRow0, Option.getD_some]
    simp [xRow0, wVec, bVec]
    ring
  have hFrameX0 : s'.readMem "flat" 0 = -1 := by
    have hf := hFrame "flat" 0 (Or.inr ⟨by
      intro j
      fin_cases j <;> simp [fusedIO, fusedAlloc, FlatAlloc.addr], by simp [fusedIO]⟩)
    unfold BlockState.readMem
    rw [hf]
    have hdec : fusedAlloc.decode 0 = some (("x" : RegionName), 0) := by
      have := fusedAlloc.decode_addr hDisj (r := "x") (by simp [fusedAlloc]) (o := 0) (by simp [fusedAlloc])
      simpa [fusedAlloc, FlatAlloc.addr] using this
    have hflat : (fusedAlloc.flattenState (optState Bool.true)).mem "flat" 0 = MemCell.real (-1) := by
      simp only [FlatAlloc.flattenState, FlatAlloc.readFlat, hdec,
        show ("flat" : RegionName) = fusedAlloc.flat from rfl, ↓reduceIte]
      rfl
    rw [hflat]
    rfl
  exact ⟨s', hExec, hY1, by rw [hY1]; linarith [invStd_xRow0_pos], hFrameX0⟩

/-- Witness for `optionalForward_run`: executes `fusedMathKernel` on `xRow0 = [-1, 1]`
for both `some bVec` and `none`, pinning `y[1] = 3 * invStd xRow0 + 7` (bias on),
showing lane 1 differs by `7`, and preserving unrelated region `"other"`. -/
theorem optionalForward_run_witness :
    ∃ tBias tNoBias,
      exec (fusedMathKernel "x" "gamma" "beta" "y" 2 2 epsilon).toAlgKernel (optState Bool.true) = some tBias ∧
      exec (fusedMathKernel "x" "gamma" "beta" "y" 2 2 epsilon).toAlgKernel (optState Bool.false) = some tNoBias ∧
      tBias.readMem "y" 1 = 3 * invStd xRow0 + 7 ∧
      tBias.readMem "y" 1 - tNoBias.readMem "y" 1 = 7 ∧
      tBias.mem "other" 0 = MemCell.real 99 := by
  have hxT : Examples.InputRowLoadedAt (optState Bool.true) "x" 2 2 xRow0 := by
    intro i; fin_cases i <;> rfl
  have hwT : ∀ i : Fin 2, (optState Bool.true).readMem "gamma" i = wVec i := by
    intro i; fin_cases i <;> rfl
  have hbT : ∀ i : Fin 2, (optState Bool.true).readMem "beta" i = (some bVec).getD (fun _ => 0) i := by
    intro i; fin_cases i <;> rfl
  have hxF : Examples.InputRowLoadedAt (optState Bool.false) "x" 2 2 xRow0 := by
    intro i; fin_cases i <;> rfl
  have hwF : ∀ i : Fin 2, (optState Bool.false).readMem "gamma" i = wVec i := by
    intro i; fin_cases i <;> rfl
  have hbF : ∀ i : Fin 2, (optState Bool.false).readMem "beta" i = (none : Option (Row 2)).getD (fun _ => 0) i := by
    intro i; fin_cases i <;> rfl
  obtain ⟨tB, hEB, hVB, hFB⟩ :=
    optionalForward_run 2 2 (by decide) (optState Bool.true) xRow0 wVec (some bVec) hxT hwT hbT
  obtain ⟨tN, hEN, hVN, _⟩ :=
    optionalForward_run 2 2 (by decide) (optState Bool.false) xRow0 wVec none hxF hwF hbF
  refine ⟨tB, tN, hEB, hEN, ?_, ?_, ?_⟩
  · have h1 := hVB 1
    have hpidT : (optState Bool.true).pid = 0 := rfl
    simp only [hpidT, Fin.val_one, Nat.zero_mul, Nat.zero_add] at h1
    rw [h1]
    simp only [affine, normalized, center, mean_xRow0, Option.getD_some]
    simp [xRow0, wVec, bVec]
    ring
  · have h1 := hVB 1
    have h2 := hVN 1
    have hpidT : (optState Bool.true).pid = 0 := rfl
    have hpidF : (optState Bool.false).pid = 0 := rfl
    simp only [hpidT, hpidF, Fin.val_one, Nat.zero_mul, Nat.zero_add] at h1 h2
    rw [h1, h2]
    simp [affine, bVec]
  · exact (hFB "other" 0 (Or.inl (by decide))).trans rfl

private def gridState : BlockState :=
  { (default : BlockState) with
    mem := fun r o =>
      if r = ("x" : RegionName) then
        if h : o / 2 < 2 then MemCell.real (xBatch ⟨o / 2, h⟩ ⟨o % 2, Nat.mod_lt _ (by decide)⟩)
        else MemCell.real 0
      else if r = ("gamma" : RegionName) then
        if h : o < 2 then MemCell.real (wVec ⟨o, h⟩) else MemCell.real 0
      else if r = ("beta" : RegionName) then
        if h : o < 2 then MemCell.real (bVec ⟨o, h⟩) else MemCell.real 0
      else MemCell.real 99 }

/-- Witness for `forwardGrid_correct`: runs two distinct rows (`xRow0`, `xRow1`)
in reversed schedule `[1, 0]`, verifying both rows' outputs and `"gamma"` frame. -/
theorem forwardGrid_correct_witness :
    ∃ t, runRows (m := 2) 2 [1, 0] gridState = some t ∧
      t.readMem "y" 1 = 3 * invStd xRow0 + 7 ∧
      t.readMem "y" 3 = 6 * invStd xRow1 + 7 ∧
      t.mem "gamma" 0 = MemCell.real 2 := by
  have hx : ∀ (r : Fin 2) (i : Fin 2), gridState.readMem "x" (r * 2 + i) = xBatch r i := by
    intro r i; fin_cases r <;> fin_cases i <;> rfl
  have hw : ∀ i : Fin 2, gridState.readMem "gamma" i = wVec i := by
    intro i; fin_cases i <;> rfl
  have hb : ∀ i : Fin 2, gridState.readMem "beta" i = (some bVec).getD (fun _ => 0) i := by
    intro i; fin_cases i <;> rfl
  have hcov : ∀ r : Fin 2, r ∈ ([1, 0] : List (Fin 2)) := by
    intro r; fin_cases r <;> simp
  obtain ⟨t, hRun, hVals, hFrame⟩ :=
    forwardGrid_correct (m := 2) (n := 2) (by decide) xBatch wVec (some bVec)
      [1, 0] hcov gridState hx hw hb
  refine ⟨t, hRun, ?_, ?_, ?_⟩
  · have h0 := hVals 0 1
    simp only [Fin.val_zero, Fin.val_one, Nat.zero_mul, Nat.zero_add] at h0
    rw [h0]
    have hx0 : xBatch 0 = xRow0 := rfl
    rw [hx0]
    simp only [affine, normalized, center, mean_xRow0, Option.getD_some]
    simp [xRow0, wVec, bVec]
    ring
  · have h1 := hVals 1 1
    simp only [Fin.val_one, one_mul] at h1
    rw [h1]
    have hx1 : xBatch 1 = xRow1 := rfl
    rw [hx1]
    simp only [affine, normalized, center, mean_xRow1, Option.getD_some]
    simp [xRow1, wVec, bVec]
    ring
  · exact (hFrame "gamma" 0 (by decide)).trans rfl

/-! ### 2. Backward.lean & maskedInputDerivative witnesses -/

/-- Witness for `inputGrad_correct` and `maskedInputDerivative`: on `n = 3, block = 4`,
`xRow3 = [-1, 0, 1]` (`mean = 0`, `variance = 2/3`, `invStd > 1`), `wVec3 = [1, 4, 2]`,
`dyRow3 = [2, 2, 1]`, perturbation `dir3 = [0, 1, 0]`, both derivatives equal
`inputGrad xRow3 wVec3 dyRow3 1 = 4 * invStd xRow3 > 4` (`≈ 4.899`). -/
theorem inputGrad_and_masked_witness :
    HasDerivAt (fun t => ∑ i, dyRow3 i * affine (fun j => xRow3 j + t * dir3 j) wVec3 (some bVec3) i)
      (4 * invStd xRow3) 0 ∧
    HasDerivAt (fun t => ∑ i, dyRow3 i * maskedForward 4 (fun j => xRow3 j + t * dir3 j) wVec3 (some bVec3) i)
      (4 * invStd xRow3) 0 ∧
    4 < 4 * invStd xRow3 := by
  have hdot : (∑ i : Fin 3, inputGrad xRow3 wVec3 dyRow3 i * dir3 i) = 4 * invStd xRow3 := by
    simp [Fin.sum_univ_three, dir3, inputGrad_xRow3_eq]
  have hmdot : (∑ i : Fin 3, maskedDX 4 xRow3 wVec3 dyRow3 i * dir3 i) = 4 * invStd xRow3 := by
    simp [maskedDX_correct (by decide : 3 ≤ 4), Fin.sum_univ_three, dir3, inputGrad_xRow3_eq]
  exact ⟨hdot ▸ inputGrad_correct (by decide) xRow3 wVec3 dyRow3 dir3 (some bVec3),
         hmdot ▸ maskedInputDerivative (by decide) (by decide) xRow3 wVec3 dyRow3 dir3 (some bVec3),
         by linarith [one_lt_invStd_xRow3]⟩

/-- Witness for `weightGrad_correct` and `biasGrad_correct`: on the 2-row batch
`(xBatch, dyBatch)` at feature `i = 1`, `biasGrad = 7 ≠ 0` and `weightGrad > 0`. -/
theorem weight_and_bias_grad_witness :
    HasDerivAt (fun t => ∑ r : Fin 2, dyBatch r 1 * (normalized (xBatch r) 1 * (3 + t) + 7))
      (weightGrad xBatch dyBatch 1) 0 ∧
    HasDerivAt (fun t => ∑ r : Fin 2, dyBatch r 1 * (0 + t)) 7 0 ∧
    0 < weightGrad xBatch dyBatch 1 := by
  have hbg : biasGrad dyBatch 1 = 7 := by
    simp [biasGrad, dyBatch, dyRow0, dyRow1, Fin.sum_univ_two]
    norm_num
  refine ⟨weightGrad_correct xBatch dyBatch 3 (fun _ => 7) 1,
          hbg ▸ biasGrad_correct dyBatch (fun _ => 0) 1, ?_⟩
  have hwg : weightGrad xBatch dyBatch 1 = 2 * invStd xRow0 + 10 * invStd xRow1 := by
    have hx0 : xBatch 0 = xRow0 := rfl
    have hx1 : xBatch 1 = xRow1 := rfl
    have hd0 : dyBatch 0 1 = 2 := rfl
    have hd1 : dyBatch 1 1 = 5 := rfl
    rw [weightGrad, Fin.sum_univ_two, hx0, hx1, hd0, hd1]
    simp only [normalized, center, mean_xRow0, mean_xRow1]
    simp [xRow0, xRow1]
    ring
  rw [hwg]
  have h0 := invStd_xRow0_pos
  have h1 := invStd_xRow1_pos
  linarith

/-- Witness for `dropping_mean_fails`: invokes `dropping_mean_fails` and pins
the exact true value `inputGrad = 0` on the constant 1-feature row. -/
theorem dropping_mean_fails_witness :
    inputGrad (n := 1) (fun _ => 0) (fun _ => 1) (fun _ => 1) 0 = 0 ∧
    (0 : ℝ) ≠ (1 - normalized (n := 1) (fun _ => 0) 0 *
      mean (normalized (n := 1) (fun _ => 0))) * invStd (n := 1) (fun _ => 0) := by
  have hzero : inputGrad (n := 1) (fun _ => 0) (fun _ => 1) (fun _ => 1) 0 = 0 := by
    simp [inputGrad, mean, normalized, center]
  exact ⟨hzero, by simpa [hzero] using dropping_mean_fails⟩

/-! ### 3. RowKernels.lean & AffineKernel.lean witnesses -/

private def rowExecState (rowPid : Nat) : BlockState :=
  { (default : BlockState) with
    pids := fun ax => if ax = 0 then rowPid else 0
    mem := fun r o =>
      if r = ("x" : RegionName) then
        if h : o / 2 < 2 then MemCell.real (xBatch ⟨o / 2, h⟩ ⟨o % 2, Nat.mod_lt _ (by decide)⟩)
        else MemCell.real 0
      else if r = ("w" : RegionName) then
        if h : o < 2 then MemCell.real (wVec ⟨o, h⟩) else MemCell.real 0
      else if r = ("b" : RegionName) then
        if h : o < 2 then MemCell.real (bVec ⟨o, h⟩) else MemCell.real 0
      else if r = ("dy" : RegionName) then
        if h : o / 2 < 2 then MemCell.real (dyBatch ⟨o / 2, h⟩ ⟨o % 2, Nat.mod_lt _ (by decide)⟩)
        else MemCell.real 0
      else MemCell.real 99 }

/-- Witness for `forwardStats_exec` and `forward_exec` (`n = 2, block = 4`, row 1
`xRow1 = [0, 4]`): writes `mean[1] = 2`, `rstd[1] = invStd xRow1 > 0`, and
`y[3] = 6 * invStd xRow1 + 7` (bias on) vs `6 * invStd xRow1` (bias off). -/
theorem forwardStats_and_forward_exec_witness :
    (∃ t, exec (Source._forward "x" "w" "b" "y" "mean" "rstd" 2 4 Bool.true).eraseDType.toAlgKernel
        (rowExecState 1) = some t ∧
      t.readMem "mean" 1 = 2 ∧
      t.readMem "rstd" 1 = invStd xRow1 ∧
      t.readMem "y" 3 = 6 * invStd xRow1 + 7 ∧
      t.readMem "y" 3 ≠ 99) ∧
    (exec (Source._forward "x" "w" "b" "y" "mean" "rstd" 2 4 Bool.false).eraseDType.toAlgKernel
        (rowExecState 1)).map (fun t => t.readMem "y" 3) = some (6 * invStd xRow1) := by
  have hrow : (fun j : Fin 2 => (rowExecState 1).readMem "x" ((rowExecState 1).pids 0 * 2 + j)) = xRow1 := by
    funext j; fin_cases j <;> rfl
  have hw : (fun j : Fin 2 => (rowExecState 1).readMem "w" j) = wVec := by
    funext j; fin_cases j <;> rfl
  have hb : (fun j : Fin 2 => (rowExecState 1).readMem "b" j) = bVec := by
    funext j; fin_cases j <;> rfl
  obtain ⟨t, hE, hM, hR⟩ := forwardStats_exec 2 4 (by decide) (rowExecState 1) Bool.true
  have hFTrue := forward_exec 2 4 (by decide) (rowExecState 1) Bool.true 1
  have hFFalse := forward_exec 2 4 (by decide) (rowExecState 1) Bool.false 1
  rw [hE] at hFTrue
  simp only [Option.map_some, Option.some.injEq] at hFTrue
  have hpid : (rowExecState 1).pids 0 = 1 := rfl
  have hYTrue : t.readMem "y" 3 = 6 * invStd xRow1 + 7 := by
    have h1 : t.readMem "y" 3 = affine xRow1 wVec (some bVec) 1 := by
      simpa [hpid, hrow, hw, hb] using hFTrue
    rw [h1]
    simp only [affine, normalized, center, mean_xRow1, Option.getD_some]
    simp [xRow1, wVec, bVec]
    ring
  have hYFalse : (exec (Source._forward "x" "w" "b" "y" "mean" "rstd" 2 4 Bool.false).eraseDType.toAlgKernel
      (rowExecState 1)).map (fun u => u.readMem "y" 3) = some (6 * invStd xRow1) := by
    have h2 : affine xRow1 wVec none 1 = 6 * invStd xRow1 := by
      simp only [affine, normalized, center, mean_xRow1, Option.getD_none]
      simp [xRow1, wVec]
      ring
    rw [hrow, hw] at hFFalse
    simp only [Bool.false_eq_true, ↓reduceIte, hpid, Fin.val_one] at hFFalse
    exact hFFalse.trans (congrArg some h2)
  refine ⟨⟨t, hE, ?_, ?_, hYTrue, ?_⟩, hYFalse⟩
  · rw [hrow, mean_xRow1] at hM
    simpa only [hpid] using hM
  · rw [hrow] at hR
    simpa only [hpid] using hR
  · rw [hYTrue]
    have hlt : invStd xRow1 < 1 := by
      unfold invStd; rw [variance_xRow1]; unfold epsilon
      have hgt : (1 : ℝ) < Real.sqrt (4 + 1 / 100000) := by
        rw [Real.lt_sqrt (by norm_num)]; norm_num
      exact inv_lt_one_of_one_lt₀ hgt
    linarith

private def xRow768 : Row 768 := fun j => if j = (767 : Fin 768) then 768 else 0
private def wVec768 : Row 768 := fun _ => 2
private def bVec768 : Row 768 := fun j => if j = (767 : Fin 768) then 11 else 0

private theorem mean_xRow768 : mean xRow768 = 1 := by
  unfold mean xRow768
  rw [Finset.sum_ite_eq']
  simp

private theorem variance_xRow768 : variance xRow768 = 767 := by
  unfold variance mean center
  simp only [mean_xRow768]
  have hterm : ∀ j : Fin 768,
      (xRow768 j - 1) ^ 2 = (if j = (767 : Fin 768) then (767 ^ 2 - 1 : ℝ) else 0) + 1 := by
    intro j
    by_cases h : j = (767 : Fin 768)
    · subst h; simp [xRow768]; norm_num
    · simp [xRow768, h]
  simp only [hterm, Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ,
    Fintype.card_fin, nsmul_eq_mul, mul_one]
  rw [Finset.sum_ite_eq']
  simp
  norm_num

private theorem invStd_xRow768_pos : 0 < invStd xRow768 := by
  unfold invStd
  rw [variance_xRow768]
  unfold epsilon
  positivity

private def gpt768State : BlockState :=
  { (default : BlockState) with
    mem := fun r k => .real (
      if r = ("x" : RegionName) ∧ k = 767 then 768
      else if r = ("w" : RegionName) then 2
      else if r = ("b" : RegionName) ∧ k = 767 then 11
      else if r = ("y" : RegionName) then 99
      else 0) }

/-- Witness for `forward768_exec`: GPT-2 768-feature launch in 1024 lanes on
non-degenerate `x[767] = 768` (other `x = 0`, so `mean = 1`, `variance = 767`),
`w ≡ 2`, and `b[767] = 11` writes `y[767] = 1534 * invStd xRow768 + 11`
(bias on, `> 11` and `≠ 99`) or `1534 * invStd xRow768` (bias off, `> 0`). -/
theorem forward768_exec_witness :
    (exec (Source._forward "x" "w" "b" "y" "mean" "rstd" 768 1024 Bool.true).eraseDType.toAlgKernel
        gpt768State).map (fun t => t.readMem "y" 767) = some (1534 * invStd xRow768 + 11) ∧
    11 < 1534 * invStd xRow768 + 11 ∧
    (exec (Source._forward "x" "w" "b" "y" "mean" "rstd" 768 1024 Bool.false).eraseDType.toAlgKernel
        gpt768State).map (fun t => t.readMem "y" 767) = some (1534 * invStd xRow768) ∧
    0 < 1534 * invStd xRow768 := by
  have hx : (fun j : Fin 768 => gpt768State.readMem "x" (gpt768State.pids 0 * 768 + j)) = xRow768 := by
    funext j
    have hpid : gpt768State.pids 0 = 0 := rfl
    rw [hpid, Nat.zero_mul, Nat.zero_add]
    by_cases h : j = (767 : Fin 768)
    · subst h; rfl
    · have hne : j.val ≠ 767 := fun hv => h (Fin.ext hv)
      simp [gpt768State, BlockState.readMem, xRow768, h, hne]
  have hw : (fun j : Fin 768 => gpt768State.readMem "w" j) = wVec768 := by
    funext j; rfl
  have hb : (fun j : Fin 768 => gpt768State.readMem "b" j) = bVec768 := by
    funext j
    by_cases h : j = (767 : Fin 768)
    · subst h; rfl
    · have hne : j.val ≠ 767 := fun hv => h (Fin.ext hv)
      simp [gpt768State, BlockState.readMem, bVec768, h, hne]
  have hAffTrue : affine xRow768 wVec768 (some bVec768) ⟨767, by decide⟩ = 1534 * invStd xRow768 + 11 := by
    simp only [affine, normalized, center, mean_xRow768, Option.getD_some, xRow768, wVec768, bVec768,
      show (⟨767, by decide⟩ : Fin 768) = (767 : Fin 768) from rfl, ↓reduceIte]
    ring
  have hAffFalse : affine xRow768 wVec768 none ⟨767, by decide⟩ = 1534 * invStd xRow768 := by
    simp only [affine, normalized, center, mean_xRow768, Option.getD_none, xRow768, wVec768,
      show (⟨767, by decide⟩ : Fin 768) = (767 : Fin 768) from rfl, ↓reduceIte]
    ring
  have hPos := invStd_xRow768_pos
  refine ⟨?_, by linarith, ?_, by linarith⟩
  · have h := forward768_exec gpt768State Bool.true ⟨767, by decide⟩
    simp only [↓reduceIte] at h
    rw [hx, hw, hb, hAffTrue] at h
    simpa [show gpt768State.pids 0 = 0 by rfl] using h
  · have h := forward768_exec gpt768State Bool.false ⟨767, by decide⟩
    simp only [Bool.false_eq_true, ↓reduceIte] at h
    rw [hx, hw, hAffFalse] at h
    simpa [show gpt768State.pids 0 = 0 by rfl] using h

private def bwdX3State : BlockState :=
  { (default : BlockState) with
    mem := fun r o =>
      if r = ("x" : RegionName) then
        if h : o < 3 then MemCell.real (xRow3 ⟨o, h⟩) else MemCell.real 0
      else if r = ("w" : RegionName) then
        if h : o < 3 then MemCell.real (wVec3 ⟨o, h⟩) else MemCell.real 0
      else if r = ("dy" : RegionName) then
        if h : o < 3 then MemCell.real (dyRow3 ⟨o, h⟩) else MemCell.real 0
      else if r = ("mean" : RegionName) ∧ o = 0 then MemCell.real (mean xRow3)
      else if r = ("rstd" : RegionName) ∧ o = 0 then MemCell.real (invStd xRow3)
      else MemCell.real 99 }

/-- Witness for `backwardX_exec`: with saved statistics for `n = 3, block = 4`,
`xRow3 = [-1, 0, 1]` (`mean = 0`, `variance = 2/3`, `invStd > 1`), `wVec3 = [1, 4, 2]`,
and `dyRow3 = [2, 2, 1]`, `Source._backward_x` overwrites sentinel `99` at `dx[1]`
with `inputGrad xRow3 wVec3 dyRow3 1 = 4 * invStd xRow3 > 4` (`≈ 4.899`). -/
theorem backwardX_exec_witness :
    ∃ t, exec (Source._backward_x "dy" "x" "w" "mean" "rstd" "dx" 3 4).eraseDType.toAlgKernel
        bwdX3State = some t ∧
      t.readMem "dx" 1 = 4 * invStd xRow3 ∧
      4 < t.readMem "dx" 1 := by
  have hrow : (fun j : Fin 3 => bwdX3State.readMem "x" (bwdX3State.pids 0 * 3 + j)) = xRow3 := by
    funext j; fin_cases j <;> rfl
  have hw : (fun j : Fin 3 => bwdX3State.readMem "w" j) = wVec3 := by
    funext j; fin_cases j <;> rfl
  have hdy : (fun j : Fin 3 => bwdX3State.readMem "dy" (bwdX3State.pids 0 * 3 + j)) = dyRow3 := by
    funext j; fin_cases j <;> rfl
  have hm : bwdX3State.readMem "mean" (bwdX3State.pids 0) =
      mean (fun j : Fin 3 => bwdX3State.readMem "x" (bwdX3State.pids 0 * 3 + j)) := by
    rw [hrow]; rfl
  have hs : bwdX3State.readMem "rstd" (bwdX3State.pids 0) =
      invStd (fun j : Fin 3 => bwdX3State.readMem "x" (bwdX3State.pids 0 * 3 + j)) := by
    rw [hrow]; rfl
  have h := backwardX_exec 3 4 (by decide) bwdX3State 1 hm hs
  cases hE : exec (Source._backward_x "dy" "x" "w" "mean" "rstd" "dx" 3 4).eraseDType.toAlgKernel bwdX3State with
  | none => simp [hE] at h
  | some t =>
    simp only [hE, Option.map_some, Option.some.injEq] at h
    have hdx : t.readMem "dx" 1 = 4 * invStd xRow3 := by
      have h1 : t.readMem "dx" 1 = inputGrad xRow3 wVec3 dyRow3 1 := by
        simpa [show bwdX3State.pids 0 = 0 by rfl, hrow, hw, hdy] using h
      exact h1.trans inputGrad_xRow3_eq
    exact ⟨t, rfl, hdx, by rw [hdx]; linarith [one_lt_invStd_xRow3]⟩

private def affineState : BlockState :=
  { (default : BlockState) with
    pids := fun _ => 1
    mem := fun p o =>
      if p = ("x" : RegionName) then
        if h : o / 2 < 2 then MemCell.real (xBatch ⟨o / 2, h⟩ ⟨o % 2, Nat.mod_lt _ (by decide)⟩)
        else MemCell.real 0
      else if p = ("dy" : RegionName) then
        if h : o / 2 < 2 then MemCell.real (dyBatch ⟨o / 2, h⟩ ⟨o % 2, Nat.mod_lt _ (by decide)⟩)
        else MemCell.real 0
      else if p = ("mean" : RegionName) then
        if h : o < 2 then MemCell.real (mean (xBatch ⟨o, h⟩)) else MemCell.real 0
      else if p = ("rstd" : RegionName) then
        if h : o < 2 then MemCell.real (invStd (xBatch ⟨o, h⟩)) else MemCell.real 0
      else MemCell.real 99 }

/-- Witness for `AffineExec.backward_affine_exec`: on 2 rows across 2 chunks of
tile 2 (`cover : 2 ≤ 2 * 2`, feature column `i = 1`), computes strictly positive
`dwOut[1] = weightGrad xBatch dyBatch 1` and sets `dbOut[1] = 7` (bias on) vs
preserving sentinel `99` (bias off). -/
theorem backward_affine_exec_witness :
    (∃ u, exec (Source._backward_affine "dy" "x" "mean" "rstd" "dwOut" "dbOut" 2 2 2 2 Bool.true).eraseDType.toAlgKernel
        affineState = some u ∧
      u.readMem "dwOut" 1 = weightGrad xBatch dyBatch 1 ∧
      0 < u.readMem "dwOut" 1 ∧
      u.readMem "dbOut" 1 = 7) ∧
    (∃ u, exec (Source._backward_affine "dy" "x" "mean" "rstd" "dwOut" "dbOut" 2 2 2 2 Bool.false).eraseDType.toAlgKernel
        affineState = some u ∧
      u.readMem "dwOut" 1 = weightGrad xBatch dyBatch 1 ∧
      u.readMem "dbOut" 1 = 99) := by
  have hx : ∀ (r : Fin 2) (j : Fin 2), affineState.readMem "x" (r.val * 2 + j.val) = xBatch r j := by
    intro r j; fin_cases r <;> fin_cases j <;> rfl
  have hd : ∀ (r : Fin 2) (j : Fin 2), affineState.readMem "dy" (r.val * 2 + j.val) = dyBatch r j := by
    intro r j; fin_cases r <;> fin_cases j <;> rfl
  have hm : ∀ r : Fin 2, affineState.readMem "mean" r = mean (xBatch r) := by
    intro r; fin_cases r <;> rfl
  have hs : ∀ r : Fin 2, affineState.readMem "rstd" r = invStd (xBatch r) := by
    intro r; fin_cases r <;> rfl
  obtain ⟨uT, hET, hWT, hBT⟩ := AffineExec.backward_affine_exec (m := 2) (n := 2) (tile := 2)
    (chunks := 2) (by decide) Bool.true affineState xBatch dyBatch 1 rfl hx hd hm hs
  obtain ⟨uF, hEF, hWF, hBF⟩ := AffineExec.backward_affine_exec (m := 2) (n := 2) (tile := 2)
    (chunks := 2) (by decide) Bool.false affineState xBatch dyBatch 1 rfl hx hd hm hs
  have hwgPos : 0 < weightGrad xBatch dyBatch 1 := weight_and_bias_grad_witness.2.2
  have hbg : biasGrad dyBatch 1 = 7 := by
    simp [biasGrad, dyBatch, dyRow0, dyRow1, Fin.sum_univ_two]; norm_num
  refine ⟨⟨uT, hET, hWT, hWT ▸ hwgPos, ?_⟩, ⟨uF, hEF, hWF, ?_⟩⟩
  · simpa [hbg] using hBT
  · simpa [affineState, BlockState.readMem] using hBF

/-! ### 4. Independent refutation attempt: stale `rstd = 0` refutes `backwardX_exec` -/

private def staleRstd3State : BlockState :=
  { bwdX3State with
    mem := fun r o =>
      if r = ("rstd" : RegionName) ∧ o = 0 then MemCell.real 0
      else bwdX3State.mem r o }

private theorem liftSumW {B : Nat} (g : Fin B → ℝ) (f : Fin B → WithBot ℝ)
    (h : ∀ j, f j = some (g j)) :
    ∑ j, f j = some (∑ j, g j) := by
  simp only [h, WithBot.sum_someTerm_eq_some]

/-- Independent refutation attempt on `n = 3, block = 4`: dropping `hs`
(`s.readMem "rstd" = invStd`) from `backwardX_exec` by supplying stale `rstd = 0`
(with accurate `mean = 0` for `xRow3 = [-1, 0, 1]`, `wVec3 = [1, 4, 2]`,
`dyRow3 = [2, 2, 1]`) causes `Source._backward_x` to execute and write `dx[1] = 0`,
whereas the true input gradient is `inputGrad xRow3 wVec3 dyRow3 1 = 4 * invStd xRow3 > 4`
(`≈ 4.899`), separating the stale output from the true gradient by more than `4`. -/
theorem refute_backwardX_stale_rstd :
    ∃ t, exec (Source._backward_x "dy" "x" "w" "mean" "rstd" "dx" 3 4).eraseDType.toAlgKernel
        staleRstd3State = some t ∧
      t.readMem "dx" 1 = 0 ∧
      4 < inputGrad xRow3 wVec3 dyRow3 1 - t.readMem "dx" 1 ∧
      t.readMem "dx" 1 ≠ inputGrad xRow3 wVec3 dyRow3 1 := by
  have hE : (exec (Source._backward_x "dy" "x" "w" "mean" "rstd" "dx" 3 4).eraseDType.toAlgKernel
      staleRstd3State).map (fun t => t.readMem "dx" 1) = some 0 := by
    simp only [exec, Source._backward_x, ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?,
      ComputeKernel.fromKernelBody, ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?,
      ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?, ComputeKernel.eraseDType,
      Kernel.eraseDType, Stmt.eraseDTypeList, Stmt.eraseDType, Op.eraseDType.eq_def,
      MemAccess.eraseDType.eq_def, MaskOpt.eraseDType.eq_def, VeriTile.Triton.eraseDType,
      NumericDType.eraseDType, ComparableDType.eraseDType, ComputeDType.eraseDType,
      Except.bind, bind, List.map]
    simp [stepStmts, stepStmt, evalOp.eq_def, Tile.bop, Tile.cop, NumericDType.add,
      NumericDType.mul, NumericDType.sub, NumericDType.div, ComparableDType.lt,
      -Tile.scalar_eta, Option.bind, staleRstd3State, bwdX3State,
      xRow3, wVec3, dyRow3, BlockState.readMem, BlockState.writeMem_mem,
      TileShape.insertAxisIndex, TileShape.axisDim, TileShape.allIndices, List.finRange,
      show (0.0 : ℝ) = 0 by norm_num]
    erw [liftSumW (fun j : Fin 4 => if j.val < 3 then
      (if h : j.val < 3 then dyRow3 ⟨j.val, h⟩ else 0) *
        (if h : j.val < 3 then wVec3 ⟨j.val, h⟩ else 0) else 0) _ ?hg]
    case hg =>
      intro k; fin_cases k <;> simp [dyRow3, wVec3]
    erw [liftSumW (fun _ : Fin 4 => (0 : ℝ)) _ ?hz]
    case hz =>
      intro k; fin_cases k <;> simp
    simp
    rfl
  cases hRun : exec (Source._backward_x "dy" "x" "w" "mean" "rstd" "dx" 3 4).eraseDType.toAlgKernel
      staleRstd3State with
  | none => simp [hRun] at hE
  | some t =>
    simp only [hRun, Option.map_some, Option.some.injEq] at hE
    have h4 := four_lt_inputGrad_xRow3
    exact ⟨t, rfl, hE, by linarith, by linarith⟩

end

#axiomsClean fusedForward_correct_witness
#axiomsClean optionalForward_run_witness
#axiomsClean forwardGrid_correct_witness
#axiomsClean inputGrad_and_masked_witness
#axiomsClean weight_and_bias_grad_witness
#axiomsClean dropping_mean_fails_witness
#axiomsClean forwardStats_and_forward_exec_witness
#axiomsClean forward768_exec_witness
#axiomsClean backwardX_exec_witness
#axiomsClean backward_affine_exec_witness
#axiomsClean refute_backwardX_stale_rstd

end VeriTile.Bench.NanoGPT.LayerNorm.Witness
