import bench.nanogpt.attention.triton.Forward.Check

/-! Sign-off witnesses and independent refutation for `#206` (nanoGPT Triton
causal attention forward).

Provides named `#axiomsClean` witnesses for the `#206` sign-off package:
- `projection_ok_witness` and `sdpa_and_exec_eq_witness`: direct instantiations
  of `projection_ok`, `sdpa_eq_fa1`, and `exec_eq` on the 2-head geometry
  `views2H` (carrying the stride-validity premise `hOValid` inside `views`).
- `forward_correct_combined_witness`: a single concrete instance (`B = 1, H = 1,
  T = 3, D = 1`, `Q = [1, 1, 1]`, `K = [0, 1, 10]`, `V = [1, 3, 100]` at row
  `i = 1`) where `Q` and `K` are nonzero, causal weights on active keys `{0, 1}`
  are non-uniform (`1/(1+e)` and `e/(1+e)`, giving causal output
  `(1 + 3e)/(1 + e) ∈ (2, 3)`, `≈ 2.462`), and the causal mask actively hides
  the large future key `K[2] = 10, V[2] = 100` (dropping the mask raises the
  unmasked output to `(1 + 3e + 100e¹⁰)/(1 + e + e¹⁰) > 90`, `≈ 99.98`).
- `forward_correct_nonuniform_witness`: multi-head (`H = 2, T = 2, D = 1`)
  non-uniform execution witness invoking `forward_correct` and `nonzero_pins_cell`.
- `causal_lookahead_controls_witness`: invokes the two execution controls
  `lookahead_fails` and `lookahead_fails_nonzero` from `Check.lean`.
- `refute_wrong_scale_disagrees`: independent refutation showing that replacing
  `defaultScale 4` (`1 / 2`) with unscaled `scale = 1` disagrees with
  `forward_correct`.

### Free-parameter inventory of the 4 signed headline statements (decision bz, #1151)
1. `sdpa_eq_fa1`: `B H T D : Nat`, `q k v : Tensor B H T D`.
2. `projection_ok`: `B H T D : Nat`, `views : FA1Views4D B H T T D`,
   `M Bd Bk blocks : Nat`.
3. `exec_eq`: `B H T D : Nat`, `views : FA1Views4D B H T T D`,
   `M Bd Bk blocks : Nat`, `s : BlockState`.
4. `forward_correct`: `B H T D M Bd Bk blocks : Nat`, `hBk : 0 < Bk`,
   `hT : 0 < T`, `tiles : T ≤ Bk * blocks`, `width : D ≤ Bd`,
   `views : FA1Views4D B H T T D` (carrying `hOValid`), `q k v : Tensor B H T D`,
   `s : BlockState`, `batch : s.pids 2 < B`, `head : s.pids 1 < H`,
   `hq`, `hk`, `hv`, `idx : TileIndex [M, Bd]`,
   `row : s.pids 0 * M + idx.1.val < T`, `feature : idx.2.1.val < D`. -/

namespace VeriTile.Bench.NanoGPT.Attention.Forward.Witness
open VeriTile.Triton VeriTile.Examples
open VeriTile.Bench.NanoGPT.Attention
open VeriTile.Bench.NanoGPT.Attention.Forward

noncomputable section

/-! ### Non-degenerate multi-head, non-zero Q/K/V fixture (`B = 1, H = 2, T = 2, D = 1`) -/

def views2H : FA1Views4D 1 2 2 2 1 :=
  ⟨⟨4, 2, 1, 1, 4, 2, 1, 1, 4, 2, 1, 1, 4, 2, 1, 1,
    by norm_num [Offset.StridesValid, Offset.maxOffset]⟩, "q", "k", "v", "o"⟩

/-- Non-zero queries (`q = 1` on head 1, `0` on head 0). -/
def q2H : Tensor 1 2 2 1 := fun (_, h, _, _, _) => if h.val = 1 then 1 else 0
/-- Distinct keys (`k = [0, 1]` on head 1, `0` on head 0) giving non-uniform weights `1` and `e`. -/
def k2H : Tensor 1 2 2 1 := fun (_, h, j, _, _) => if h.val = 1 ∧ j.val = 1 then 1 else 0
/-- Distinct values (`v = [1, 3]` on head 1, `[5, 7]` on head 0). -/
def v2H : Tensor 1 2 2 1 := fun (_, h, j, _, _) =>
  if h.val = 1 then (if j.val = 0 then 1 else 3) else (if j.val = 0 then 5 else 7)

def state2H : BlockState :=
  { (default : BlockState) with
    pids := fun ax => if ax = 1 then 1 else 0
    mem := fun r off =>
      if r = "q" then MemCell.real (if 2 ≤ off ∧ off < 4 then 1 else 0)
      else if r = "k" then MemCell.real (if off = 3 then 1 else 0)
      else if r = "v" then
        MemCell.real (if off = 0 then 5 else if off = 1 then 7 else if off = 2 then 1 else 3)
      else MemCell.real 0 }

private theorem loaded2H :
    TensorView.loaded state2H views2H.qView q2H ∧
    TensorView.loaded state2H views2H.kView k2H ∧
    TensorView.loaded state2H views2H.vView v2H := by
  refine ⟨?_, ?_, ?_⟩
  · rintro ⟨b, h, i, d, u⟩; fin_cases b; fin_cases h <;> fin_cases i <;> fin_cases d <;> rfl
  · rintro ⟨b, h, i, d, u⟩; fin_cases b; fin_cases h <;> fin_cases i <;> fin_cases d <;> rfl
  · rintro ⟨b, h, i, d, u⟩; fin_cases b; fin_cases h <;> fin_cases i <;> fin_cases d <;> rfl

private theorem sdpa_head1_row1 :
    sdpa q2H k2H v2H (0, 1, 1, 0, ⟨⟩) = (1 + 3 * Real.exp 1) / (1 + Real.exp 1) := by
  have hsc : defaultScale 1 = 1 := by simp [defaultScale]
  simp [sdpa, masked, hsc, q2H, k2H, v2H, Fin.sum_univ_two]
  ring

private theorem sdpa_head1_row1_gt_two :
    2 < (1 + 3 * Real.exp 1) / (1 + Real.exp 1) := by
  have he : 1 < Real.exp 1 := Real.one_lt_exp_iff.mpr (by norm_num)
  have hden : 0 < 1 + Real.exp 1 := by positivity
  rw [lt_div_iff₀ hden]
  linarith

/-- Witness for `projection_ok`: `kernel views2H 16 16 16 1` projects cleanly to
`.ok .toAlgKernel` on the concrete 2-head padded geometry. -/
theorem projection_ok_witness :
    (kernel views2H 16 16 16 1).toAlgorithm? = .ok (kernel views2H 16 16 16 1).toAlgKernel :=
  projection_ok views2H 16 16 16 1

/-- Witness for `sdpa_eq_fa1` and `exec_eq`: on the 2-head non-uniform fixture
`state2H`, `sdpa` matches `attentionReal4DCausal` at `defaultScale 1 = 1`, and
`exec (kernel ...).toAlgKernel` equals `exec (views2H.causalBoundaryKernelD ...).toAlgKernel`
(both succeeding with `some finished`). -/
theorem sdpa_and_exec_eq_witness :
    sdpa q2H k2H v2H (0, 1, 1, 0, ⟨⟩) =
      VeriTile.Examples.attentionReal4DCausal q2H k2H v2H (defaultScale 1) (0, 1, 1, 0, ⟨⟩) ∧
    ∃ finished,
      exec (kernel views2H 16 16 16 1).toAlgKernel state2H = some finished ∧
      exec (views2H.causalBoundaryKernelD 16 16 16 1 (defaultScale 1)).toAlgKernel state2H =
        some finished := by
  obtain ⟨hq, hk, hv⟩ := loaded2H
  obtain ⟨finished, hRun, _⟩ := forward_correct (M := 16) (Bd := 16) (Bk := 16) (blocks := 1)
    (by decide) (by decide) (by decide) (by decide) views2H q2H k2H v2H state2H
    (by decide) (by decide) hq hk hv (1, 0, ⟨⟩) (by decide) (by decide)
  exact ⟨congrFun (sdpa_eq_fa1 q2H k2H v2H) _, finished, hRun,
    (exec_eq views2H 16 16 16 1 state2H).symm.trans hRun⟩

/-- Witness for `forward_correct` and `nonzero_pins_cell`: executing `kernel` on
head `h = 1`, row `i = 1` with non-zero `Q, K, V` pins the full tagged cell
`finished.mem "o" 3 = MemCell.real ((1 + 3 * e) / (1 + e))`, strictly greater
than the uniform-weight average `2` and distinct from initial `MemCell.real 0`. -/
theorem forward_correct_nonuniform_witness :
    ∃ finished,
      exec (kernel views2H 16 16 16 1).toAlgKernel state2H = some finished ∧
      finished.mem "o" 3 = MemCell.real ((1 + 3 * Real.exp 1) / (1 + Real.exp 1)) ∧
      2 < finished.readMem "o" 3 ∧
      finished.readMem "o" 3 ≠ state2H.readMem "o" 3 := by
  obtain ⟨hq, hk, hv⟩ := loaded2H
  obtain ⟨finished, hRun, hVal⟩ := forward_correct (M := 16) (Bd := 16) (Bk := 16) (blocks := 1)
    (by decide) (by decide) (by decide) (by decide) views2H q2H k2H v2H state2H
    (by decide) (by decide) hq hk hv (1, 0, ⟨⟩) (by decide) (by decide)
  have hobs : finished.readMem "o" 3 = (1 + 3 * Real.exp 1) / (1 + Real.exp 1) := by
    have h1 : finished.readMem "o" 3 = sdpa q2H k2H v2H (0, 1, 1, 0, ⟨⟩) := by
      simpa [views2H, FA1Views4D.outBlockOffsetD, state2H] using hVal
    exact h1.trans sdpa_head1_row1
  have hgt : 2 < (1 + 3 * Real.exp 1) / (1 + Real.exp 1) := sdpa_head1_row1_gt_two
  have hne0 : (1 + 3 * Real.exp 1) / (1 + Real.exp 1) ≠ 0 := by linarith
  have hcell := Tests.nonzero_pins_cell finished "o" 3 _ hne0 hobs
  refine ⟨finished, hRun, hcell, hobs ▸ hgt, ?_⟩
  have hinit : state2H.readMem "o" 3 = 0 := rfl
  rw [hobs, hinit]
  exact hne0

/-! ### Combined single-instance witness: active causal mask + nonzero Q/K + non-uniform weights (`B = 1, H = 1, T = 3, D = 1`) -/

def viewsComb : FA1Views4D 1 1 3 3 1 :=
  ⟨⟨3, 3, 1, 1, 3, 3, 1, 1, 3, 3, 1, 1, 3, 3, 1, 1,
    by norm_num [Offset.StridesValid, Offset.maxOffset]⟩, "q", "k", "v", "o"⟩

/-- Nonzero queries `Q = [1, 1, 1]`. -/
def qComb : Tensor 1 1 3 1 := fun _ => 1
/-- Nonzero, non-uniform keys `K = [0, 1, 10]` (large masked future key `K[2] = 10`). -/
def kComb : Tensor 1 1 3 1 := fun (_, _, j, _, _) =>
  if j.val = 0 then 0 else if j.val = 1 then 1 else 10
/-- Distinct values `V = [1, 3, 100]` (large value on masked future key `j = 2`). -/
def vComb : Tensor 1 1 3 1 := fun (_, _, j, _, _) =>
  if j.val = 0 then 1 else if j.val = 1 then 3 else 100

def stateComb : BlockState :=
  { (default : BlockState) with
    mem := fun r off =>
      if r = "q" then MemCell.real (if off < 3 then 1 else 0)
      else if r = "k" then MemCell.real (if off = 1 then 1 else if off = 2 then 10 else 0)
      else if r = "v" then MemCell.real (if off = 0 then 1 else if off = 1 then 3 else if off = 2 then 100 else 0)
      else MemCell.real 0 }

private theorem loadedComb :
    TensorView.loaded stateComb viewsComb.qView qComb ∧
    TensorView.loaded stateComb viewsComb.kView kComb ∧
    TensorView.loaded stateComb viewsComb.vView vComb := by
  refine ⟨?_, ?_, ?_⟩
  · rintro ⟨b, h, i, d, u⟩; fin_cases b; fin_cases h; fin_cases i <;> fin_cases d <;> rfl
  · rintro ⟨b, h, i, d, u⟩; fin_cases b; fin_cases h; fin_cases i <;> fin_cases d <;> rfl
  · rintro ⟨b, h, i, d, u⟩; fin_cases b; fin_cases h; fin_cases i <;> fin_cases d <;> rfl

/-- Combined single-instance witness for `forward_correct` (#206): on `B = 1, H = 1,
T = 3, D = 1` with `Q = [1, 1, 1]`, `K = [0, 1, 10]`, `V = [1, 3, 100]` at row `i = 1`,
1. `Q` and `K` are nonzero;
2. the causal attention weights on active keys `{0, 1}` are non-uniform
   (`1/(1+e)` and `e/(1+e)`), writing tagged cell
   `finished.mem "o" 1 = MemCell.real ((1 + 3*e)/(1 + e))` with `2 < o[1] < 3`
   (`≈ 2.462`, strictly above the uniform average `2`);
3. the causal mask actively hides the large future key `K[2] = 10, V[2] = 100`:
   dropping the mask (`masked (fun _ _ => True)`) gives
   `(1 + 3*e + 100*e¹⁰)/(1 + e + e¹⁰) > 90` (`≈ 99.98`), so `o[1] < 3 < 90 < unmasked`. -/
theorem forward_correct_combined_witness :
    ∃ finished,
      exec (kernel viewsComb 16 16 16 1).toAlgKernel stateComb = some finished ∧
      finished.mem "o" 1 = MemCell.real ((1 + 3 * Real.exp 1) / (1 + Real.exp 1)) ∧
      2 < finished.readMem "o" 1 ∧
      finished.readMem "o" 1 < 3 ∧
      90 < masked (fun _ _ => True) qComb kComb vComb (0, 0, 1, 0, ⟨⟩) ∧
      finished.readMem "o" 1 ≠ masked (fun _ _ => True) qComb kComb vComb (0, 0, 1, 0, ⟨⟩) := by
  obtain ⟨hq, hk, hv⟩ := loadedComb
  obtain ⟨finished, hRun, hVal⟩ := forward_correct (M := 16) (Bd := 16) (Bk := 16) (blocks := 1)
    (by decide) (by decide) (by decide) (by decide) viewsComb qComb kComb vComb stateComb
    (by decide) (by decide) hq hk hv (1, 0, ⟨⟩) (by decide) (by decide)
  have hsc : defaultScale 1 = 1 := by simp [defaultScale]
  have hsdpa : sdpa qComb kComb vComb (0, 0, 1, 0, ⟨⟩) = (1 + 3 * Real.exp 1) / (1 + Real.exp 1) := by
    simp [sdpa, masked, hsc, qComb, kComb, vComb, Fin.sum_univ_three]
    ring
  have hunmasked : masked (fun _ _ => True) qComb kComb vComb (0, 0, 1, 0, ⟨⟩) =
      (1 + 3 * Real.exp 1 + 100 * Real.exp 10) / (1 + Real.exp 1 + Real.exp 10) := by
    simp [masked, hsc, qComb, kComb, vComb, Fin.sum_univ_three]
    ring
  have hobs : finished.readMem "o" 1 = (1 + 3 * Real.exp 1) / (1 + Real.exp 1) := by
    have h1 : finished.readMem "o" 1 = sdpa qComb kComb vComb (0, 0, 1, 0, ⟨⟩) := by
      simpa [viewsComb, FA1Views4D.outBlockOffsetD, stateComb] using hVal
    exact h1.trans hsdpa
  have he1_gt : (2 : ℝ) < Real.exp 1 := by
    have := Real.add_one_lt_exp (by norm_num : (1 : ℝ) ≠ 0)
    linarith
  have he9_gt : (512 : ℝ) < Real.exp 9 := by
    have hpow : (2 : ℝ) ^ 9 < (Real.exp 1) ^ 9 :=
      pow_lt_pow_left₀ he1_gt (by norm_num) (by norm_num)
    rw [← Real.exp_nat_mul] at hpow
    norm_num at hpow
    exact hpow
  have he10_gt : 512 * Real.exp 1 < Real.exp 10 := by
    have hmul : Real.exp 10 = Real.exp 1 * Real.exp 9 := by
      rw [← Real.exp_add]; norm_num
    rw [hmul]
    nlinarith
  have hgt2 : 2 < (1 + 3 * Real.exp 1) / (1 + Real.exp 1) := sdpa_head1_row1_gt_two
  have hlt3 : (1 + 3 * Real.exp 1) / (1 + Real.exp 1) < 3 := by
    have hden : 0 < 1 + Real.exp 1 := by positivity
    rw [div_lt_iff₀ hden]
    linarith
  have hgt90 : 90 < (1 + 3 * Real.exp 1 + 100 * Real.exp 10) / (1 + Real.exp 1 + Real.exp 10) := by
    have hden : 0 < 1 + Real.exp 1 + Real.exp 10 := by positivity
    rw [lt_div_iff₀ hden]
    linarith
  have hne0 : (1 + 3 * Real.exp 1) / (1 + Real.exp 1) ≠ 0 := by linarith
  have hcell := Tests.nonzero_pins_cell finished "o" 1 _ hne0 hobs
  refine ⟨finished, hRun, hcell, hobs ▸ hgt2, hobs ▸ hlt3, hunmasked ▸ hgt90, ?_⟩
  rw [hobs, hunmasked]
  linarith

private def views1H : FA1Views4D 1 1 2 2 1 :=
  ⟨⟨2, 2, 1, 1, 2, 2, 1, 1, 2, 2, 1, 1, 2, 2, 1, 1,
    by norm_num [Offset.StridesValid, Offset.maxOffset]⟩, "q", "k", "v", "o"⟩

/-- Witness invoking the two causal-vs-lookahead execution controls in `Check.lean`
(`lookahead_fails` and `lookahead_fails_nonzero`). -/
theorem causal_lookahead_controls_witness :
    (∃ f, exec (kernel views1H 16 16 16 1).toAlgKernel
      { (default : BlockState) with mem := fun r off => MemCell.real (if r = "v" ∧ off = 1 then 2 else 0) } = some f ∧
      f.readMem "o" 0 = 0) ∧
    (∃ f, exec (kernel views1H 16 16 16 1).toAlgKernel
      { (default : BlockState) with mem := fun r off => MemCell.real (if r = "v" then (if off = 0 then 1 else 3) else 0) } = some f ∧
      f.mem "o" 0 = MemCell.real 1) := by
  obtain ⟨f0, hRun0, hVal0, _⟩ := Tests.lookahead_fails
  obtain ⟨f1, hRun1, hCell1, _, _⟩ := Tests.lookahead_fails_nonzero
  exact ⟨⟨f0, hRun0, hVal0⟩, ⟨f1, hRun1, hCell1⟩⟩

/-! ### Independent refutation attempt: unscaled `scale = 1` disagrees with `defaultScale 4 = 1/2` -/

def viewsD4 : FA1Views4D 1 1 2 2 4 :=
  ⟨⟨8, 8, 4, 1, 8, 8, 4, 1, 8, 8, 4, 1, 8, 8, 4, 1,
    by norm_num [Offset.StridesValid, Offset.maxOffset]⟩, "q", "k", "v", "o"⟩

def qD4 : Tensor 1 1 2 4 := fun (_, _, i, d, _) => if i.val = 1 ∧ d.val = 0 then 1 else 0
def kD4 : Tensor 1 1 2 4 := fun (_, _, j, d, _) => if j.val = 1 ∧ d.val = 0 then 2 else 0
def vD4 : Tensor 1 1 2 4 := fun (_, _, j, d, _) => if j.val = 1 ∧ d.val = 0 then 1 else 0

def stateD4 : BlockState :=
  { (default : BlockState) with
    mem := fun r off =>
      if r = "q" then MemCell.real (if off = 4 then 1 else 0)
      else if r = "k" then MemCell.real (if off = 4 then 2 else 0)
      else if r = "v" then MemCell.real (if off = 4 then 1 else 0)
      else MemCell.real 0 }

/-- Independent refutation attempt: replacing `defaultScale 4 = 1 / 2` with
unscaled `scale = 1` refutes agreement with `forward_correct`. At `D = 4`, row 1
with `Q · K = [0, 2]` and `V = [0, 1]`, the executed causal kernel writes
`e / (1 + e)`, whereas unscaled `attentionReal4DCausal ... 1` gives `e^2 / (1 + e^2)`. -/
theorem refute_wrong_scale_disagrees :
    ∃ finished,
      exec (kernel viewsD4 16 16 16 1).toAlgKernel stateD4 = some finished ∧
      finished.readMem "o" 4 = Real.exp 1 / (1 + Real.exp 1) ∧
      finished.readMem "o" 4 ≠
        VeriTile.Examples.attentionReal4DCausal qD4 kD4 vD4 1 (0, 0, 1, 0, ⟨⟩) := by
  have hq : TensorView.loaded stateD4 viewsD4.qView qD4 := by
    rintro ⟨b, h, i, d, u⟩; fin_cases b; fin_cases h; fin_cases i <;> fin_cases d <;> rfl
  have hk : TensorView.loaded stateD4 viewsD4.kView kD4 := by
    rintro ⟨b, h, i, d, u⟩; fin_cases b; fin_cases h; fin_cases i <;> fin_cases d <;> rfl
  have hv : TensorView.loaded stateD4 viewsD4.vView vD4 := by
    rintro ⟨b, h, i, d, u⟩; fin_cases b; fin_cases h; fin_cases i <;> fin_cases d <;> rfl
  obtain ⟨finished, hRun, hVal⟩ := forward_correct (M := 16) (Bd := 16) (Bk := 16) (blocks := 1)
    (by decide) (by decide) (by decide) (by decide) viewsD4 qD4 kD4 vD4 stateD4
    (by decide) (by decide) hq hk hv (1, 0, ⟨⟩) (by decide) (by decide)
  have hsc4 : defaultScale 4 = 1 / 2 := by
    unfold defaultScale
    have h4 : Real.sqrt (4 : ℝ) = 2 := by
      rw [show (4 : ℝ) = 2 ^ 2 by norm_num, Real.sqrt_sq (by norm_num)]
    norm_num [h4]
  have hsdpa : sdpa qD4 kD4 vD4 (0, 0, 1, 0, ⟨⟩) = Real.exp 1 / (1 + Real.exp 1) := by
    simp [sdpa, masked, hsc4, qD4, kD4, vD4, Fin.sum_univ_two, Fin.sum_univ_four]
  have hunscaled : VeriTile.Examples.attentionReal4DCausal qD4 kD4 vD4 1 (0, 0, 1, 0, ⟨⟩) =
      Real.exp 2 / (1 + Real.exp 2) := by
    simp [VeriTile.Examples.attentionReal4DCausal, VeriTile.Examples.attentionRealCausal,
      VeriTile.Examples.sliceBH, qD4, kD4, vD4, Fin.sum_univ_two, Fin.sum_univ_four]
  have hobs : finished.readMem "o" 4 = Real.exp 1 / (1 + Real.exp 1) := by
    have h1 : finished.readMem "o" 4 = sdpa qD4 kD4 vD4 (0, 0, 1, 0, ⟨⟩) := by
      simpa [viewsD4, FA1Views4D.outBlockOffsetD, stateD4] using hVal
    exact h1.trans hsdpa
  refine ⟨finished, hRun, hobs, ?_⟩
  rw [hobs, hunscaled]
  have hlt : Real.exp 1 < Real.exp 2 := Real.exp_lt_exp.mpr (by norm_num)
  have hd1 : 0 < 1 + Real.exp 1 := by positivity
  have hd2 : 0 < 1 + Real.exp 2 := by positivity
  intro heq
  have hmul : Real.exp 1 * (1 + Real.exp 2) = Real.exp 2 * (1 + Real.exp 1) := by
    exact (div_eq_div_iff hd1.ne' hd2.ne').mp heq
  linarith

end

#axiomsClean projection_ok_witness
#axiomsClean sdpa_and_exec_eq_witness
#axiomsClean forward_correct_nonuniform_witness
#axiomsClean forward_correct_combined_witness
#axiomsClean causal_lookahead_controls_witness
#axiomsClean refute_wrong_scale_disagrees

end VeriTile.Bench.NanoGPT.Attention.Forward.Witness
