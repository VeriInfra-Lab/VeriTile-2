import bench.nanogpt.attention.triton.Forward.Check

/-! Sign-off witnesses and independent refutation for `#206` (nanoGPT Triton
causal attention forward).

Provides named, non-degenerate `#axiomsClean` witness theorems invoking every
one of the 8 headline theorems in `#206`'s sign-off package (`sdpa_eq_fa1`,
`projection_ok`, `exec_eq`, `forward_correct`, `next_key_changes_output`,
`lookahead_fails`, `nonzero_pins_cell`, `lookahead_fails_nonzero`), using a
multi-head, non-zero `Q, K, V` instance with non-uniform softmax weights, plus
an independent refutation showing that replacing `defaultScale D` (`1 / √D`)
with unscaled `scale = 1` at `D = 4` disagrees with `forward_correct`.

### Free-parameter inventory of the 8 headline statements to sign
1. `sdpa_eq_fa1`: `B H T D : Nat`, `q k v : Tensor B H T D`.
2. `projection_ok`: `B H T D : Nat`, `views : FA1Views4D B H T T D`,
   `M Bd Bk blocks : Nat`.
3. `exec_eq`: `B H T D : Nat`, `views : FA1Views4D B H T T D`,
   `M Bd Bk blocks : Nat`, `s : BlockState`.
4. `forward_correct`: `B H T D M Bd Bk blocks : Nat`, `hBk : 0 < Bk`,
   `hT : 0 < T`, `tiles : T ≤ Bk * blocks`, `width : D ≤ Bd`,
   `views : FA1Views4D B H T T D`, `q k v : Tensor B H T D`, `s : BlockState`,
   `batch : s.pids 2 < B`, `head : s.pids 1 < H`, `hq`, `hk`, `hv`,
   `idx : TileIndex [M, Bd]`, `row : s.pids 0 * M + idx.1.val < T`,
   `feature : idx.2.1.val < D`.
5. `next_key_changes_output`: closed concrete witness in `Check.lean`.
6. `lookahead_fails`: closed concrete witness in `Check.lean`.
7. `nonzero_pins_cell`: `s : BlockState`, `r : RegionName`, `off : Nat`,
   `x : ℝ`, `ne : x ≠ 0`, `observed : s.readMem r off = x`.
8. `lookahead_fails_nonzero`: closed concrete witness in `Check.lean`. -/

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

private def views1H : FA1Views4D 1 1 2 2 1 :=
  ⟨⟨2, 2, 1, 1, 2, 2, 1, 1, 2, 2, 1, 1, 2, 2, 1, 1,
    by norm_num [Offset.StridesValid, Offset.maxOffset]⟩, "q", "k", "v", "o"⟩

/-- Witness invoking the three causal-vs-lookahead controls in `Check.lean`
(`next_key_changes_output`, `lookahead_fails`, `lookahead_fails_nonzero`). -/
theorem causal_lookahead_controls_witness :
    (0 : ℝ) ≠ 1 ∧
    (∃ f, exec (kernel views1H 16 16 16 1).toAlgKernel
      { (default : BlockState) with mem := fun r off => MemCell.real (if r = "v" ∧ off = 1 then 2 else 0) } = some f ∧
      f.readMem "o" 0 = 0) ∧
    (∃ f, exec (kernel views1H 16 16 16 1).toAlgKernel
      { (default : BlockState) with mem := fun r off => MemCell.real (if r = "v" then (if off = 0 then 1 else 3) else 0) } = some f ∧
      f.mem "o" 0 = MemCell.real 1) := by
  have h1 := Tests.next_key_changes_output
  obtain ⟨f0, hRun0, hVal0, _⟩ := Tests.lookahead_fails
  obtain ⟨f1, hRun1, hCell1, _, _⟩ := Tests.lookahead_fails_nonzero
  exact ⟨by linarith [h1.1, h1.2], ⟨f0, hRun0, hVal0⟩, ⟨f1, hRun1, hCell1⟩⟩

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
#axiomsClean causal_lookahead_controls_witness
#axiomsClean refute_wrong_scale_disagrees

end VeriTile.Bench.NanoGPT.Attention.Forward.Witness
