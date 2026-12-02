import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import VeriTile.Meta.StatementAudit

/-! Real-semantics specification of nanoGPT's cross-entropy loss (`model.py:187`,
`F.cross_entropy(logits.view(-1, V), targets.view(-1), ignore_index=-1)` with
default `reduction='mean'`).

Per owner decisions on #214:
- All-ignored batches (`activeCount = 0`) return `none` in `Option ℝ` (reflecting
  PyTorch's undefined `0 / 0` mean, which produces `NaN`).
- The four VeriTileBench `local_cross_entropy_{fwd,dx,ignore_fwd,ignore_dx}`
  statement-only drafts (fixed `128 × 2 × 1024`, unreduced loss, `-100` / `< 1/8`
  selector) are not adopted.
- The companion Triton kernels (PR 2) use one block per row with power-of-two
  `BLOCK_V ≥ V` (including `V = 50257 ≤ 65536`) and two-stage mean reduction. -/
namespace VeriTile.Bench.NanoGPT.CrossEntropy

/-- nanoGPT's ignore index (`model.py:187`). -/
def ignoreIndex : Int := -1

abbrev Row (V : Nat) := Fin V → ℝ
abbrev Logits (N V : Nat) := Fin N → Row V
abbrev Targets (N : Nat) := Fin N → Int

/-- Every non-ignored target index lies in `[0, V)`. -/
def TargetsValid (V : Nat) {N : Nat} (ignore : Int) (targets : Targets N) : Prop :=
  ∀ i : Fin N, targets i ≠ ignore → 0 ≤ targets i ∧ targets i < V

/-- Decode a target integer into `Fin V`, returning `none` when it equals
`ignore` or is out of range. -/
def targetIndex? (V : Nat) (ignore : Int) (y : Int) : Option (Fin V) :=
  if y = ignore then none
  else if h : 0 ≤ y ∧ y < V then some ⟨y.toNat, by omega⟩
  else none

theorem targetIndex?_eq_none_of_ignore {V : Nat} (ignore : Int) :
    targetIndex? V ignore ignore = none := by
  simp [targetIndex?]

theorem targetIndex?_isSome_of_valid {N V : Nat} {ignore : Int} {targets : Targets N}
    (hvalid : TargetsValid V ignore targets) {i : Fin N} (hact : targets i ≠ ignore) :
    ∃ k : Fin V, targetIndex? V ignore (targets i) = some k ∧ (k.val : Int) = targets i := by
  have hrange := hvalid i hact
  refine ⟨⟨(targets i).toNat, by omega⟩, ?_, Int.toNat_of_nonneg hrange.1⟩
  simp [targetIndex?, hact, hrange.1, hrange.2]

/-- Number of non-ignored rows in the batch. -/
def activeCount {N : Nat} (ignore : Int) (targets : Targets N) : Nat :=
  (Finset.univ.filter fun i : Fin N => targets i ≠ ignore).card

theorem activeCount_eq_zero_iff {N : Nat} (ignore : Int) (targets : Targets N) :
    activeCount ignore targets = 0 ↔ ∀ i : Fin N, targets i = ignore := by
  unfold activeCount
  rw [Finset.card_eq_zero, Finset.filter_eq_empty_iff]
  simp

noncomputable def sumExp {V : Nat} (x : Row V) : ℝ :=
  ∑ c : Fin V, Real.exp (x c)

noncomputable def logSumExp {V : Nat} (x : Row V) : ℝ :=
  Real.log (sumExp x)

noncomputable def softmax {V : Nat} (x : Row V) (c : Fin V) : ℝ :=
  Real.exp (x c) / sumExp x

/-- Per-row negative log-likelihood `log (∑_c exp (x c)) - x y`. -/
noncomputable def rowLoss {V : Nat} (x : Row V) (y : Fin V) : ℝ :=
  logSumExp x - x y

/-- Per-row loss masked by `targetIndex?`: `rowLoss` on valid active rows
(`0 ≤ y < V`, `y ≠ ignore`), and `0` on ignored or out-of-range targets.
Agrees with PyTorch under `TargetsValid`; PyTorch raises on out-of-range
non-ignored targets, whereas this specification assigns them zero loss by
convention. -/
noncomputable def maskedRowLoss {V : Nat} (ignore : Int) (x : Row V) (y : Int) : ℝ :=
  match targetIndex? V ignore y with
  | none => 0
  | some k => rowLoss x k

/-- Mean cross-entropy loss over non-ignored rows for an arbitrary `ignore`
sentinel. Returns `none` when `activeCount = 0`. Agrees with PyTorch under
`TargetsValid V ignore targets`: a target outside `[0, V)` other than `ignore`
counts as active in `activeCount` with loss `0` by convention (where PyTorch
raises an out-of-bounds error). Companion kernel theorems assume
`TargetsValid`. -/
noncomputable def forwardWith {N V : Nat} (ignore : Int)
    (logits : Logits N V) (targets : Targets N) : Option ℝ :=
  let count := activeCount ignore targets
  if count = 0 then none
  else some ((∑ i : Fin N, maskedRowLoss ignore (logits i) (targets i)) / (count : ℝ))

/-- nanoGPT cross-entropy forward (`ignore_index = -1`). Agrees with PyTorch
under `TargetsValid V ignoreIndex targets`: a target outside `[0, V)` other
than `-1` counts as active with loss `0` by convention (where PyTorch raises an
out-of-bounds error). Companion kernel theorems assume `TargetsValid`. -/
noncomputable def forward {N V : Nat} (logits : Logits N V) (targets : Targets N) : Option ℝ :=
  forwardWith ignoreIndex logits targets

/-- Gradient of `rowLoss` w.r.t. logit entry `c`: `softmax(x)_c - 1_{c = y}`. -/
noncomputable def rowGrad {V : Nat} (x : Row V) (y : Fin V) (c : Fin V) : ℝ :=
  softmax x c - if c = y then 1 else 0

/-- Gradient of mean cross-entropy w.r.t. `logits i c` for upstream cotangent
`dLoss`. Ignored rows receive `0`; when `activeCount = 0`, every entry is `0`.
Agrees with PyTorch under `TargetsValid V ignore targets`: a target outside
`[0, V)` other than `ignore` counts as active in `activeCount` with zero
gradient by convention (where PyTorch raises an out-of-bounds error). Companion
kernel theorems assume `TargetsValid`. -/
noncomputable def backwardWith {N V : Nat} (ignore : Int)
    (logits : Logits N V) (targets : Targets N) (dLoss : ℝ) (i : Fin N) (c : Fin V) : ℝ :=
  let count := activeCount ignore targets
  if count = 0 then 0
  else match targetIndex? V ignore (targets i) with
    | none => 0
    | some k => dLoss * rowGrad (logits i) k c / (count : ℝ)

/-- nanoGPT cross-entropy backward (`ignore_index = -1`). Agrees with PyTorch
under `TargetsValid V ignoreIndex targets`: a target outside `[0, V)` other
than `-1` counts as active in `activeCount` with zero gradient by convention
(where PyTorch raises an out-of-bounds error). Companion kernel theorems assume
`TargetsValid`. -/
noncomputable def backward {N V : Nat}
    (logits : Logits N V) (targets : Targets N) (dLoss : ℝ) (i : Fin N) (c : Fin V) : ℝ :=
  backwardWith ignoreIndex logits targets dLoss i c

/-! ### Row-level mathematical identities -/

theorem sumExp_pos {V : Nat} (hV : 0 < V) (x : Row V) : 0 < sumExp x := by
  unfold sumExp
  have hne : (Finset.univ : Finset (Fin V)).Nonempty := ⟨⟨0, hV⟩, Finset.mem_univ _⟩
  exact Finset.sum_pos (fun c _ => Real.exp_pos (x c)) hne

theorem softmax_pos {V : Nat} (hV : 0 < V) (x : Row V) (c : Fin V) : 0 < softmax x c :=
  div_pos (Real.exp_pos (x c)) (sumExp_pos hV x)

theorem softmax_sum_one {V : Nat} (hV : 0 < V) (x : Row V) : ∑ c : Fin V, softmax x c = 1 := by
  unfold softmax
  simp_rw [div_eq_mul_inv]
  rw [← Finset.sum_mul]
  exact mul_inv_cancel₀ (sumExp_pos hV x).ne'

/-- Equivalence with PyTorch's documented formula `-log (exp x_y / ∑_c exp x_c)`. -/
theorem rowLoss_eq_neg_log_softmax {V : Nat} (hV : 0 < V) (x : Row V) (y : Fin V) :
    rowLoss x y = -Real.log (softmax x y) := by
  unfold rowLoss logSumExp softmax
  rw [Real.log_div (Real.exp_pos (x y)).ne' (sumExp_pos hV x).ne', Real.log_exp]
  ring

theorem sumExp_shift {V : Nat} (x : Row V) (m : ℝ) :
    sumExp (fun c => x c - m) = sumExp x * Real.exp (-m) := by
  unfold sumExp
  rw [Finset.sum_mul]
  refine Finset.sum_congr rfl fun c _ => ?_
  dsimp only
  rw [sub_eq_add_neg, Real.exp_add]

theorem logSumExp_shift {V : Nat} (hV : 0 < V) (x : Row V) (m : ℝ) :
    logSumExp (fun c => x c - m) + m = logSumExp x := by
  unfold logSumExp
  rw [sumExp_shift, Real.log_mul (sumExp_pos hV x).ne' (Real.exp_pos (-m)).ne', Real.log_exp]
  ring

theorem rowLoss_shift {V : Nat} (hV : 0 < V) (x : Row V) (y : Fin V) (m : ℝ) :
    rowLoss (fun c => x c - m) y = rowLoss x y := by
  unfold rowLoss
  have h := logSumExp_shift hV x m
  linarith

theorem softmax_shift {V : Nat} (x : Row V) (m : ℝ) (c : Fin V) :
    softmax (fun j => x j - m) c = softmax x c := by
  unfold softmax
  dsimp only
  rw [sumExp_shift, sub_eq_add_neg, Real.exp_add]
  exact mul_div_mul_right (Real.exp (x c)) (sumExp x) (Real.exp_pos (-m)).ne'

/-! ### All-ignored and active-batch behavior -/

theorem forwardWith_allIgnored {N V : Nat} (ignore : Int)
    (logits : Logits N V) (targets : Targets N)
    (hall : ∀ i : Fin N, targets i = ignore) :
    forwardWith ignore logits targets = none := by
  have hc : activeCount ignore targets = 0 := (activeCount_eq_zero_iff ignore targets).mpr hall
  simp [forwardWith, hc]

theorem forward_allIgnored {N V : Nat} (logits : Logits N V) (targets : Targets N)
    (hall : ∀ i : Fin N, targets i = ignoreIndex) :
    forward logits targets = none :=
  forwardWith_allIgnored ignoreIndex logits targets hall

theorem forwardWith_eq_none_iff {N V : Nat} (ignore : Int)
    (logits : Logits N V) (targets : Targets N) :
    forwardWith ignore logits targets = none ↔ activeCount ignore targets = 0 := by
  unfold forwardWith
  by_cases h : activeCount ignore targets = 0 <;> simp [h]

theorem forward_eq_none_iff {N V : Nat} (logits : Logits N V) (targets : Targets N) :
    forward logits targets = none ↔ activeCount ignoreIndex targets = 0 :=
  forwardWith_eq_none_iff ignoreIndex logits targets

theorem forwardWith_of_activeCount_pos {N V : Nat} (ignore : Int)
    (logits : Logits N V) (targets : Targets N)
    (hpos : 0 < activeCount ignore targets) :
    forwardWith ignore logits targets =
      some ((∑ i : Fin N, maskedRowLoss ignore (logits i) (targets i)) /
        (activeCount ignore targets : ℝ)) := by
  have hne : activeCount ignore targets ≠ 0 := Nat.ne_of_gt hpos
  simp [forwardWith, hne]

theorem backwardWith_ignored {N V : Nat} (ignore : Int)
    (logits : Logits N V) (targets : Targets N) (dLoss : ℝ) {i : Fin N}
    (hign : targets i = ignore) (c : Fin V) :
    backwardWith ignore logits targets dLoss i c = 0 := by
  unfold backwardWith
  by_cases h : activeCount ignore targets = 0
  · simp [h]
  · simp [h, hign, targetIndex?_eq_none_of_ignore]

theorem backward_allIgnored {N V : Nat}
    (logits : Logits N V) (targets : Targets N) (dLoss : ℝ)
    (hall : ∀ i : Fin N, targets i = ignoreIndex) (i : Fin N) (c : Fin V) :
    backward logits targets dLoss i c = 0 :=
  backwardWith_ignored ignoreIndex logits targets dLoss (hall i) c

/-! ### Directional derivative connecting forward and backward -/

theorem rowLoss_hasDerivAt_dir {V : Nat} (hV : 0 < V) (x h : Row V) (y : Fin V) :
    HasDerivAt (fun t : ℝ => rowLoss (fun c => x c + t * h c) y)
      (∑ c : Fin V, rowGrad x y c * h c) 0 := by
  have hsum_deriv :
      HasDerivAt (fun t : ℝ => sumExp (fun c => x c + t * h c))
        (∑ c : Fin V, Real.exp (x c) * h c) 0 := by
    unfold sumExp
    have hterm : ∀ c ∈ (Finset.univ : Finset (Fin V)),
        HasDerivAt (fun t : ℝ => Real.exp (x c + t * h c)) (Real.exp (x c) * h c) 0 := by
      intro c _
      have hlin : HasDerivAt (fun t : ℝ => x c + t * h c) (h c) 0 := by
        simpa using ((hasDerivAt_id (0 : ℝ)).mul_const (h c)).const_add (x c)
      simpa using (Real.hasDerivAt_exp (x c + 0 * h c)).comp 0 hlin
    exact HasDerivAt.fun_sum hterm
  have hlog :
      HasDerivAt (fun t : ℝ => logSumExp (fun c => x c + t * h c))
        ((∑ c : Fin V, Real.exp (x c) * h c) / sumExp x) 0 := by
    have h0 : sumExp (fun c => x c + (0 : ℝ) * h c) = sumExp x := by
      simp [sumExp]
    have hne : sumExp (fun c => x c + (0 : ℝ) * h c) ≠ 0 := by
      rw [h0]
      exact (sumExp_pos hV x).ne'
    simpa [logSumExp, h0] using hsum_deriv.log hne
  have hy : HasDerivAt (fun t : ℝ => x y + t * h y) (h y) 0 := by
    simpa using ((hasDerivAt_id (0 : ℝ)).mul_const (h y)).const_add (x y)
  have hsub := hlog.sub hy
  convert hsub using 1
  calc
    ∑ c : Fin V, rowGrad x y c * h c
        = ∑ c : Fin V, (softmax x c * h c - (if c = y then 1 else 0) * h c) := by
          refine Finset.sum_congr rfl fun c _ => ?_
          unfold rowGrad; ring
    _ = (∑ c : Fin V, softmax x c * h c) - ∑ c : Fin V, (if c = y then 1 else 0) * h c := by
          rw [Finset.sum_sub_distrib]
    _ = (∑ c : Fin V, Real.exp (x c) * h c) / sumExp x - h y := by
          congr 1
          · rw [div_eq_mul_inv, Finset.sum_mul]
            refine Finset.sum_congr rfl fun c _ => ?_
            unfold softmax; ring
          · simp

/-- When `activeCount > 0`, `forward` returns `some (f t)` along `logits + t • dir`,
and `dLoss * f'(0)` equals the inner product of `backward` with `dir`. -/
theorem forward_hasDerivAt_dir {N V : Nat} (hV : 0 < V)
    (logits dir : Logits N V) (targets : Targets N) (dLoss : ℝ)
    (hpos : 0 < activeCount ignoreIndex targets) :
    ∃ f : ℝ → ℝ,
      (∀ t : ℝ, forward (fun i c => logits i c + t * dir i c) targets = some (f t)) ∧
      HasDerivAt (fun t : ℝ => dLoss * f t)
        (∑ i : Fin N, ∑ c : Fin V, backward logits targets dLoss i c * dir i c) 0 := by
  let count := activeCount ignoreIndex targets
  let f : ℝ → ℝ := fun t =>
    (∑ i : Fin N, maskedRowLoss ignoreIndex (fun c => logits i c + t * dir i c) (targets i)) /
      (count : ℝ)
  refine ⟨f, fun t => forwardWith_of_activeCount_pos ignoreIndex _ targets hpos, ?_⟩
  have hrow : ∀ i ∈ (Finset.univ : Finset (Fin N)),
      HasDerivAt
        (fun t : ℝ => maskedRowLoss ignoreIndex (fun c => logits i c + t * dir i c) (targets i))
        (match targetIndex? V ignoreIndex (targets i) with
         | none => 0
         | some k => ∑ c : Fin V, rowGrad (logits i) k c * dir i c) 0 := by
    intro i _
    unfold maskedRowLoss
    cases hidx : targetIndex? V ignoreIndex (targets i) with
    | none => simpa using hasDerivAt_const (0 : ℝ) (0 : ℝ)
    | some k => exact rowLoss_hasDerivAt_dir hV (logits i) (dir i) k
  have hsum := HasDerivAt.fun_sum hrow
  have hscaled := (hsum.div_const (count : ℝ)).const_mul dLoss
  convert hscaled using 1
  have hne : activeCount ignoreIndex targets ≠ 0 := Nat.ne_of_gt hpos
  rw [div_eq_mul_inv, Finset.sum_mul, Finset.mul_sum]
  refine Finset.sum_congr rfl fun i _ => ?_
  cases hidx : targetIndex? V ignoreIndex (targets i) with
  | none =>
    simp [backward, backwardWith, hne, hidx]
  | some k =>
    simp only [backward, backwardWith, hne, ↓reduceIte, hidx]
    rw [Finset.sum_mul, Finset.mul_sum]
    refine Finset.sum_congr rfl fun c _ => ?_
    dsimp only [count]
    ring

/-! ### Non-degenerate concrete instances and negative witnesses -/

private def logits2 : Logits 2 2 :=
  fun i => if i = 0 then ![0, 1] else ![3, -2]

private def targets2Mixed : Targets 2 := ![0, -1]
private def targets2AllIgnored : Targets 2 := ![-1, -1]

theorem activeCount_targets2Mixed : activeCount ignoreIndex targets2Mixed = 1 := by decide

theorem targets2Mixed_valid : TargetsValid 2 ignoreIndex targets2Mixed := by
  intro i hact
  fin_cases i
  · norm_num [targets2Mixed]
  · exact False.elim (hact rfl)

/-- Non-degenerate mixed instance on non-uniform logits (`[0, 1]`, target `0`,
plus one ignored row): loss is `log (1 + exp 1) > 0`, not divided by `N = 2`. -/
theorem concrete_mixed_forward :
    forward logits2 targets2Mixed = some (Real.log (1 + Real.exp 1)) ∧
    0 < Real.log (1 + Real.exp 1) := by
  constructor
  · rw [forward, forwardWith_of_activeCount_pos ignoreIndex logits2 targets2Mixed
      (by rw [activeCount_targets2Mixed]; decide), activeCount_targets2Mixed]
    simp [Fin.sum_univ_two, maskedRowLoss, targetIndex?, targets2Mixed, ignoreIndex,
      rowLoss, logSumExp, sumExp, logits2]
  · exact Real.log_pos (by linarith [Real.exp_pos (1 : ℝ)])

/-- Negative witness 1: using PyTorch's default `ignore_index = -100` instead of
nanoGPT's `-1` counts the `-1` row as active (dividing by 2 instead of 1) and
produces a strictly different value. -/
theorem wrong_ignoreIndex_differs :
    forwardWith (-100) logits2 targets2Mixed ≠ forward logits2 targets2Mixed := by
  have h100 : activeCount (-100) targets2Mixed = 2 := by decide
  intro heq
  have hL : forwardWith (-100) logits2 targets2Mixed = some (Real.log (1 + Real.exp 1) / 2) := by
    rw [forwardWith_of_activeCount_pos (-100) logits2 targets2Mixed (by rw [h100]; decide), h100]
    simp [Fin.sum_univ_two, maskedRowLoss, targetIndex?, targets2Mixed,
      rowLoss, logSumExp, sumExp, logits2]
  rw [hL, concrete_mixed_forward.1] at heq
  have hval := Option.some.inj heq
  linarith [concrete_mixed_forward.2]

/-- Negative witness 2: dividing the sum of masked losses by total batch size
`N = 2` instead of `activeCount = 1` disagrees with `forward`. -/
theorem wrong_denominator_N_differs :
    some ((∑ i : Fin 2, maskedRowLoss ignoreIndex (logits2 i) (targets2Mixed i)) / (2 : ℝ)) ≠
      forward logits2 targets2Mixed := by
  intro heq
  have hsum :
      (∑ i : Fin 2, maskedRowLoss ignoreIndex (logits2 i) (targets2Mixed i)) =
        Real.log (1 + Real.exp 1) := by
    simp [Fin.sum_univ_two, maskedRowLoss, targetIndex?, targets2Mixed, ignoreIndex,
      rowLoss, logSumExp, sumExp, logits2]
  rw [hsum, concrete_mixed_forward.1] at heq
  have hval := Option.some.inj heq
  linarith [concrete_mixed_forward.2]

/-- Concrete all-ignored instance: forward is `none` and backward is `0`. -/
theorem concrete_allIgnored :
    forward logits2 targets2AllIgnored = none ∧
    ∀ i c, backward logits2 targets2AllIgnored 1 i c = 0 := by
  have hall : ∀ i : Fin 2, targets2AllIgnored i = ignoreIndex := by
    intro i; fin_cases i <;> rfl
  exact ⟨forward_allIgnored _ _ hall, backward_allIgnored _ _ 1 hall⟩

/-- Non-degenerate GPT-2 vocabulary instance (`V = 50257`, fitting in
`BLOCK_V = 65536 = 2^16`): one active row targeting token `42`, one ignored row.
Forward equals `some (Real.log 50257)` (positive); backward is `1 / 50257 - 1`
at the target column, `1 / 50257` at non-target columns, and `0` on the ignored
row. -/
theorem gpt2_vocab_50257_instance :
    let logits : Logits 2 50257 := fun _ _ => 0
    let targets : Targets 2 := ![42, -1]
    50257 ≤ 65536 ∧
    TargetsValid 50257 ignoreIndex targets ∧
    activeCount ignoreIndex targets = 1 ∧
    forward logits targets = some (Real.log 50257) ∧
    0 < Real.log 50257 ∧
    backward logits targets 1 ⟨0, by decide⟩ ⟨42, by decide⟩ = (50257 : ℝ)⁻¹ - 1 ∧
    backward logits targets 1 ⟨0, by decide⟩ ⟨0, by decide⟩ = (50257 : ℝ)⁻¹ ∧
    ∀ c : Fin 50257, backward logits targets 1 ⟨1, by decide⟩ c = 0 := by
  dsimp only
  let logits : Logits 2 50257 := fun _ _ => 0
  let targets : Targets 2 := ![42, -1]
  have hcount : activeCount ignoreIndex targets = 1 := by decide
  have hvalid : TargetsValid 50257 ignoreIndex targets := by
    intro i hact
    fin_cases i
    · norm_num [targets]
    · exact False.elim (hact rfl)
  have hsumExp : sumExp (fun _ : Fin 50257 => (0 : ℝ)) = 50257 := by
    simp [sumExp]
  refine ⟨by decide, hvalid, hcount, ?_, ?_, ?_, ?_, ?_⟩
  · rw [forward, forwardWith_of_activeCount_pos ignoreIndex logits targets
      (by rw [hcount]; decide), hcount]
    simp [Fin.sum_univ_two, maskedRowLoss, targetIndex?, targets, logits, ignoreIndex,
      rowLoss, logSumExp, hsumExp]
  · exact Real.log_pos (by norm_num)
  · unfold backward backwardWith
    rw [hcount]
    simp [targetIndex?, ignoreIndex, rowGrad, softmax, hsumExp]
  · unfold backward backwardWith
    rw [hcount]
    simp [targetIndex?, ignoreIndex, rowGrad, softmax, hsumExp]
  · intro c
    exact backwardWith_ignored ignoreIndex logits targets 1 rfl c

/-- Non-degenerate 3-row, 3-class instance with two active rows (distinct
targets `2` and `0`), one ignored row (`-1`), and non-uniform logits, pinning
the active-count denominator `2` in both forward and backward. -/
private def logits3 : Logits 3 3 := ![![0, 1, 2], ![1, 0, 0], ![5, 5, 5]]
private def targets3 : Targets 3 := ![2, 0, -1]

theorem concrete_two_active_forward :
    forward logits3 targets3 =
      some (((Real.log (Real.exp 0 + Real.exp 1 + Real.exp 2) - 2) +
             (Real.log (Real.exp 1 + Real.exp 0 + Real.exp 0) - 1)) / 2) := by
  have hc : activeCount ignoreIndex targets3 = 2 := by decide
  rw [forward, forwardWith_of_activeCount_pos ignoreIndex logits3 targets3 (by rw [hc]; decide), hc]
  simp [Fin.sum_univ_three, maskedRowLoss, targetIndex?, targets3, ignoreIndex, rowLoss,
    logSumExp, sumExp, logits3]

theorem concrete_two_active_backward :
    backward logits3 targets3 3 1 0 = 3 * (Real.exp 1 / (Real.exp 1 + 1 + 1) - 1) / 2 := by
  have hc : activeCount ignoreIndex targets3 = 2 := by decide
  unfold backward backwardWith; rw [hc]
  simp [targetIndex?, targets3, ignoreIndex, rowGrad, softmax, sumExp, Fin.sum_univ_three, logits3]

#axiomsClean targetIndex?_eq_none_of_ignore
#axiomsClean targetIndex?_isSome_of_valid
#axiomsClean activeCount_eq_zero_iff
#axiomsClean sumExp_pos
#axiomsClean softmax_pos
#axiomsClean softmax_sum_one
#axiomsClean rowLoss_eq_neg_log_softmax
#axiomsClean sumExp_shift
#axiomsClean logSumExp_shift
#axiomsClean rowLoss_shift
#axiomsClean softmax_shift
#axiomsClean forwardWith_allIgnored
#axiomsClean forward_allIgnored
#axiomsClean forwardWith_eq_none_iff
#axiomsClean forward_eq_none_iff
#axiomsClean forwardWith_of_activeCount_pos
#axiomsClean backwardWith_ignored
#axiomsClean backward_allIgnored
#axiomsClean rowLoss_hasDerivAt_dir
#axiomsClean forward_hasDerivAt_dir
#axiomsClean activeCount_targets2Mixed
#axiomsClean targets2Mixed_valid
#axiomsClean concrete_mixed_forward
#axiomsClean wrong_ignoreIndex_differs
#axiomsClean wrong_denominator_N_differs
#axiomsClean concrete_allIgnored
#axiomsClean gpt2_vocab_50257_instance
#axiomsClean concrete_two_active_forward
#axiomsClean concrete_two_active_backward

end VeriTile.Bench.NanoGPT.CrossEntropy
