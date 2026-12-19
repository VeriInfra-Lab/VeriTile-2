import bench.nanogpt.cross_entropy.tilelang.Correct

/-! Closed zero-hypothesis concrete witnesses and negative controls for #215
(nanoGPT cross-entropy forward and backward in TileLang).

Every witness in this file has ZERO region-name premises (`Name.toString`
inequalities are discharged completely in-kernel via `name_str_toString_ne`):

1. `witness_mixed_active_and_ignored`: `N = 2, V = 2` mixed active + ignored
   batch (`logits = [[0, 1], [3, -2]]`, `targets = [0, -1]`, `dLoss = 1`)
   executed with reversed CTA schedules `[1, 0]` and reversed `T.Parallel(2)`
   iteration orders `[[1], [0]]`: verifies exact `Out[0] = log(1 + exp 1) > 0`,
   `ActiveCount[0] = 1`, exact `DLogits` on both active and ignored rows, and
   preservation of an unrelated global canary cell `Other[0] = 42`.
2. `witness_two_active_one_ignored`: `N = 3, V = 3` batch matching `Spec`'s
   sign-off instance (`logits = [[0, 1, 2], [1, 0, 0], [5, 5, 5]]`,
   `targets = [2, 0, -1]`, `dLoss = 3`) under reversed CTA schedules `[2, 1, 0]`
   and reversed `T.Parallel(3)` orders `[[2], [1], [0]]`.
3. `witness_all_ignored`: `N = 2, V = 2` all-ignored batch (`targets = [-1, -1]`,
   `dLoss = 5`): verifies `Spec.forward = none`, `ActiveCount[0] = 0`,
   `Out[0] = 0`, every `DLogits[i, c] = 0`, and `Other[0] = 42`.
4. `witness_count_all_negative` (mandatory negative example): executing the
   buggy `execFullCountAll` kernel (counting ignored rows in the mean
   denominator `N = 2` instead of `activeCount = 1`) on the mixed batch stores
   `Out[0] = log(1 + exp 1) / 2 < log(1 + exp 1)` (disagreeing with
   `Spec.forward`) AND stores `DLogits[0, 0] = (1 / (1 + exp 1) - 1) / 2`
   (disagreeing with `Spec.backward`).
5. `witness_wrong_ignoreIndex_negative`: using PyTorch's default
   `ignore_index = -100` instead of nanoGPT's `-1` disagrees with `Spec.forward`
   on the mixed batch. -/
namespace VeriTile.Bench.NanoGPT.CrossEntropy.TileLang.Tests
open VeriTile.Dist VeriTile.TileLang VeriTile.Triton
open VeriTile.Bench.NanoGPT.CrossEntropy
open VeriTile.Bench.NanoGPT.CrossEntropy.TileLang
noncomputable section

-- Fast-math disabled and quotation acceptance checks (universal in `n, v`).
example (n v : Nat) : (rowFwdBound n v).accepted = Bool.true := rowFwdBound_accepted n v
example (n : Nat) : (meanBound n).accepted = Bool.true := meanBound_accepted n
example (n v : Nat) : (bwdBound n v).accepted = Bool.true := bwdBound_accepted n v
example (n : Nat) : (meanCountAllBound n).accepted = Bool.true := meanCountAllBound_accepted n
example (n v : Nat) : (rowFwdBound n v).fastMath = some Bool.false := rowFwdBound_fastMath n v
example (n : Nat) : (meanBound n).fastMath = some Bool.false := meanBound_fastMath n
example (n v : Nat) : (bwdBound n v).fastMath = some Bool.false := bwdBound_fastMath n v
example (n : Nat) : (meanCountAllBound n).fastMath = some Bool.false := meanCountAllBound_fastMath n

/-- Concrete initial `DistState` loading `Logits`, `Targets`, `Consts = [log2e, ln2]`,
`DLoss[0] = dLoss`, and an unrelated global canary `Other[0] = 42`. -/
def mkInitState {n v : Nat} (logits : Logits n v) (targets : Targets n)
    (dLoss : ℝ) : DistState :=
  { DistState.single default with
    cell := fun a =>
      if a.space = .global 0 then
        if a.region.name = (`Logits).toString then
          if h : a.offset < n * v then
            if hv : 0 < v then
              .of .fp32 (some (logits ⟨a.offset / v, Nat.div_lt_of_lt_mul (by rwa [Nat.mul_comm])⟩
                ⟨a.offset % v, Nat.mod_lt _ hv⟩))
            else .of .fp32 (some 0)
          else .of .fp32 (some 0)
        else if a.region.name = (`Targets).toString then
          if h : a.offset < n then .of .int (targets ⟨a.offset, h⟩)
          else .of .int 0
        else if a.region.name = (`Consts).toString then
          if a.offset = 0 then .of .fp32 (some log2e)
          else if a.offset = 1 then .of .fp32 (some ln2)
          else .of .fp32 (some 0)
        else if a.region.name = (`DLoss).toString then
          if a.offset = 0 then .of .fp32 (some dLoss)
          else .of .fp32 (some 0)
        else if a.region.name = (`Other).toString then
          if a.offset = 0 then .of .fp32 (some 42)
          else .of .fp32 (some 0)
        else .of .fp32 (some 0)
      else .of .fp32 (some 0) }

private theorem mkInitState_logits {n v : Nat} (hv : 0 < v) (logits : Logits n v)
    (targets : Targets n) (dLoss : ℝ) :
    LogitsMatches (mkInitState logits targets dLoss) logits := by
  intro i c
  have hlt : i.val * v + c.val < n * v := by
    have h1 : (i.val + 1) * v ≤ n * v := Nat.mul_le_mul_right v i.isLt
    rw [Nat.add_mul, Nat.one_mul] at h1
    omega
  have hdiv : (i.val * v + c.val) / v = i.val := by
    rw [Nat.mul_comm i.val v, Nat.mul_add_div hv, Nat.div_eq_of_lt c.isLt, Nat.add_zero]
  have hmod : (i.val * v + c.val) % v = c.val := by
    rw [Nat.mul_comm i.val v, Nat.mul_add_mod, Nat.mod_eq_of_lt c.isLt]
  simp only [mkInitState, globalAddr, ↓reduceIte, hlt, hv, dite_true]
  have hi : (⟨(i.val * v + c.val) / v,
      Nat.div_lt_of_lt_mul (by rw [Nat.mul_comm v n]; exact hlt)⟩ : Fin n) = i := Fin.ext hdiv
  have hc : (⟨(i.val * v + c.val) % v, Nat.mod_lt _ hv⟩ : Fin v) = c := Fin.ext hmod
  rw [hi, hc]

private theorem mkInitState_targets {n v : Nat} (logits : Logits n v)
    (targets : Targets n) (dLoss : ℝ) :
    TargetsMatches (mkInitState logits targets dLoss) targets := by
  intro i
  have hne : (`Targets).toString ≠ (`Logits).toString := by discharge_name_ne
  simp only [mkInitState, globalAddr, hne, ↓reduceIte, i.isLt, dite_true]

private theorem mkInitState_consts {n v : Nat} (logits : Logits n v)
    (targets : Targets n) (dLoss : ℝ) :
    ConstsMatches (mkInitState logits targets dLoss) := by
  have h1 : (`Consts).toString ≠ (`Logits).toString := by discharge_name_ne
  have h2 : (`Consts).toString ≠ (`Targets).toString := by discharge_name_ne
  constructor <;> simp [mkInitState, globalAddr, h1, h2]

private theorem mkInitState_dloss {n v : Nat} (logits : Logits n v)
    (targets : Targets n) (dLoss : ℝ) :
    (mkInitState logits targets dLoss).cell (globalAddr `DLoss 0) = .of .fp32 (some dLoss) := by
  have h1 : (`DLoss).toString ≠ (`Logits).toString := by discharge_name_ne
  have h2 : (`DLoss).toString ≠ (`Targets).toString := by discharge_name_ne
  have h3 : (`DLoss).toString ≠ (`Consts).toString := by discharge_name_ne
  simp [mkInitState, globalAddr, h1, h2, h3]

private theorem mkInitState_other {n v : Nat} (logits : Logits n v)
    (targets : Targets n) (dLoss : ℝ) :
    (mkInitState logits targets dLoss).cell (globalAddr `Other 0) = .of .fp32 (some 42) := by
  have h1 : (`Other).toString ≠ (`Logits).toString := by discharge_name_ne
  have h2 : (`Other).toString ≠ (`Targets).toString := by discharge_name_ne
  have h3 : (`Other).toString ≠ (`Consts).toString := by discharge_name_ne
  have h4 : (`Other).toString ≠ (`DLoss).toString := by discharge_name_ne
  simp [mkInitState, globalAddr, h1, h2, h3, h4]

/-! ### Witness 1: Mixed active + ignored batch (`N = 2, V = 2`), reversed schedules -/

def logits2 : Logits 2 2 := fun i => if i = 0 then ![0, 1] else ![3, -2]
def targets2Mixed : Targets 2 := ![0, -1]
def targets2AllIgnored : Targets 2 := ![-1, -1]

def revSched2 : List (Fin 2) := [⟨1, by decide⟩, ⟨0, by decide⟩]
def revOrd2 : List (List Nat) := [[1], [0]]

/-- Closed zero-hypothesis witness: mixed active + ignored batch (`N = 2, V = 2`) under
reversed CTA schedules `[1, 0]` and reversed `T.Parallel(2)` iteration order `[[1], [0]]`.
Verifies exact forward loss `log(1 + exp 1) > 0`, `ActiveCount[0] = 1`, exact active and
ignored backward gradients, and frame preservation on `Other[0] = 42`. -/
theorem witness_mixed_active_and_ignored :
    let σ0 := mkInitState logits2 targets2Mixed 1
    let assign : Fin 2 → List Nat → Agent := fun i _ => .cta ⟨0, [i.val]⟩
    ∃ σ',
      execFull .triv 2 2 assign assign assign (fun _ => revOrd2) (fun _ => revOrd2) (fun _ => revOrd2)
        revSched2 revSched2 σ0 = some σ' ∧
      forward logits2 targets2Mixed = some (Real.log (1 + Real.exp 1)) ∧
      σ'.cell (globalAddr `Out 0) = .of .fp32 (some (Real.log (1 + Real.exp 1))) ∧
      0 < Real.log (1 + Real.exp 1) ∧
      σ'.cell (globalAddr `ActiveCount 0) = .of .fp32 (some 1) ∧
      σ'.cell (globalAddr `DLogits 0) = .of .fp32 (some (1 / (1 + Real.exp 1) - 1)) ∧
      σ'.cell (globalAddr `DLogits 1) = .of .fp32 (some (Real.exp 1 / (1 + Real.exp 1))) ∧
      σ'.cell (globalAddr `DLogits 2) = .of .fp32 (some 0) ∧
      σ'.cell (globalAddr `DLogits 3) = .of .fp32 (some 0) ∧
      σ'.cell (globalAddr `Other 0) = .of .fp32 (some 42) := by
  dsimp only
  let σ0 := mkInitState logits2 targets2Mixed 1
  let assign : Fin 2 → List Nat → Agent := fun i _ => .cta ⟨0, [i.val]⟩
  have hvalid : TargetsValid 2 ignoreIndex targets2Mixed := by
    intro i hact; fin_cases i
    · norm_num [targets2Mixed]
    · exact absurd rfl hact
  have hcnt : activeCount ignoreIndex targets2Mixed = 1 := by decide
  have hperm2 : revOrd2.Perm ((List.range 2).map fun c => [c]) := by
    show [[1], [0]].Perm [[0], [1]]
    exact List.Perm.swap [0] [1] []
  have hcov2 : ∀ i : Fin 2, i ∈ revSched2 := fun i => by fin_cases i <;> decide
  obtain ⟨σ', val, hrun, hfwd, hOut, hAC, hDL, hfr⟩ := full_active_correct .triv (fun _ => rfl)
    (by decide) (by decide) (by decide) logits2 targets2Mixed hvalid (by rw [hcnt]; decide) 1
    assign assign assign (fun _ _ => rfl) (fun _ _ => rfl) (fun _ _ => rfl)
    (fun _ => revOrd2) (fun _ => revOrd2) (fun _ => revOrd2)
    (fun _ => hperm2) (fun _ => hperm2) (fun _ => hperm2)
    revSched2 revSched2 (by decide) hcov2 (by decide) hcov2 σ0
    (mkInitState_logits (by decide) _ _ _) (mkInitState_targets _ _ _)
    (mkInitState_dloss _ _ _) (mkInitState_consts _ _ _)
  have hfwd_val : forward logits2 targets2Mixed = some (Real.log (1 + Real.exp 1)) := by
    rw [forward, forwardWith_of_activeCount_pos ignoreIndex logits2 targets2Mixed (by rw [hcnt]; decide), hcnt]
    simp [Fin.sum_univ_two, maskedRowLoss, targetIndex?, targets2Mixed, ignoreIndex,
      rowLoss, logSumExp, sumExp, logits2]
  have hval_eq : val = Real.log (1 + Real.exp 1) := Option.some.inj (hfwd.symm.trans hfwd_val)
  subst hval_eq
  have hpos : 0 < Real.log (1 + Real.exp 1) := Real.log_pos (by linarith [Real.exp_pos (1 : ℝ)])
  have hb00 : backward logits2 targets2Mixed 1 0 0 =
      1 / (1 + Real.exp 1) - 1 := by
    unfold backward backwardWith
    rw [hcnt]
    simp [targetIndex?, targets2Mixed, ignoreIndex, rowGrad, softmax, sumExp, Fin.sum_univ_two, logits2]
  have hb01 : backward logits2 targets2Mixed 1 0 1 =
      Real.exp 1 / (1 + Real.exp 1) := by
    unfold backward backwardWith
    rw [hcnt]
    simp [targetIndex?, targets2Mixed, ignoreIndex, rowGrad, softmax, sumExp, Fin.sum_univ_two, logits2]
  have hb10 : backward logits2 targets2Mixed 1 1 0 = 0 := by
    unfold backward backwardWith; rw [hcnt]; simp [targetIndex?, targets2Mixed, ignoreIndex]
  have hb11 : backward logits2 targets2Mixed 1 1 1 = 0 := by
    unfold backward backwardWith; rw [hcnt]; simp [targetIndex?, targets2Mixed, ignoreIndex]
  have hOther : σ'.cell (globalAddr `Other 0) = .of .fp32 (some 42) := by
    rw [hfr _ (fun _ => ⟨globalAddr_ne_of_name (by discharge_name_ne),
        globalAddr_ne_of_name (by discharge_name_ne),
        globalAddr_ne_of_name (by discharge_name_ne), by simp [globalAddr]⟩)
      (globalAddr_ne_of_name (by discharge_name_ne))
      (globalAddr_ne_of_name (by discharge_name_ne))
      (fun _ _ => globalAddr_ne_of_name (by discharge_name_ne))]
    exact mkInitState_other _ _ _
  refine ⟨σ', hrun, hfwd_val, hOut, hpos, ?_, ?_, ?_, ?_, ?_, hOther⟩
  · simpa [hcnt] using hAC
  · have h := hDL 0 0; rw [hb00] at h; exact h
  · have h := hDL 0 1; rw [hb01] at h; exact h
  · have h := hDL 1 0; rw [hb10] at h; exact h
  · have h := hDL 1 1; rw [hb11] at h; exact h

/-! ### Witness 2: 2-active + 1-ignored batch (`N = 3, V = 3`, `dLoss = 3`), matching `Spec` -/

def logits3 : Logits 3 3 := ![![0, 1, 2], ![1, 0, 0], ![5, 5, 5]]
def targets3 : Targets 3 := ![2, 0, -1]

def revSched3 : List (Fin 3) := [⟨2, by decide⟩, ⟨1, by decide⟩, ⟨0, by decide⟩]
def revOrd3 : List (List Nat) := [[2], [1], [0]]

/-- Closed zero-hypothesis witness matching `Spec`'s sign-off 3-row instance (`N = 3, V = 3`,
two active rows + one ignored row, `dLoss = 3`) with reversed CTA schedules and reversed
`T.Parallel(3)` iteration order. -/
theorem witness_two_active_one_ignored :
    let σ0 := mkInitState logits3 targets3 3
    let assign : Fin 3 → List Nat → Agent := fun i _ => .cta ⟨0, [i.val]⟩
    let expectedLoss :=
      ((Real.log (Real.exp 0 + Real.exp 1 + Real.exp 2) - 2) +
       (Real.log (Real.exp 1 + Real.exp 0 + Real.exp 0) - 1)) / 2
    ∃ σ',
      execFull .triv 3 3 assign assign assign (fun _ => revOrd3) (fun _ => revOrd3) (fun _ => revOrd3)
        revSched3 revSched3 σ0 = some σ' ∧
      σ'.cell (globalAddr `Out 0) = .of .fp32 (some expectedLoss) ∧
      σ'.cell (globalAddr `ActiveCount 0) = .of .fp32 (some 2) ∧
      σ'.cell (globalAddr `DLogits 3) = .of .fp32 (some (3 * (Real.exp 1 / (Real.exp 1 + 2) - 1) / 2)) ∧
      (∀ c : Fin 3, σ'.cell (globalAddr `DLogits (6 + c.val)) = .of .fp32 (some 0)) := by
  dsimp only
  let σ0 := mkInitState logits3 targets3 3
  let assign : Fin 3 → List Nat → Agent := fun i _ => .cta ⟨0, [i.val]⟩
  have hvalid : TargetsValid 3 ignoreIndex targets3 := by
    intro i hact; fin_cases i
    · norm_num [targets3]
    · norm_num [targets3]
    · exact absurd rfl hact
  have hcnt : activeCount ignoreIndex targets3 = 2 := by decide
  have hperm3 : revOrd3.Perm ((List.range 3).map fun c => [c]) := by
    show [[2], [1], [0]].Perm [[0], [1], [2]]
    exact List.Perm.trans (List.Perm.swap [1] [2] [[0]])
      (List.Perm.trans (List.Perm.cons [1] (List.Perm.swap [0] [2] []))
        (List.Perm.swap [0] [1] [[2]]))
  have hcov3 : ∀ i : Fin 3, i ∈ revSched3 := fun i => by fin_cases i <;> decide
  obtain ⟨σ', val, hrun, hfwd, hOut, hAC, hDL, _⟩ := full_active_correct .triv (fun _ => rfl)
    (by decide) (by decide) (by decide) logits3 targets3 hvalid (by rw [hcnt]; decide) 3
    assign assign assign (fun _ _ => rfl) (fun _ _ => rfl) (fun _ _ => rfl)
    (fun _ => revOrd3) (fun _ => revOrd3) (fun _ => revOrd3)
    (fun _ => hperm3) (fun _ => hperm3) (fun _ => hperm3)
    revSched3 revSched3 (by decide) hcov3 (by decide) hcov3 σ0
    (mkInitState_logits (by decide) _ _ _) (mkInitState_targets _ _ _)
    (mkInitState_dloss _ _ _) (mkInitState_consts _ _ _)
  have hfwd_spec : forward logits3 targets3 =
      some (((Real.log (Real.exp 0 + Real.exp 1 + Real.exp 2) - 2) +
             (Real.log (Real.exp 1 + Real.exp 0 + Real.exp 0) - 1)) / 2) :=
    concrete_two_active_forward
  have hval_eq := Option.some.inj (hfwd.symm.trans hfwd_spec)
  subst hval_eq
  have hb10 : backward logits3 targets3 3 1 0 =
      3 * (Real.exp 1 / (Real.exp 1 + 2) - 1) / 2 := by
    have hspec : backward logits3 targets3 3 1 0 =
        3 * (Real.exp 1 / (Real.exp 1 + 1 + 1) - 1) / 2 := concrete_two_active_backward
    rw [hspec]; ring
  refine ⟨σ', hrun, hOut, by simpa [hcnt] using hAC, ?_, ?_⟩
  · have h := hDL 1 0; rw [hb10] at h; exact h
  · intro c
    have hign : backward logits3 targets3 3 2 c = 0 :=
      backwardWith_ignored ignoreIndex logits3 targets3 3 (i := 2) rfl c
    have h := hDL 2 c
    rw [hign] at h
    exact h

/-! ### Witness 3: All-ignored batch (`N = 2, V = 2`, `targets = [-1, -1]`) -/

/-- Closed zero-hypothesis witness: all-ignored batch (`targets = [-1, -1]`, `dLoss = 5`).
Verifies `Spec.forward = none`, `ActiveCount[0] = 0`, `Out[0] = 0`, every `DLogits[i, c] = 0`,
and frame preservation on `Other[0] = 42`. -/
theorem witness_all_ignored :
    let σ0 := mkInitState logits2 targets2AllIgnored 5
    let assign : Fin 2 → List Nat → Agent := fun i _ => .cta ⟨0, [i.val]⟩
    ∃ σ',
      execFull .triv 2 2 assign assign assign (fun _ => revOrd2) (fun _ => revOrd2) (fun _ => revOrd2)
        revSched2 revSched2 σ0 = some σ' ∧
      forward logits2 targets2AllIgnored = none ∧
      σ'.cell (globalAddr `Out 0) = .of .fp32 (some 0) ∧
      σ'.cell (globalAddr `ActiveCount 0) = .of .fp32 (some 0) ∧
      (∀ (i : Fin 2) (c : Fin 2), σ'.cell (globalAddr `DLogits (i.val * 2 + c.val)) = .of .fp32 (some 0)) ∧
      σ'.cell (globalAddr `Other 0) = .of .fp32 (some 42) := by
  dsimp only
  let σ0 := mkInitState logits2 targets2AllIgnored 5
  let assign : Fin 2 → List Nat → Agent := fun i _ => .cta ⟨0, [i.val]⟩
  have hzero : activeCount ignoreIndex targets2AllIgnored = 0 := by decide
  have hperm2 : revOrd2.Perm ((List.range 2).map fun c => [c]) := List.Perm.swap [0] [1] []
  have hcov2 : ∀ i : Fin 2, i ∈ revSched2 := fun i => by fin_cases i <;> decide
  obtain ⟨σ', hrun, hfwd, hOut, hAC, hDL, hfr⟩ := full_allIgnored_correct .triv (fun _ => rfl)
    (by decide) (by decide) (by decide) logits2 targets2AllIgnored hzero 5
    assign assign assign (fun _ _ => rfl) (fun _ _ => rfl) (fun _ _ => rfl)
    (fun _ => revOrd2) (fun _ => revOrd2) (fun _ => revOrd2)
    (fun _ => hperm2) (fun _ => hperm2) (fun _ => hperm2)
    revSched2 revSched2 (by decide) hcov2 (by decide) hcov2 σ0
    (mkInitState_logits (by decide) _ _ _) (mkInitState_targets _ _ _)
    (mkInitState_dloss _ _ _) (mkInitState_consts _ _ _)
  have hOther : σ'.cell (globalAddr `Other 0) = .of .fp32 (some 42) := by
    rw [hfr _ (fun _ => ⟨globalAddr_ne_of_name (by discharge_name_ne),
        globalAddr_ne_of_name (by discharge_name_ne),
        globalAddr_ne_of_name (by discharge_name_ne), by simp [globalAddr]⟩)
      (globalAddr_ne_of_name (by discharge_name_ne))
      (globalAddr_ne_of_name (by discharge_name_ne))
      (fun _ _ => globalAddr_ne_of_name (by discharge_name_ne))]
    exact mkInitState_other _ _ _
  exact ⟨σ', hrun, hfwd, hOut, hAC, fun i c => (hDL i c).1, hOther⟩

/-! ### Witness 4 (Mandatory Negative Control): counting ignored rows in the mean fails -/

/-- **Closed concrete mandatory negative witness.** Executing `execFullCountAll` (dividing by
`N = 2` instead of `activeCount = 1`) on `logits2, targets2Mixed, dLoss = 1` succeeds and
strictly disagrees with BOTH `Spec.forward` (writing `log(1 + exp 1) / 2 < log(1 + exp 1)`)
AND `Spec.backward` (writing a strictly halved gradient on row 0, target class 0). -/
theorem witness_count_all_negative :
    let σ0 := mkInitState logits2 targets2Mixed 1
    let assign : Fin 2 → List Nat → Agent := fun i _ => .cta ⟨0, [i.val]⟩
    ∃ σ', ∃ badLoss goodLoss badGrad : ℝ,
      execFullCountAll .triv 2 2 assign assign assign
        (fun _ => revOrd2) (fun _ => revOrd2) (fun _ => revOrd2)
        revSched2 revSched2 σ0 = some σ' ∧
      forward logits2 targets2Mixed = some goodLoss ∧
      σ'.cell (globalAddr `Out 0) = .of .fp32 (some badLoss) ∧
      badLoss < goodLoss ∧
      some badLoss ≠ forward logits2 targets2Mixed ∧
      σ'.cell (globalAddr `DLogits 0) = .of .fp32 (some badGrad) ∧
      badGrad ≠ backward logits2 targets2Mixed 1 ⟨0, by decide⟩ ⟨0, by decide⟩ := by
  dsimp only
  let σ0 := mkInitState logits2 targets2Mixed 1
  let assign : Fin 2 → List Nat → Agent := fun i _ => .cta ⟨0, [i.val]⟩
  have hvalid : TargetsValid 2 ignoreIndex targets2Mixed := by
    intro i hact; fin_cases i
    · norm_num [targets2Mixed]
    · exact absurd rfl hact
  have hcnt : activeCount ignoreIndex targets2Mixed = 1 := by decide
  have hperm2 : revOrd2.Perm ((List.range 2).map fun c => [c]) := List.Perm.swap [0] [1] []
  have hcov2 : ∀ i : Fin 2, i ∈ revSched2 := fun i => by fin_cases i <;> decide
  obtain ⟨σ', badLoss, goodLoss, hrun, hfwd, hOut, hlt, hneF, hGrad⟩ :=
    meanCountAll_disagrees_forward_and_backward .triv (fun _ => rfl)
      (by decide) (by decide) logits2 targets2Mixed hvalid
      (by rw [hcnt]; decide) (by rw [hcnt]; decide) 1 (by norm_num)
      assign assign assign (fun _ _ => rfl) (fun _ _ => rfl) (fun _ _ => rfl)
      (fun _ => revOrd2) (fun _ => revOrd2) (fun _ => revOrd2)
      (fun _ => hperm2) (fun _ => hperm2) (fun _ => hperm2)
      revSched2 revSched2 (by decide) hcov2 (by decide) hcov2 σ0
      (mkInitState_logits (by decide) _ _ _) (mkInitState_targets _ _ _)
      (mkInitState_dloss _ _ _) (mkInitState_consts _ _ _)
  obtain ⟨k, badGrad, hk, hDL, hneG⟩ := hGrad ⟨0, by decide⟩ (by decide)
  have hk0 : k = ⟨0, by decide⟩ := by
    have h0 : targetIndex? 2 ignoreIndex (targets2Mixed ⟨0, by decide⟩) = some ⟨0, by decide⟩ := by
      simp [targetIndex?, targets2Mixed, ignoreIndex]
    exact Option.some.inj (hk.symm.trans h0)
  subst hk0
  exact ⟨σ', badLoss, goodLoss, badGrad, hrun, hfwd, hOut, hlt, hneF, by simpa using hDL, hneG⟩

/-! ### Witness 5 (Secondary Negative Control): PyTorch default `ignore_index = -100` fails -/

/-- Closed concrete witness: using PyTorch's default `ignore_index = -100` instead of
nanoGPT's `-1` disagrees with `Spec.forward` on `logits2, targets2Mixed`. -/
theorem witness_wrong_ignoreIndex_negative :
    forwardWith (-100) logits2 targets2Mixed ≠ forward logits2 targets2Mixed :=
  wrong_ignoreIndex_differs

end
end VeriTile.Bench.NanoGPT.CrossEntropy.TileLang.Tests

#axiomsClean VeriTile.Bench.NanoGPT.CrossEntropy.TileLang.Tests.witness_mixed_active_and_ignored
#axiomsClean VeriTile.Bench.NanoGPT.CrossEntropy.TileLang.Tests.witness_two_active_one_ignored
#axiomsClean VeriTile.Bench.NanoGPT.CrossEntropy.TileLang.Tests.witness_all_ignored
#axiomsClean VeriTile.Bench.NanoGPT.CrossEntropy.TileLang.Tests.witness_count_all_negative
#axiomsClean VeriTile.Bench.NanoGPT.CrossEntropy.TileLang.Tests.witness_wrong_ignoreIndex_negative

#print_trust_assumptions VeriTile.Bench.NanoGPT.CrossEntropy.TileLang.Tests.witness_mixed_active_and_ignored
#print_trust_assumptions VeriTile.Bench.NanoGPT.CrossEntropy.TileLang.Tests.witness_two_active_one_ignored
#print_trust_assumptions VeriTile.Bench.NanoGPT.CrossEntropy.TileLang.Tests.witness_all_ignored
#print_trust_assumptions VeriTile.Bench.NanoGPT.CrossEntropy.TileLang.Tests.witness_count_all_negative
#print_trust_assumptions VeriTile.Bench.NanoGPT.CrossEntropy.TileLang.Tests.witness_wrong_ignoreIndex_negative
