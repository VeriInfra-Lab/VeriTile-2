import bench.nanogpt.cross_entropy.Spec

/-! Named witnesses (#834) for the signed cross-entropy theorems that no signed
instance in `Spec` uses. They reuse the sign-off instance: `N = 3`, `V = 3`,
logits `[[0, 1, 2], [1, 0, 0], [5, 5, 5]]`, targets `[2, 0, -1]`. -/
namespace VeriTile.Bench.NanoGPT.CrossEntropy.Witness

def logits : Logits 3 3 := ![![0, 1, 2], ![1, 0, 0], ![5, 5, 5]]
def targets : Targets 3 := ![2, 0, -1]
def ignored : Targets 3 := ![-1, -1, -1]
/-- Perturb logit `(0, 0)` only. -/
def dir : Logits 3 3 := fun i c => if i = 0 ∧ c = 0 then 1 else 0

/-- The mean is undefined exactly when no row is active: the all-ignored batch
gives `none`, the sign-off batch does not, and with PyTorch's default
`ignore_index = -100` the all-`-1` batch has three active rows. -/
theorem noneIffActive :
    forward logits ignored = none ∧ forward logits targets ≠ none ∧
    forwardWith (-100) logits ignored ≠ none :=
  ⟨(forward_eq_none_iff _ _).mpr (by decide),
   fun h => absurd ((forward_eq_none_iff _ _).mp h) (by decide),
   fun h => absurd ((forwardWith_eq_none_iff _ _ _).mp h) (by decide)⟩

/-- PyTorch's documented formula on the first sign-off row (target `2`). -/
theorem rowLossSoftmax : rowLoss (logits 0) 2 = -Real.log (softmax (logits 0) 2) :=
  rowLoss_eq_neg_log_softmax (by decide) _ _

/-- Subtracting the row maximum `2`, as a numerically stable kernel does, keeps
log-sum-exp up to the shift, the row loss and every softmax entry. -/
theorem stableShift :
    logSumExp (fun c => logits 0 c - 2) + 2 = logSumExp (logits 0) ∧
    rowLoss (fun c => logits 0 c - 2) 2 = rowLoss (logits 0) 2 ∧
    ∀ c, softmax (fun j => logits 0 j - 2) c = softmax (logits 0) c :=
  ⟨logSumExp_shift (by decide) (logits 0) 2, rowLoss_shift (by decide) (logits 0) 2 2,
   softmax_shift (logits 0) 2⟩

/-- Moving logit `0` of the first row: the row loss has the `rowGrad` derivative. -/
theorem rowDerivative :
    HasDerivAt (fun t : ℝ => rowLoss (fun c => logits 0 c + t * dir 0 c) 2)
      (∑ c : Fin 3, rowGrad (logits 0) 2 c * dir 0 c) 0 :=
  rowLoss_hasDerivAt_dir (by decide) _ _ _

/-- Along `logits + t • dir` the forward mean stays defined, and with upstream
gradient `3` its derivative at `0` is the backward pairing, which is
`3 * softmax(row 0)_0 / 2`: nonzero, divided by the two active rows. -/
theorem forwardDerivative :
    (∃ f : ℝ → ℝ,
      (∀ t : ℝ, forward (fun i c => logits i c + t * dir i c) targets = some (f t)) ∧
      HasDerivAt (fun t : ℝ => 3 * f t)
        (∑ i : Fin 3, ∑ c : Fin 3, backward logits targets 3 i c * dir i c) 0) ∧
    (∑ i : Fin 3, ∑ c : Fin 3, backward logits targets 3 i c * dir i c) =
      3 * softmax (logits 0) 0 / 2 ∧
    0 < softmax (logits 0) 0 := by
  have hc : activeCount ignoreIndex targets = 2 := by decide
  refine ⟨forward_hasDerivAt_dir (by decide) logits dir targets 3 (by rw [hc]; decide), ?_,
    softmax_pos (by decide) _ _⟩
  unfold backward backwardWith; rw [hc]
  simp [Fin.sum_univ_three, dir, targetIndex?, targets, ignoreIndex, rowGrad]

/-- Perturb logit `(1, 0)`, the target logit of the second sign-off row. -/
def dirTarget : Logits 3 3 := fun i c => if i = 1 ∧ c = 0 then 1 else 0

/-- Raising the target logit of row `[1, 0, 0]` (target `0`) with upstream
gradient `3` lowers the forward mean: its derivative at `0` is the signed
backward entry `(1, 0)`, the negative value `3 * (e / (e + 2) - 1) / 2`. -/
theorem targetDerivative :
    (∃ f : ℝ → ℝ,
      (∀ t : ℝ, forward (fun i c => logits i c + t * dirTarget i c) targets = some (f t)) ∧
      HasDerivAt (fun t : ℝ => 3 * f t) (3 * (Real.exp 1 / (Real.exp 1 + 2) - 1) / 2) 0) ∧
    3 * (Real.exp 1 / (Real.exp 1 + 2) - 1) / 2 < 0 := by
  have hc : activeCount ignoreIndex targets = 2 := by decide
  obtain ⟨f, hf, hd⟩ :=
    forward_hasDerivAt_dir (by decide) logits dirTarget targets 3 (by rw [hc]; decide)
  have hsum : (∑ i : Fin 3, ∑ c : Fin 3, backward logits targets 3 i c * dirTarget i c) =
      3 * (Real.exp 1 / (Real.exp 1 + 2) - 1) / 2 := by
    simp only [Fin.sum_univ_three, dirTarget]
    simp
    -- `logits`/`targets` unfold to the signed row's private `logits3`/`targets3`.
    refine (concrete_two_active_backward : backward logits targets 3 1 0 = _).trans ?_
    ring
  refine ⟨⟨f, hf, hsum ▸ hd⟩, ?_⟩
  have : Real.exp 1 / (Real.exp 1 + 2) < 1 := (div_lt_one (by positivity)).mpr (by linarith)
  linarith

end VeriTile.Bench.NanoGPT.CrossEntropy.Witness

#axiomsClean VeriTile.Bench.NanoGPT.CrossEntropy.Witness.noneIffActive
#axiomsClean VeriTile.Bench.NanoGPT.CrossEntropy.Witness.rowLossSoftmax
#axiomsClean VeriTile.Bench.NanoGPT.CrossEntropy.Witness.stableShift
#axiomsClean VeriTile.Bench.NanoGPT.CrossEntropy.Witness.rowDerivative
#axiomsClean VeriTile.Bench.NanoGPT.CrossEntropy.Witness.forwardDerivative
#axiomsClean VeriTile.Bench.NanoGPT.CrossEntropy.Witness.targetDerivative
