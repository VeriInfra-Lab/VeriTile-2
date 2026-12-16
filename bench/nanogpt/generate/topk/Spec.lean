import Mathlib.Data.Multiset.Sort
import Mathlib.Data.Real.Basic
import Mathlib.Data.Fintype.Card
import VeriTile.Meta.StatementAudit

/-! Specification of temperature scaling and the top-k filter in nanoGPT's
`generate` (#224), on one row of real logits.

nanoGPT `3adf61e`, model.py L317-L322:

    logits = logits[:, -1, :] / temperature
    if top_k is not None:
        v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
        logits[logits < v[:, [-1]]] = -float('Inf')

`torch.topk` "Returns the k largest elements" (PyTorch 2.8 documentation), sorted
in descending order by default, so `v[:, [-1]]` is the k-th largest value counted
with multiplicity. `kthLargest` is that entry of the descending sort. Only the
value is used, so the unstable order of tied indices does not matter. Entries
equal to it survive the strict `<`, so more than k entries can survive. `⊥` of
`WithBot ℝ` stands for `-inf`. -/
namespace VeriTile.Bench.NanoGPT.Generate.TopK

open Finset

/-- `logits / temperature` on one row. -/
noncomputable def scaleRow {V : Nat} (temperature : ℝ) (x : Fin V → ℝ) : Fin V → ℝ :=
  fun j => x j / temperature

/-- The row's values in descending order, with multiplicity. -/
noncomputable def descending {V : Nat} (x : Fin V → ℝ) : List ℝ :=
  (Multiset.map x univ.val).sort (· ≥ ·)

/-- The k-th largest value (k counted from 1), `v[:, [-1]]` of `torch.topk(x, k)`. -/
noncomputable def kthLargest {V : Nat} (x : Fin V → ℝ) (k : Nat) : ℝ :=
  (descending x).getD (k - 1) 0

/-- `logits[logits < v[:, [-1]]] = -inf` on one entry. -/
noncomputable def topKFilter {V : Nat} (x : Fin V → ℝ) (k : Nat) (j : Fin V) : WithBot ℝ :=
  if x j < kthLargest x k then ⊥ else (x j : WithBot ℝ)

/-- Temperature scaling followed by the top-k filter: entry `j` of nanoGPT's
filtered logits for `top_k = k`. -/
noncomputable def temperatureTopK {V : Nat} (temperature : ℝ) (k : Nat) (x : Fin V → ℝ)
    (j : Fin V) : WithBot ℝ :=
  topKFilter (scaleRow temperature x) k j

/-- The negative example of #224: the filter with `≤` in place of nanoGPT's `<`. -/
noncomputable def topKFilterLe {V : Nat} (x : Fin V → ℝ) (k : Nat) (j : Fin V) : WithBot ℝ :=
  if x j ≤ kthLargest x k then ⊥ else (x j : WithBot ℝ)

/-- The number of entries strictly above entry `j`. -/
noncomputable def countAbove {V : Nat} (x : Fin V → ℝ) (j : Fin V) : Nat :=
  (univ.filter fun i => x j < x i).card

theorem length_descending {V : Nat} (x : Fin V → ℝ) : (descending x).length = V := by
  simp [descending]

private theorem countP_descending {V : Nat} (x : Fin V → ℝ) (p : ℝ → Bool) :
    (descending x).countP p = (univ.filter fun i => p (x i)).card := by
  have hp : (fun b => decide (p b = true)) = p := funext fun b => by simp
  have h := Multiset.coe_countP (p := fun v => p v = true) (descending x)
  rw [hp] at h
  rw [← h, descending, Multiset.sort_eq, Multiset.countP_map]
  rfl

/-- The first `i + 1` entries of a descending list are at least its entry `i`. -/
private theorem le_countP_ge {L : List ℝ} (hL : L.Pairwise (· ≥ ·)) {i : Nat}
    (hi : i < L.length) : i + 1 ≤ L.countP (fun v => decide (L[i] ≤ v)) := by
  have key : ∀ a ∈ L.take (i + 1), L[i] ≤ a := by
    intro a ha
    obtain ⟨m, hm, rfl⟩ := List.mem_iff_getElem.mp ha
    rw [List.length_take] at hm
    simp only [List.getElem_take]
    rcases Nat.lt_or_ge m i with h | h
    · exact List.pairwise_iff_getElem.mp hL m i (by omega) hi h
    · have : m = i := by omega
      subst this
      exact le_rfl
  have htake : (L.take (i + 1)).countP (fun v => decide (L[i] ≤ v)) = i + 1 := by
    rw [List.countP_eq_length.mpr (fun a ha => decide_eq_true (key a ha)), List.length_take]
    omega
  exact htake.symm.trans_le (List.take_sublist (i + 1) L).countP_le

/-- At most `i` entries of a descending list exceed its entry `i`. -/
private theorem countP_gt_le {L : List ℝ} (hL : L.Pairwise (· ≥ ·)) {i : Nat}
    (hi : i < L.length) : L.countP (fun v => decide (L[i] < v)) ≤ i := by
  generalize hy : L[i] = y
  have hdrop : ∀ a ∈ L.drop i, a ≤ y := by
    intro a ha
    obtain ⟨m, hm, rfl⟩ := List.mem_iff_getElem.mp ha
    rw [List.length_drop] at hm
    simp only [List.getElem_drop]
    rw [← hy]
    rcases Nat.eq_zero_or_pos m with h | h
    · subst h
      simp
    · exact List.pairwise_iff_getElem.mp hL i (i + m) hi (by omega) (by omega)
  have h1 : (L.drop i).countP (fun v => decide (y < v)) = 0 :=
    List.countP_eq_zero.mpr fun a ha => by simpa using hdrop a ha
  have h2 : (L.take i).countP (fun v => decide (y < v)) ≤ i :=
    List.countP_le_length.trans (by rw [List.length_take]; omega)
  rw [← List.take_append_drop i L, List.countP_append, h1]
  simpa using h2

/-- An entry lies below the k-th largest value exactly when at least k entries
are strictly above it. -/
theorem lt_kthLargest_iff {V : Nat} (x : Fin V → ℝ) {k : Nat} (hk : 1 ≤ k) (hkV : k ≤ V)
    (j : Fin V) : x j < kthLargest x k ↔ k ≤ countAbove x j := by
  have hlen := length_descending x
  have hL : (descending x).Pairwise (· ≥ ·) := Multiset.pairwise_sort _ _
  have hy : kthLargest x k = (descending x)[k - 1]'(by omega) := by
    simp [kthLargest, List.getD_eq_getElem?_getD, List.getElem?_eq_getElem (h := (by omega : k - 1 < (descending x).length))]
  have hge := le_countP_ge hL (i := k - 1) (by omega)
  have hgt := countP_gt_le hL (i := k - 1) (by omega)
  rw [show k - 1 + 1 = k by omega] at hge
  rw [countP_descending] at hge hgt
  rw [hy]
  generalize (descending x)[k - 1]'(by omega) = y at hge hgt
  simp only [decide_eq_true_eq] at hge hgt
  unfold countAbove
  constructor
  · intro h
    refine le_trans hge (Finset.card_le_card fun i hi => ?_)
    simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hi ⊢
    exact lt_of_lt_of_le h hi
  · intro h
    by_contra hy
    push Not at hy
    have : (univ.filter fun i => x j < x i).card ≤ k - 1 :=
      le_trans (Finset.card_le_card fun i hi => by
        simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hi ⊢
        exact lt_of_le_of_lt hy hi) hgt
    omega

/-- The k-th largest value is one of the entries. -/
theorem kthLargest_mem {V : Nat} (x : Fin V → ℝ) {k : Nat} (hk : 1 ≤ k) (hkV : k ≤ V) :
    ∃ i, kthLargest x k = x i := by
  have hlen := length_descending x
  have hy : kthLargest x k = (descending x)[k - 1]'(by omega) := by
    simp [kthLargest, List.getD_eq_getElem?_getD, List.getElem?_eq_getElem (h := (by omega : k - 1 < (descending x).length))]
  have hmem : kthLargest x k ∈ (descending x : Multiset ℝ) := by
    rw [hy, Multiset.mem_coe]
    exact List.getElem_mem _
  rw [descending, Multiset.sort_eq] at hmem
  obtain ⟨i, -, hi⟩ := Multiset.mem_map.mp hmem
  exact ⟨i, hi.symm⟩

/-- The filter keeps entry `j` exactly when fewer than k entries are strictly above it. -/
theorem topKFilter_eq_count {V : Nat} (x : Fin V → ℝ) {k : Nat} (hk : 1 ≤ k) (hkV : k ≤ V)
    (j : Fin V) :
    topKFilter x k j = if countAbove x j < k then (x j : WithBot ℝ) else ⊥ := by
  unfold topKFilter
  by_cases h : k ≤ countAbove x j
  · rw [if_pos ((lt_kthLargest_iff x hk hkV j).mpr h), if_neg (Nat.not_lt.mpr h)]
  · rw [if_neg (fun h' => h ((lt_kthLargest_iff x hk hkV j).mp h')), if_pos (Nat.lt_of_not_le h)]

end VeriTile.Bench.NanoGPT.Generate.TopK
