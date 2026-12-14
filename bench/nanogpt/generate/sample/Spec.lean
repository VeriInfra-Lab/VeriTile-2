import Mathlib.Data.Real.Basic
import Mathlib.Data.Fintype.Card
import Mathlib.Data.Fintype.BigOperators
import Mathlib.MeasureTheory.Measure.Lebesgue.Basic
import VeriTile.Meta.StatementAudit

/-! Specification of inverse-CDF multinomial sampling in nanoGPT's `generate` (#226),
on one row of real probabilities.

nanoGPT `3adf61e`, model.py L323-L326:

    probs = F.softmax(logits, dim=-1)
    idx_next = torch.multinomial(probs, num_samples=1)

This specification is relative to a given uniform draw `u ∈ [0, 1)` (from a
deterministic `rand`, not PyTorch's RNG stream) and makes no claim of equality
with `torch.multinomial`. The autoregressive generation loop stays host code in
the trust base.

For a probability distribution `p : Fin V → ℝ` (`p i ≥ 0`, `∑ i, p i = 1`) and
`u ∈ [0, 1)`, inverse-CDF sampling selects the smallest index `i : Fin V` whose
inclusive cumulative probability `cumProb p (i + 1) = ∑_{j ≤ i} p j` strictly
exceeds `u`. Every `u ∈ [0, 1)` selects a unique valid index `i < V`, equal to
`countCdfLe p u` (the number of bins whose inclusive CDF is at most `u`). The
set of draws `u ∈ [0, 1)` selecting index `i` is the half-open interval
`[cumProb p i, cumProb p (i + 1))` of length `p i` (empty when `p i = 0`), with
Lebesgue measure `ENNReal.ofReal (p i)`. -/
namespace VeriTile.Bench.NanoGPT.Generate.Sample

open Finset

/-- A finite probability distribution on `Fin V`: nonnegative entries summing to 1. -/
def IsProbDist {V : Nat} (p : Fin V → ℝ) : Prop :=
  (∀ i : Fin V, 0 ≤ p i) ∧ (∑ i : Fin V, p i) = 1

theorem IsProbDist.pos {V : Nat} {p : Fin V → ℝ} (hp : IsProbDist p) : 0 < V := by
  by_contra h
  have h0 : V = 0 := by omega
  subst h0
  have := hp.2
  simp at this

/-- Exclusive cumulative probability strictly before index `m`: `∑_{j < m} p j`.
Thus `cumProb p 0 = 0`, `cumProb p (i + 1)` is the inclusive cumulative
probability through index `i`, and `cumProb p V = ∑ i, p i`. -/
noncomputable def cumProb {V : Nat} (p : Fin V → ℝ) (m : Nat) : ℝ :=
  ∑ j ∈ univ.filter (fun j : Fin V => j.val < m), p j

theorem cumProb_zero {V : Nat} (p : Fin V → ℝ) : cumProb p 0 = 0 := by
  simp [cumProb]

theorem cumProb_eq_sum_le {V : Nat} (p : Fin V → ℝ) (m : Nat) :
    cumProb p (m + 1) = ∑ j ∈ univ.filter (fun j : Fin V => j.val ≤ m), p j := by
  unfold cumProb
  congr 1
  ext j
  simp

theorem cumProb_succ {V : Nat} (p : Fin V → ℝ) (i : Fin V) :
    cumProb p (i.val + 1) = cumProb p i.val + p i := by
  unfold cumProb
  have hset : univ.filter (fun j : Fin V => j.val < i.val + 1) =
      insert i (univ.filter (fun j : Fin V => j.val < i.val)) := by
    ext j
    simp only [mem_filter, mem_univ, true_and, mem_insert, Fin.ext_iff]
    omega
  have hni : i ∉ univ.filter (fun j : Fin V => j.val < i.val) := by
    simp
  rw [hset, sum_insert hni, add_comm]

theorem cumProb_full {V : Nat} (p : Fin V → ℝ) :
    cumProb p V = ∑ i : Fin V, p i := by
  unfold cumProb
  have hset : univ.filter (fun j : Fin V => j.val < V) = univ := by
    ext j
    simp
  rw [hset]

theorem cumProb_full_eq_one {V : Nat} {p : Fin V → ℝ} (hp : IsProbDist p) :
    cumProb p V = 1 := by
  rw [cumProb_full, hp.2]

theorem cumProb_mono {V : Nat} {p : Fin V → ℝ} (hnn : ∀ i : Fin V, 0 ≤ p i)
    {a b : Nat} (hab : a ≤ b) : cumProb p a ≤ cumProb p b := by
  unfold cumProb
  refine sum_le_sum_of_subset_of_nonneg (fun j hj => ?_) (fun j _ _ => hnn j)
  simp only [mem_filter, mem_univ, true_and] at hj ⊢
  omega

theorem cumProb_nonneg {V : Nat} {p : Fin V → ℝ} (hnn : ∀ i : Fin V, 0 ≤ p i) (m : Nat) :
    0 ≤ cumProb p m := by
  rw [← cumProb_zero p]
  exact cumProb_mono hnn (Nat.zero_le m)

theorem cumProb_le_one {V : Nat} {p : Fin V → ℝ} (hp : IsProbDist p) (m : Nat) :
    cumProb p m ≤ 1 := by
  rw [← cumProb_full_eq_one hp]
  unfold cumProb
  refine sum_le_sum_of_subset_of_nonneg (fun j _ => ?_) (fun j _ _ => hp.1 j)
  simp

/-- `i` is the smallest index whose inclusive cumulative probability strictly
exceeds `u`. -/
def IsInverseCDFSample {V : Nat} (p : Fin V → ℝ) (u : ℝ) (i : Fin V) : Prop :=
  u < cumProb p (i.val + 1) ∧ ∀ j : Fin V, u < cumProb p (j.val + 1) → i.val ≤ j.val

/-- The smallest index `k < V` whose inclusive cumulative probability strictly
exceeds `u`, or `V` if none exists (impossible when `IsProbDist p` and `u < 1`). -/
noncomputable def sampleIndex {V : Nat} (p : Fin V → ℝ) (u : ℝ) : Nat :=
  open Classical in
  if h : ∃ k : Nat, k < V ∧ u < cumProb p (k + 1) then Nat.find h else V

/-- Number of bins whose inclusive cumulative probability is at most `u`. -/
noncomputable def countCdfLe {V : Nat} (p : Fin V → ℝ) (u : ℝ) : Nat :=
  open Classical in
  (univ.filter fun j : Fin V => cumProb p (j.val + 1) ≤ u).card

/-- Negative-control comparator: number of bins whose inclusive cumulative
probability is strictly below `u` (corresponds to selecting the first index with
`cumProb p (k + 1) ≥ u` instead of `> u`). Fails at exact CDF boundaries and can
select a zero-probability bin at `u = 0`. -/
noncomputable def countCdfLt {V : Nat} (p : Fin V → ℝ) (u : ℝ) : Nat :=
  open Classical in
  (univ.filter fun j : Fin V => cumProb p (j.val + 1) < u).card

private theorem exists_gt_u {V : Nat} {p : Fin V → ℝ} (hp : IsProbDist p) {u : ℝ} (hu : u < 1) :
    ∃ k : Nat, k < V ∧ u < cumProb p (k + 1) := by
  have hV : 0 < V := hp.pos
  refine ⟨V - 1, by omega, ?_⟩
  have hEq : V - 1 + 1 = V := by omega
  rw [hEq, cumProb_full_eq_one hp]
  exact hu

theorem sampleIndex_lt {V : Nat} {p : Fin V → ℝ} (hp : IsProbDist p) {u : ℝ} (hu : u < 1) :
    sampleIndex p u < V := by
  classical
  have hex := exists_gt_u hp hu
  unfold sampleIndex
  rw [dif_pos hex]
  exact (Nat.find_spec hex).1

theorem sampleIndex_spec {V : Nat} {p : Fin V → ℝ} (hp : IsProbDist p) {u : ℝ} (hu : u < 1) :
    IsInverseCDFSample p u ⟨sampleIndex p u, sampleIndex_lt hp hu⟩ := by
  classical
  have hex := exists_gt_u hp hu
  have hval : sampleIndex p u = Nat.find hex := by
    unfold sampleIndex
    rw [dif_pos hex]
  refine ⟨?_, ?_⟩
  · simpa only [hval] using (Nat.find_spec hex).2
  · intro j hj
    simp only [hval]
    exact Nat.find_min' hex ⟨j.isLt, hj⟩

/-- For any probability distribution `p` and any `u < 1`, there is a unique
index `i : Fin V` satisfying the inverse-CDF specification. -/
theorem existsUnique_inverseCDFSample {V : Nat} {p : Fin V → ℝ} (hp : IsProbDist p)
    {u : ℝ} (hu : u < 1) :
    ∃! i : Fin V, IsInverseCDFSample p u i := by
  refine ⟨⟨sampleIndex p u, sampleIndex_lt hp hu⟩, sampleIndex_spec hp hu, ?_⟩
  intro j hj
  have h1 := (sampleIndex_spec hp hu).2 j hj.1
  have h2 := hj.2 ⟨sampleIndex p u, sampleIndex_lt hp hu⟩ (sampleIndex_spec hp hu).1
  exact Fin.ext (le_antisymm h2 h1)

/-- For `u ∈ [0, 1)`, `sampleIndex p u = i` iff `u` lies in the half-open bin
interval `[cumProb p i, cumProb p (i + 1))`. -/
theorem sampleIndex_eq_iff {V : Nat} {p : Fin V → ℝ} (hp : IsProbDist p)
    {u : ℝ} (hu0 : 0 ≤ u) (hu1 : u < 1) (i : Fin V) :
    sampleIndex p u = i.val ↔ cumProb p i.val ≤ u ∧ u < cumProb p (i.val + 1) := by
  have hspec := sampleIndex_spec hp hu1
  constructor
  · intro heq
    have hgt : u < cumProb p (i.val + 1) := by
      have := hspec.1
      simpa only [heq] using this
    refine ⟨?_, hgt⟩
    rcases Nat.eq_zero_or_pos i.val with h0 | hpos
    · rw [h0, cumProb_zero]
      exact hu0
    · by_contra hlt
      push Not at hlt
      let prev : Fin V := ⟨i.val - 1, by omega⟩
      have hprev : u < cumProb p (prev.val + 1) := by
        simpa [prev, Nat.sub_add_cancel hpos] using hlt
      have hle := hspec.2 prev hprev
      have : i.val ≤ i.val - 1 := by simpa [heq, prev] using hle
      omega
  · rintro ⟨hle, hgt⟩
    have hi : IsInverseCDFSample p u i := by
      refine ⟨hgt, fun j hj => ?_⟩
      by_contra hlt
      push Not at hlt
      have hmono : cumProb p (j.val + 1) ≤ cumProb p i.val :=
        cumProb_mono hp.1 (by omega)
      linarith
    have huniq := (existsUnique_inverseCDFSample hp hu1).unique hi hspec
    exact congrArg Fin.val huniq.symm

/-- Equivalence with the count formulation executed by the kernels: for any
probability distribution `p` and `u < 1`, `sampleIndex p u` equals the number
of bins whose inclusive cumulative probability is at most `u`. -/
theorem sampleIndex_eq_countCdfLe {V : Nat} {p : Fin V → ℝ} (hp : IsProbDist p)
    {u : ℝ} (hu : u < 1) :
    sampleIndex p u = countCdfLe p u := by
  classical
  have hspec := sampleIndex_spec hp hu
  have hltV := sampleIndex_lt hp hu
  unfold countCdfLe
  have hset : (univ.filter fun j : Fin V => cumProb p (j.val + 1) ≤ u) =
      univ.filter fun j : Fin V => j.val < sampleIndex p u := by
    ext j
    simp only [mem_filter, mem_univ, true_and]
    constructor
    · intro hle
      by_contra hge
      push Not at hge
      have hmono : cumProb p (sampleIndex p u + 1) ≤ cumProb p (j.val + 1) :=
        cumProb_mono hp.1 (by omega)
      have := hspec.1
      linarith
    · intro hlt
      by_contra hgt
      push Not at hgt
      have hle : sampleIndex p u ≤ j.val := hspec.2 j hgt
      omega
  rw [hset]
  have hcard : (univ.filter fun j : Fin V => j.val < sampleIndex p u).card =
      (Finset.range (sampleIndex p u)).card := by
    refine Finset.card_bij (fun (j : Fin V) _ => j.val) ?_ ?_ ?_
    · intro j hj
      simp only [mem_filter, mem_univ, true_and] at hj
      exact Finset.mem_range.mpr hj
    · intro a _ b _ hab
      exact Fin.ext hab
    · intro n hn
      have hn' := Finset.mem_range.mp hn
      exact ⟨⟨n, lt_trans hn' hltV⟩, by simp [hn'], rfl⟩
  rw [hcard, Finset.card_range]

/-- The set of uniform draws `u ∈ [0, 1)` that select index `i`. -/
def selectingSet {V : Nat} (p : Fin V → ℝ) (i : Fin V) : Set ℝ :=
  {u : ℝ | 0 ≤ u ∧ u < 1 ∧ sampleIndex p u = i.val}

/-- Real-number interval characterization: for a probability distribution `p`, the
set of draws `u ∈ [0, 1)` selecting index `i` is exactly the half-open interval
`[cumProb p i, cumProb p (i + 1))`. -/
theorem selectingSet_eq_Ico {V : Nat} {p : Fin V → ℝ} (hp : IsProbDist p) (i : Fin V) :
    selectingSet p i = Set.Ico (cumProb p i.val) (cumProb p (i.val + 1)) := by
  ext u
  simp only [selectingSet, Set.mem_setOf_eq, Set.mem_Ico]
  constructor
  · rintro ⟨hu0, hu1, heq⟩
    exact (sampleIndex_eq_iff hp hu0 hu1 i).mp heq
  · rintro ⟨hlo, hhi⟩
    have hu0 : 0 ≤ u := le_trans (cumProb_nonneg hp.1 i.val) hlo
    have hu1 : u < 1 := lt_of_lt_of_le hhi (cumProb_le_one hp (i.val + 1))
    exact ⟨hu0, hu1, (sampleIndex_eq_iff hp hu0 hu1 i).mpr ⟨hlo, hhi⟩⟩

/-- Real-number length lemma: the length of index `i`'s selecting interval
`[cumProb p i, cumProb p (i + 1))` is `p i`. -/
theorem selectingInterval_length {V : Nat} (p : Fin V → ℝ) (i : Fin V) :
    cumProb p (i.val + 1) - cumProb p i.val = p i := by
  rw [cumProb_succ]
  ring

/-- Lebesgue measure lemma: the set of uniform draws `u ∈ [0, 1)` selecting
index `i` has Lebesgue measure `p i`. -/
theorem selectingSet_volume {V : Nat} {p : Fin V → ℝ} (hp : IsProbDist p) (i : Fin V) :
    MeasureTheory.volume (selectingSet p i) = ENNReal.ofReal (p i) := by
  rw [selectingSet_eq_Ico hp i, Real.volume_Ico, selectingInterval_length]

/-- A zero-probability index is never selected by any `u ∈ [0, 1)`. -/
theorem selectingSet_eq_empty_of_zero {V : Nat} {p : Fin V → ℝ} (hp : IsProbDist p)
    {i : Fin V} (hzero : p i = 0) :
    selectingSet p i = ∅ := by
  rw [selectingSet_eq_Ico hp i, cumProb_succ, hzero, add_zero, Set.Ico_self]

theorem selectingSet_nonempty_iff {V : Nat} {p : Fin V → ℝ} (hp : IsProbDist p) (i : Fin V) :
    (selectingSet p i).Nonempty ↔ 0 < p i := by
  rw [selectingSet_eq_Ico hp i, Set.nonempty_Ico, cumProb_succ]
  constructor <;> intro h <;> linarith

/-- Distinct indices have disjoint selecting sets. -/
theorem selectingSet_pairwiseDisjoint {V : Nat} {p : Fin V → ℝ} :
    Pairwise (fun i j : Fin V => Disjoint (selectingSet p i) (selectingSet p j)) := by
  intro i j hij
  rw [Set.disjoint_left]
  intro u hui huj
  exact hij (Fin.ext (hui.2.2.symm.trans huj.2.2))

/-- The selecting sets partition `[0, 1)`. -/
theorem iUnion_selectingSet {V : Nat} {p : Fin V → ℝ} (hp : IsProbDist p) :
    (⋃ i : Fin V, selectingSet p i) = Set.Ico (0 : ℝ) 1 := by
  ext u
  simp only [Set.mem_iUnion, selectingSet, Set.mem_setOf_eq, Set.mem_Ico]
  constructor
  · rintro ⟨_, hu0, hu1, _⟩
    exact ⟨hu0, hu1⟩
  · rintro ⟨hu0, hu1⟩
    exact ⟨⟨sampleIndex p u, sampleIndex_lt hp hu1⟩, hu0, hu1, rfl⟩

/-- Edge case: `u = 0` selects index `0` whenever `p 0 > 0`. -/
theorem sampleIndex_zero_of_pos {V : Nat} {p : Fin V → ℝ} (hp : IsProbDist p)
    (h0 : 0 < p ⟨0, hp.pos⟩) :
    sampleIndex p 0 = 0 := by
  have h := (sampleIndex_eq_iff hp le_rfl zero_lt_one ⟨0, hp.pos⟩).mpr
  refine h ⟨by simp [cumProb_zero], ?_⟩
  rw [cumProb_succ, cumProb_zero, zero_add]
  exact h0

/-- Edge case: a zero-probability bin is skipped for every `u ∈ [0, 1)`. -/
theorem sampleIndex_skips_zero {V : Nat} {p : Fin V → ℝ} (hp : IsProbDist p)
    {u : ℝ} (hu0 : 0 ≤ u) (hu1 : u < 1) {i : Fin V} (hzero : p i = 0) :
    sampleIndex p u ≠ i.val := by
  intro heq
  have hmem : u ∈ selectingSet p i := ⟨hu0, hu1, heq⟩
  rw [selectingSet_eq_empty_of_zero hp hzero] at hmem
  exact hmem

/-- Edge case: at exact boundary `u = cumProb p i`, any positive-mass bin `i`
is selected (the half-open interval is closed on the left). -/
theorem sampleIndex_at_boundary {V : Nat} {p : Fin V → ℝ} (hp : IsProbDist p)
    (i : Fin V) (hpos : 0 < p i) :
    sampleIndex p (cumProb p i.val) = i.val := by
  have hu0 : 0 ≤ cumProb p i.val := cumProb_nonneg hp.1 i.val
  have hu1 : cumProb p i.val < 1 := by
    have hsucc := cumProb_succ p i
    have hle := cumProb_le_one hp (i.val + 1)
    linarith
  refine (sampleIndex_eq_iff hp hu0 hu1 i).mpr ⟨le_rfl, ?_⟩
  rw [cumProb_succ]
  linarith

/-- Prefix count of bins strictly below `m` whose inclusive cumulative
probability is at most `u`: `countCdfLePrefix p u 0 = 0`, each step `j` adds 1
iff `cumProb p (j + 1) ≤ u`, and `countCdfLePrefix p u V = countCdfLe p u`. -/
noncomputable def countCdfLePrefix {V : Nat} (p : Fin V → ℝ) (u : ℝ) (m : Nat) : Nat :=
  open Classical in
  (univ.filter fun j : Fin V => j.val < m ∧ cumProb p (j.val + 1) ≤ u).card

theorem countCdfLePrefix_zero {V : Nat} (p : Fin V → ℝ) (u : ℝ) :
    countCdfLePrefix p u 0 = 0 := by
  classical
  simp [countCdfLePrefix]

theorem countCdfLePrefix_succ {V : Nat} (p : Fin V → ℝ) (u : ℝ) (i : Fin V) :
    countCdfLePrefix p u (i.val + 1) =
      if cumProb p (i.val + 1) ≤ u then countCdfLePrefix p u i.val + 1
      else countCdfLePrefix p u i.val := by
  classical
  unfold countCdfLePrefix
  split_ifs with hle
  · have hset : (univ.filter fun j : Fin V => j.val < i.val + 1 ∧ cumProb p (j.val + 1) ≤ u) =
        insert i (univ.filter fun j : Fin V => j.val < i.val ∧ cumProb p (j.val + 1) ≤ u) := by
      ext j
      simp only [mem_filter, mem_univ, true_and, mem_insert, Fin.ext_iff]
      constructor
      · intro ⟨hj, hcj⟩
        rcases Nat.lt_or_eq_of_le (Nat.lt_succ_iff.mp hj) with hlt | heq
        · exact Or.inr ⟨hlt, hcj⟩
        · exact Or.inl heq
      · rintro (heq | ⟨hlt, hcj⟩)
        · rw [heq]; exact ⟨Nat.lt_succ_self _, hle⟩
        · exact ⟨Nat.lt_succ_of_lt hlt, hcj⟩
    have hni : i ∉ univ.filter (fun j : Fin V => j.val < i.val ∧ cumProb p (j.val + 1) ≤ u) := by
      simp
    rw [hset, card_insert_of_notMem hni]
  · congr 1
    ext j
    simp only [mem_filter, mem_univ, true_and]
    constructor
    · intro ⟨hj, hcj⟩
      rcases Nat.lt_or_eq_of_le (Nat.lt_succ_iff.mp hj) with hlt | heq
      · exact ⟨hlt, hcj⟩
      · have hji : j = i := Fin.ext heq
        subst hji
        exact (hle hcj).elim
    · intro ⟨hlt, hcj⟩
      exact ⟨Nat.lt_succ_of_lt hlt, hcj⟩

theorem countCdfLePrefix_full {V : Nat} (p : Fin V → ℝ) (u : ℝ) :
    countCdfLePrefix p u V = countCdfLe p u := by
  classical
  unfold countCdfLePrefix countCdfLe
  congr 1
  ext j
  simp

theorem countCdfLePrefix_le {V : Nat} (p : Fin V → ℝ) (u : ℝ) (m : Nat) :
    countCdfLePrefix p u m ≤ V := by
  classical
  unfold countCdfLePrefix
  calc
    (univ.filter fun j : Fin V => j.val < m ∧ cumProb p (j.val + 1) ≤ u).card
      ≤ (univ : Finset (Fin V)).card := card_filter_le _ _
    _ = V := by simp

#axiomsClean existsUnique_inverseCDFSample
#axiomsClean sampleIndex_eq_iff
#axiomsClean sampleIndex_eq_countCdfLe
#axiomsClean countCdfLePrefix_succ
#axiomsClean countCdfLePrefix_full
#axiomsClean selectingSet_eq_Ico
#axiomsClean selectingInterval_length
#axiomsClean selectingSet_volume
#axiomsClean selectingSet_eq_empty_of_zero
#axiomsClean iUnion_selectingSet

end VeriTile.Bench.NanoGPT.Generate.Sample
