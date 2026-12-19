import VeriTile.Dist.Spec.RankTensor
import VeriTile.Dist.Meta.PrintTrustAssumptions
import Mathlib.Analysis.Complex.Exponential
import Mathlib.Algebra.BigOperators.Ring.Finset

/-!
# Attention Chunk Merge Specification (S7.5)

Exact-real (`ℝ`) specification and theorems for merging query-row attention
partial results across key chunks (FlashAttention / Ring-Attention style).
Every declaration in this module is currently `UNSIGNED. Owner: S7.5.` and
remains unsigned until a ledger kernel cites it.

Arithmetic: all values and softmax denominators are exact real numbers (`ℝ`).
No floating-point type or rounding claim appears in this module.
-/

namespace VeriTile.Dist

open scoped BigOperators

/-- UNSIGNED. Owner: S7.5. The attention result of one query row over one
chunk of keys: `weight` is the softmax denominator, the sum of the
exponentiated scores of the chunk; `out` is the output row, the average of the
chunk's values with these weights. -/
structure AttentionPartial (ι : Type) where
  weight : ℝ
  out : ι → ℝ

/-- UNSIGNED. Owner: S7.5. Extensionality for `AttentionPartial`. -/
@[ext]
theorem AttentionPartial.ext {ι : Type} {a b : AttentionPartial ι}
    (hw : a.weight = b.weight) (ho : ∀ j, a.out j = b.out j) : a = b := by
  cases a
  cases b
  simp only [mk.injEq]
  exact ⟨hw, funext ho⟩

/-- UNSIGNED. Owner: S7.5. The merge of the partial results of
`numChunks` chunks: the denominators are added, and the outputs are averaged
with the denominators as weights. Both sums use the tree `order`. Claims about
all chunks use `order.Covers`. A zero total denominator gives zero coordinates
under the total division on exact reals. -/
noncomputable def attentionMerge {numChunks : Nat} {ι : Type}
    (order : ReduceOrder (Fin numChunks)) (parts : Fin numChunks → AttentionPartial ι) :
    AttentionPartial ι where
  weight := order.eval fun c => (parts c).weight
  out := fun d =>
    (order.eval fun c => (parts c).weight * (parts c).out d) /
      order.eval fun c => (parts c).weight

/-- UNSIGNED. Owner: S7.5. Compute one chunk from the query row's unnormalized scores and
value rows. The same tree selects and orders keys in both reductions. The empty
tree has zero mass and returns zero in every coordinate by exact-real division. -/
noncomputable def AttentionPartial.ofScores {key ι : Type} (keys : ReduceOrder key)
    (score : key → ℝ) (value : key → ι → ℝ) : AttentionPartial ι :=
  let mass := keys.eval (fun k => Real.exp (score k))
  ⟨mass, fun j => keys.eval (fun k => Real.exp (score k) * value k j) / mass⟩

private theorem expMass {key : Type} (keys : ReduceOrder key) (score : key → ℝ) :
    0 ≤ keys.eval (fun k => Real.exp (score k)) ∧
      (keys.eval (fun k => Real.exp (score k)) = 0 → keys.leaves = []) := by
  induction keys with
  | zero => exact ⟨le_rfl, fun _ => rfl⟩
  | input k => exact ⟨(Real.exp_pos _).le, fun h => False.elim ((Real.exp_pos _).ne' h)⟩
  | add l r hl hr =>
    refine ⟨add_nonneg hl.1 hr.1, ?_⟩
    intro zero
    change l.eval _ + r.eval _ = 0 at zero
    obtain ⟨a, b⟩ := (add_eq_zero_iff_of_nonneg hl.1 hr.1).mp zero
    simp [ReduceOrder.leaves, hl.2 a, hr.2 b]

private theorem reduceOrder_eval_mul_left {key : Type} (keys : ReduceOrder key)
    (c : ℝ) (f : key → ℝ) :
    keys.eval (fun k => c * f k) = c * keys.eval f := by
  induction keys with
  | zero => simp [ReduceOrder.eval]
  | input k => rfl
  | add l r ihl ihr => simp [ReduceOrder.eval, ihl, ihr, mul_add]

/-- UNSIGNED. Owner: S7.5. Recover the unnormalized numerator even for an empty chunk. -/
theorem AttentionPartial.ofScores_mass_out {key ι : Type} (keys : ReduceOrder key)
    (score : key → ℝ) (value : key → ι → ℝ) (j : ι) :
    (ofScores keys score value).weight * (ofScores keys score value).out j =
      keys.eval (fun k => Real.exp (score k) * value k j) := by
  unfold ofScores
  dsimp only
  by_cases h : keys.eval (fun k => Real.exp (score k)) = 0
  · rw [h, zero_mul, ReduceOrder.eval_eq_sum_leaves, (expMass keys score).2 h]
    simp
  · exact mul_div_cancel₀ _ h

/-- UNSIGNED. Owner: S7.5. Every score-computed chunk has non-negative softmax denominator. -/
theorem AttentionPartial.ofScores_weight_nonneg {key ι : Type} (keys : ReduceOrder key)
    (score : key → ℝ) (value : key → ι → ℝ) :
    0 ≤ (ofScores keys score value).weight :=
  (expMass keys score).1

/-- UNSIGNED. Owner: S7.5. Any chunk whose key tree has at least one leaf has strictly
positive softmax denominator over exact reals `ℝ`. -/
theorem AttentionPartial.ofScores_pos_weight {key ι : Type} (keys : ReduceOrder key)
    (score : key → ℝ) (value : key → ι → ℝ) (hne : keys.leaves ≠ []) :
    0 < (ofScores keys score value).weight := by
  have h := expMass keys score
  exact lt_of_le_of_ne h.1 (fun heq => hne (h.2 heq.symm))

/-- UNSIGNED. Owner: S7.5. A merge of actual query chunks recovers the exact numerator and
denominator across all selected keys, with both levels of reduction explicit. -/
theorem attentionMerge_ofScores {n : Nat} {key ι : Type} (order : ReduceOrder (Fin n))
    (keys : Fin n → ReduceOrder key) (scores : Fin n → key → ℝ) (values : Fin n → key → ι → ℝ) :
    let parts := fun c => AttentionPartial.ofScores (keys c) (scores c) (values c)
    (attentionMerge order parts).weight = order.eval (fun c => (keys c).eval (fun k => Real.exp (scores c k))) ∧
    ∀ j, (attentionMerge order parts).out j =
      order.eval (fun c => (keys c).eval (fun k => Real.exp (scores c k) * values c k j)) /
      order.eval (fun c => (keys c).eval (fun k => Real.exp (scores c k))) := by
  refine ⟨rfl, ?_⟩
  intro j
  simp only [attentionMerge, AttentionPartial.ofScores_mass_out]
  rfl

/-- UNSIGNED. Owner: S7.5. An all-chunk claim must cover every chunk exactly once. Under
that condition the observable denominator and output have the finite-sum form. -/
theorem attentionMerge_of_covers {n : Nat} {ι : Type} (order : ReduceOrder (Fin n))
    (parts : Fin n → AttentionPartial ι) (covers : order.Covers) :
    (attentionMerge order parts).weight = ∑ c, (parts c).weight ∧
    ∀ j, (attentionMerge order parts).out j = (∑ c, (parts c).weight * (parts c).out j) / ∑ c, (parts c).weight := by
  refine ⟨ReduceOrder.eval_eq_sum_of_covers _ covers, fun j => ?_⟩
  simp only [attentionMerge, ReduceOrder.eval_eq_sum_of_covers _ covers]

/-- UNSIGNED. Owner: S7.5. Over exact reals `ℝ`, merging `n` score-computed chunks
with a covering tree yields the finite sum of chunk denominators and the weighted
ratio of chunk numerators. -/
theorem attentionMerge_ofScores_covers {n : Nat} {key ι : Type} (order : ReduceOrder (Fin n))
    (keys : Fin n → ReduceOrder key) (scores : Fin n → key → ℝ) (values : Fin n → key → ι → ℝ)
    (covers : order.Covers) :
    let parts := fun c => AttentionPartial.ofScores (keys c) (scores c) (values c)
    (attentionMerge order parts).weight =
      ∑ c, (keys c).eval (fun k => Real.exp (scores c k)) ∧
    ∀ j, (attentionMerge order parts).out j =
      (∑ c, (keys c).eval (fun k => Real.exp (scores c k) * values c k j)) /
      ∑ c, (keys c).eval (fun k => Real.exp (scores c k)) := by
  have h := attentionMerge_ofScores order keys scores values
  refine ⟨?_, fun j => ?_⟩
  · rw [h.1, ReduceOrder.eval_eq_sum_of_covers _ covers]
  · rw [h.2 j, ReduceOrder.eval_eq_sum_of_covers _ covers, ReduceOrder.eval_eq_sum_of_covers _ covers]

/-- UNSIGNED. Owner: S7.5. Partition equivalence over exact reals `ℝ`: if `n` chunks
partition a finite key set `K` into pairwise-disjoint subsets whose union is `Finset.univ`,
each chunk's tree covers its subset, and the merge tree covers all `n` chunks, then merging
the chunk partials equals `AttentionPartial.ofScores` over any full covering tree of `K`.
Exact real arithmetic only; no floating-point rounding claim is made. -/
theorem attentionMerge_partition_eq_full {n : Nat} {K ι : Type} [Fintype K] [DecidableEq K]
    (order : ReduceOrder (Fin n)) (fullKeys : ReduceOrder K)
    (partition : Fin n → Finset K) (keys : Fin n → ReduceOrder K)
    (score : K → ℝ) (value : K → ι → ℝ)
    (horder : order.Covers)
    (hfull : fullKeys.Covers)
    (hkeys : ∀ c, (keys c).CoversOn (partition c))
    (hdisj : ∀ c₁ c₂, c₁ ≠ c₂ → Disjoint (partition c₁) (partition c₂))
    (hunion : Finset.univ.biUnion partition = Finset.univ) :
    attentionMerge order (fun c => AttentionPartial.ofScores (keys c) score value) =
      AttentionPartial.ofScores fullKeys score value := by
  have sum_eq : ∀ f : K → ℝ, ∑ c, (keys c).eval f = fullKeys.eval f := by
    intro f
    calc
      ∑ c, (keys c).eval f
          = ∑ c, ∑ k ∈ partition c, f k :=
            Finset.sum_congr rfl fun c _ => ReduceOrder.eval_eq_sum_of_coversOn f (hkeys c)
      _ = ∑ k ∈ Finset.univ.biUnion partition, f k :=
            (Finset.sum_biUnion fun c₁ _ c₂ _ hne => hdisj c₁ c₂ hne).symm
      _ = ∑ k, f k := by rw [hunion]
      _ = fullKeys.eval f := (ReduceOrder.eval_eq_sum_of_covers f hfull).symm
  have hm := attentionMerge_ofScores_covers order keys (fun _ => score) (fun _ => value) horder
  refine AttentionPartial.ext ?_ ?_
  · rw [hm.1, sum_eq]
    rfl
  · intro j
    rw [hm.2 j, sum_eq, sum_eq]
    rfl

/-- UNSIGNED. Owner: S7.5. Explicit positive-mass corollary: under a covering merge tree,
if every chunk has non-negative weight and at least one chunk has strictly positive weight,
the merged denominator is strictly positive. -/
theorem attentionMerge_pos_weight {n : Nat} {ι : Type} (order : ReduceOrder (Fin n))
    (parts : Fin n → AttentionPartial ι) (covers : order.Covers)
    (hnonneg : ∀ c, 0 ≤ (parts c).weight)
    (hpos : ∃ c₀, 0 < (parts c₀).weight) :
    0 < (attentionMerge order parts).weight := by
  rw [(attentionMerge_of_covers order parts covers).1]
  obtain ⟨c₀, hc₀⟩ := hpos
  exact Finset.sum_pos' (fun c _ => hnonneg c) ⟨c₀, Finset.mem_univ c₀, hc₀⟩

/-- UNSIGNED. Owner: S7.5. Under a covering merge tree with non-negative chunk weights
and at least one strictly positive chunk weight, the per-chunk normalized merge weights
sum to `1` over exact reals `ℝ`. -/
theorem attentionMerge_weights_sum_one {n : Nat} {ι : Type} (order : ReduceOrder (Fin n))
    (parts : Fin n → AttentionPartial ι) (covers : order.Covers)
    (hnonneg : ∀ c, 0 ≤ (parts c).weight)
    (hpos : ∃ c₀, 0 < (parts c₀).weight) :
    ∑ c, (parts c).weight / (attentionMerge order parts).weight = 1 := by
  have hWpos : 0 < (attentionMerge order parts).weight :=
    attentionMerge_pos_weight order parts covers hnonneg hpos
  rw [← Finset.sum_div, ← (attentionMerge_of_covers order parts covers).1]
  exact div_self hWpos.ne'

/-- UNSIGNED. Owner: S7.5. Reassociation invariance over exact reals `ℝ`: any two covering
merge trees over the same chunk partials yield identical merged `AttentionPartial` values
(both `weight` and `out`). Exact real arithmetic only; no IEEE floating-point rounding
invariance is claimed. -/
theorem attentionMerge_reassociate {n : Nat} {ι : Type}
    (order₁ order₂ : ReduceOrder (Fin n)) (parts : Fin n → AttentionPartial ι)
    (covers₁ : order₁.Covers) (covers₂ : order₂.Covers) :
    attentionMerge order₁ parts = attentionMerge order₂ parts := by
  have h₁ := attentionMerge_of_covers order₁ parts covers₁
  have h₂ := attentionMerge_of_covers order₂ parts covers₂
  exact AttentionPartial.ext (h₁.1.trans h₂.1.symm) (fun j => (h₁.2 j).trans (h₂.2 j).symm)

/-- UNSIGNED. Owner: S7.5. Online-softmax max-shift invariance for a single chunk over
exact reals `ℝ`: subtracting a uniform shift `m` from all scores scales `.weight` by
`Real.exp (-m)` and preserves `.out`. -/
theorem AttentionPartial.ofScores_shift {key ι : Type} (keys : ReduceOrder key)
    (score : key → ℝ) (value : key → ι → ℝ) (m : ℝ) :
    (ofScores keys (fun k => score k - m) value).weight =
      Real.exp (-m) * (ofScores keys score value).weight ∧
    (ofScores keys (fun k => score k - m) value).out =
      (ofScores keys score value).out := by
  have hexp : ∀ k, Real.exp (score k - m) = Real.exp (-m) * Real.exp (score k) := by
    intro k
    rw [sub_eq_add_neg, add_comm, Real.exp_add]
  have hmass :
      keys.eval (fun k => Real.exp (score k - m)) =
        Real.exp (-m) * keys.eval (fun k => Real.exp (score k)) := by
    have hfun : (fun k => Real.exp (score k - m)) = (fun k => Real.exp (-m) * Real.exp (score k)) :=
      funext hexp
    rw [hfun, reduceOrder_eval_mul_left]
  refine ⟨hmass, ?_⟩
  funext j
  have hnum :
      keys.eval (fun k => Real.exp (score k - m) * value k j) =
        Real.exp (-m) * keys.eval (fun k => Real.exp (score k) * value k j) := by
    have hfun :
        (fun k => Real.exp (score k - m) * value k j) =
          (fun k => Real.exp (-m) * (Real.exp (score k) * value k j)) := by
      funext k
      rw [hexp k, mul_assoc]
    rw [hfun, reduceOrder_eval_mul_left]
  simp only [ofScores]
  rw [hnum, hmass]
  exact mul_div_mul_left _ _ (Real.exp_pos (-m)).ne'

/-- UNSIGNED. Owner: S7.5. Online-softmax max-shift invariance across a chunk merge over
exact reals `ℝ`: subtracting a uniform constant `m` from all scores across every chunk
scales the merged `.weight` by `Real.exp (-m)` and preserves the merged `.out`. Exact
real arithmetic only; no floating-point rounding claim is made. -/
theorem attentionMerge_scale_invariant {n : Nat} {key ι : Type}
    (order : ReduceOrder (Fin n)) (keys : Fin n → ReduceOrder key)
    (scores : Fin n → key → ℝ) (values : Fin n → key → ι → ℝ) (m : ℝ) :
    let orig := fun c => AttentionPartial.ofScores (keys c) (scores c) (values c)
    let shifted := fun c => AttentionPartial.ofScores (keys c) (fun k => scores c k - m) (values c)
    (attentionMerge order shifted).weight = Real.exp (-m) * (attentionMerge order orig).weight ∧
    (attentionMerge order shifted).out = (attentionMerge order orig).out := by
  dsimp only
  have hw :
      (fun c => (AttentionPartial.ofScores (keys c) (fun k => scores c k - m) (values c)).weight) =
        (fun c => Real.exp (-m) * (AttentionPartial.ofScores (keys c) (scores c) (values c)).weight) :=
    funext fun c => (AttentionPartial.ofScores_shift (keys c) (scores c) (values c) m).1
  have hmass :
      (attentionMerge order
          (fun c => AttentionPartial.ofScores (keys c) (fun k => scores c k - m) (values c))).weight =
        Real.exp (-m) *
          (attentionMerge order (fun c => AttentionPartial.ofScores (keys c) (scores c) (values c))).weight := by
    simp only [attentionMerge, hw, reduceOrder_eval_mul_left]
  refine ⟨hmass, ?_⟩
  funext j
  have hnum_fun :
      (fun c =>
          (AttentionPartial.ofScores (keys c) (fun k => scores c k - m) (values c)).weight *
            (AttentionPartial.ofScores (keys c) (fun k => scores c k - m) (values c)).out j) =
        (fun c =>
          Real.exp (-m) *
            ((AttentionPartial.ofScores (keys c) (scores c) (values c)).weight *
              (AttentionPartial.ofScores (keys c) (scores c) (values c)).out j)) := by
    funext c
    have hshift := AttentionPartial.ofScores_shift (keys c) (scores c) (values c) m
    rw [hshift.1, hshift.2, mul_assoc]
  simp only [attentionMerge]
  rw [hnum_fun, hw, reduceOrder_eval_mul_left, reduceOrder_eval_mul_left]
  exact mul_div_mul_left _ _ (Real.exp_pos (-m)).ne'

namespace S75Examples

/-- One chunk contributes two zero-score keys valued 3 and 9; the other
contributes one key valued 18. The three keys have equal mass. -/
theorem chunk_readback :
    let ks : Fin 2 → ReduceOrder (Fin 2) := fun c =>
      if c = 0 then .add (.input 0) (.input 1) else .input 0
    let values : Fin 2 → Fin 2 → Unit → ℝ := fun c k _ =>
      if c = 0 then (if k = 0 then 3 else 9) else 18
    let merged := attentionMerge (.add (.input 1) (.input 0))
      (fun c => AttentionPartial.ofScores (ks c) (fun _ => 0) (values c))
    merged.weight = 3 ∧ merged.out () = 10 := by
  norm_num [attentionMerge, AttentionPartial.ofScores, ReduceOrder.eval]

theorem empty_merge : (attentionMerge (.zero : ReduceOrder (Fin 0))
    (fun c => Fin.elim0 c : Fin 0 → AttentionPartial Unit)).out () = 0 := by
  simp [attentionMerge, ReduceOrder.eval]

end S75Examples

#axiomsClean AttentionPartial.ofScores_mass_out
/--
info: Trust assumptions used by AttentionPartial.ofScores_mass_out:
  none
-/
#guard_msgs in
#print_trust_assumptions AttentionPartial.ofScores_mass_out

#axiomsClean AttentionPartial.ofScores_weight_nonneg
/--
info: Trust assumptions used by AttentionPartial.ofScores_weight_nonneg:
  none
-/
#guard_msgs in
#print_trust_assumptions AttentionPartial.ofScores_weight_nonneg

#axiomsClean AttentionPartial.ofScores_pos_weight
/--
info: Trust assumptions used by AttentionPartial.ofScores_pos_weight:
  none
-/
#guard_msgs in
#print_trust_assumptions AttentionPartial.ofScores_pos_weight

#axiomsClean AttentionPartial.ofScores_shift
/--
info: Trust assumptions used by AttentionPartial.ofScores_shift:
  none
-/
#guard_msgs in
#print_trust_assumptions AttentionPartial.ofScores_shift

#axiomsClean attentionMerge_ofScores
/--
info: Trust assumptions used by attentionMerge_ofScores:
  none
-/
#guard_msgs in
#print_trust_assumptions attentionMerge_ofScores

#axiomsClean attentionMerge_of_covers
/--
info: Trust assumptions used by attentionMerge_of_covers:
  none
-/
#guard_msgs in
#print_trust_assumptions attentionMerge_of_covers

#axiomsClean attentionMerge_ofScores_covers
/--
info: Trust assumptions used by attentionMerge_ofScores_covers:
  none
-/
#guard_msgs in
#print_trust_assumptions attentionMerge_ofScores_covers

#axiomsClean attentionMerge_partition_eq_full
/--
info: Trust assumptions used by attentionMerge_partition_eq_full:
  none
-/
#guard_msgs in
#print_trust_assumptions attentionMerge_partition_eq_full

#axiomsClean attentionMerge_pos_weight
/--
info: Trust assumptions used by attentionMerge_pos_weight:
  none
-/
#guard_msgs in
#print_trust_assumptions attentionMerge_pos_weight

#axiomsClean attentionMerge_weights_sum_one
/--
info: Trust assumptions used by attentionMerge_weights_sum_one:
  none
-/
#guard_msgs in
#print_trust_assumptions attentionMerge_weights_sum_one

#axiomsClean attentionMerge_reassociate
/--
info: Trust assumptions used by attentionMerge_reassociate:
  none
-/
#guard_msgs in
#print_trust_assumptions attentionMerge_reassociate

#axiomsClean attentionMerge_scale_invariant
/--
info: Trust assumptions used by attentionMerge_scale_invariant:
  none
-/
#guard_msgs in
#print_trust_assumptions attentionMerge_scale_invariant

#axiomsClean S75Examples.chunk_readback
/--
info: Trust assumptions used by S75Examples.chunk_readback:
  none
-/
#guard_msgs in
#print_trust_assumptions S75Examples.chunk_readback

#axiomsClean S75Examples.empty_merge
/--
info: Trust assumptions used by S75Examples.empty_merge:
  none
-/
#guard_msgs in
#print_trust_assumptions S75Examples.empty_merge

end VeriTile.Dist
