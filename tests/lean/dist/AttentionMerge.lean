import VeriTile.Dist.Spec.AttentionMerge
import Mathlib.Analysis.SpecialFunctions.Log.Basic

/-!
Public client tests for `VeriTile.Dist.Spec.AttentionMerge` (S7.5).

Every positive witness and negative example is a closed zero-binder theorem on
genuinely asymmetric concrete inputs (distinct scores `0`, `Real.log 2`,
`Real.log 5` giving weights `1`, `2`, `5`, distinct 2-coordinate value vectors
in `Fin 2 → ℝ`, and distinct chunk sizes/orders), audited with `#axiomsClean`
and `#print_trust_assumptions`.
-/

namespace VeriTile.Tests.Dist.AttentionMerge

open VeriTile.Dist
open scoped BigOperators

noncomputable section

/-- Asymmetric scores on 3 keys: `exp(0) = 1`, `exp(log 2) = 2`, `exp(log 5) = 5`. -/
private def score3 : Fin 3 → ℝ
  | ⟨0, _⟩ => 0
  | ⟨1, _⟩ => Real.log 2
  | ⟨2, _⟩ => Real.log 5

/-- Asymmetric 2D value rows on 3 keys:
- key 0 (weight 1): `(3, 10)`
- key 1 (weight 2): `(9, 25)`
- key 2 (weight 5): `(15, 4)`
Chunk 0 = `{0, 1}` has weight `3`, numerator `(21, 60)`, output `(7, 20)`.
Chunk 1 = `{2}` has weight `5`, numerator `(75, 20)`, output `(15, 4)`.
Merged result has weight `8`, numerator `(96, 80)`, output `(12, 10)`. -/
private def value3 : Fin 3 → Fin 2 → ℝ
  | ⟨0, _⟩, ⟨0, _⟩ => 3
  | ⟨0, _⟩, ⟨1, _⟩ => 10
  | ⟨1, _⟩, ⟨0, _⟩ => 9
  | ⟨1, _⟩, ⟨1, _⟩ => 25
  | ⟨2, _⟩, ⟨0, _⟩ => 15
  | ⟨2, _⟩, ⟨1, _⟩ => 4

private def partition2 : Fin 2 → Finset (Fin 3)
  | ⟨0, _⟩ => {0, 1}
  | ⟨1, _⟩ => {2}

private def chunkKeys2 : Fin 2 → ReduceOrder (Fin 3)
  | ⟨0, _⟩ => .add (.input 0) (.input 1)
  | ⟨1, _⟩ => .input 2

private def mergeOrderRev2 : ReduceOrder (Fin 2) :=
  .add (.input 1) (.input 0)

private def fullKeys3 : ReduceOrder (Fin 3) :=
  .add (.add (.input 2) (.input 0)) (.input 1)

private def partsFromScores2 : Fin 2 → AttentionPartial (Fin 2) :=
  fun c => AttentionPartial.ofScores (chunkKeys2 c) score3 value3

private def explicitParts2 : Fin 2 → AttentionPartial (Fin 2)
  | ⟨0, _⟩ => ⟨3, fun j => if j = 0 then 7 else 20⟩
  | ⟨1, _⟩ => ⟨5, fun j => if j = 0 then 15 else 4⟩

private def explicitParts3 : Fin 3 → AttentionPartial (Fin 2)
  | ⟨0, _⟩ => ⟨1, fun j => if j = 0 then 3 else 10⟩
  | ⟨1, _⟩ => ⟨2, fun j => if j = 0 then 9 else 25⟩
  | ⟨2, _⟩ => ⟨5, fun j => if j = 0 then 15 else 4⟩

private def reassocLeft3 : ReduceOrder (Fin 3) :=
  .add (.add (.input 0) (.input 1)) (.input 2)

private def reassocRightRev3 : ReduceOrder (Fin 3) :=
  .add (.input 2) (.add (.input 1) (.input 0))

private theorem exp_score3_0 : Real.exp (score3 0) = 1 := by
  simp [score3]

private theorem exp_score3_1 : Real.exp (score3 1) = 2 := by
  simpa [score3] using Real.exp_log (by norm_num : (0 : ℝ) < 2)

private theorem exp_score3_2 : Real.exp (score3 2) = 5 := by
  simpa [score3] using Real.exp_log (by norm_num : (0 : ℝ) < 5)

private theorem sum_fin2 (f : Fin 2 → ℝ) : ∑ c : Fin 2, f c = f 0 + f 1 := by
  rw [show (Finset.univ : Finset (Fin 2)) = {0, 1} from by decide,
    Finset.sum_pair (by decide)]

/-- Closed witness for `AttentionPartial.ofScores` and `AttentionPartial.ofScores_mass_out`
on chunk 0 (keys `0` and `1` with distinct weights `1` and `2` and 2D outputs `(3, 10)` and `(9, 25)`). -/
theorem ofScores_mass_out_witness :
    let p0 := AttentionPartial.ofScores (chunkKeys2 0) score3 value3
    p0.weight = 3 ∧
    p0.out 0 = 7 ∧
    p0.out 1 = 20 ∧
    p0.weight * p0.out 0 = 21 ∧
    p0.weight * p0.out 1 = 60 := by
  dsimp only
  have hm0 := AttentionPartial.ofScores_mass_out (chunkKeys2 0) score3 value3 0
  have hm1 := AttentionPartial.ofScores_mass_out (chunkKeys2 0) score3 value3 1
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · simp [AttentionPartial.ofScores, chunkKeys2, ReduceOrder.eval, exp_score3_0, exp_score3_1]
    norm_num
  · simp [AttentionPartial.ofScores, chunkKeys2, ReduceOrder.eval, exp_score3_0, exp_score3_1, value3]
    norm_num
  · simp [AttentionPartial.ofScores, chunkKeys2, ReduceOrder.eval, exp_score3_0, exp_score3_1, value3]
    norm_num
  · rw [hm0]
    simp only [chunkKeys2, ReduceOrder.eval, exp_score3_0, exp_score3_1, value3]
    norm_num
  · rw [hm1]
    simp only [chunkKeys2, ReduceOrder.eval, exp_score3_0, exp_score3_1, value3]
    norm_num

/-- Closed witness for `attentionMerge` and `attentionMerge_ofScores` across two asymmetric
score-computed chunks merged in reversed order `(1, 0)`. -/
theorem attentionMerge_ofScores_witness :
    let merged := attentionMerge mergeOrderRev2 partsFromScores2
    merged.weight = 8 ∧ merged.out 0 = 12 ∧ merged.out 1 = 10 := by
  dsimp only
  have h := attentionMerge_ofScores mergeOrderRev2 chunkKeys2 (fun _ => score3) (fun _ => value3)
  dsimp only at h
  refine ⟨?_, ?_, ?_⟩
  · change (attentionMerge mergeOrderRev2
      (fun c => AttentionPartial.ofScores (chunkKeys2 c) score3 value3)).weight = 8
    rw [h.1]
    simp only [mergeOrderRev2, chunkKeys2, ReduceOrder.eval, exp_score3_0, exp_score3_1, exp_score3_2]
    norm_num
  · change (attentionMerge mergeOrderRev2
      (fun c => AttentionPartial.ofScores (chunkKeys2 c) score3 value3)).out 0 = 12
    rw [h.2 0]
    simp only [mergeOrderRev2, chunkKeys2, ReduceOrder.eval, exp_score3_0, exp_score3_1, exp_score3_2, value3]
    norm_num
  · change (attentionMerge mergeOrderRev2
      (fun c => AttentionPartial.ofScores (chunkKeys2 c) score3 value3)).out 1 = 10
    rw [h.2 1]
    simp only [mergeOrderRev2, chunkKeys2, ReduceOrder.eval, exp_score3_0, exp_score3_1, exp_score3_2, value3]
    norm_num

/-- Closed witness for `attentionMerge_of_covers` on explicit asymmetric chunk partials
`(3, (7, 20))` and `(5, (15, 4))`. -/
theorem attentionMerge_of_covers_witness :
    let merged := attentionMerge mergeOrderRev2 explicitParts2
    merged.weight = 8 ∧ merged.out 0 = 12 ∧ merged.out 1 = 10 := by
  dsimp only
  have hcov : mergeOrderRev2.Covers := by decide
  have h := attentionMerge_of_covers mergeOrderRev2 explicitParts2 hcov
  refine ⟨?_, ?_, ?_⟩
  · rw [h.1, sum_fin2]
    simp [explicitParts2]
    norm_num
  · rw [h.2 0, sum_fin2, sum_fin2]
    simp [explicitParts2]
    norm_num
  · rw [h.2 1, sum_fin2, sum_fin2]
    simp [explicitParts2]
    norm_num

/-- Closed witness for `attentionMerge_ofScores_covers` on two asymmetric score-computed chunks. -/
theorem attentionMerge_ofScores_covers_witness :
    let merged := attentionMerge mergeOrderRev2 partsFromScores2
    merged.weight = 8 ∧ merged.out 0 = 12 ∧ merged.out 1 = 10 := by
  dsimp only
  have hcov : mergeOrderRev2.Covers := by decide
  have h := attentionMerge_ofScores_covers mergeOrderRev2 chunkKeys2
    (fun _ => score3) (fun _ => value3) hcov
  dsimp only at h
  refine ⟨?_, ?_, ?_⟩
  · change (attentionMerge mergeOrderRev2
      (fun c => AttentionPartial.ofScores (chunkKeys2 c) score3 value3)).weight = 8
    rw [h.1, sum_fin2]
    simp only [chunkKeys2, ReduceOrder.eval, exp_score3_0, exp_score3_1, exp_score3_2]
    norm_num
  · change (attentionMerge mergeOrderRev2
      (fun c => AttentionPartial.ofScores (chunkKeys2 c) score3 value3)).out 0 = 12
    rw [h.2 0, sum_fin2, sum_fin2]
    simp only [chunkKeys2, ReduceOrder.eval, exp_score3_0, exp_score3_1, exp_score3_2, value3]
    norm_num
  · change (attentionMerge mergeOrderRev2
      (fun c => AttentionPartial.ofScores (chunkKeys2 c) score3 value3)).out 1 = 10
    rw [h.2 1, sum_fin2, sum_fin2]
    simp only [chunkKeys2, ReduceOrder.eval, exp_score3_0, exp_score3_1, exp_score3_2, value3]
    norm_num

/-- Closed witness for `attentionMerge_partition_eq_full`: merging chunks `{0, 1}` and `{2}`
equals `AttentionPartial.ofScores` over a differently ordered full covering tree of `Fin 3`,
with concrete readback `(weight = 8, out 0 = 12, out 1 = 10)`. -/
theorem attentionMerge_partition_eq_full_witness :
    let merged := attentionMerge mergeOrderRev2 partsFromScores2
    let fullRes := AttentionPartial.ofScores fullKeys3 score3 value3
    merged = fullRes ∧ fullRes.weight = 8 ∧ fullRes.out 0 = 12 ∧ fullRes.out 1 = 10 := by
  dsimp only
  have heq :
      attentionMerge mergeOrderRev2 partsFromScores2 =
        AttentionPartial.ofScores fullKeys3 score3 value3 :=
    attentionMerge_partition_eq_full mergeOrderRev2 fullKeys3 partition2 chunkKeys2 score3 value3
      (by decide)
      (by decide)
      (by
        intro c
        fin_cases c <;> decide)
      (by
        intro c₁ c₂ hne
        fin_cases c₁ <;> fin_cases c₂
        · exact absurd rfl hne
        · decide
        · decide
        · exact absurd rfl hne)
      (by decide)
  have hm := attentionMerge_ofScores_witness
  refine ⟨heq, ?_, ?_, ?_⟩
  · rw [← heq]; exact hm.1
  · rw [← heq]; exact hm.2.1
  · rw [← heq]; exact hm.2.2

/-- Closed witness for `AttentionPartial.ofScores_pos_weight`, `attentionMerge_pos_weight`,
and `attentionMerge_weights_sum_one`: strictly positive mass and normalized chunk weights
summing to `1`. -/
theorem attentionMerge_pos_weight_witness :
    let merged := attentionMerge mergeOrderRev2 partsFromScores2
    0 < (partsFromScores2 0).weight ∧
    0 < merged.weight ∧
    merged.weight = 8 ∧
    ∑ c : Fin 2, (partsFromScores2 c).weight / merged.weight = 1 := by
  dsimp only
  have hcov : mergeOrderRev2.Covers := by decide
  have hnonneg : ∀ c : Fin 2, 0 ≤ (partsFromScores2 c).weight :=
    fun c => AttentionPartial.ofScores_weight_nonneg (chunkKeys2 c) score3 value3
  have hpos0 : 0 < (partsFromScores2 0).weight :=
    AttentionPartial.ofScores_pos_weight (chunkKeys2 0) score3 value3 (by decide)
  have hposM : 0 < (attentionMerge mergeOrderRev2 partsFromScores2).weight :=
    attentionMerge_pos_weight mergeOrderRev2 partsFromScores2 hcov hnonneg ⟨0, hpos0⟩
  have hsum1 :
      ∑ c : Fin 2, (partsFromScores2 c).weight /
        (attentionMerge mergeOrderRev2 partsFromScores2).weight = 1 :=
    attentionMerge_weights_sum_one mergeOrderRev2 partsFromScores2 hcov hnonneg ⟨0, hpos0⟩
  exact ⟨hpos0, hposM, attentionMerge_ofScores_witness.1, hsum1⟩

/-- Closed witness for `attentionMerge_reassociate` on 3 asymmetric chunks with weights
`1, 2, 5`: left-associated `(0 + 1) + 2` and right-associated reversed `2 + (1 + 0)`
produce identical exact-real `AttentionPartial` values `(weight = 8, out 0 = 12, out 1 = 10)`. -/
theorem attentionMerge_reassociate_witness :
    let mLeft := attentionMerge reassocLeft3 explicitParts3
    let mRight := attentionMerge reassocRightRev3 explicitParts3
    mLeft = mRight ∧ mLeft.weight = 8 ∧ mLeft.out 0 = 12 ∧ mLeft.out 1 = 10 := by
  dsimp only
  have heq :
      attentionMerge reassocLeft3 explicitParts3 =
        attentionMerge reassocRightRev3 explicitParts3 :=
    attentionMerge_reassociate reassocLeft3 reassocRightRev3 explicitParts3
      (by decide) (by decide)
  refine ⟨heq, ?_, ?_, ?_⟩
  · simp [attentionMerge, reassocLeft3, explicitParts3, ReduceOrder.eval]
    norm_num
  · simp [attentionMerge, reassocLeft3, explicitParts3, ReduceOrder.eval]
    norm_num
  · simp [attentionMerge, reassocLeft3, explicitParts3, ReduceOrder.eval]
    norm_num

/-- Closed witness for `AttentionPartial.ofScores_shift` and `attentionMerge_scale_invariant`:
shifting all scores by `m = Real.log 2` scales merged weight by `exp(-log 2) = 1/2` (from `8`
to `4`) while preserving both merged output coordinates `(12, 10)` exactly. -/
theorem attentionMerge_scale_invariant_witness :
    let m : ℝ := Real.log 2
    let orig := attentionMerge mergeOrderRev2 partsFromScores2
    let shiftedParts := fun c =>
      AttentionPartial.ofScores (chunkKeys2 c) (fun k => score3 k - m) value3
    let shifted := attentionMerge mergeOrderRev2 shiftedParts
    shifted.weight = 4 ∧
    shifted.out = orig.out ∧
    shifted.out 0 = 12 ∧
    shifted.out 1 = 10 := by
  dsimp only
  have hinv := attentionMerge_scale_invariant mergeOrderRev2 chunkKeys2
    (fun _ => score3) (fun _ => value3) (Real.log 2)
  dsimp only at hinv
  have hexp_neg : Real.exp (-Real.log 2) = (2 : ℝ)⁻¹ := by
    rw [Real.exp_neg, Real.exp_log (by norm_num : (0 : ℝ) < 2)]
  have horig := attentionMerge_ofScores_witness
  refine ⟨?_, hinv.2, ?_, ?_⟩
  · rw [hinv.1, hexp_neg]
    change (2 : ℝ)⁻¹ * (attentionMerge mergeOrderRev2 partsFromScores2).weight = 4
    rw [horig.1]
    norm_num
  · rw [hinv.2]
    exact horig.2.1
  · rw [hinv.2]
    exact horig.2.2

/-! ### Negative examples (closed zero-binder witnesses) -/

/-- Asymmetric chunk partials for negative coverage examples:
chunk 0 has weight `1` and output `(10, 4)`; chunk 1 has weight `3` and output `(22, 16)`.
A covering merge gives weight `4` and output `(19, 13)`. -/
private def negParts2 : Fin 2 → AttentionPartial (Fin 2)
  | ⟨0, _⟩ => ⟨1, fun j => if j = 0 then 10 else 4⟩
  | ⟨1, _⟩ => ⟨3, fun j => if j = 0 then 22 else 16⟩

private def dupOrder2 : ReduceOrder (Fin 2) :=
  .add (.input 0) (.add (.input 0) (.input 1))

private def dropOrder2 : ReduceOrder (Fin 2) :=
  .input 0

/-- Negative example 1: duplicating chunk 0 violates `ReduceOrder.Covers` and shifts both
merged weight (`5 ≠ 4`) and merged output (`(86/5, 56/5) ≠ (19, 13)`). -/
theorem duplicate_chunk_breaks_covers :
    let merged := attentionMerge dupOrder2 negParts2
    ¬ dupOrder2.Covers ∧
    merged.weight = 5 ∧
    merged.out 0 = 86 / 5 ∧
    merged.out 0 ≠ 19 ∧
    merged.out 1 = 56 / 5 ∧
    merged.out 1 ≠ 13 := by
  dsimp only
  refine ⟨by decide, ?_, ?_, ?_, ?_, ?_⟩
  · simp [attentionMerge, dupOrder2, negParts2, ReduceOrder.eval]; norm_num
  · simp [attentionMerge, dupOrder2, negParts2, ReduceOrder.eval]; norm_num
  · simp [attentionMerge, dupOrder2, negParts2, ReduceOrder.eval]; norm_num
  · simp [attentionMerge, dupOrder2, negParts2, ReduceOrder.eval]; norm_num
  · simp [attentionMerge, dupOrder2, negParts2, ReduceOrder.eval]; norm_num

/-- Negative example 2: dropping chunk 1 violates `ReduceOrder.Covers` and produces
wrong weight (`1 ≠ 4`) and wrong output (`(10, 4) ≠ (19, 13)`). -/
theorem dropped_chunk_breaks_covers :
    let merged := attentionMerge dropOrder2 negParts2
    ¬ dropOrder2.Covers ∧
    merged.weight = 1 ∧
    merged.out 0 = 10 ∧
    merged.out 0 ≠ 19 ∧
    merged.out 1 = 4 ∧
    merged.out 1 ≠ 13 := by
  dsimp only
  refine ⟨by decide, ?_, ?_, ?_, ?_, ?_⟩
  · simp [attentionMerge, dropOrder2, negParts2, ReduceOrder.eval]
  · simp [attentionMerge, dropOrder2, negParts2, ReduceOrder.eval]
  · simp [attentionMerge, dropOrder2, negParts2, ReduceOrder.eval]
  · simp [attentionMerge, dropOrder2, negParts2, ReduceOrder.eval]
  · simp [attentionMerge, dropOrder2, negParts2, ReduceOrder.eval]

/-- Negative example 3: empty `Fin 0` merge has zero denominator and zero output in every
coordinate under Lean's exact-real total division (`0 / 0 = 0`). -/
theorem empty_merge_zero_weight :
    let merged : AttentionPartial (Fin 2) :=
      attentionMerge (.zero : ReduceOrder (Fin 0)) (fun c => Fin.elim0 c)
    merged.weight = 0 ∧ merged.out 0 = 0 ∧ merged.out 1 = 0 := by
  simp [attentionMerge, ReduceOrder.eval]

/-! ### Trust and axiom audits -/

#axiomsClean ofScores_mass_out_witness
/--
info: Trust assumptions used by ofScores_mass_out_witness:
  none
-/
#guard_msgs in
#print_trust_assumptions ofScores_mass_out_witness

#axiomsClean attentionMerge_ofScores_witness
/--
info: Trust assumptions used by attentionMerge_ofScores_witness:
  none
-/
#guard_msgs in
#print_trust_assumptions attentionMerge_ofScores_witness

#axiomsClean attentionMerge_of_covers_witness
/--
info: Trust assumptions used by attentionMerge_of_covers_witness:
  none
-/
#guard_msgs in
#print_trust_assumptions attentionMerge_of_covers_witness

#axiomsClean attentionMerge_ofScores_covers_witness
/--
info: Trust assumptions used by attentionMerge_ofScores_covers_witness:
  none
-/
#guard_msgs in
#print_trust_assumptions attentionMerge_ofScores_covers_witness

#axiomsClean attentionMerge_partition_eq_full_witness
/--
info: Trust assumptions used by attentionMerge_partition_eq_full_witness:
  none
-/
#guard_msgs in
#print_trust_assumptions attentionMerge_partition_eq_full_witness

#axiomsClean attentionMerge_pos_weight_witness
/--
info: Trust assumptions used by attentionMerge_pos_weight_witness:
  none
-/
#guard_msgs in
#print_trust_assumptions attentionMerge_pos_weight_witness

#axiomsClean attentionMerge_reassociate_witness
/--
info: Trust assumptions used by attentionMerge_reassociate_witness:
  none
-/
#guard_msgs in
#print_trust_assumptions attentionMerge_reassociate_witness

#axiomsClean attentionMerge_scale_invariant_witness
/--
info: Trust assumptions used by attentionMerge_scale_invariant_witness:
  none
-/
#guard_msgs in
#print_trust_assumptions attentionMerge_scale_invariant_witness

#axiomsClean duplicate_chunk_breaks_covers
/--
info: Trust assumptions used by duplicate_chunk_breaks_covers:
  none
-/
#guard_msgs in
#print_trust_assumptions duplicate_chunk_breaks_covers

#axiomsClean dropped_chunk_breaks_covers
/--
info: Trust assumptions used by dropped_chunk_breaks_covers:
  none
-/
#guard_msgs in
#print_trust_assumptions dropped_chunk_breaks_covers

#axiomsClean empty_merge_zero_weight
/--
info: Trust assumptions used by empty_merge_zero_weight:
  none
-/
#guard_msgs in
#print_trust_assumptions empty_merge_zero_weight

end

end VeriTile.Tests.Dist.AttentionMerge
