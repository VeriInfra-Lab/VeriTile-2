import VeriTile.Dist.Spec.AllReduce
import bench.dist.tutorials.T05.Contract
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! Post-GEMM value boundary of MoE D5 (`moe_reduce_ar.py`, `#188`), reusing the
per-rank top-k slot summation boundary of K-M.8 (`moe_reduce_rs/Proofs/Reference.lean`)
composed with the signed S7.3 `allReduce` specification (`VeriTile.Dist.allReduce`).

Each rank holds `grouped_gemm_out` reshaped to `(ntokens, topk, N)`. Local top-k
reduction sums the `topk` expert slots per `(token, col)` into `symm_reduce_buffer`,
and the allreduce sums every rank's `symm_reduce_buffer` into `symm_output_buffer`
on every rank.

User decision `w, B1 (a)` (2026-11-28, `#188`): `exact_bf16_coordinate` states
explicit BF16 exact-representability hypotheses for every intermediate sum, and
`two_ranks_bf16` exhibits a non-trivial witness where both ranks contribute nonzero
values to every output element. Outputs of the overlapped producer and consumer
kernels remain unproved until `#187` and the missing-grid-barrier repair land. -/

namespace VeriTile.Bench.MoeReduceAR.Reference
open VeriTile.Triton VeriTile.Dist
open scoped BigOperators

/-- Per-rank sum over expert slots, followed by the signed S7.3 allreduce.
Every destination rank receives the full `[tokens, cols]` summed tensor. -/
noncomputable def output {ranks tokens slots cols : Nat}
    (order : Fin ranks → Fin tokens × Fin cols → ReduceOrder (Fin ranks))
    (rows : Fin ranks → Fin tokens → Fin slots → Fin cols → ℝ) :
    RankTensor ranks (Fin tokens × Fin cols) :=
  allReduce order (fun q tc => ∑ k, rows q tc.1 k tc.2)

/-- Under any covering reduction order, every destination rank receives the sum
over all ranks and expert slots at `(t, col)`. -/
theorem output_of_covers {ranks tokens slots cols : Nat}
    (order : Fin ranks → Fin tokens × Fin cols → ReduceOrder (Fin ranks))
    (rows : Fin ranks → Fin tokens → Fin slots → Fin cols → ℝ)
    (dst : Fin ranks) (t : Fin tokens) (col : Fin cols)
    (cover : (order dst (t, col)).Covers) :
    output order rows dst (t, col) = ∑ q, ∑ k, rows q t k col :=
  allReduce_eq_sum_of_covers _ _ _ _ cover

/-- Every pair of destination ranks with covering orders agrees at `(t, col)`. -/
theorem output_rank_invariant {ranks tokens slots cols : Nat}
    (order : Fin ranks → Fin tokens × Fin cols → ReduceOrder (Fin ranks))
    (rows : Fin ranks → Fin tokens → Fin slots → Fin cols → ℝ)
    (dst₁ dst₂ : Fin ranks) (t : Fin tokens) (col : Fin cols)
    (c₁ : (order dst₁ (t, col)).Covers) (c₂ : (order dst₂ (t, col)).Covers) :
    output order rows dst₁ (t, col) = output order rows dst₂ (t, col) := by
  rw [output_of_covers _ _ _ _ _ c₁, output_of_covers _ _ _ _ _ c₂]

private theorem add_exact (x y : T05.BF16.Word) (a b : Rat)
    (hx : x.toRat? = some a) (hy : y.toRat? = some b) (exactSum : T05.BF16.Representable (a + b)) :
    (FP.add .ieeeValue x y).toRat? = some (a + b) := by
  let w : Bool → T05.BF16.Word := fun k => if k then y else x
  let v : Bool → Rat := fun k => if k then b else a
  have finite (k : Bool) : (w k).toRat? = some (v k) := by cases k <;> assumption
  have ok : T05.BF16.ExactOrder ([false, true].map v) := ⟨exactSum, trivial⟩
  exact T05.BF16.words_exact w v [false, true] finite ok

/-- For two PEs and two expert slots per token, BF16 evaluation agrees with the
signed S7.3 allreduce reference on every destination rank `dst` when both local
slot sums and the cross-rank sum are exactly representable in BF16 (user decision
`w, B1 (a)`). The supplied words are the post-GEMM cells. -/
theorem exact_bf16_coordinate {tokens cols : Nat}
    (values : Fin 2 → Fin tokens → Fin 2 → Fin cols → Rat)
    (dst : Fin 2) (t : Fin tokens) (c : Fin cols)
    (words : Fin 2 → Fin 2 → T05.BF16.Word) :
    let v := fun (q j : Fin 2) => values q t j c
    let subtotal := fun (q : Fin 2) => v q 0 + v q 1
    (∀ q j, (words q j).toRat? = some (v q j)) →
    (∀ q, T05.BF16.Representable (subtotal q)) →
    T05.BF16.Representable (subtotal 0 + subtotal 1) →
    ∃ z : Rat,
      (FP.add .ieeeValue (FP.add .ieeeValue (words 0 0) (words 0 1))
        (FP.add .ieeeValue (words 1 0) (words 1 1))).toRat? = some z ∧
      (z : ℝ) = output (fun _ _ => .add (.input 0) (.input 1))
        (fun q token slot col => (values q token slot col : ℝ)) dst (t, c) := by
  intro v subtotal finite localExact rankExact
  have localWord (q : Fin 2) := add_exact _ _ _ _ (finite q 0) (finite q 1) (localExact q)
  refine ⟨_, add_exact _ _ _ _ (localWord 0) (localWord 1) rankExact, ?_⟩
  unfold output allReduce
  simp [ReduceOrder.eval, Fin.sum_univ_two, v]

#axiomsClean exact_bf16_coordinate

/-- Non-trivial two-rank fixture (2 ranks × 2 tokens × 2 expert slots × 2 columns),
matching the post-GEMM values of `moe_reduce_rs/Proofs/Reference.lean`. -/
private def rows : Fin 2 → Fin 2 → Fin 2 → Fin 2 → ℤ :=
  ![ ![ ![![1, 2], ![3, 5]], ![![2, -1], ![5, 4]] ],
     ![ ![![7, 11], ![-2, 1]], ![![3, 8], ![4, -2]] ] ]

private def expected : Fin 2 → Fin 2 → ℤ := ![![9, 19], ![14, 9]]

/-- Every destination rank receives the same allreduced 2×2 output tensor. -/
theorem two_ranks_allreduce (dst t col : Fin 2) :
    output (fun _ _ => .add (.input 0) (.input 1))
      (fun q tok k c => (rows q tok k c : ℝ)) dst (t, col) = (expected t col : ℝ) := by
  unfold output allReduce
  fin_cases dst <;> fin_cases t <;> fin_cases col <;>
    norm_num [ReduceOrder.eval, Fin.sum_univ_two, rows, expected]

private def localSum (q t col : Fin 2) : FP.Value .bf16 :=
  FP.add .ieeeValue (FP.round .bf16 .ieeeValue (rows q t 0 col : Rat) false)
    (FP.round .bf16 .ieeeValue (rows q t 1 col : Rat) false)

/-- Non-trivial BF16 witness (`w, B1 (a)`): for every `(token, col)`, BOTH ranks
contribute nonzero local sums (`4, 5` for `(0,0)`; `7, 12` for `(0,1)`;
`7, 7` for `(1,0)`; `3, 6` for `(1,1)`), every intermediate BF16 sum is exact,
and the cross-rank BF16 sum equals `expected t col`. -/
theorem two_ranks_bf16 : ∀ (t c : Fin 2),
    (∀ q : Fin 2, (localSum q t c).toRat? = some ((rows q t 0 c + rows q t 1 c : ℤ) : Rat) ∧
      rows q t 0 c + rows q t 1 c ≠ 0) ∧
    (FP.add .ieeeValue (localSum 0 t c) (localSum 1 t c)).toRat? = some (expected t c : Rat) := by
  decide +kernel

/-- Negative rounding control: `256 + 1` loses 1 in BF16 (`¬ Representable 257`),
so adding peer contribution `2` yields `258` instead of the real sum `259`. -/
theorem rounding_control :
    let w := fun q : Rat => FP.round .bf16 .ieeeValue q false
    let rounded := FP.add .ieeeValue (w 256) (w 1)
    rounded.toRat? = some (256 : Rat) ∧
      (FP.add .ieeeValue rounded (w 2)).toRat? ≠ some (259 : Rat) ∧
      (FP.add .ieeeValue rounded (w 2)).toRat? = some (258 : Rat) ∧
      ¬ T05.BF16.Representable (256 + 1) := by
  refine ⟨by decide +kernel, by decide +kernel, by decide +kernel, fun h => ?_⟩
  exact (by decide +kernel : (FP.round .bf16 .ieeeValue (256 + 1) false).toRat? ≠ some (256 + 1)) (h false)

#print_trust_assumptions exact_bf16_coordinate
#print_trust_assumptions two_ranks_bf16
#axiomsClean output_of_covers
#axiomsClean output_rank_invariant
#axiomsClean two_ranks_allreduce
#axiomsClean two_ranks_bf16
#axiomsClean rounding_control

end VeriTile.Bench.MoeReduceAR.Reference
