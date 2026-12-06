import VeriTile.Dist.Spec.ReduceScatter
import bench.dist.tutorials.T05.Contract
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! The post-GEMM value boundary of D4's non-overlapped reference.
Its `grouped_gemm_out.reshape(ntokens, topk, N)` has one row per
(token, expert slot). The host sums the slot axis before reduce-scatter.
The values here are the stored, already weighted GEMM results. -/
namespace VeriTile.Bench.MoeReduceRS.Reference
open VeriTile.Triton VeriTile.Dist
open scoped BigOperators

/-- Per-rank sum over expert slots, followed by the signed reduce-scatter.
The result takes the contiguous token chunk belonging to each output PE. -/
noncomputable def output {ranks chunk slots cols : Nat}
    (order : Fin ranks → Fin chunk × Fin cols → ReduceOrder (Fin ranks))
    (rows : Fin ranks → Fin (ranks*chunk) → Fin slots → Fin cols → ℝ) :=
  reduceScatter order (fun q tc => ∑ k, rows q tc.1 k tc.2)

/-- With a covering rank order, the reference equals the sum of each
source PE's expert contributions at the destination token and column. -/
theorem output_of_covers {ranks chunk slots cols : Nat}
    (order : Fin ranks → Fin chunk × Fin cols → ReduceOrder (Fin ranks))
    (rows : Fin ranks → Fin (ranks*chunk) → Fin slots → Fin cols → ℝ)
    (dst : Fin ranks) (t : Fin chunk) (col : Fin cols) (cover : (order dst (t,col)).Covers) :
    output order rows dst (t,col) = ∑ q, ∑ k, rows q (finProdFinEquiv (dst,t)) k col :=
  reduceScatter_eq_sum_of_covers _ _ _ _ _ cover

private theorem add_exact (x y : T05.BF16.Word) (a b : Rat)
    (hx : x.toRat? = some a) (hy : y.toRat? = some b) (exactSum : T05.BF16.Representable (a+b)) :
    (FP.add .ieeeValue x y).toRat? = some (a+b) := by
  let w : Bool → T05.BF16.Word := fun k => if k then y else x
  let v : Bool → Rat := fun k => if k then b else a
  have finite (k : Bool) : (w k).toRat? = some (v k) := by cases k <;> assumption
  have ok : T05.BF16.ExactOrder ([false,true].map v) := ⟨exactSum,trivial⟩
  exact T05.BF16.words_exact w v [false,true] finite ok

/-- For two PEs and two slots per token, BF16 agrees with the signed
reference at a coordinate when the two local prefix sums and the cross-rank
prefix sum are representable. The supplied words are the post-GEMM cells. -/
theorem exact_bf16_coordinate {chunk cols : Nat}
    (values : Fin 2 → Fin (2*chunk) → Fin 2 → Fin cols → Rat)
    (dst : Fin 2) (t : Fin chunk) (c : Fin cols)
    (words : Fin 2 → Fin 2 → T05.BF16.Word) :
    let token := finProdFinEquiv (dst,t)
    let v := fun (q j : Fin 2) => values q token j c
    let subtotal := fun (q : Fin 2) => v q 0 + v q 1
    (∀ q j, (words q j).toRat? = some (v q j)) →
    (∀ q, T05.BF16.Representable (subtotal q)) →
    T05.BF16.Representable (subtotal 0 + subtotal 1) →
    ∃ z : Rat,
      (FP.add .ieeeValue (FP.add .ieeeValue (words 0 0) (words 0 1))
        (FP.add .ieeeValue (words 1 0) (words 1 1))).toRat? = some z ∧
      (z : ℝ) = output (fun _ _ => .add (.input 0) (.input 1))
        (fun q token slot col => (values q token slot col : ℝ)) dst (t,c) := by
  intro token v subtotal finite localExact rankExact
  have localWord (q : Fin 2) := add_exact _ _ _ _ (finite q 0) (finite q 1) (localExact q)
  refine ⟨_,add_exact _ _ _ _ (localWord 0) (localWord 1) rankExact,?_⟩
  unfold output
  rw [reduceScatter_twoRanks]
  simp [Fin.sum_univ_two,v,token]

#axiomsClean exact_bf16_coordinate

private def rows : Fin 2 → Fin 2 → Fin 2 → Fin 2 → ℤ :=
  ![ ![ ![![1,2], ![3,5]], ![![2,-1], ![5,4]] ],
     ![ ![![7,11], ![-2,1]], ![![3,8], ![4,-2]] ] ]

private def expected : Fin 2 → Fin 2 → ℤ := ![![9,19], ![14,9]]

/-- All four coordinates of the signed two-rank specification for the fixture. -/
theorem two_shards (r col : Fin 2) :
    output (chunk := 1) (fun _ _ => .add (.input 0) (.input 1))
      (fun q t k c => (rows q t k c : ℝ)) r (0,col) = (expected r col : ℝ) := by
  unfold output
  rw [reduceScatter_twoRanks]
  fin_cases r <;> fin_cases col <;> norm_num [Fin.sum_univ_two, rows, expected, finProdFinEquiv]

private def localSum (q t col : Fin 2) : FP.Value .bf16 :=
  FP.add .ieeeValue (FP.round .bf16 .ieeeValue (rows q t 0 col : Rat) false)
    (FP.round .bf16 .ieeeValue (rows q t 1 col : Rat) false)

/-- Under the software nearest-even BF16 profile, each local two-slot
sum is exact and nonzero. Adding both rank contributions gives the expected
coordinate for each token and column, with exact intermediate sums. -/
theorem two_shards_bf16 : ∀ (t c : Fin 2),
    (∀ q : Fin 2, (localSum q t c).toRat? = some ((rows q t 0 c + rows q t 1 c : ℤ) : Rat) ∧
      rows q t 0 c + rows q t 1 c ≠ 0) ∧
    (FP.add .ieeeValue (localSum 0 t c) (localSum 1 t c)).toRat? = some (expected t c : Rat) := by
  decide +kernel

/-- A two-PE rounding control: 256+1 loses one in the first expert sum.
The other PE contributes 2, so the result is 258 instead of the real 259.
If the other PE contributes 1 to an exact local 256, the cross-rank
addition itself loses one. -/
theorem rounding_control :
    let w := fun q : Rat => FP.round .bf16 .ieeeValue q false
    let rounded := FP.add .ieeeValue (w 256) (w 1)
    rounded.toRat? = some (256 : Rat) ∧
      (FP.add .ieeeValue rounded (w 2)).toRat? ≠ some (259 : Rat) ∧
      (FP.add .ieeeValue rounded (w 2)).toRat? = some (258 : Rat) ∧
      ¬ T05.BF16.Representable (256+1) := by
  refine ⟨by decide +kernel, by decide +kernel, by decide +kernel, fun h => ?_⟩
  exact (by decide +kernel : (FP.round .bf16 .ieeeValue (256+1) false).toRat? ≠ some (256+1)) (h false)

#print_trust_assumptions exact_bf16_coordinate
#print_trust_assumptions two_shards_bf16
#axiomsClean rounding_control
#axiomsClean output_of_covers
#axiomsClean two_shards
#axiomsClean two_shards_bf16
end VeriTile.Bench.MoeReduceRS.Reference
