import bench.tilelang.examples.families.Arithmetic

/-! A2 and C1. Real reductions over active elements only. -/
namespace VeriTile.Bench.TileLang.Examples.Families
open VeriTile.Triton
noncomputable section

theorem serial_sum {α : Type} (xs : List α) (f : α → ℝ) (start : ℝ) :
    xs.foldl (fun acc i => acc + f i) start = start + (xs.map f).sum := by
  induction xs generalizing start with
  | nil => simp
  | cons a xs ih => simp only [List.foldl_cons, ih, List.map_cons, List.sum_cons, add_assoc]

/-- The source's three serial loops: row maximum, exponential denominator,
then pointwise normalization. The initial read uses the nonempty row. -/
def runSoftmax {n : Nat} (x : Fin n → ℝ) (mask : Option (Fin n → ℝ))
    (i : Fin n) : ℝ :=
  let cols := List.finRange n
  let peak := cols.foldl (fun m j => max m (x j)) (x ⟨0, Nat.zero_lt_of_lt i.isLt⟩)
  let weight := fun j => softWeight (x j) peak (bias mask j)
  weight i / cols.foldl (fun acc j => acc + weight j) 0

theorem softmax_serial {n : Nat} (x : Fin n → ℝ) (mask : Option (Fin n → ℝ)) (i : Fin n) :
    runSoftmax x mask i =
      Real.exp (x i + bias mask i) / ∑ j, Real.exp (x j + bias mask j) := by
  unfold runSoftmax
  dsimp only
  rw [serial_sum, zero_add, ← List.ofFn_eq_map, List.sum_ofFn]
  apply row_softmax_correct

theorem softmax_den_positive {n : Nat} (x : Fin n → ℝ) (mask : Option (Fin n → ℝ))
    (i : Fin n) (m : ℝ) : 0 < ∑ j, softWeight (x j) m (bias mask j) := by
  exact Finset.sum_pos (fun _ _ => pow2_pos _) ⟨i, Finset.mem_univ _⟩

/-- Suppress the artificial initial maximum on the first iteration and use
alpha zero there, just as in the source. No key is read for the empty list. -/
def runOnline : List (List (ℝ × ℝ)) → ℝ
  | [] => 0
  | first :: rest =>
    let peak := blockMax (first.headD (0,0)).1 first
    let den := first.foldl (fun z p => z + pow2 (p.1 - peak)) 0
    let acc := first.foldl (fun z p => z + pow2 (p.1 - peak) * p.2) 0
    let st := rest.foldl osBlockStep (peak, den, acc)
    st.2.2 / st.2.1

theorem online_eq (blocks : List (List (ℝ × ℝ))) :
    runOnline blocks = (blocks.flatten.map (fun p => pow2 p.1 * p.2)).sum /
      (blocks.flatten.map (fun p => pow2 p.1)).sum := by
  cases blocks with
  | nil => simp [runOnline]
  | cons b bs =>
    obtain ⟨hl, ht⟩ := osBlockStep_foldl_consistent (b :: bs) (b.headD (0,0)).1
      0 0 0 0 (by simp) (by simp)
    simp only [List.foldl_cons, osBlockStep, zero_mul, zero_add] at ht hl
    simp only [runOnline, serial_sum, zero_add]
    rw [ht, hl, mul_div_mul_left _ _ (pow2_pos _).ne']

/-- The inner 96-term loop, two packed scale indices, 64-key blocks with a
short last block, and one BF16 output coordinate under real semantics. -/
theorem attention_serial (n m d : Nat) (q k v : Nat → Nat → ℝ) (qs ks : Nat → ℝ) :
    let score := fun j => (List.range 96).foldl (fun z i => z + q m i * k j i) 0 * qs (m/128) * ks (j/64)
    runOnline (blocks64 ((List.range n).map fun j => (score j, v j d))) =
      ((List.range n).map fun j => pow2 (dotScore q k qs ks m j) * v j d).sum /
      ((List.range n).map fun j => pow2 (dotScore q k qs ks m j)).sum := by
  have dot (j : Nat) : (List.range 96).foldl (fun z i => z + q m i * k j i) 0 =
      ∑ i ∈ Finset.range 96, q m i * k j i := by
    rw [serial_sum, zero_add]
    generalize (96 : Nat) = width
    induction width with
    | zero => simp
    | succ a ih =>
      rw [List.range_succ, List.map_append, List.sum_append, List.map_singleton, List.sum_singleton,
        ih, Finset.sum_range_succ]
  dsimp only
  rw [online_eq, blocks64_flatten]
  simp only [List.map_map, Function.comp_def, dot, dotScore]

#axiomsClean softmax_serial
#axiomsClean attention_serial
end
end VeriTile.Bench.TileLang.Examples.Families
