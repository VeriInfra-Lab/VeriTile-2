import VeriTile.TileLang
import VeriTile.Triton.Math.Attention
import VeriTile.Meta.StatementAudit

/-! Real arithmetic of the active lanes. All finite sums are in the real
interpretation, including the FP16 staging and BF16 stores of attention. -/
namespace VeriTile.Bench.TileLang.Examples.Families
open VeriTile.Triton
noncomputable section

/-! A2. Only active columns occur in either loop. The peak is taken from X,
before adding the optional mask. No reduction over a padded bottom is used. -/

def bias {n : Nat} (mask : Option (Fin n → ℝ)) (i : Fin n) : ℝ :=
  match mask with
  | some b => b i
  | none => 0

def softWeight (x m b : ℝ) := pow2 ((x - m + b) * (1 / Real.log 2))

theorem softWeight_eq (x m b : ℝ) :
    softWeight x m b = Real.exp (-m) * Real.exp (x + b) := by
  unfold softWeight pow2
  rw [← Real.exp_add]
  congr 1
  have h : Real.log 2 ≠ 0 := ne_of_gt (Real.log_pos (by norm_num))
  field_simp
  ring

theorem row_softmax_correct {n : Nat} (x : Fin n → ℝ)
    (mask : Option (Fin n → ℝ)) (i : Fin n) (peak : ℝ) :
    softWeight (x i) peak (bias mask i) / (∑ j, softWeight (x j) peak (bias mask j)) =
    Real.exp (x i + bias mask i) / (∑ j, Real.exp (x j + bias mask j)) := by
  simp only [softWeight_eq, ← Finset.mul_sum]
  exact mul_div_mul_left _ _ (Real.exp_pos _).ne'

/-! B1. Tiled FP32 product, with independent element strides. Each term
corresponds to one lane of the K dimension of a 32-wide shared tile. -/

def tiledDot (terms : Nat → ℝ) (k : Nat) : Nat → ℝ
  | 0 => 0
  | t + 1 => tiledDot terms k t +
      ∑ j ∈ Finset.range 32, if t * 32 + j < k then terms (t * 32 + j) else 0

theorem tiledDot_eq (f : Nat → ℝ) (k t : Nat) :
    tiledDot f k t = ∑ j ∈ Finset.range (t * 32), if j < k then f j else 0 := by
  induction t with
  | zero => simp [tiledDot]
  | succ t ih =>
    rw [tiledDot, ih, Nat.succ_mul, Finset.sum_range_add]

theorem product_correct (k sx sk sy sn r c : Nat) (x y : Nat → ℝ) :
    tiledDot (fun j => x (r * sx + j * sk) * y (j * sy + c * sn)) k ((k + 31) / 32) =
      ∑ j : Fin k, x (r * sx + j.val * sk) * y (j.val * sy + c * sn) := by
  let f := fun j => x (r * sx + j * sk) * y (j * sy + c * sn)
  rw [tiledDot_eq]
  change (∑ j ∈ Finset.range ((k + 31) / 32 * 32), if j < k then f j else 0) =
    ∑ j : Fin k, f j.val
  rw [← Finset.sum_range, ← Finset.sum_filter]
  have h : (Finset.range ((k + 31) / 32 * 32)).filter (· < k) = Finset.range k := by
    ext i
    simp only [Finset.mem_filter, Finset.mem_range]
    omega
  rw [h]

theorem product_lane (i j : Nat) :
    i / 32 * 32 + i % 32 = i ∧ j / 32 * 32 + j % 32 = j ∧
    i % 32 < 32 ∧ j % 32 < 32 := by omega

/-! C1. One head and one value column. The host flattens batch/head together.
The last key block is short. The first valid dot initializes the peak. -/

def blocks64 {α : Type} (xs : List α) : List (List α) :=
  if xs.length ≤ 64 then [xs] else xs.take 64 :: blocks64 (xs.drop 64)
termination_by xs.length
decreasing_by simp; omega

theorem blocks64_flatten {α : Type} (xs : List α) : (blocks64 xs).flatten = xs := by
  rw [blocks64]
  split
  · simp
  · simp [blocks64_flatten (xs.drop 64)]
termination_by xs.length
decreasing_by simp; omega

def dotScore (q k : Nat → Nat → ℝ) (qs ks : Nat → ℝ) (m j : Nat) : ℝ :=
  (∑ d ∈ Finset.range 96, q m d * k j d) * qs (m / 128) * ks (j / 64)

theorem attention_correct (n m d : Nat) (q k v : Nat → Nat → ℝ) (qs ks : Nat → ℝ) :
    let score := dotScore q k qs ks m
    let pairs := (List.range n).map (fun j => (score j, v j d))
    let st := (blocks64 pairs).foldl osBlockStep (score 0, 0, 0)
    st.2.2 / st.2.1 =
      ((List.range n).map fun j => pow2 (score j) * v j d).sum /
      ((List.range n).map fun j => pow2 (score j)).sum := by
  intro score pairs st
  obtain ⟨hl, ht⟩ := osBlockStep_foldl_consistent (blocks64 pairs) (score 0) 0 0 0 0
    (by simp) (by simp)
  unfold st
  rw [ht, hl, mul_div_mul_left _ _ (pow2_pos _).ne', blocks64_flatten]
  simp [pairs, Function.comp_def]

#axiomsClean row_softmax_correct
#axiomsClean product_correct
#axiomsClean attention_correct
end
end VeriTile.Bench.TileLang.Examples.Families
