import VeriTile.Meta.StatementAudit
import Mathlib.Analysis.SpecialFunctions.Sqrt
import Mathlib.Analysis.Calculus.Deriv.Inv
import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Analysis.Calculus.Deriv.Pow
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Positivity

/-! Real derivatives of the last-dimension population LayerNorm in nanoGPT. -/

namespace VeriTile.Bench.NanoGPT.LayerNorm

noncomputable section

abbrev Row (n : Nat) := Fin n → ℝ
def epsilon : ℝ := 1 / 100000
def mean {n} (x : Row n) : ℝ := (∑ i, x i) / n
def center {n} (x : Row n) (i : Fin n) := x i - mean x
def variance {n} (x : Row n) := mean fun i => (center x i) ^ 2
def invStd {n} (x : Row n) := (Real.sqrt (variance x + epsilon))⁻¹
def normalized {n} (x : Row n) (i : Fin n) := center x i * invStd x

def affine {n} (x w : Row n) (bias : Option (Row n)) (i : Fin n) :=
  normalized x i * w i + bias.getD (fun _ => 0) i

def inputGrad {n} (x w dy : Row n) (i : Fin n) :=
  let g := fun j => dy j * w j
  (g i - mean g - normalized x i * mean (fun j => g j * normalized x j)) * invStd x

def weightGrad {m n} (x dy : Fin m → Row n) (i : Fin n) :=
  ∑ r, dy r i * normalized (x r) i

def biasGrad {m n} (dy : Fin m → Row n) (i : Fin n) := ∑ r, dy r i

private theorem variance_eps_pos {n} (x : Row n) : 0 < variance x + epsilon := by
  unfold variance mean epsilon
  positivity

private theorem center_sum {n} (hn : 0 < n) (x : Row n) : ∑ i, center x i = 0 := by
  simp [center, mean, Finset.sum_sub_distrib, nsmul_eq_mul]
  field_simp
  ring

private theorem hasDeriv_mean {n} (v : Fin n → ℝ → ℝ) (v' : Row n)
    (hv : ∀ i, HasDerivAt (v i) (v' i) 0) :
    HasDerivAt (fun t => mean (fun i => v i t)) (mean v') 0 :=
  (HasDerivAt.fun_sum (u := Finset.univ) (fun i _ => hv i)).div_const _

/-- The population variance follows a real perturbation of the whole input row. -/
private theorem hasDeriv_variance {n} (hn : 0 < n) (x h : Row n) :
    HasDerivAt (fun t => variance (fun i => x i + t * h i))
      (2 * mean (fun i => center x i * h i)) 0 := by
  let v := fun (i : Fin n) (t : ℝ) => x i + t * h i
  have hv (i) : HasDerivAt (v i) (h i) 0 := by
    simpa [v] using ((hasDerivAt_id (0 : ℝ)).mul_const (h i)).const_add (x i)
  have hc (i) := (hv i).sub (hasDeriv_mean v h hv)
  have hc2 (i) := (hc i).pow 2
  have heq : (∑ i, 2 * center x i * (h i - mean h)) =
      2 * (∑ i, center x i * h i) := by
    calc
      _ = ∑ i, 2 * (center x i * h i - center x i * mean h) := by
        apply Finset.sum_congr rfl
        intro i _
        ring
      _ = _ := by rw [← Finset.mul_sum, Finset.sum_sub_distrib, ← Finset.sum_mul, center_sum hn]; ring
  convert hasDeriv_mean (fun i t => (v i t - mean (fun j => v j t)) ^ 2) _ hc2 using 1
  simp only [v, Pi.sub_apply, zero_mul, add_zero, Nat.cast_ofNat, Nat.reduceSub, pow_one]
  change 2 * ((∑ i, center x i * h i) / n) =
    (∑ i, 2 * center x i * (h i - mean h)) / n
  rw [heq]
  ring

/-- A change to an input coordinate affects every normalized output in its row. -/
private theorem hasDeriv_normalized {n} (hn : 0 < n) (x h : Row n) (i : Fin n) :
    HasDerivAt (fun t => normalized (fun j => x j + t * h j) i)
      (invStd x * (h i - mean h - normalized x i *
         mean (fun j => normalized x j * h j))) 0 := by
  let v := fun (i : Fin n) (t : ℝ) => x i + t * h i
  have hv (j) : HasDerivAt (v j) (h j) 0 := by
    simpa [v] using ((hasDerivAt_id (0 : ℝ)).mul_const (h j)).const_add (x j)
  have hc := (hv i).sub (hasDeriv_mean v h hv)
  have hpos := variance_eps_pos x
  have hroot : Real.sqrt (variance x + epsilon) ≠ 0 := (Real.sqrt_pos.2 hpos).ne'
  have hs := ((hasDeriv_variance hn x h).add_const epsilon).sqrt (by simpa using hpos.ne')
  have hi := hs.inv (by simpa using hroot)
  convert hc.mul hi using 1
  · simp only [v, Pi.inv_apply, Pi.sub_apply, zero_mul, add_zero]
    have hp : mean (fun j => normalized x j * h j) =
        mean (fun j => center x j * h j) * invStd x := by
      simp only [normalized, mean, mul_right_comm (center x _) (invStd x), ← Finset.sum_mul]
      ring
    rw [hp]
    unfold normalized invStd center
    field_simp
    ring

/-- The input kernel's vector is the gradient: pairing it with any direction is the
derivative of the scalarized affine forward, for either bias choice. -/
theorem inputGrad_correct {n} (hn : 0 < n) (x w dy h : Row n) (bias : Option (Row n)) :
    HasDerivAt (fun t => ∑ i, dy i * affine (fun j => x j + t * h j) w bias i)
      (∑ i, inputGrad x w dy i * h i) 0 := by
  have deriv (i : Fin n) := (((hasDeriv_normalized hn x h i).mul_const (w i)).add_const
    (bias.getD (fun _ => 0) i)).const_mul (dy i)
  convert HasDerivAt.fun_sum (u := Finset.univ) (fun i _ => deriv i) using 1
  · let g := fun i => dy i * w i
    let z := normalized x
    let a := invStd x
    change (∑ i, (g i - mean g - z i * mean (fun j => g j * z j)) * a * h i) =
      ∑ i, dy i * ((a * (h i - mean h - z i * mean (fun j => z j * h j))) * w i)
    calc
      _ = (∑ i, g i * h i) * a - (∑ i, h i) * (mean g * a) -
          (∑ i, z i * h i) * (mean (fun j => g j * z j) * a) := by
        simp only [Finset.sum_mul, ← Finset.sum_sub_distrib]
        apply Finset.sum_congr rfl
        intro _ _
        ring
      _ = (∑ i, g i * h i) * a - (∑ i, g i) * (mean h * a) -
          (∑ i, g i * z i) * (mean (fun j => z j * h j) * a) := by unfold mean; ring
      _ = _ := by
        simp only [Finset.sum_mul, ← Finset.sum_sub_distrib]
        apply Finset.sum_congr rfl
        intro _ _
        dsimp [g]
        ring

/-- One weight is shared by every row. -/
theorem weightGrad_correct {m n} (x dy : Fin m → Row n) (w : ℝ) (b : Fin m → ℝ) (i : Fin n) :
    HasDerivAt (fun t => ∑ r, dy r i * (normalized (x r) i * (w + t) + b r))
      (weightGrad x dy i) 0 := by
  apply HasDerivAt.fun_sum
  intro r _
  simpa using ((((hasDerivAt_id (0 : ℝ)).const_add w).const_mul
    (normalized (x r) i)).add_const (b r)).const_mul (dy r i)

/-- A present bias is shared by every row. -/
theorem biasGrad_correct {m n} (dy : Fin m → Row n) (y : Fin m → ℝ) (i : Fin n) :
    HasDerivAt (fun t => ∑ r, dy r i * (y r + t)) (biasGrad dy i) 0 := by
  apply HasDerivAt.fun_sum
  intro r _
  simpa using ((hasDerivAt_id (0 : ℝ)).const_add (y r)).const_mul (dy r i)

/-- The constant, one-feature row has zero input derivative. Dropping the mean
gradient gives a nonzero value even though the normalized output is constant. -/
theorem dropping_mean_fails :
    inputGrad (n := 1) (fun _ => 0) (fun _ => 1) (fun _ => 1) 0 ≠
      (1 - normalized (n := 1) (fun _ => 0) 0 *
        mean (normalized (n := 1) (fun _ => 0))) * invStd (n := 1) (fun _ => 0) := by
  simp [inputGrad, mean, normalized, center, invStd, variance, epsilon]
  positivity

end

end VeriTile.Bench.NanoGPT.LayerNorm
