import Mathlib.Analysis.Real.Pi.Irrational
import VeriTile.Examples.ApproxGeLU.Kernel

/-! nanoGPT calls `nn.GELU()` with exact erf semantics (KernelMap §5).
The existing `VeriTile.Math.geluError_mid_taylor20_cert_standalone` concerns
the separate tanh approximation on its stated interval. -/
namespace VeriTile.Bench.NanoGPT.GELU

open VeriTile.Math

noncomputable def normalCdf (x : ℝ) : ℝ :=
  (1 + realErf (x / Real.sqrt 2)) / 2

noncomputable def normalDensity (x : ℝ) : ℝ :=
  Real.exp (-(x * x) / 2) / (Real.sqrt 2 * Real.sqrt Real.pi)

noncomputable def forward := exactGeLUScalarForCert

noncomputable def backward (x dy : ℝ) : ℝ :=
  dy * (normalCdf x + x * normalDensity x)

theorem forward_eq (x : ℝ) : forward x = x * normalCdf x := by
  unfold forward exactGeLUScalarForCert normalCdf
  ring

private theorem cdf_hasDerivAt (x : ℝ) : HasDerivAt normalCdf (normalDensity x) x := by
  have h := ((hasDerivAt_const x (1 : ℝ)).add ((realErf_hasDerivAt (x / Real.sqrt 2)).comp x
    ((hasDerivAt_id x).div_const (Real.sqrt 2)))).div_const 2
  have square : Real.sqrt 2 * Real.sqrt 2 = 2 := Real.mul_self_sqrt (by norm_num)
  have expo : -(x / Real.sqrt 2 * (x / Real.sqrt 2)) = -(x * x) / 2 := by
    rw [div_mul_div_comm, square, neg_div]
  convert h using 1
  unfold normalDensity gaussianKernel
  rw [expo]
  ring

theorem forward_hasDerivAt (x : ℝ) :
    HasDerivAt forward (normalCdf x + x * normalDensity x) x := by
  rw [show forward = id * normalCdf by funext z; exact forward_eq z]
  simpa only [one_mul, id_eq] using (hasDerivAt_id x).mul (cdf_hasDerivAt x)

theorem backward_eq_deriv (x dy : ℝ) : backward x dy = dy * deriv forward x := by
  rw [(forward_hasDerivAt x).deriv]
  rfl

/-- The actual tanh implementation differs from exact GELU. Its normalized
sigmoid has rational slope at the origin, whereas the normalized erf does not. -/
theorem tanh_not_exact : VeriTile.Examples.approxGeLUScalar ≠ forward := by
  let q : ℚ := 7978845608028654 / 10000000000000000
  let c : ℝ := 7978845608028654 / 10000000000000000
  let k : ℝ := 44715 / 1000000
  let a := fun x : ℝ => 2 * Real.sigmoid (2 * (c * (x + k * (x * x * x)))) - 1
  let b := fun x : ℝ => realErf (x / Real.sqrt 2)
  intro equal
  have he : a = b := by
    funext x
    by_cases hx : x = 0
    · subst x
      norm_num [a, b, realErf]
    · have eq := congrFun equal x
      change 1 / 2 * x * (1 + a x) = 1 / 2 * x * (1 + b x) at eq
      exact add_left_cancel (mul_left_cancel₀ (mul_ne_zero (by norm_num) hx) eq)
  have hi := hasDerivAt_id (0 : ℝ)
  have u := ((hi.add (((hi.mul hi).mul hi).const_mul k)).const_mul c).const_mul 2
  have ha : HasDerivAt a c 0 := by
    convert (((Real.hasDerivAt_sigmoid _).comp 0 u).const_mul 2).sub_const 1 using 1
    norm_num [a, Function.comp_def]
  have hb : HasDerivAt b ((2 / Real.sqrt Real.pi) * (1 / Real.sqrt 2)) 0 := by
    simpa [b, gaussianKernel, Function.comp_def] using
      (realErf_hasDerivAt (0 / Real.sqrt 2)).comp 0 (hi.div_const (Real.sqrt 2))
  rw [he] at ha
  have slope := ha.unique hb
  have mult : c * Real.sqrt 2 * Real.sqrt Real.pi = 2 := by
    field_simp [Real.sqrt_ne_zero'.mpr Real.pi_pos] at slope
    linarith
  have hsq := congrArg (fun t : ℝ => t ^ 2) mult
  dsimp only at hsq
  rw [mul_pow, mul_pow, Real.sq_sqrt (by norm_num), Real.sq_sqrt Real.pi_pos.le] at hsq
  apply irrational_pi.ne_rat (2 / q ^ 2)
  push_cast
  apply (eq_div_iff (pow_ne_zero 2 (show (q : ℝ) ≠ 0 by norm_num [q]))).2
  rw [show (q : ℝ) = c by norm_num [q, c]]
  linarith

end VeriTile.Bench.NanoGPT.GELU
