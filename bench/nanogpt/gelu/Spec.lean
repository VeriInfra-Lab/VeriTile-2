import Mathlib.Analysis.Real.Pi.Bounds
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

/-- Parameterized cubic-tanh GELU approximation for arbitrary real constants
`c` and `k`. PyTorch's `nn.GELU(approximate='tanh')` uses `c = √(2 / π)` and
`k = 0.044715`; `VeriTile.Examples.approxGeLUScalar` uses a decimal
approximation of `c`. -/
noncomputable def tanhApprox (c k x : ℝ) : ℝ :=
  1 / 2 * x * (1 + Real.tanh (c * (x + k * x ^ 3)))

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

private theorem two_sigmoid_sub_one_eq_tanh (u : ℝ) :
    2 * Real.sigmoid (2 * u) - 1 = Real.tanh u := by
  rw [Real.sigmoid, Real.tanh_eq_sinh_div_cosh, Real.sinh_eq, Real.cosh_eq]
  have hpos1 : (0 : ℝ) < 1 + Real.exp (-(2 * u)) := by positivity
  have hpos2 : (0 : ℝ) < Real.exp u + Real.exp (-u) := by positivity
  have h2u : Real.exp (-(2 * u)) = Real.exp (-u) * Real.exp (-u) := by
    rw [← Real.exp_add]; ring_nf
  have hmul : Real.exp u * Real.exp (-u) = 1 := by
    rw [← Real.exp_add]; simp
  field_simp [hpos1.ne', hpos2.ne']
  rw [h2u]
  linear_combination -2 * Real.exp (-u) * hmul

theorem approxGeLUScalar_eq_tanhApprox :
    VeriTile.Examples.approxGeLUScalar =
      tanhApprox (7978845608028654 / 10000000000000000) (44715 / 1000000) := by
  funext x
  unfold VeriTile.Examples.approxGeLUScalar tanhApprox
  dsimp only
  rw [two_sigmoid_sub_one_eq_tanh]
  ring_nf

private theorem realErf_pos_of_pos {z : ℝ} (hz : 0 < z) : 0 < realErf z := by
  have hmono : StrictMono realErf := by
    apply strictMono_of_deriv_pos
    intro t
    rw [(realErf_hasDerivAt t).deriv]
    unfold gaussianKernel
    positivity
  simpa [realErf_zero] using hmono hz

private theorem tanh_nonpos_of_nonpos {u : ℝ} (hu : u ≤ 0) : Real.tanh u ≤ 0 := by
  rw [Real.tanh_eq_sinh_div_cosh]
  exact div_nonpos_of_nonpos_of_nonneg (Real.sinh_nonpos_iff.mpr hu) (Real.cosh_pos u).le

private theorem one_sub_tanh_sq_eq_inv_cosh_sq (u : ℝ) :
    1 - Real.tanh u ^ 2 = (Real.cosh u ^ 2)⁻¹ := by
  rw [Real.tanh_eq_sinh_div_cosh, div_pow]
  have hc : Real.cosh u ^ 2 ≠ 0 := by positivity
  have hcs := Real.cosh_sq_sub_sinh_sq u
  field_simp [hc]
  linarith

/-- Constant-independent negative witness (#901): no choice of real constants
`c` and `k` makes the cubic-tanh GELU approximation equal to exact-erf GELU.
Unlike an origin-slope rationality proof, this rejects even the exact
constant `c = √(2 / π)` and any cubic coefficient `k`. -/
theorem tanhApprox_ne_forward (c k : ℝ) : tanhApprox c k ≠ forward := by
  intro equal
  let a : ℝ → ℝ := fun x => Real.tanh (c * (x + k * x ^ 3))
  let b : ℝ → ℝ := fun x => realErf (x / Real.sqrt 2)
  have he : a = b := by
    funext x
    by_cases hx : x = 0
    · subst x
      simp [a, b]
    · have eq := congrFun equal x
      change 1 / 2 * x * (1 + a x) = 1 / 2 * x * (1 + b x) at eq
      exact add_left_cancel (mul_left_cancel₀ (mul_ne_zero (by norm_num) hx) eq)
  have hpos_erf : ∀ x : ℝ, 0 < x → 0 < b x := fun x hx =>
    realErf_pos_of_pos (div_pos hx (Real.sqrt_pos.mpr (by norm_num)))
  have hc_pos : 0 < c := by
    by_contra hc_le
    push Not at hc_le
    by_cases hk : 0 ≤ k
    · have h1 := congrFun he 1
      have hle : a 1 ≤ 0 := tanh_nonpos_of_nonpos (by nlinarith)
      linarith [hpos_erf 1 (by norm_num)]
    · push Not at hk
      set x : ℝ := 1 / (2 - k) with hx_def
      have hden : 0 < 2 - k := by linarith
      have hx_pos : 0 < x := div_pos (by norm_num) hden
      have hx_lt1 : x < 1 := (div_lt_one hden).mpr (by linarith)
      have hx_sq_lt : x ^ 2 < x := by nlinarith
      have h1kx2 : 0 < 1 + k * x ^ 2 := by
        have hkx : -k * x < 1 := by
          have : -k < 2 - k := by linarith
          have h1 : (-k) / (2 - k) < 1 := (div_lt_one hden).mpr this
          simpa [hx_def, div_eq_mul_inv, mul_comm] using h1
        nlinarith
      have hu : c * (x + k * x ^ 3) ≤ 0 := by
        have hfac : x + k * x ^ 3 = x * (1 + k * x ^ 2) := by ring
        rw [hfac]
        exact mul_nonpos_of_nonpos_of_nonneg hc_le (mul_nonneg hx_pos.le h1kx2.le)
      have hle : a x ≤ 0 := tanh_nonpos_of_nonpos hu
      have hEq := congrFun he x
      linarith [hpos_erf x hx_pos]
  have hk_nonneg : 0 ≤ k := by
    by_contra hk_neg
    push Not at hk_neg
    set x : ℝ := 1 + 1 / (-k) with hx_def
    have hnk : 0 < -k := by linarith
    have hx_gt1 : 1 < x := by
      have : 0 < 1 / (-k) := div_pos (by norm_num) hnk
      linarith
    have hx_pos : 0 < x := by linarith
    have hkx2 : 1 + k * x ^ 2 < 0 := by
      have hx_gt_inv : 1 / (-k) < x := by linarith
      have h1 : 1 < (-k) * x := ((div_lt_iff₀ hnk).mp hx_gt_inv).trans_eq (mul_comm _ _)
      have h2 : (-k) * x < (-k) * x ^ 2 := by nlinarith
      linarith
    have hu : c * (x + k * x ^ 3) ≤ 0 := by
      have hfac : x + k * x ^ 3 = x * (1 + k * x ^ 2) := by ring
      rw [hfac]
      exact mul_nonpos_of_nonneg_of_nonpos hc_pos.le (mul_nonpos_of_nonneg_of_nonpos hx_pos.le hkx2.le)
    have hle : a x ≤ 0 := tanh_nonpos_of_nonpos hu
    have hEq := congrFun he x
    linarith [hpos_erf x hx_pos]
  have hderiv : ∀ x : ℝ,
      c * (1 + 3 * k * x ^ 2) / Real.cosh (c * (x + k * x ^ 3)) ^ 2 =
        (2 / (Real.sqrt Real.pi * Real.sqrt 2)) * Real.exp (-(x ^ 2) / 2) := by
    intro x
    have hi := hasDerivAt_id x
    have hu : HasDerivAt (fun t : ℝ => c * (t + k * t ^ 3)) (c * (1 + 3 * k * x ^ 2)) x := by
      have h3 : HasDerivAt (fun t : ℝ => t ^ 3) (3 * x ^ 2) x := by
        simpa using (hasDerivAt_pow 3 x)
      convert ((hi.add (h3.const_mul k)).const_mul c) using 1
      ring
    have ha : HasDerivAt a
        ((1 - Real.tanh (c * (x + k * x ^ 3)) ^ 2) * (c * (1 + 3 * k * x ^ 2))) x := by
      simpa [a, Function.comp_def] using (tanh_hasDerivAt (c * (x + k * x ^ 3))).comp x hu
    have hb : HasDerivAt b
        ((2 / Real.sqrt Real.pi) * gaussianKernel (x / Real.sqrt 2) * (1 / Real.sqrt 2)) x := by
      simpa [b, Function.comp_def] using
        (realErf_hasDerivAt (x / Real.sqrt 2)).comp x (hi.div_const (Real.sqrt 2))
    rw [he] at ha
    have huniq := ha.unique hb
    rw [one_sub_tanh_sq_eq_inv_cosh_sq] at huniq
    unfold gaussianKernel at huniq
    have hsq2 : Real.sqrt 2 * Real.sqrt 2 = 2 := Real.mul_self_sqrt (by norm_num)
    have hexp : -(x / Real.sqrt 2 * (x / Real.sqrt 2)) = -(x ^ 2) / 2 := by
      rw [div_mul_div_comm, hsq2, sq, neg_div]
    rw [hexp] at huniq
    have hpi : Real.sqrt Real.pi ≠ 0 := (Real.sqrt_pos.mpr Real.pi_pos).ne'
    have hs2 : Real.sqrt 2 ≠ 0 := (Real.sqrt_pos.mpr (by norm_num)).ne'
    have hcosh : Real.cosh (c * (x + k * x ^ 3)) ^ 2 ≠ 0 := by positivity
    rw [← div_eq_inv_mul] at huniq
    convert huniq using 1
    field_simp [hpi, hs2]
  rcases eq_or_lt_of_le hk_nonneg with rfl | hk_pos
  · -- Case k = 0: c / cosh(c x)^2 decays exponentially, while exp(-x^2/2) decays quadratically.
    let x : ℝ := max 2 (max (8 * c) (2 / c))
    have hx2 : 2 ≤ x := le_max_left _ _
    have hx8c : 8 * c ≤ x := le_trans (le_max_left _ _) (le_max_right _ _)
    have hx2c : 2 / c ≤ x := le_trans (le_max_right _ _) (le_max_right _ _)
    have hcx_nonneg : 0 ≤ c * x := mul_nonneg hc_pos.le (by linarith)
    have hcosh_le : Real.cosh (c * x) ≤ Real.exp (c * x) := by
      rw [Real.cosh_eq]
      have hle : Real.exp (-(c * x)) ≤ Real.exp (c * x) := Real.exp_le_exp.mpr (by linarith)
      linarith
    have hcosh_sq_le : Real.cosh (c * x) ^ 2 ≤ Real.exp (2 * c * x) := by
      have hsq : Real.cosh (c * x) ^ 2 ≤ Real.exp (c * x) ^ 2 :=
        pow_le_pow_left₀ (Real.cosh_pos _).le hcosh_le 2
      have hexp2 : Real.exp (c * x) ^ 2 = Real.exp (2 * c * x) := by
        rw [sq, ← Real.exp_add]; ring_nf
      linarith
    have hlhs : c * Real.exp (-(2 * c * x)) ≤ c / Real.cosh (c * x) ^ 2 := by
      rw [Real.exp_neg, ← div_eq_mul_inv]
      exact div_le_div_of_nonneg_left hc_pos.le (by positivity) hcosh_sq_le
    have hconst_lt : 2 / (Real.sqrt Real.pi * Real.sqrt 2) < 1 := by
      have hden_pos : 0 < Real.sqrt Real.pi * Real.sqrt 2 := by positivity
      rw [div_lt_one hden_pos]
      have hsq : (2 : ℝ) ^ 2 < (Real.sqrt Real.pi * Real.sqrt 2) ^ 2 := by
        rw [mul_pow, Real.sq_sqrt Real.pi_pos.le, Real.sq_sqrt (by norm_num)]
        linarith [Real.pi_gt_three]
      nlinarith [sq_nonneg (Real.sqrt Real.pi * Real.sqrt 2 - 2)]
    have hrhs : (2 / (Real.sqrt Real.pi * Real.sqrt 2)) * Real.exp (-(x ^ 2) / 2) <
        Real.exp (-(x ^ 2) / 2) := by
      nlinarith [Real.exp_pos (-(x ^ 2) / 2)]
    have hgap : x ^ 2 / 4 ≤ x ^ 2 / 2 - 2 * c * x := by nlinarith
    have hquad : 1 / c ≤ x ^ 2 / 4 := by
      have h1 : 2 ≤ c * x := (div_le_iff₀ hc_pos).mp hx2c |>.trans_eq (mul_comm _ _)
      have h2 : 4 ≤ c * x ^ 2 := by nlinarith
      rw [div_le_div_iff₀ hc_pos (by norm_num)]
      linarith
    have hexp_gt : 1 / c < Real.exp (x ^ 2 / 2 - 2 * c * x) := by
      have h1 : 1 + x ^ 2 / 4 ≤ Real.exp (x ^ 2 / 4) := by
        linarith [Real.add_one_le_exp (x ^ 2 / 4)]
      have h2 : Real.exp (x ^ 2 / 4) ≤ Real.exp (x ^ 2 / 2 - 2 * c * x) :=
        Real.exp_le_exp.mpr hgap
      linarith
    have hstrict : Real.exp (-(x ^ 2) / 2) < c * Real.exp (-(2 * c * x)) := by
      have hmul := mul_lt_mul_of_pos_right hexp_gt (mul_pos hc_pos (Real.exp_pos (-(x ^ 2) / 2)))
      have hL : 1 / c * (c * Real.exp (-(x ^ 2) / 2)) = Real.exp (-(x ^ 2) / 2) := by
        field_simp [hc_pos.ne']
      have hR : Real.exp (x ^ 2 / 2 - 2 * c * x) * (c * Real.exp (-(x ^ 2) / 2)) =
          c * Real.exp (-(2 * c * x)) := by
        rw [mul_left_comm, ← Real.exp_add]
        congr 2; ring
      rw [hL, hR] at hmul
      exact hmul
    have hEq := hderiv x
    simp only [zero_mul, mul_zero, add_zero, mul_one] at hEq
    exact not_lt_of_ge hlhs ((hrhs.trans hstrict).trans_eq' hEq.symm)
  · -- Case k > 0: c (1 + 3 k x^2) / cosh(c(x + k x^3))^2 decays as exp(-2 c k x^3), faster than exp(-x^2/2).
    let x : ℝ := max 1 (max (1 / (c * k)) (8 / k + 25))
    have hx1 : 1 ≤ x := le_max_left _ _
    have hxck : 1 / (c * k) ≤ x := le_trans (le_max_left _ _) (le_max_right _ _)
    have hxk : 8 / k + 25 ≤ x := le_trans (le_max_right _ _) (le_max_right _ _)
    let u : ℝ := c * (x + k * x ^ 3)
    have hck_pos : 0 < c * k := mul_pos hc_pos hk_pos
    have hu_ge : c * k * x ^ 3 ≤ u := by
      dsimp only [u]; nlinarith
    have hcosh_gt : Real.exp u / 2 < Real.cosh u := by
      rw [Real.cosh_eq]
      linarith [Real.exp_pos (-u)]
    have hcosh_sq_gt : Real.exp (2 * u) / 4 < Real.cosh u ^ 2 := by
      have hsq : (Real.exp u / 2) ^ 2 < Real.cosh u ^ 2 :=
        pow_lt_pow_left₀ hcosh_gt (by positivity) (by norm_num)
      have hexp2 : (Real.exp u / 2) ^ 2 = Real.exp (2 * u) / 4 := by
        rw [div_pow, sq, ← Real.exp_add]; ring_nf
      linarith
    have hinv_le : (Real.cosh u ^ 2)⁻¹ ≤ 4 * Real.exp (-(2 * c * k * x ^ 3)) := by
      have h1 : (Real.cosh u ^ 2)⁻¹ ≤ (Real.exp (2 * u) / 4)⁻¹ :=
        inv_anti₀ (by positivity) hcosh_sq_gt.le
      have h2 : (Real.exp (2 * u) / 4)⁻¹ = 4 * Real.exp (-(2 * u)) := by
        rw [inv_div, div_eq_mul_inv, ← Real.exp_neg]
      have h3 : Real.exp (-(2 * u)) ≤ Real.exp (-(2 * c * k * x ^ 3)) :=
        Real.exp_le_exp.mpr (by linarith)
      calc
        (Real.cosh u ^ 2)⁻¹ ≤ (Real.exp (2 * u) / 4)⁻¹ := h1
        _ = 4 * Real.exp (-(2 * u)) := h2
        _ ≤ 4 * Real.exp (-(2 * c * k * x ^ 3)) := by gcongr
    have hnum_pos : 0 < c * (1 + 3 * k * x ^ 2) := by positivity
    have hlhs : c * (1 + 3 * k * x ^ 2) / Real.cosh u ^ 2 ≤
        4 * c * (1 + 3 * k * x ^ 2) * Real.exp (-(2 * c * k * x ^ 3)) := by
      rw [div_eq_mul_inv]
      calc
        c * (1 + 3 * k * x ^ 2) * (Real.cosh u ^ 2)⁻¹
            ≤ c * (1 + 3 * k * x ^ 2) * (4 * Real.exp (-(2 * c * k * x ^ 3))) :=
          mul_le_mul_of_nonneg_left hinv_le hnum_pos.le
        _ = 4 * c * (1 + 3 * k * x ^ 2) * Real.exp (-(2 * c * k * x ^ 3)) := by ring
    have hconst_gt : (1 : ℝ) / 2 < 2 / (Real.sqrt Real.pi * Real.sqrt 2) := by
      have hden_pos : 0 < Real.sqrt Real.pi * Real.sqrt 2 := by positivity
      rw [div_lt_div_iff₀ (by norm_num) hden_pos]
      have hsq : (Real.sqrt Real.pi * Real.sqrt 2) ^ 2 < 4 ^ 2 := by
        rw [mul_pow, Real.sq_sqrt Real.pi_pos.le, Real.sq_sqrt (by norm_num)]
        linarith [Real.pi_lt_four]
      nlinarith [sq_nonneg (4 - Real.sqrt Real.pi * Real.sqrt 2)]
    have hrhs : (1 / 2) * Real.exp (-(x ^ 2) / 2) <
        (2 / (Real.sqrt Real.pi * Real.sqrt 2)) * Real.exp (-(x ^ 2) / 2) :=
      mul_lt_mul_of_pos_right hconst_gt (Real.exp_pos _)
    have hckx : 1 ≤ c * k * x := by
      have := (div_le_iff₀ hck_pos).mp hxck
      linarith
    have hgap : c * k * x ^ 3 ≤ 2 * c * k * x ^ 3 - x ^ 2 / 2 := by
      have : x ^ 2 ≤ c * k * x ^ 3 := by nlinarith
      linarith [sq_nonneg x]
    have hpoly : 8 * c * (1 + 3 * k * x ^ 2) < c * k * x ^ 3 := by
      have hk1 : 8 + 25 * k ≤ k * x := by
        have h1 : (8 / k + 25) * k ≤ x * k := mul_le_mul_of_nonneg_right hxk hk_pos.le
        have h2 : (8 / k + 25) * k = 8 + 25 * k := by field_simp [hk_pos.ne']
        linarith
      have hx2_ge1 : 1 ≤ x ^ 2 := by nlinarith
      have h3 : 8 + 24 * k * x ^ 2 < k * x ^ 3 := by
        have h4 : (8 + 25 * k) * x ^ 2 ≤ k * x ^ 3 := by
          have := mul_le_mul_of_nonneg_right hk1 (sq_nonneg x)
          linarith
        nlinarith
      have h5 : 8 * (1 + 3 * k * x ^ 2) < k * x ^ 3 := by linarith
      have := mul_lt_mul_of_pos_left h5 hc_pos
      linarith
    have hexp_gt : 8 * c * (1 + 3 * k * x ^ 2) < Real.exp (2 * c * k * x ^ 3 - x ^ 2 / 2) :=
      lt_of_lt_of_le (by linarith [hpoly])
        ((Real.add_one_le_exp (c * k * x ^ 3)).trans (Real.exp_le_exp.mpr hgap))
    have hstrict : 4 * c * (1 + 3 * k * x ^ 2) * Real.exp (-(2 * c * k * x ^ 3)) <
        (1 / 2) * Real.exp (-(x ^ 2) / 2) := by
      have hmul := mul_lt_mul_of_pos_right hexp_gt
        (mul_pos (by norm_num : (0 : ℝ) < 1 / 2) (Real.exp_pos (-(2 * c * k * x ^ 3))))
      have hL : 8 * c * (1 + 3 * k * x ^ 2) * (1 / 2 * Real.exp (-(2 * c * k * x ^ 3))) =
          4 * c * (1 + 3 * k * x ^ 2) * Real.exp (-(2 * c * k * x ^ 3)) := by ring
      have hR : Real.exp (2 * c * k * x ^ 3 - x ^ 2 / 2) * (1 / 2 * Real.exp (-(2 * c * k * x ^ 3))) =
          (1 / 2) * Real.exp (-(x ^ 2) / 2) := by
        rw [mul_left_comm, ← Real.exp_add]
        congr 2; ring
      rw [hL, hR] at hmul
      exact hmul
    have hEq := hderiv x
    change c * (1 + 3 * k * x ^ 2) / Real.cosh u ^ 2 = _ at hEq
    exact not_lt_of_ge hlhs ((hstrict.trans hrhs).trans_eq hEq.symm)

/-- PyTorch's `nn.GELU(approximate='tanh')` with the exact `√(2 / π)` constant
differs from exact-erf GELU. -/
theorem pytorch_tanh_not_exact :
    tanhApprox (Real.sqrt (2 / Real.pi)) (44715 / 1000000) ≠ forward :=
  tanhApprox_ne_forward _ _

/-- The actual tanh implementation differs from exact GELU, proved via the
constant-independent witness rather than rationality of the decimal constant. -/
theorem tanh_not_exact : VeriTile.Examples.approxGeLUScalar ≠ forward := by
  rw [approxGeLUScalar_eq_tanhApprox]
  exact tanhApprox_ne_forward _ _

end VeriTile.Bench.NanoGPT.GELU
