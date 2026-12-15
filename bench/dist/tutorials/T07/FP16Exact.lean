import bench.dist.tutorials.T07.Correct
import VeriTile.Triton.Float.ScalarOps
import VeriTile.Triton.Float.BitValueLaws
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! Result with an exact-summation premise for Tutorial 07 (K17/K18) against a separate
software IEEE 754 binary32-fold / binary16-rounding reference (`cellFP16Output`), in the style
of K10's `VeriTile.Bench.T05.BF16.source_ordered_launch` (#1734).

The T07 launch model itself still accumulates in `.real` (`contractOp` is `.dotAcc .fp16 .fp16 .real`,
`Proofs/GemmSegment.lean:21–25`), its `withPrecision` is the identity and `castFloat` does not round
(`Proofs/GemmSegment.lean:470`), and `VeriTile/Dist` has no rounding model. Under `ExactDot`
(every partial sum of the products in every reduction order is representable in IEEE 754 binary32,
and the final mathematical dot product is representable in IEEE 754 binary16), the real-valued
output cell of signed `VeriTile.Bench.T07.t07_implementsAll` equals the decoded value of the
separate software FP32-fold / FP16-rounding reference `cellFP16Output` in **any** reduction
order `ord` (`ord.Perm (List.finRange g.K)`).

**Scope limits (FP-04, FP-05, FP-12, DL-65):**
- The tutorial's own run uses `torch.randn` FP16 inputs (`07-overlapping-allgather-gemm-fixed.py:525–526`),
  for which `ExactDot` does not hold in practice, so this theorem does not cover the tutorial's own numeric run.
- The reduction order and internal rounding of `tl.dot` on the GPU are not modelled.
- This result says nothing about GPU values outside the exact-summation premise, gives no error bound,
  and distributed numerical results in general remain a boundary (DL-65).
- Reuses `VeriTile.Triton.FP.round`, `FP.add`, and `FP.mul` for binary32 arithmetic and adds
  a local software binary16 reference model without editing any frozen or `VeriTile/Triton` file.
- The theorems in this module are **unsigned** until the owner signs them. -/

namespace VeriTile.Bench.T07.FP16Exact
open VeriTile VeriTile.Triton VeriTile.Dist
open VeriTile.Bench.T07
open VeriTile.Bench.T07.AllSchedules

/-! ### Section 1: IEEE 754 binary16 (FP16) software value model -/

/-- A 16-bit IEEE 754 binary16 word (1 sign bit, 5 exponent bits with bias 15,
10 fraction bits), preserving signed zeros and NaN payloads. -/
structure FP16Word where
  bits : BitVec 16
  deriving Repr, BEq, DecidableEq

namespace FP16Word

def ofBits (n : Nat) : FP16Word := ⟨BitVec.ofNat 16 n⟩

def raw (x : FP16Word) : Nat := x.bits.toNat

def sign (x : FP16Word) : Bool := x.raw / 32768 != 0

def exponent (x : FP16Word) : Nat := (x.raw / 1024) % 32

def fraction (x : FP16Word) : Nat := x.raw % 1024

private def pack (negative : Bool) (exp frac : Nat) : FP16Word :=
  ofBits ((if negative then 32768 else 0) + exp * 1024 + frac)

def zero (negative : Bool := Bool.false) : FP16Word := pack negative 0 0

def infinity (negative : Bool := Bool.false) : FP16Word := pack negative 31 0

/-- Canonical positive quiet NaN for the software binary16 profile. -/
def qNaN : FP16Word := pack Bool.false 31 512

def maxFinite (negative : Bool := Bool.false) : FP16Word := pack negative 30 1023

/-- Exact decoding of an IEEE 754 binary16 word (exponent bias 15, 10 fraction bits). -/
def decode (x : FP16Word) : FP.Decoded :=
  let exp := x.exponent
  let frac := x.fraction
  if exp == 31 then
    if frac == 0 then .infinity x.sign
    else .nan x.sign (frac < 512) frac
  else
    let significand := if exp == 0 then frac else 1024 + frac
    let scale : Int := (if exp == 0 then -14 else (exp : Int) - 15) - 10
    .finite x.sign (Rat.ofInt significand * FP.pow2 scale)

/-- Finite rational projection of a binary16 word; `none` for infinity and NaN. -/
def toRat? (x : FP16Word) : Option Rat :=
  match x.decode with
  | .finite negative magnitude => some (if negative then -magnitude else magnitude)
  | _ => none

end FP16Word

private def roundMagnitudeNE (q : Rat) : Nat :=
  let n := q.num.natAbs / q.den
  let rem := q.num.natAbs % q.den
  let up := 2 * rem > q.den || (2 * rem == q.den && n % 2 == 1)
  if up then n + 1 else n

/-- Round an exact rational directly to IEEE 754 binary16 (round-to-nearest-even,
no subnormal flushing), mirroring `VeriTile.Triton.FP.round`. -/
def roundFP16 (q : Rat) (negativeZero : Bool := Bool.false) : FP16Word :=
  if q == 0 then FP16Word.zero negativeZero
  else
    let negative := q < 0
    let magnitude := q.abs
    let estimate : Int := (magnitude.num.natAbs.log2 : Int) - magnitude.den.log2
    let exponent := if magnitude < FP.pow2 estimate then estimate - 1 else estimate
    let step : Int := max exponent (-14) - 10
    let significand := roundMagnitudeNE (magnitude / FP.pow2 step)
    let carry := significand >= 2048
    let significand := if carry then significand / 2 else significand
    let exponent := step + 10 + (if carry then 1 else 0)
    if exponent > 15 then FP16Word.infinity negative
    else if significand < 1024 then
      FP16Word.ofBits ((if negative then 32768 else 0) + significand)
    else
      FP16Word.ofBits ((if negative then 32768 else 0) +
        (exponent + 15).toNat * 1024 + significand - 1024)

/-- Cast an IEEE 754 binary32 word to IEEE 754 binary16 (round-to-nearest-even,
no subnormal flushing), preserving signed zero, infinity, and canonical quiet NaN. -/
def fp32ToFP16 (x : FP.Value .fp32) : FP16Word :=
  match x.decode with
  | .nan .. => FP16Word.qNaN
  | .infinity negative => FP16Word.infinity negative
  | .finite negative magnitude =>
    roundFP16 (if negative then -magnitude else magnitude) negative

/-- Widen an IEEE 754 binary16 word to IEEE 754 binary32 via `FP.round .fp32 .ieeeValue`. -/
def fp16ToFP32 (x : FP16Word) : FP.Value .fp32 :=
  match x.decode with
  | .nan .. => FP.Value.qNaN .fp32
  | .infinity negative => FP.Value.infinity .fp32 negative
  | .finite negative magnitude =>
    FP.round .fp32 .ieeeValue (if negative then -magnitude else magnitude) negative

/-! ### Section 2: Representability, FP32 fold, and `ExactDot` premise -/

/-- Exact representability in IEEE 754 binary32 (nearest-even, no flushing) under
either signed-zero encoding, mirroring `VeriTile.Bench.T05.BF16.Representable`. -/
def RepresentableFP32 (q : Rat) : Prop :=
  ∀ zeroSign, (FP.round .fp32 .ieeeValue q zeroSign).toRat? = some q

/-- Exact representability in IEEE 754 binary16 (nearest-even, no flushing) under
either signed-zero encoding. -/
def RepresentableFP16 (q : Rat) : Prop :=
  ∀ zeroSign, (roundFP16 q zeroSign).toRat? = some q

/-- Every prefix sum of `xs` starting from `acc` is representable in IEEE 754 binary32. -/
def ExactPrefixFP32 (acc : Rat) : List Rat → Prop
  | [] => True
  | x :: xs => RepresentableFP32 (acc + x) ∧ ExactPrefixFP32 (acc + x) xs

/-- Exactness premise for one GEMM output cell of contraction length `K`:
for every reduction order `ord` (every permutation of `List.finRange K`), every partial
sum of the products `a k * b k` starting from `0` is representable in IEEE 754 binary32,
and the final mathematical dot product is representable in IEEE 754 binary16. -/
structure ExactDot {K : Nat} (a b : Fin K → Rat) : Prop where
  prefixFP32 : ∀ (ord : List (Fin K)), ord.Perm (List.finRange K) →
    ExactPrefixFP32 0 (ord.map fun k => a k * b k)
  finalFP16 : RepresentableFP16 (∑ k : Fin K, a k * b k)

/-- FP32 left fold starting from `+0.0` (matching `tl.zeros(..., dtype=tl.float32)`),
accumulating with `VeriTile.Triton.FP.add .ieeeValue`. -/
def fp32Fold (xs : List (FP.Value .fp32)) : FP.Value .fp32 :=
  xs.foldl (FP.add .ieeeValue) (FP.Value.zero .fp32)

/-- FP32 fold of the products `a k * b k` (widened from FP16 to FP32 and multiplied via
`FP.mul .ieeeValue`) in reduction order `ord`. -/
def fp32Dot {K : Nat} (a b : Fin K → FP16Word) (ord : List (Fin K)) : FP.Value .fp32 :=
  fp32Fold (ord.map fun k => FP.mul .ieeeValue (fp16ToFP32 (a k)) (fp16ToFP32 (b k)))

/-- FP32 fold of the products in reduction order `ord`, rounded once to IEEE 754 binary16. -/
def fp16Dot {K : Nat} (a b : Fin K → FP16Word) (ord : List (Fin K)) : FP16Word :=
  fp32ToFP16 (fp32Dot a b ord)

/-- Per-cell FP16 word output for T07 at destination rank `dst` and global coordinates
`(r, c)` under reduction order `ord`. -/
def cellFP16Output (g : GlobalShape) (aWord bWord : Nat → Nat → Nat → FP16Word)
    (dst : Fin g.w) (r c : Nat) (ord : List (Fin g.K)) : FP16Word :=
  fp16Dot (fun k => aWord (r / g.rows) (r % g.rows) k.val)
    (fun k => bWord dst.val c k.val) ord

/-! ### Section 3: Exact dyadic representability helpers (FP32 and FP16) -/

private theorem fp32_zero_toRat? (zeroSign : Bool) :
    (FP.Value.zero .fp32 zeroSign).toRat? = some 0 := by
  cases zeroSign <;> decide +kernel

private theorem fp16_zero_toRat? (zeroSign : Bool) :
    (FP16Word.zero zeroSign).toRat? = some 0 := by
  cases zeroSign <;> decide +kernel

theorem representableFP32_zero : RepresentableFP32 0 := by
  intro z
  cases z <;> decide +kernel

theorem representableFP16_zero : RepresentableFP16 0 := by
  intro z
  cases z <;> decide +kernel

private theorem round_fp32_zeroSign_irrel {q : Rat} (hq : q ≠ 0) (z₁ z₂ : Bool) :
    FP.round .fp32 .ieeeValue q z₁ = FP.round .fp32 .ieeeValue q z₂ := by
  unfold FP.round
  simp [beq_iff_eq, hq]

private theorem roundFP16_zeroSign_irrel {q : Rat} (hq : q ≠ 0) (z₁ z₂ : Bool) :
    roundFP16 q z₁ = roundFP16 q z₂ := by
  unfold roundFP16
  simp [beq_iff_eq, hq]

private theorem fp32_pack_lt (neg : Bool) (expNat n : Nat) (hexp : expNat < 255) (hn : n < 16777216) :
    (if neg then 2147483648 else 0) + expNat * 8388608 + n - 8388608 < 4294967296 := by
  cases neg <;> simp only [Bool.false_eq_true, ↓reduceIte] <;> omega

private theorem fp16_pack_lt (neg : Bool) (expNat n : Nat) (hexp : expNat < 31) (hn : n < 2048) :
    (if neg then 32768 else 0) + expNat * 1024 + n - 1024 < 65536 := by
  cases neg <;> simp only [Bool.false_eq_true, ↓reduceIte] <;> omega

private theorem packed_fp32_raw (neg : Bool) (expNat n fracNat : Nat)
    (hlo : 8388608 ≤ n) (hhi : n < 16777216) (hexp_lt : expNat < 255)
    (hfrac : fracNat = n - 8388608) :
    (FP.Value.ofBits .fp32
      ((if neg then 2 ^ (FP.Format.fp32.fractionBits + 8) else 0) +
        expNat * 2 ^ FP.Format.fp32.fractionBits + n - 2 ^ FP.Format.fp32.fractionBits)).raw =
      (if neg then 2147483648 else 0) + expNat * 8388608 + fracNat := by
  have hpow32 : (2 : Nat) ^ (23 + 9) = 4294967296 := by norm_num
  have hpow31 : (2 : Nat) ^ (23 + 8) = 2147483648 := by norm_num
  have hpow23 : (2 : Nat) ^ 23 = 8388608 := by norm_num
  simp only [FP.Value.raw, FP.Value.ofBits, FP.Format.width, FP.Format.fractionBits,
    BitVec.toNat_ofNat, hpow32, hpow31, hpow23]
  rw [Nat.mod_eq_of_lt (fp32_pack_lt neg expNat n hexp_lt hhi)]
  cases neg <;> simp only [Bool.false_eq_true, ↓reduceIte] <;> omega

private theorem fp32_fields_of_raw (neg : Bool) (expNat fracNat : Nat) (w : FP.Value .fp32)
    (hexp_lt : expNat < 255) (hfrac_lt : fracNat < 8388608)
    (hraw : w.raw = (if neg then 2147483648 else 0) + expNat * 8388608 + fracNat) :
    w.sign = neg ∧ w.exponent = expNat ∧ w.fraction = fracNat := by
  have hpow31 : (2 : Nat) ^ (23 + 8) = 2147483648 := by norm_num
  have hpow23 : (2 : Nat) ^ 23 = 8388608 := by norm_num
  have hmid_lt : expNat * 8388608 + fracNat < 2147483648 := by omega
  have hsplit : (if neg then 2147483648 else 0) + expNat * 8388608 + fracNat =
      8388608 * ((if neg then 256 else 0) + expNat) + fracNat := by
    cases neg <;> simp only [Bool.false_eq_true, ↓reduceIte] <;> omega
  refine ⟨?_, ?_, ?_⟩
  · unfold FP.Value.sign
    rw [hraw]
    simp only [FP.Format.fractionBits, hpow31]
    cases neg
    · simp only [Bool.false_eq_true, ↓reduceIte, Nat.zero_add]
      rw [Nat.div_eq_of_lt hmid_lt]; rfl
    · simp only [↓reduceIte]
      have hre : 2147483648 + expNat * 8388608 + fracNat =
          2147483648 * 1 + (expNat * 8388608 + fracNat) := by omega
      rw [hre, Nat.mul_add_div (by omega : 0 < 2147483648), Nat.div_eq_of_lt hmid_lt]
      rfl
  · unfold FP.Value.exponent
    rw [hraw, hsplit]
    simp only [FP.Format.fractionBits, hpow23]
    rw [Nat.mul_add_div (by omega : 0 < 8388608), Nat.div_eq_of_lt hfrac_lt, Nat.add_zero]
    cases neg
    · simp only [Bool.false_eq_true, ↓reduceIte, Nat.zero_add]
      exact Nat.mod_eq_of_lt (by omega)
    · simp only [↓reduceIte]
      rw [Nat.add_mod_left]
      exact Nat.mod_eq_of_lt (by omega)
  · unfold FP.Value.fraction
    rw [hraw, hsplit]
    simp only [FP.Format.fractionBits, hpow23]
    rw [Nat.mul_add_mod, Nat.mod_eq_of_lt hfrac_lt]

private theorem fp32_normal_toRat?_of_fields (neg : Bool) (expNat fracNat n : Nat) (e : Int)
    (w : FP.Value .fp32)
    (hsign : w.sign = neg) (hexp : w.exponent = expNat) (hfrac_eq : w.fraction = fracNat)
    (hexp_pos : 1 ≤ expNat) (hexp_lt : expNat < 255)
    (hsig : 2 ^ 23 + fracNat = n)
    (hscale : (expNat : Int) - 127 - (23 : Nat) = e) :
    w.toRat? = some (if neg then -((n : Rat) * FP.pow2 e) else (n : Rat) * FP.pow2 e) := by
  have hexp_ne255 : (expNat == 255) = Bool.false := by simp; omega
  have hexp_ne0 : (expNat == 0) = Bool.false := by simp; omega
  unfold FP.Value.toRat? FP.Value.decode
  rw [hexp, hfrac_eq, hsign]
  dsimp only
  rw [hexp_ne255, hexp_ne0]
  simp only [Bool.false_eq_true, ↓reduceIte, FP.Format.fractionBits]
  rw [hsig, hscale]
  rfl

private theorem packed_fp32_normal_toRat? (neg : Bool) (n : Nat) (e : Int)
    (hlo : 2 ^ 23 ≤ n) (hhi : n < 2 ^ 24)
    (helo : -126 ≤ e + 23) (hehi : e + 23 ≤ 127) :
    (FP.BitValueLaws.packed .fp32 neg n e).toRat? =
      some (if neg then -((n : Rat) * FP.pow2 e) else (n : Rat) * FP.pow2 e) := by
  have hlo' : 8388608 ≤ n := by simpa using hlo
  have hhi' : n < 16777216 := by simpa using hhi
  have hnotlt : ¬ n < 2 ^ FP.Format.fp32.fractionBits := by
    simp only [FP.Format.fractionBits]; omega
  unfold FP.BitValueLaws.packed
  rw [if_neg hnotlt]
  have hexp_pos : 1 ≤ (e + (FP.Format.fp32.fractionBits : Int) + 127).toNat := by
    simp only [FP.Format.fractionBits]; omega
  have hexp_lt : (e + (FP.Format.fp32.fractionBits : Int) + 127).toNat < 255 := by
    simp only [FP.Format.fractionBits]; omega
  have hraw := packed_fp32_raw neg (e + (FP.Format.fp32.fractionBits : Int) + 127).toNat n
    (n - 8388608) hlo' hhi' hexp_lt rfl
  obtain ⟨hsign, hexp, hfrac⟩ := fp32_fields_of_raw neg
    (e + (FP.Format.fp32.fractionBits : Int) + 127).toNat (n - 8388608) _
    hexp_lt (by omega) hraw
  have hpow23 : (2 : Nat) ^ 23 = 8388608 := by norm_num
  exact fp32_normal_toRat?_of_fields neg (e + (FP.Format.fp32.fractionBits : Int) + 127).toNat
    (n - 8388608) n e _ hsign hexp hfrac hexp_pos hexp_lt (by rw [hpow23]; omega)
    (by simp only [FP.Format.fractionBits]; omega)

/-- Every dyadic `± m * 2^e` with `m ≤ 2^24`, `-126 ≤ e`, and `e + 24 ≤ 127` is
exactly representable in IEEE 754 binary32. -/
theorem representableFP32_dyadic (neg : Bool) (m : Nat) (e : Int)
    (hm : m ≤ 2 ^ 24) (hlo : -126 ≤ e) (hhi : e + 24 ≤ 127) :
    RepresentableFP32 (if neg then -((m : Rat) * FP.pow2 e) else (m : Rat) * FP.pow2 e) := by
  by_cases hm0 : m = 0
  · subst hm0
    have hq : (if neg then -(((0 : Nat) : Rat) * FP.pow2 e) else ((0 : Nat) : Rat) * FP.pow2 e) = 0 := by
      cases neg <;> simp
    rw [hq]
    exact representableFP32_zero
  · have hmpos : 0 < m := Nat.pos_of_ne_zero hm0
    have hmag_pos : (0 : Rat) < (m : Rat) * FP.pow2 e :=
      mul_pos (by exact_mod_cast hmpos) (FP.BitValueLaws.pow2_pos e)
    have hq_ne : (if neg then -((m : Rat) * FP.pow2 e) else (m : Rat) * FP.pow2 e) ≠ 0 := by
      cases neg
      · exact ne_of_gt hmag_pos
      · exact neg_ne_zero.mpr (ne_of_gt hmag_pos)
    intro z
    rw [round_fp32_zeroSign_irrel hq_ne z neg]
    by_cases htop : m = 2 ^ 24
    · subst htop
      have heq : (((2 ^ 24 : Nat) : Rat) * FP.pow2 e) = (((2 ^ 23 : Nat) : Rat) * FP.pow2 (e + 1)) := by
        rw [VeriTile.Triton.Random.RoundBridge.pow2_eq_zpow,
          VeriTile.Triton.Random.RoundBridge.pow2_eq_zpow,
          zpow_add₀ (by norm_num : (2 : Rat) ≠ 0), zpow_one]
        push_cast
        ring
      have hscale : FP.BitValueLaws.ExactScale .fp32 (2 ^ 23) (e + 1) := by
        refine ⟨by decide, by decide, ?_, ?_, Or.inl (by decide)⟩ <;>
          simp only [FP.Format.fractionBits] <;> omega
      rw [heq, FP.BitValueLaws.round_scaled .fp32 neg (2 ^ 23) (e + 1) hscale]
      exact packed_fp32_normal_toRat? neg (2 ^ 23) (e + 1) (le_refl _) (by decide) (by omega) (by omega)
    · have hmlt : m < 2 ^ 24 := by omega
      have hlog_lt : m.log2 < 24 := (Nat.log2_lt hm0).mpr hmlt
      let s : Nat := 23 - m.log2
      let n : Nat := m * 2 ^ s
      let e' : Int := e - (s : Int)
      have hn_lo : 2 ^ 23 ≤ n := by
        have h1 : 2 ^ m.log2 ≤ m := Nat.log2_self_le hm0
        have h2 : 2 ^ m.log2 * 2 ^ s ≤ m * 2 ^ s := Nat.mul_le_mul_right _ h1
        have hpow : 2 ^ m.log2 * 2 ^ s = 2 ^ 23 := by
          rw [← Nat.pow_add]
          congr 1
          omega
        omega
      have hn_hi : n < 2 ^ 24 := by
        have h1 : m < 2 ^ (m.log2 + 1) := Nat.lt_log2_self
        have h2 : m * 2 ^ s < 2 ^ (m.log2 + 1) * 2 ^ s :=
          Nat.mul_lt_mul_of_pos_right h1 (by positivity)
        have hpow : 2 ^ (m.log2 + 1) * 2 ^ s = 2 ^ 24 := by
          rw [← Nat.pow_add]
          congr 1
          omega
        omega
      have heq : ((m : Rat) * FP.pow2 e) = ((n : Rat) * FP.pow2 e') := by
        rw [VeriTile.Triton.Random.RoundBridge.pow2_eq_zpow,
          VeriTile.Triton.Random.RoundBridge.pow2_eq_zpow]
        have he_split : e = (s : Int) + e' := by omega
        rw [he_split, zpow_add₀ (by norm_num : (2 : Rat) ≠ 0), zpow_natCast]
        simp only [n, Nat.cast_mul, Nat.cast_pow, Nat.cast_ofNat]
        ring
      have hscale : FP.BitValueLaws.ExactScale .fp32 n e' := by
        refine ⟨by omega, ?_, ?_, ?_, Or.inl ?_⟩ <;>
          simp only [FP.Format.fractionBits] <;> omega
      rw [heq, FP.BitValueLaws.round_scaled .fp32 neg n e' hscale]
      exact packed_fp32_normal_toRat? neg n e' hn_lo hn_hi (by omega) (by omega)

/-- Every integer `z` with `|z| ≤ 2^24` is exactly representable in IEEE 754 binary32. -/
theorem representableFP32_int (z : Int) (hz : z.natAbs ≤ 2 ^ 24) :
    RepresentableFP32 (z : Rat) := by
  have h := representableFP32_dyadic (decide (z < 0)) z.natAbs 0 hz (by omega) (by omega)
  have hpow : FP.pow2 0 = 1 := by decide
  rw [hpow, mul_one] at h
  have hcast : (if decide (z < 0) then -(z.natAbs : Rat) else (z.natAbs : Rat)) = (z : Rat) := by
    by_cases hlt : z < 0
    · simp only [hlt, decide_true, ↓reduceIte]
      have : ((z.natAbs : Int) : Rat) = -(z : Rat) := by
        have hneg : (z.natAbs : Int) = -z := Int.ofNat_natAbs_of_nonpos (le_of_lt hlt)
        exact_mod_cast hneg
      have h2 : (z.natAbs : Rat) = -(z : Rat) := by simpa using this
      linarith
    · simp only [hlt, decide_false, Bool.false_eq_true, ↓reduceIte]
      have hnn : (z.natAbs : Int) = z := Int.natAbs_of_nonneg (not_lt.mp hlt)
      have : ((z.natAbs : Int) : Rat) = (z : Rat) := congrArg (Int.cast : Int → Rat) hnn
      simpa using this
  rwa [hcast] at h

/-- Every finite IEEE 754 binary16 word is exactly representable in IEEE 754 binary32. -/
theorem fp16_representableFP32 (w : FP16Word) (q : Rat) (h : w.toRat? = some q) :
    RepresentableFP32 q := by
  unfold FP16Word.toRat? FP16Word.decode at h
  by_cases he31 : w.exponent = 31
  · by_cases hfr : w.fraction = 0 <;> simp [he31, hfr] at h
  · have hexp_lt : w.exponent < 31 := by
      have : w.exponent < 32 := Nat.mod_lt _ (by decide)
      omega
    have hfrac_lt : w.fraction < 1024 := Nat.mod_lt _ (by decide)
    have h31 : (w.exponent == 31) = Bool.false := by simp [he31]
    simp only [h31, Bool.false_eq_true, ↓reduceIte] at h
    injection h with hq
    subst q
    set sig : Nat := if w.exponent == 0 then w.fraction else 1024 + w.fraction
    set scale : Int := (if w.exponent == 0 then -14 else (w.exponent : Int) - 15) - 10
    have hsig : sig ≤ 2 ^ 24 := by
      by_cases h0 : w.exponent = 0 <;> simp [sig, h0] <;> omega
    have hlo : -126 ≤ scale := by
      by_cases h0 : w.exponent = 0
      · simp [scale, h0]
      · simp [scale, h0]; omega
    have hhi : scale + 24 ≤ 127 := by
      by_cases h0 : w.exponent = 0
      · simp [scale, h0]
      · simp [scale, h0]; omega
    exact representableFP32_dyadic w.sign sig scale hsig hlo hhi

/-- The exact product of any two finite IEEE 754 binary16 words is unconditionally
representable in IEEE 754 binary32 (significand product `< 2^22 < 2^24`, scale in `[-48, 10]`). -/
theorem fp16_mul_representableFP32 (wa wb : FP16Word) (qa qb : Rat)
    (ha : wa.toRat? = some qa) (hb : wb.toRat? = some qb) :
    RepresentableFP32 (qa * qb) := by
  unfold FP16Word.toRat? FP16Word.decode at ha hb
  by_cases ha31 : wa.exponent = 31
  · by_cases hfr : wa.fraction = 0 <;> simp [ha31, hfr] at ha
  · by_cases hb31 : wb.exponent = 31
    · by_cases hfr : wb.fraction = 0 <;> simp [hb31, hfr] at hb
    · have ha_exp : wa.exponent < 31 := by
        have : wa.exponent < 32 := Nat.mod_lt _ (by decide)
        omega
      have hb_exp : wb.exponent < 31 := by
        have : wb.exponent < 32 := Nat.mod_lt _ (by decide)
        omega
      have ha_frac : wa.fraction < 1024 := Nat.mod_lt _ (by decide)
      have hb_frac : wb.fraction < 1024 := Nat.mod_lt _ (by decide)
      have ha31f : (wa.exponent == 31) = Bool.false := by simp [ha31]
      have hb31f : (wb.exponent == 31) = Bool.false := by simp [hb31]
      simp only [ha31f, Bool.false_eq_true, ↓reduceIte] at ha
      simp only [hb31f, Bool.false_eq_true, ↓reduceIte] at hb
      injection ha with hqa; injection hb with hqb
      subst qa; subst qb
      set siga : Nat := if wa.exponent == 0 then wa.fraction else 1024 + wa.fraction
      set sigb : Nat := if wb.exponent == 0 then wb.fraction else 1024 + wb.fraction
      set sca : Int := (if wa.exponent == 0 then -14 else (wa.exponent : Int) - 15) - 10
      set scb : Int := (if wb.exponent == 0 then -14 else (wb.exponent : Int) - 15) - 10
      have hsiga : siga < 2048 := by by_cases h0 : wa.exponent = 0 <;> simp [siga, h0] <;> omega
      have hsigb : sigb < 2048 := by by_cases h0 : wb.exponent = 0 <;> simp [sigb, h0] <;> omega
      have hmul_le : siga * sigb ≤ 2 ^ 24 := by
        have h1 : siga * sigb ≤ 2048 * 2048 := Nat.mul_le_mul (le_of_lt hsiga) (le_of_lt hsigb)
        omega
      have hsca_lo : -24 ≤ sca := by
        by_cases h0 : wa.exponent = 0
        · simp [sca, h0]
        · simp [sca, h0]; omega
      have hsca_hi : sca ≤ 5 := by
        by_cases h0 : wa.exponent = 0
        · simp [sca, h0]
        · simp [sca, h0]; omega
      have hscb_lo : -24 ≤ scb := by
        by_cases h0 : wb.exponent = 0
        · simp [scb, h0]
        · simp [scb, h0]; omega
      have hscb_hi : scb ≤ 5 := by
        by_cases h0 : wb.exponent = 0
        · simp [scb, h0]
        · simp [scb, h0]; omega
      have hprod_eq :
          (if wa.sign then -(Rat.ofInt siga * FP.pow2 sca) else Rat.ofInt siga * FP.pow2 sca) *
          (if wb.sign then -(Rat.ofInt sigb * FP.pow2 scb) else Rat.ofInt sigb * FP.pow2 scb) =
          (if (wa.sign != wb.sign) then -(((siga * sigb : Nat) : Rat) * FP.pow2 (sca + scb))
           else ((siga * sigb : Nat) : Rat) * FP.pow2 (sca + scb)) := by
        change (if wa.sign then -((siga : Rat) * FP.pow2 sca) else (siga : Rat) * FP.pow2 sca) *
          (if wb.sign then -((sigb : Rat) * FP.pow2 scb) else (sigb : Rat) * FP.pow2 scb) = _
        rw [VeriTile.Triton.Random.RoundBridge.pow2_eq_zpow,
          VeriTile.Triton.Random.RoundBridge.pow2_eq_zpow,
          VeriTile.Triton.Random.RoundBridge.pow2_eq_zpow,
          zpow_add₀ (by norm_num : (2 : Rat) ≠ 0)]
        cases wa.sign <;> cases wb.sign <;> simp <;> ring
      rw [hprod_eq]
      exact representableFP32_dyadic (wa.sign != wb.sign) (siga * sigb) (sca + scb)
        hmul_le (by omega) (by omega)

private theorem roundMagnitudeNE_nat (n : Nat) : roundMagnitudeNE (n : Rat) = n := by
  unfold roundMagnitudeNE
  simp only [Rat.num_natCast, Rat.den_natCast, Int.natAbs_natCast, Nat.div_one, Nat.mod_one,
    Nat.mul_zero, gt_iff_lt, Nat.not_lt_zero, decide_false, Bool.false_or]
  simp

private theorem roundFP16_normal_toRat? (neg : Bool) (n : Nat) (e : Int)
    (hnlo : 1024 ≤ n) (hnhi : n < 2048) (helo : -14 ≤ e + 10) (hehi : e + 10 ≤ 15) :
    (roundFP16 (if neg then -((n : Rat) * FP.pow2 e) else (n : Rat) * FP.pow2 e) neg).toRat? =
      some (if neg then -((n : Rat) * FP.pow2 e) else (n : Rat) * FP.pow2 e) := by
  have hnpos : 0 < n := by omega
  have hm : (0 : Rat) < (n : Rat) * FP.pow2 e :=
    mul_pos (by exact_mod_cast hnpos) (FP.BitValueLaws.pow2_pos e)
  have hlog : n.log2 = 10 := by
    have h1 : 10 ≤ n.log2 := (Nat.le_log2 (by omega)).mpr hnlo
    have h2 : n.log2 < 11 := (Nat.log2_lt (by omega)).mpr hnhi
    omega
  have hest : ((((n : Rat) * FP.pow2 e).num.natAbs.log2 : Int) -
      ((n : Rat) * FP.pow2 e).den.log2) = 10 + e := by
    rw [FP.BitValueLaws.scaled_exponent_estimate n e hnpos, hlog]
    rfl
  have hlower : FP.pow2 (10 + e) ≤ (n : Rat) * FP.pow2 e := by
    simpa [hlog] using FP.BitValueLaws.scaled_lower n e hnpos
  have hstep : max (10 + e) (-14) - 10 = e := by
    rw [max_eq_left (by omega)]
    omega
  have hs : roundMagnitudeNE (((n : Rat) * FP.pow2 e) / FP.pow2 e) = n := by
    rw [mul_div_cancel_right₀ _ (FP.BitValueLaws.pow2_ne_zero e), roundMagnitudeNE_nat]
  have hround_eq :
      roundFP16 (if neg then -((n : Rat) * FP.pow2 e) else (n : Rat) * FP.pow2 e) neg =
      FP16Word.ofBits ((if neg then 32768 else 0) + (e + 10 + 15).toNat * 1024 + n - 1024) := by
    unfold roundFP16
    cases neg
    · simp only [Bool.false_eq_true, ↓reduceIte, beq_iff_eq, ne_of_gt hm,
        not_lt_of_ge hm.le, Rat.abs_of_nonneg hm.le, hest, not_lt_of_ge hlower,
        hstep, hs, show ¬ n ≥ 2048 by omega, show ¬ n < 1024 by omega, Int.add_zero,
        show ¬ e + 10 > 15 by omega]
    · simp only [↓reduceIte, beq_iff_eq, neg_ne_zero.mpr (ne_of_gt hm),
        neg_lt_zero.mpr hm, Rat.abs_neg, Rat.abs_of_nonneg hm.le, hest, not_lt_of_ge hlower,
        hstep, hs, show ¬ n ≥ 2048 by omega, show ¬ n < 1024 by omega, Int.add_zero,
        show ¬ e + 10 > 15 by omega]
  rw [hround_eq]
  set expNat : Nat := (e + 10 + 15).toNat
  set fracNat : Nat := n - 1024
  have hexp_pos : 1 ≤ expNat := by simp only [expNat]; omega
  have hexp_lt : expNat < 31 := by simp only [expNat]; omega
  have hfrac_lt : fracNat < 1024 := by omega
  have hpow16 : (2 : Nat) ^ 16 = 65536 := by norm_num
  have hraw : (FP16Word.ofBits ((if neg then 32768 else 0) + expNat * 1024 + n - 1024)).raw =
      (if neg then 32768 else 0) + expNat * 1024 + fracNat := by
    simp only [FP16Word.raw, FP16Word.ofBits, BitVec.toNat_ofNat, hpow16]
    rw [Nat.mod_eq_of_lt (fp16_pack_lt neg expNat n hexp_lt hnhi)]
    cases neg <;> simp only [Bool.false_eq_true, ↓reduceIte] <;> omega
  have hsign : (FP16Word.ofBits ((if neg then 32768 else 0) + expNat * 1024 + n - 1024)).sign = neg := by
    unfold FP16Word.sign
    rw [hraw]
    cases neg
    · have hdiv : ((if Bool.false then 32768 else 0) + expNat * 1024 + fracNat) / 32768 = 0 := by
        simp only [Bool.false_eq_true, ↓reduceIte]; omega
      rw [hdiv]; rfl
    · have hdiv : ((if Bool.true then 32768 else 0) + expNat * 1024 + fracNat) / 32768 = 1 := by
        simp only [↓reduceIte]; omega
      rw [hdiv]; rfl
  have hexp : (FP16Word.ofBits ((if neg then 32768 else 0) + expNat * 1024 + n - 1024)).exponent = expNat := by
    unfold FP16Word.exponent
    rw [hraw]
    cases neg <;> simp only [Bool.false_eq_true, ↓reduceIte] <;> omega
  have hfrac : (FP16Word.ofBits ((if neg then 32768 else 0) + expNat * 1024 + n - 1024)).fraction = fracNat := by
    unfold FP16Word.fraction
    rw [hraw]
    cases neg <;> simp only [Bool.false_eq_true, ↓reduceIte] <;> omega
  have hexp_ne31 : (expNat == 31) = Bool.false := by simp; omega
  have hexp_ne0 : (expNat == 0) = Bool.false := by simp; omega
  have hscale : (expNat : Int) - 15 - 10 = e := by simp only [expNat]; omega
  have hsig : 1024 + fracNat = n := by omega
  unfold FP16Word.toRat? FP16Word.decode
  rw [hexp, hfrac, hsign]
  dsimp only
  rw [hexp_ne31, hexp_ne0]
  simp only [Bool.false_eq_true, ↓reduceIte]
  rw [hsig, hscale]
  rfl

/-- Every dyadic `± m * 2^e` with `m ≤ 2048`, `-14 ≤ e`, and `e + 11 ≤ 15` is
exactly representable in IEEE 754 binary16. -/
theorem representableFP16_dyadic (neg : Bool) (m : Nat) (e : Int)
    (hm : m ≤ 2048) (hlo : -14 ≤ e) (hhi : e + 11 ≤ 15) :
    RepresentableFP16 (if neg then -((m : Rat) * FP.pow2 e) else (m : Rat) * FP.pow2 e) := by
  by_cases hm0 : m = 0
  · subst hm0
    have hq : (if neg then -(((0 : Nat) : Rat) * FP.pow2 e) else ((0 : Nat) : Rat) * FP.pow2 e) = 0 := by
      cases neg <;> simp
    rw [hq]
    exact representableFP16_zero
  · have hmpos : 0 < m := Nat.pos_of_ne_zero hm0
    have hmag_pos : (0 : Rat) < (m : Rat) * FP.pow2 e :=
      mul_pos (by exact_mod_cast hmpos) (FP.BitValueLaws.pow2_pos e)
    have hq_ne : (if neg then -((m : Rat) * FP.pow2 e) else (m : Rat) * FP.pow2 e) ≠ 0 := by
      cases neg
      · exact ne_of_gt hmag_pos
      · exact neg_ne_zero.mpr (ne_of_gt hmag_pos)
    intro z
    rw [roundFP16_zeroSign_irrel hq_ne z neg]
    by_cases htop : m = 2048
    · subst htop
      have heq : (((2048 : Nat) : Rat) * FP.pow2 e) = (((1024 : Nat) : Rat) * FP.pow2 (e + 1)) := by
        rw [VeriTile.Triton.Random.RoundBridge.pow2_eq_zpow,
          VeriTile.Triton.Random.RoundBridge.pow2_eq_zpow,
          zpow_add₀ (by norm_num : (2 : Rat) ≠ 0), zpow_one]
        push_cast
        ring
      rw [heq]
      exact roundFP16_normal_toRat? neg 1024 (e + 1) (le_refl _) (by decide) (by omega) (by omega)
    · have hmlt : m < 2048 := by omega
      have hlog_lt : m.log2 < 11 := (Nat.log2_lt hm0).mpr hmlt
      let s : Nat := 10 - m.log2
      let n : Nat := m * 2 ^ s
      let e' : Int := e - (s : Int)
      have hn_lo : 1024 ≤ n := by
        have h1 : 2 ^ m.log2 ≤ m := Nat.log2_self_le hm0
        have h2 : 2 ^ m.log2 * 2 ^ s ≤ m * 2 ^ s := Nat.mul_le_mul_right _ h1
        have hpow : 2 ^ m.log2 * 2 ^ s = 2 ^ 10 := by
          rw [← Nat.pow_add]; congr 1; omega
        omega
      have hn_hi : n < 2048 := by
        have h1 : m < 2 ^ (m.log2 + 1) := Nat.lt_log2_self
        have h2 : m * 2 ^ s < 2 ^ (m.log2 + 1) * 2 ^ s :=
          Nat.mul_lt_mul_of_pos_right h1 (by positivity)
        have hpow : 2 ^ (m.log2 + 1) * 2 ^ s = 2 ^ 11 := by
          rw [← Nat.pow_add]; congr 1; omega
        omega
      have heq : ((m : Rat) * FP.pow2 e) = ((n : Rat) * FP.pow2 e') := by
        rw [VeriTile.Triton.Random.RoundBridge.pow2_eq_zpow,
          VeriTile.Triton.Random.RoundBridge.pow2_eq_zpow]
        have he_split : e = (s : Int) + e' := by omega
        rw [he_split, zpow_add₀ (by norm_num : (2 : Rat) ≠ 0), zpow_natCast]
        simp only [n, Nat.cast_mul, Nat.cast_pow, Nat.cast_ofNat]
        ring
      rw [heq]
      exact roundFP16_normal_toRat? neg n e' hn_lo hn_hi (by omega) (by omega)

/-- Every integer `z` with `|z| ≤ 2048` is exactly representable in IEEE 754 binary16. -/
theorem representableFP16_int (z : Int) (hz : z.natAbs ≤ 2048) :
    RepresentableFP16 (z : Rat) := by
  have h := representableFP16_dyadic (decide (z < 0)) z.natAbs 0 hz (by omega) (by omega)
  have hpow : FP.pow2 0 = 1 := by decide
  rw [hpow, mul_one] at h
  have hcast : (if decide (z < 0) then -(z.natAbs : Rat) else (z.natAbs : Rat)) = (z : Rat) := by
    by_cases hlt : z < 0
    · simp only [hlt, decide_true, ↓reduceIte]
      have hneg : (z.natAbs : Int) = -z := Int.ofNat_natAbs_of_nonpos (le_of_lt hlt)
      have h2 : (z.natAbs : Rat) = -(z : Rat) := by
        have : ((z.natAbs : Int) : Rat) = ((-z : Int) : Rat) := congrArg (Int.cast : Int → Rat) hneg
        simpa using this
      linarith
    · simp only [hlt, decide_false, Bool.false_eq_true, ↓reduceIte]
      have hnn : (z.natAbs : Int) = z := Int.natAbs_of_nonneg (not_lt.mp hlt)
      have : ((z.natAbs : Int) : Rat) = (z : Rat) := congrArg (Int.cast : Int → Rat) hnn
      simpa using this
  rwa [hcast] at h

/-- Sufficient condition for `ExactDot` at arbitrary contraction length `K`: when every
product is an integer `p k : Int`, the L1 sum `∑ |p k|` fits in `2^24` (so every partial
sum in every permutation is representable in FP32), and the final sum fits in `2048`
(so the final value is representable in FP16). -/
theorem exactDot_of_int {K : Nat} (a b : Fin K → Rat) (p : Fin K → Int)
    (hp : ∀ k, a k * b k = (p k : Rat))
    (hL1 : (∑ k : Fin K, (p k).natAbs) ≤ 2 ^ 24)
    (hFinal : (∑ k : Fin K, p k).natAbs ≤ 2048) :
    ExactDot a b := by
  have hprefix_int : ∀ (acc : Int) (xs : List Int),
      acc.natAbs + (xs.map Int.natAbs).sum ≤ 2 ^ 24 →
      ExactPrefixFP32 (acc : Rat) (xs.map fun z : Int => (z : Rat)) := by
    intro acc xs
    induction xs generalizing acc with
    | nil => intro _; trivial
    | cons x rest ih =>
      intro hbound
      simp only [List.map_cons, List.sum_cons] at hbound ⊢
      have hstep : (acc + x).natAbs ≤ acc.natAbs + x.natAbs := Int.natAbs_add_le acc x
      refine ⟨?_, ?_⟩
      · rw [← Int.cast_add]
        exact representableFP32_int (acc + x) (by omega)
      · rw [← Int.cast_add]
        exact ih (acc + x) (by omega)
  refine ⟨?_, ?_⟩
  · intro ord hperm
    have hmap : (ord.map fun k => a k * b k) = (ord.map p).map (fun z : Int => (z : Rat)) := by
      rw [List.map_map]
      congr 1
      funext k
      exact hp k
    rw [hmap]
    have hsum_perm : ((ord.map p).map Int.natAbs).sum = ∑ k : Fin K, (p k).natAbs := by
      rw [List.map_map]
      have hp' : (ord.map (Int.natAbs ∘ p)).Perm ((List.finRange K).map (Int.natAbs ∘ p)) :=
        hperm.map _
      rw [hp'.sum_eq, ← Fin.sum_univ_def]
      rfl
    have h0 := hprefix_int 0 (ord.map p) (by rw [Int.natAbs_zero, Nat.zero_add, hsum_perm]; exact hL1)
    simpa using h0
  · have hsum : (∑ k : Fin K, a k * b k) = ((∑ k : Fin K, p k : Int) : Rat) := by
      simp [hp]
    rw [hsum]
    exact representableFP16_int _ hFinal

/-! ### Section 4: Exactness of FP32 fold and FP16 rounding (pure algebraic/FP layer) -/

theorem add_fp32_exact (x y : FP.Value .fp32) (a b : Rat)
    (hx : x.toRat? = some a) (hy : y.toRat? = some b)
    (hsum : RepresentableFP32 (a + b)) :
    (FP.add .ieeeValue x y).toRat? = some (a + b) := by
  cases dx : x.decode with
  | nan _ _ _ => simp [FP.Value.toRat?, dx] at hx
  | infinity _ => simp [FP.Value.toRat?, dx] at hx
  | finite sx ax =>
    cases dy : y.decode with
    | nan _ _ _ => simp [FP.Value.toRat?, dy] at hy
    | infinity _ => simp [FP.Value.toRat?, dy] at hy
    | finite sy by' =>
      simp [FP.Value.toRat?, dx] at hx
      simp [FP.Value.toRat?, dy] at hy
      subst a; subst b
      unfold FP.add FP.prepare
      simp only [FP.Config.ieeeValue, Bool.false_and, Bool.false_eq_true, ↓reduceIte]
      rw [dx, dy]
      change (FP.round .fp32 .ieeeValue
        ((if sx then -ax else ax) + (if sy then -by' else by')) _).toRat? = _
      exact hsum _

theorem mul_fp32_exact (x y : FP.Value .fp32) (a b : Rat)
    (hx : x.toRat? = some a) (hy : y.toRat? = some b)
    (hprod : RepresentableFP32 (a * b)) :
    (FP.mul .ieeeValue x y).toRat? = some (a * b) := by
  cases dx : x.decode with
  | nan _ _ _ => simp [FP.Value.toRat?, dx] at hx
  | infinity _ => simp [FP.Value.toRat?, dx] at hx
  | finite sx ax =>
    cases dy : y.decode with
    | nan _ _ _ => simp [FP.Value.toRat?, dy] at hy
    | infinity _ => simp [FP.Value.toRat?, dy] at hy
    | finite sy by' =>
      simp [FP.Value.toRat?, dx] at hx
      simp [FP.Value.toRat?, dy] at hy
      subst a; subst b
      unfold FP.mul FP.prepare
      simp only [FP.Config.ieeeValue, Bool.false_and, Bool.false_eq_true, ↓reduceIte]
      rw [dx, dy]
      have hmul : (if (sx != sy) then -(ax * by') else ax * by') =
          (if sx then -ax else ax) * (if sy then -by' else by') := by
        cases sx <;> cases sy <;> simp
      change (FP.round .fp32 .ieeeValue
        (if (sx != sy) then -(ax * by') else ax * by') (sx != sy)).toRat? = _
      rw [hmul]
      exact hprod _

theorem fp16ToFP32_toRat? (x : FP16Word) (q : Rat) (hx : x.toRat? = some q) :
    (fp16ToFP32 x).toRat? = some q := by
  have hrep := fp16_representableFP32 x q hx
  cases dx : x.decode with
  | nan _ _ _ => simp [FP16Word.toRat?, dx] at hx
  | infinity _ => simp [FP16Word.toRat?, dx] at hx
  | finite s m =>
    simp [FP16Word.toRat?, dx] at hx
    subst q
    simp only [fp16ToFP32, dx]
    exact hrep s

theorem fp32ToFP16_exact (x : FP.Value .fp32) (q : Rat)
    (hx : x.toRat? = some q) (hrep : RepresentableFP16 q) :
    (fp32ToFP16 x).toRat? = some q := by
  cases dx : x.decode with
  | nan _ _ _ => simp [FP.Value.toRat?, dx] at hx
  | infinity _ => simp [FP.Value.toRat?, dx] at hx
  | finite s m =>
    simp [FP.Value.toRat?, dx] at hx
    subst q
    simp only [fp32ToFP16, dx]
    exact hrep s

private theorem foldl_fp32_exact {ι : Type} (word : ι → FP.Value .fp32) (val : ι → Rat)
    (hval : ∀ i, (word i).toRat? = some (val i)) (rest : List ι)
    (acc : FP.Value .fp32) (q : Rat) (hacc : acc.toRat? = some q)
    (hexact : ExactPrefixFP32 q (rest.map val)) :
    ((rest.map word).foldl (FP.add .ieeeValue) acc).toRat? =
      some ((rest.map val).foldl (· + ·) q) := by
  induction rest generalizing acc q with
  | nil => exact hacc
  | cons head tail ih =>
    exact ih _ _ (add_fp32_exact _ _ _ _ hacc (hval head) hexact.1) hexact.2

private theorem foldl_add_rat (xs : List Rat) (acc : Rat) :
    xs.foldl (· + ·) acc = acc + xs.sum := by
  induction xs generalizing acc with
  | nil => simp
  | cons x rest ih =>
    simp [List.foldl_cons, List.sum_cons, ih, add_assoc]

/-- Under `ExactPrefixFP32 0`, `fp32Fold` computes the exact rational sum of its summands. -/
theorem fp32Fold_exact {ι : Type} (word : ι → FP.Value .fp32) (val : ι → Rat)
    (hval : ∀ i, (word i).toRat? = some (val i)) (ord : List ι)
    (hexact : ExactPrefixFP32 0 (ord.map val)) :
    (fp32Fold (ord.map word)).toRat? = some (ord.map val).sum := by
  unfold fp32Fold
  rw [foldl_fp32_exact word val hval ord (FP.Value.zero .fp32) 0 (fp32_zero_toRat? Bool.false) hexact,
    foldl_add_rat, zero_add]

/-- Under `ExactDot`, the FP32 fold of the widened FP16 products decodes to the exact
mathematical dot product in **any** reduction order `ord`. -/
theorem fp32Dot_exact {K : Nat} (a b : Fin K → FP16Word) (aVal bVal : Fin K → Rat)
    (ha : ∀ k, (a k).toRat? = some (aVal k))
    (hb : ∀ k, (b k).toRat? = some (bVal k))
    (hexact : ExactDot aVal bVal)
    (ord : List (Fin K)) (hord : ord.Perm (List.finRange K)) :
    (fp32Dot a b ord).toRat? = some (∑ k : Fin K, aVal k * bVal k) := by
  have hprod : ∀ k, (FP.mul .ieeeValue (fp16ToFP32 (a k)) (fp16ToFP32 (b k))).toRat? =
      some (aVal k * bVal k) := fun k =>
    mul_fp32_exact _ _ _ _ (fp16ToFP32_toRat? (a k) (aVal k) (ha k))
      (fp16ToFP32_toRat? (b k) (bVal k) (hb k))
      (fp16_mul_representableFP32 (a k) (b k) (aVal k) (bVal k) (ha k) (hb k))
  unfold fp32Dot
  rw [fp32Fold_exact _ (fun k => aVal k * bVal k) hprod ord (hexact.prefixFP32 ord hord)]
  congr 1
  have hp : (ord.map fun k => aVal k * bVal k).Perm ((List.finRange K).map fun k => aVal k * bVal k) :=
    hord.map _
  rw [hp.sum_eq, ← Fin.sum_univ_def]

/-- Under `ExactDot`, the FP32 fold of the products in **any** reduction order `ord`,
rounded once to IEEE 754 binary16, decodes to the exact mathematical dot product. -/
theorem fp16Dot_exact {K : Nat} (a b : Fin K → FP16Word) (aVal bVal : Fin K → Rat)
    (ha : ∀ k, (a k).toRat? = some (aVal k))
    (hb : ∀ k, (b k).toRat? = some (bVal k))
    (hexact : ExactDot aVal bVal)
    (ord : List (Fin K)) (hord : ord.Perm (List.finRange K)) :
    (fp16Dot a b ord).toRat? = some (∑ k : Fin K, aVal k * bVal k) :=
  fp32ToFP16_exact (fp32Dot a b ord) _ (fp32Dot_exact a b aVal bVal ha hb hexact ord hord)
    hexact.finalFP16

/-! ### Section 5: Connection to signed `allGatherGemm` and signed `t07_implementsAll` -/

noncomputable section

/-- Unsigned (pending owner sign-off, #1734). **Spec-level exact-case FP16 theorem for T07**:
at any destination rank `dst` and in-bounds coordinate `(r, c)`, when `aWord` and `bWord`
decode to `aVal` and `bVal` and the cell satisfies `ExactDot`, `cellFP16Output` (FP32 fold
in **any** reduction order `ord`, rounded once to IEEE 754 binary16) decodes to the exact
signed S7.1 `allGatherGemm` value. -/
theorem allGatherGemm_eq_fp16Dot (g : GlobalShape)
    (aWord bWord : Nat → Nat → Nat → FP16Word)
    (aVal bVal : Nat → Nat → Nat → Rat)
    (dst : Fin g.w) (r c : Nat) (hr : r < g.M) (hc : c < g.N)
    (hA : ∀ (k : Fin g.K), (aWord (r / g.rows) (r % g.rows) k.val).toRat? =
      some (aVal (r / g.rows) (r % g.rows) k.val))
    (hB : ∀ (k : Fin g.K), (bWord dst.val c k.val).toRat? = some (bVal dst.val c k.val))
    (hExact : ExactDot (fun k : Fin g.K => aVal (r / g.rows) (r % g.rows) k.val)
      (fun k : Fin g.K => bVal dst.val c k.val))
    (ord : List (Fin g.K)) (hord : ord.Perm (List.finRange g.K)) :
    ((cellFP16Output g aWord bWord dst r c ord).toRat?).map (fun q : Rat => (q : ℝ)) =
      some (allGatherGemm
        (specA g (fun r' row k => (aVal r' row k : ℝ)))
        (specB g (fun d col k => (bVal d col k : ℝ))) dst
        (finProdFinEquiv
          (⟨r / g.rows, (Nat.div_lt_iff_lt_mul g.posRows).mpr (by simpa [GlobalShape.M, Nat.mul_comm] using hr)⟩,
           ⟨r % g.rows, Nat.mod_lt r g.posRows⟩),
         ⟨c, hc⟩, PUnit.unit)) := by
  unfold cellFP16Output
  rw [fp16Dot_exact _ _ _ _ hA hB hExact ord hord]
  simp only [Option.map_some]
  congr 1
  rw [allGatherGemm_apply]
  unfold specA specB
  push_cast
  rfl

/-- Unsigned (pending owner sign-off, #1734). **Whole-launch exact-case FP32-fold /
FP16-rounded output for signed `t07_implementsAll` (K17/K18)**:
given finite IEEE 754 binary16 input words `aWord`, `bWord` decoding to `aVal`, `bVal`,
when every in-bounds output cell satisfies `ExactDot`, every completed schedule of
`g.t07Launch w` from any `InitData` state (under signed B3(b) `order : g.RelayStreamOrder`)
stores in every output cell `C[dst][r, c]` both:
1. the signed S7.1 `allGatherGemm` real value (from signed `t07_implementsAll`), and
2. the decoded value of `cellFP16Output g aWord bWord dst r c ord` — the FP32 fold of the
   products in **any** reduction order `ord` (`ord.Perm (List.finRange g.K)`), rounded once
   to IEEE 754 binary16.

**Scope limits (FP-04, FP-05, FP-12):** the reduction order and rounding of `tl.dot` on the
GPU are not modelled; this result says nothing about GPU values outside the exact case and
gives no error bound. -/
theorem t07_implementsAll_fp16_exact (g : GlobalShape) (w : CellWrites)
    (aWord bWord : Nat → Nat → Nat → FP16Word)
    (aVal bVal : Nat → Nat → Nat → Rat)
    {init : DistState}
    (hinit : g.InitData (fun r row k => (aVal r row k : ℝ))
      (fun d col k => (bVal d col k : ℝ)) init)
    (order : g.RelayStreamOrder)
    (hA : ∀ (r : Fin g.w) (row : Nat), row < g.rows → ∀ (k : Fin g.K),
      (aWord r.val row k.val).toRat? = some (aVal r.val row k.val))
    (hB : ∀ (d : Fin g.w) (col : Nat), col < g.N → ∀ (k : Fin g.K),
      (bWord d.val col k.val).toRat? = some (bVal d.val col k.val))
    (hExact : ∀ (dst : Fin g.w) (r c : Nat), r < g.M → c < g.N →
      ExactDot (fun k : Fin g.K => aVal (r / g.rows) (r % g.rows) k.val)
        (fun k : Fin g.K => bVal dst.val c k.val)) :
    ImplementsAll (g.t07Launch w) init (fun final =>
      ∀ (dst : Fin g.w) (r c : Nat) (hr : r < g.M) (hc : c < g.N),
        final.mem.cell (g.cCell dst.val r c) =
          MemCell.of .fp16 (some (allGatherGemm
            (specA g (fun r' row k => (aVal r' row k : ℝ)))
            (specB g (fun d col k => (bVal d col k : ℝ))) dst
            (finProdFinEquiv
              (⟨r / g.rows, (Nat.div_lt_iff_lt_mul g.posRows).mpr (by simpa [GlobalShape.M, Nat.mul_comm] using hr)⟩,
               ⟨r % g.rows, Nat.mod_lt r g.posRows⟩),
             ⟨c, hc⟩, PUnit.unit))) ∧
        ∀ (ord : List (Fin g.K)), ord.Perm (List.finRange g.K) →
          ((cellFP16Output g aWord bWord dst r c ord).toRat?).map
            (fun q : Rat => MemCell.of .fp16 (some (q : ℝ))) =
            some (final.mem.cell (g.cCell dst.val r c))) := by
  obtain ⟨hsafe, hpost⟩ := VeriTile.Bench.T07.t07_implementsAll g w hinit order
  refine ⟨hsafe, fun sched final hrun hcomp dst r c hr hc => ?_⟩
  have hcell := hpost sched final hrun hcomp dst r c hr hc
  refine ⟨hcell, fun ord hord => ?_⟩
  have hrDiv : r / g.rows < g.w :=
    (Nat.div_lt_iff_lt_mul g.posRows).mpr (by simpa [GlobalShape.M, Nat.mul_comm] using hr)
  have hAcell : ∀ k : Fin g.K, (aWord (r / g.rows) (r % g.rows) k.val).toRat? =
      some (aVal (r / g.rows) (r % g.rows) k.val) :=
    hA ⟨r / g.rows, hrDiv⟩ (r % g.rows) (Nat.mod_lt r g.posRows)
  have hBcell : ∀ k : Fin g.K, (bWord dst.val c k.val).toRat? = some (bVal dst.val c k.val) :=
    hB dst c hc
  have hspec := allGatherGemm_eq_fp16Dot g aWord bWord aVal bVal dst r c hr hc
    hAcell hBcell (hExact dst r c hr hc) ord hord
  rw [hcell]
  cases hrat : (cellFP16Output g aWord bWord dst r c ord).toRat? with
  | none =>
    simp [hrat] at hspec
  | some q =>
    simp only [hrat, Option.map_some, Option.some.injEq] at hspec ⊢
    rw [hspec]

#axiomsClean representableFP32_dyadic
#axiomsClean representableFP32_int
#axiomsClean fp16_representableFP32
#axiomsClean fp16_mul_representableFP32
#axiomsClean representableFP16_dyadic
#axiomsClean representableFP16_int
#axiomsClean exactDot_of_int
#axiomsClean fp32Fold_exact
#axiomsClean fp32Dot_exact
#axiomsClean fp16Dot_exact
#axiomsClean allGatherGemm_eq_fp16Dot
#axiomsClean t07_implementsAll_fp16_exact

/--
info: Trust assumptions used by allGatherGemm_eq_fp16Dot:
  none
-/
#guard_msgs in
#print_trust_assumptions allGatherGemm_eq_fp16Dot

/--
info: Trust assumptions used by t07_implementsAll_fp16_exact:
  same_rank_current_stream_order (semantic source)
-/
#guard_msgs in
#print_trust_assumptions t07_implementsAll_fp16_exact

end
end VeriTile.Bench.T07.FP16Exact
