-- Source: ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a python/triton_dist/kernels/nvidia/moe_reduce_rs.py:611-615,690-721,758; moe_utils.py:426-435
-- Licence: MIT
-- Changes: Issue #1590 Part 5 — software IEEE 754 binary16 nearest-even two-level reduction model, general exact-case equivalence to Reference.output, bridges into signed A2A and Ring D4 launches, and two live negative rounding examples (local top-k and cross-rank)
import bench.dist.moe.moe_reduce_rs.Proofs.Reference
import bench.dist.moe.moe_reduce_rs.Proofs.A2AConsumerImplements
import bench.dist.moe.moe_reduce_rs.Proofs.RingConsumerImplements
import VeriTile.Triton.Float.BitValue
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-!
# D4 (`moe_reduce_rs`) IEEE 754 Binary16 (FP16) Rounding Model and Exact-Case Bridge (#1590 Part 5)

The signed D4 consumer launches (`A2AConsumerImplements.a2a_implements_all` and
`RingConsumerImplements.ring_implements_all`) track mathematical real values in dtype-erased
S3 `.fp16` cells (`fp16Val (fp16Cell x) = x`, no rounding). In the pinned Triton-distributed
source (`ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a`), both
consumers accumulate in IEEE FP16:

- **A2A consumer** (`moe_reduce_rs.py`, vendored L614–618 / pin L611–615; host sum vendored
  L761 / pin L758): local top-k left-associated FP16 accumulation into `symm_reduced_topk`,
  followed by cross-rank `torch.sum(..., dim=0)` in FP16.
- **Ring consumer** (`moe_reduce_rs.py`, vendored L693–721 / pin L690–718; `moe_utils.py`,
  vendored L429–438 / pin L426–435): round-0 local top-k FP16 accumulation into peer `symm`,
  followed by round-1 local top-k FP16 accumulation plus peer `bias` in FP16 into `output`.

This module defines a self-contained software IEEE 754 binary16 nearest-even model (1 sign bit,
5 exponent bits with bias 15, 10 fraction bits, no subnormal flushing — modelled on
`VeriTile.Triton.FP` (hand-written; no theorem relates them, since `FP.Format` has no binary16)
without editing any frozen or `VeriTile/` file), proves:

1. **`d4ReduceScatterFP16_eq_reference_exact`**: for arbitrary `(ranks, chunk, slots, cols)`,
   any covering `ReduceOrder`, and any permutation `rankOrder`, when every input word decodes
   and every local top-k and cross-rank FP16 partial sum is binary16-representable, the
   two-level FP16 reduction `d4ReduceScatterFP16` equals `Reference.output`
   (`#print_trust_assumptions: none`).
2. **`d4_a2a_fp16_exact`**: bridges directly into signed `A2AConsumerImplements.a2a_implements_all`
   (both intermediate peer `symm` cells and final `hostSum` match the exact-case FP16 model;
   `#print_trust_assumptions: none`).
3. **`d4_ring_fp16_exact`**: bridges directly into signed `RingConsumerImplements.ring_implements_all`
   (direct `output[0]` cell matches the exact-case FP16 model in ring order `[r, peerFin r]`;
   `#print_trust_assumptions`: ONLY A21 `d4_ring_signal_fence_cumulative` and A22
   `d4_ring_signal_wait_acquire`).
4. **Two distinct live negative rounding examples** witnessed on live race-free completed runs
   of BOTH signed launches:
   - **Local top-k FP16 rounding (`D4:615–616` / `moe_utils.py:432`):** inputs `2048` and `1`
     are each FP16-exact, yet their local top-k FP16 sum `2049` rounds to `2048`, diverging
     from the live signed A2A and Ring runs' exact real output `2049`.
   - **Cross-rank FP16 rounding:** every input and every rank's local top-k sum is FP16-exact
     (rank 0: `512 + 512 = 1024`; rank 1: `512 + 513 = 1025`), yet the cross-rank FP16 sum
     `1024 + 1025 = 2049` rounds to `2048`, diverging from the live signed A2A and Ring runs'
     exact real output `2049`.

**Boundaries:**
- Software IEEE 754 binary16 nearest-even model (`roundFP16` / `fp16Add`), not hardware FP16
  execution; PyTorch's internal `torch.sum` reduction tree is not modelled (left-associated
  rank order `[0, 1]` is used for A2A).
- Post-GEMM boundary only: the grouped GEMM computation itself and its FP16 conversion remain
  open under `#1590` Part 5.
- All theorems in this module are **unsigned**, gate-checked follow-up results.
-/

namespace VeriTile.Bench.MoeReduceRS.FP16Rounding
open VeriTile VeriTile.Triton VeriTile.Dist
open scoped BigOperators

/-! ### Section 1: Software IEEE 754 binary16 (FP16) nearest-even model -/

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

private def signedRat (negative : Bool) (magnitude : Rat) : Rat :=
  if negative then -magnitude else magnitude

private def roundMagnitudeNE (q : Rat) : Nat :=
  let n := q.num.natAbs / q.den
  let rem := q.num.natAbs % q.den
  let up := 2 * rem > q.den || (2 * rem == q.den && n % 2 == 1)
  if up then n + 1 else n

/-- Round an exact rational directly to IEEE 754 binary16 (round-to-nearest-even,
no subnormal flushing), modelled on `VeriTile.Triton.FP.round _ .ieeeValue` (hand-written; no theorem relates them, since `FP.Format` has no binary16). -/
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

/-- Exact IEEE 754 binary16 addition (round-to-nearest-even, no subnormal flushing),
modelled on `VeriTile.Triton.FP.add .ieeeValue` (hand-written; no theorem relates them, since `FP.Format` has no binary16). -/
def fp16Add (x y : FP16Word) : FP16Word :=
  match x.decode, y.decode with
  | .nan .., _ | _, .nan .. => FP16Word.qNaN
  | .infinity sx, .infinity sy => if sx == sy then FP16Word.infinity sx else FP16Word.qNaN
  | .infinity sx, _ => FP16Word.infinity sx
  | _, .infinity sy => FP16Word.infinity sy
  | .finite sx mx, .finite sy my =>
    let negativeZero := if mx == 0 && my == 0 && sx == sy then sx else Bool.false
    roundFP16 (signedRat sx mx + signedRat sy my) negativeZero

/-- Left-associated IEEE FP16 accumulation: empty list yields `+0.0`, non-empty list
seeds with the head and folds left with `fp16Add`. Matches Triton's
`reduced_topk = tl.load(input_ptrs); for j in range(1, TOPK): reduced_topk += ...`. -/
def fp16Sum : List FP16Word → FP16Word
  | [] => FP16Word.zero
  | x :: xs => xs.foldl fp16Add x

/-- Per-rank local top-k FP16 reduction over `slots` expert slots in slot order `0, 1, ...`. -/
def d4LocalTopkFP16 {slots : Nat} (slotWord : Fin slots → FP16Word) : FP16Word :=
  fp16Sum ((List.finRange slots).map slotWord)

/-- Two-level D4 FP16 reduce-scatter: for destination rank `dst` and local coordinate
`tc = (t, col)`, computes each rank's local top-k FP16 sum (`d4LocalTopkFP16`) and
accumulates across ranks in `rankOrder dst tc` using left-associated `fp16Sum`. -/
def d4ReduceScatterFP16 {ranks chunk slots cols : Nat}
    (rankOrder : Fin ranks → Fin chunk × Fin cols → List (Fin ranks))
    (words : Fin ranks → Fin (ranks * chunk) → Fin slots → Fin cols → FP16Word)
    (dst : Fin ranks) (tc : Fin chunk × Fin cols) : FP16Word :=
  fp16Sum ((rankOrder dst tc).map fun q =>
    d4LocalTopkFP16 (fun k => words q (finProdFinEquiv (dst, tc.1)) k tc.2))

/-! ### Section 2: Representability and general exact-case theorem -/

/-- Exact representability in IEEE 754 binary16 (nearest-even, no flushing) under
either signed-zero encoding, mirroring `VeriTile.Bench.T05.BF16.Representable`. -/
def RepresentableFP16 (q : Rat) : Prop :=
  ∀ zeroSign, (roundFP16 q zeroSign).toRat? = some q

/-- Every prefix sum starting from `acc` is binary16-representable. -/
def ExactFromFP16 (acc : Rat) : List Rat → Prop
  | [] => True
  | x :: xs => RepresentableFP16 (acc + x) ∧ ExactFromFP16 (acc + x) xs

/-- The first element seeds the accumulator and every subsequent left-associated partial
sum is binary16-representable. -/
def ExactOrderFP16 : List Rat → Prop
  | [] => True
  | x :: xs => ExactFromFP16 x xs

/-- Exact rational counterpart of `fp16Sum` on an ordered list of indices. -/
def foldRat {ι : Type} (value : ι → Rat) : List ι → Rat
  | [] => 0
  | x :: xs => xs.foldl (fun acc i => acc + value i) (value x)

theorem fp16Add_exact {x y : FP16Word} {a b : Rat}
    (hx : x.toRat? = some a) (hy : y.toRat? = some b)
    (hexact : RepresentableFP16 (a + b)) :
    (fp16Add x y).toRat? = some (a + b) := by
  cases dx : x.decode with
  | nan _ _ _ => simp [FP16Word.toRat?, dx] at hx
  | infinity _ => simp [FP16Word.toRat?, dx] at hx
  | finite sx mx =>
    cases dy : y.decode with
    | nan _ _ _ => simp [FP16Word.toRat?, dy] at hy
    | infinity _ => simp [FP16Word.toRat?, dy] at hy
    | finite sy my =>
      simp [FP16Word.toRat?, dx] at hx
      simp [FP16Word.toRat?, dy] at hy
      subst a; subst b
      simpa [fp16Add, dx, dy, signedRat] using
        hexact (if mx == 0 && my == 0 && sx == sy then sx else Bool.false)

private theorem fp16Fold_exact {ι : Type} (word : ι → FP16Word) (value : ι → Rat)
    (hfin : ∀ i, (word i).toRat? = some (value i)) (rest : List ι)
    (acc : FP16Word) (q : Rat) (hacc : acc.toRat? = some q)
    (hexact : ExactFromFP16 q (rest.map value)) :
    ((rest.map word).foldl fp16Add acc).toRat? =
      some (rest.foldl (fun a i => a + value i) q) := by
  induction rest generalizing acc q with
  | nil => exact hacc
  | cons hd tl ih =>
    exact ih _ _ (fp16Add_exact hacc (hfin hd) hexact.1) hexact.2

theorem fp16Sum_exact {ι : Type} (word : ι → FP16Word) (value : ι → Rat) (order : List ι)
    (hfin : ∀ i, (word i).toRat? = some (value i))
    (hexact : ExactOrderFP16 (order.map value)) :
    (fp16Sum (order.map word)).toRat? = some (foldRat value order) := by
  cases order with
  | nil => exact (by decide +kernel : FP16Word.zero.toRat? = some (0 : Rat))
  | cons hd tl =>
    simpa [fp16Sum, foldRat] using
      fp16Fold_exact word value hfin tl (word hd) (value hd) (hfin hd) hexact

private theorem foldl_add_rat {ι : Type} (value : ι → Rat) (l : List ι) (acc : Rat) :
    l.foldl (fun a i => a + value i) acc = acc + (l.map value).sum := by
  induction l generalizing acc with
  | nil => simp
  | cons hd tl ih =>
    simp only [List.foldl_cons, List.map_cons, List.sum_cons, ih]
    ring

theorem foldRat_eq_list_sum {ι : Type} (value : ι → Rat) (l : List ι) :
    foldRat value l = (l.map value).sum := by
  cases l with
  | nil => rfl
  | cons hd tl =>
    simp only [foldRat, foldl_add_rat, List.map_cons, List.sum_cons]

private theorem list_sum_finRange {n : Nat} (value : Fin n → Rat) :
    ((List.finRange n).map value).sum = ∑ i : Fin n, value i := by
  rw [Fin.sum_univ_def]

theorem foldRat_eq_fin_sum_of_perm {n : Nat} (value : Fin n → Rat) {order : List (Fin n)}
    (hperm : order.Perm (List.finRange n)) :
    foldRat value order = ∑ i : Fin n, value i := by
  rw [foldRat_eq_list_sum, (hperm.map value).sum_eq, list_sum_finRange]

/-- Per-rank local top-k FP16 sum equals the exact rational slot sum when all slot words
decode and every local left-associated partial sum is binary16-representable. -/
theorem d4LocalTopkFP16_exact {slots : Nat} (slotWord : Fin slots → FP16Word)
    (slotVal : Fin slots → Rat)
    (hfin : ∀ k, (slotWord k).toRat? = some (slotVal k))
    (hexact : ExactOrderFP16 ((List.finRange slots).map slotVal)) :
    (d4LocalTopkFP16 slotWord).toRat? = some (∑ k : Fin slots, slotVal k) := by
  unfold d4LocalTopkFP16
  rw [fp16Sum_exact slotWord slotVal (List.finRange slots) hfin hexact,
    foldRat_eq_fin_sum_of_perm slotVal (List.Perm.refl _)]

/-- **General exact-case theorem (`d4ReduceScatterFP16_eq_reference_exact`):**
For arbitrary `(ranks, chunk, slots, cols)`, any covering `ReduceOrder`, and any
permutation `rankOrder` of `List.finRange ranks`, when every input word decodes and every
local top-k and cross-rank FP16 partial sum is binary16-representable, the two-level FP16
reduction `d4ReduceScatterFP16` decodes to a rational whose real cast equals
`Reference.output`. Zero trust assumptions (`#print_trust_assumptions: none`). -/
theorem d4ReduceScatterFP16_eq_reference_exact {ranks chunk slots cols : Nat}
    (order : Fin ranks → Fin chunk × Fin cols → ReduceOrder (Fin ranks))
    (rankOrder : Fin ranks → Fin chunk × Fin cols → List (Fin ranks))
    (words : Fin ranks → Fin (ranks * chunk) → Fin slots → Fin cols → FP16Word)
    (values : Fin ranks → Fin (ranks * chunk) → Fin slots → Fin cols → Rat)
    (dst : Fin ranks) (t : Fin chunk) (col : Fin cols)
    (hcov : (order dst (t, col)).Covers)
    (hperm : (rankOrder dst (t, col)).Perm (List.finRange ranks))
    (hfin : ∀ q k, (words q (finProdFinEquiv (dst, t)) k col).toRat? =
      some (values q (finProdFinEquiv (dst, t)) k col))
    (hlocal : ∀ q, ExactOrderFP16 ((List.finRange slots).map fun k =>
      values q (finProdFinEquiv (dst, t)) k col))
    (hcross : ExactOrderFP16 ((rankOrder dst (t, col)).map fun q =>
      ∑ k : Fin slots, values q (finProdFinEquiv (dst, t)) k col)) :
    ∃ z : Rat,
      (d4ReduceScatterFP16 rankOrder words dst (t, col)).toRat? = some z ∧
      (z : ℝ) = Reference.output order (fun q tok k c => (values q tok k c : ℝ)) dst (t, col) := by
  let localWord : Fin ranks → FP16Word := fun q =>
    d4LocalTopkFP16 (fun k => words q (finProdFinEquiv (dst, t)) k col)
  let localVal : Fin ranks → Rat := fun q =>
    ∑ k : Fin slots, values q (finProdFinEquiv (dst, t)) k col
  have hlocFin : ∀ q, (localWord q).toRat? = some (localVal q) := fun q =>
    d4LocalTopkFP16_exact (fun k => words q (finProdFinEquiv (dst, t)) k col)
      (fun k => values q (finProdFinEquiv (dst, t)) k col) (hfin q) (hlocal q)
  refine ⟨∑ q : Fin ranks, localVal q, ?_, ?_⟩
  · unfold d4ReduceScatterFP16
    rw [fp16Sum_exact localWord localVal (rankOrder dst (t, col)) hlocFin hcross,
      foldRat_eq_fin_sum_of_perm localVal hperm]
  · rw [Reference.output_of_covers _ _ _ _ _ hcov]
    simp only [localVal, Rat.cast_sum]

/-! ### Section 3: Direct bridges into signed D4 A2A and Ring launches -/

/-- Canonical rank order `[0, 1]` matching A2A's host reduction (`hostOrder`). -/
def a2aRankOrder : Fin 2 → Fin 1 × Fin 1 → List (Fin 2) :=
  fun _ _ => [0, 1]

/-- Ring round-1 reduction order `[r, peerFin r]` matching `RingConsumerImplements.ringOrder`:
local top-k FP16 sum on rank `r`, plus peer `peerFin r`'s top-k FP16 sum loaded from `symm[r]`. -/
def ringRankOrder : Fin 2 → Fin 1 × Fin 1 → List (Fin 2) :=
  fun r _ => [r, RingConsumerHist.peerFin r]

private theorem a2aRankOrder_perm (dst : Fin 2) (tc : Fin 1 × Fin 1) :
    (a2aRankOrder dst tc).Perm (List.finRange 2) := by
  show ([0, 1] : List (Fin 2)).Perm [0, 1]
  exact List.Perm.refl _

private theorem ringRankOrder_perm (dst : Fin 2) (tc : Fin 1 × Fin 1) :
    (ringRankOrder dst tc).Perm (List.finRange 2) := by
  fin_cases dst
  · show ([0, 1] : List (Fin 2)).Perm [0, 1]
    exact List.Perm.refl _
  · show ([1, 0] : List (Fin 2)).Perm [0, 1]
    exact List.Perm.swap 0 1 []

private theorem hostOrder_covers (dst : Fin 2) (tc : Fin 1 × Fin 1) :
    (A2AConsumerPayload.hostOrder dst tc).Covers :=
  ⟨by simp [A2AConsumerPayload.hostOrder, ReduceOrder.leaves],
   fun x => by fin_cases x <;> simp [A2AConsumerPayload.hostOrder, ReduceOrder.leaves]⟩

private theorem ringOrder_covers (dst : Fin 2) (tc : Fin 1 × Fin 1) :
    (RingConsumerImplements.ringOrder dst tc).Covers := by
  fin_cases dst <;>
    exact ⟨by simp [RingConsumerImplements.ringOrder, RingConsumerHist.peerFin, ReduceOrder.leaves],
      fun x => by fin_cases x <;> simp [RingConsumerImplements.ringOrder, RingConsumerHist.peerFin, ReduceOrder.leaves]⟩

/-- **`d4_a2a_fp16_exact`:** plugs directly into signed
`A2AConsumerImplements.a2a_implements_all` (zero new trust assumptions;
`#print_trust_assumptions: none`). When the launch state's `gemm_out` cells hold the rational
values `values` whose binary16 words decode and whose local top-k and cross-rank partial sums
are binary16-representable, every completed run of the signed A2A launch stores each rank's
exact `d4LocalTopkFP16` word into peer `symm[p, r]` and yields `hostSum` equal to
`d4ReduceScatterFP16 a2aRankOrder words p (0, 0)`. -/
theorem d4_a2a_fp16_exact {keep : Bool} {w : CellWrites} {init : DistState}
    (hstart : ∀ x : A2AConsumerSound.Who,
      A2AConsumerGuards.Inv keep x (A2AConsumerSound.startOf x) (init.view x.agent))
    (hz : A2AConsumerCounter.CounterZero init)
    (hr : A2AConsumerImplements.ReadyZero init)
    (hwz : A2AConsumerWords.WordsZero init)
    (words : Fin 2 → Fin 2 → Fin 2 → Fin 1 → FP16Word)
    (values : Fin 2 → Fin 2 → Fin 2 → Fin 1 → Rat)
    (hgemm : ∀ (q tok k : Fin 2),
      A2AConsumerPayload.gv init q (2 * tok.1 + k.1) = (values q tok k 0 : ℝ))
    (hfin : ∀ (q tok k : Fin 2), (words q tok k 0).toRat? = some (values q tok k 0))
    (hlocal : ∀ (q tok : Fin 2),
      ExactOrderFP16 ((List.finRange 2).map fun k => values q tok k 0))
    (hcross : ∀ (p : Fin 2),
      ExactOrderFP16 ((a2aRankOrder p (0, 0)).map fun q =>
        ∑ k : Fin 2, values q (finProdFinEquiv (p, (0 : Fin 1))) k 0)) :
    ImplementsAll (A2AConsumerSound.launch keep w) init
      (fun f =>
        A2AConsumerImplements.Post init f ∧
        (∀ p r : Fin 2,
          ∃ s : Rat,
            (d4LocalTopkFP16 (fun k => words r (finProdFinEquiv (p, (0 : Fin 1))) k 0)).toRat? = some s ∧
            f.mem.cell (A2AConsumerPayload.symAddr p r) = A2AConsumerPayload.fp16Cell (s : ℝ)) ∧
        (∀ p : Fin 2,
          ∃ z : Rat,
            (d4ReduceScatterFP16 a2aRankOrder words p (0, 0)).toRat? = some z ∧
            A2AConsumerPayload.hostSum f.mem p = (z : ℝ))) := by
  obtain ⟨hsafe, hpost⟩ := A2AConsumerImplements.a2a_implements_all (w := w) hstart hz hr hwz
  refine ⟨hsafe, fun sched f hrun hdone => ?_⟩
  have hp := hpost sched f hrun hdone
  refine ⟨hp, fun p r => ?_, fun p => ?_⟩
  · have hloc := d4LocalTopkFP16_exact
      (fun k => words r (finProdFinEquiv (p, (0 : Fin 1))) k 0)
      (fun k => values r (finProdFinEquiv (p, (0 : Fin 1))) k 0)
      (fun k => hfin r (finProdFinEquiv (p, (0 : Fin 1))) k)
      (hlocal r (finProdFinEquiv (p, (0 : Fin 1))))
    refine ⟨∑ k : Fin 2, values r (finProdFinEquiv (p, (0 : Fin 1))) k 0, hloc, ?_⟩
    rw [hp.1 p r]
    congr 1
    have htok : (finProdFinEquiv (p, (0 : Fin 1)) : Fin 2) = p := by fin_cases p <;> rfl
    rw [htok, Fin.sum_univ_two, Rat.cast_add, ← hgemm r p 0, ← hgemm r p 1]
    simp
  · obtain ⟨z, hzRat, hzReal⟩ := d4ReduceScatterFP16_eq_reference_exact
      A2AConsumerPayload.hostOrder a2aRankOrder words values p 0 0
      (hostOrder_covers p (0, 0)) (a2aRankOrder_perm p (0, 0))
      (fun q k => hfin q (finProdFinEquiv (p, (0 : Fin 1))) k)
      (fun q => hlocal q (finProdFinEquiv (p, (0 : Fin 1))))
      (hcross p)
    refine ⟨z, hzRat, ?_⟩
    have hrows : A2AConsumerPayload.rowsOf init = fun q tok k c => (values q tok k c : ℝ) := by
      funext q tok k c
      fin_cases c
      exact hgemm q tok k
    rw [hp.2 p, hrows, ← hzReal]

/-- **`d4_ring_fp16_exact`:** plugs directly into signed
`RingConsumerImplements.ring_implements_all` (zero new trust assumptions;
`#print_trust_assumptions` cites ONLY A21 `d4_ring_signal_fence_cumulative` and A22
`d4_ring_signal_wait_acquire`). When the launch state's `gemm_out` cells hold the rational
values `values` whose binary16 words decode and whose local top-k and cross-rank partial sums
are binary16-representable, every completed run of the signed Ring launch writes into rank
`r`'s `output[0]` the exact `d4ReduceScatterFP16 ringRankOrder words r (0, 0)` value. -/
theorem d4_ring_fp16_exact {keep : Bool} {w : CellWrites} {init : DistState}
    (hstart : ∀ x : RingConsumerSound.Who,
      RingConsumerGuards.Inv keep x (RingConsumerSound.startOf x) (init.view x.agent))
    (hz : A2AConsumerCounter.CounterZero init)
    (hrs : RingConsumerSound.RsCounterZero init)
    (hr : A2AConsumerImplements.ReadyZero init)
    (hs : RingConsumerSound.SymmSignalZero init)
    (fsrc : Assumption.d4_ring_signal_fence_cumulative)
    (wsrc : Assumption.d4_ring_signal_wait_acquire)
    (words : Fin 2 → Fin 2 → Fin 2 → Fin 1 → FP16Word)
    (values : Fin 2 → Fin 2 → Fin 2 → Fin 1 → Rat)
    (hgemm : ∀ (q tok k : Fin 2),
      RingConsumerImplements.gv init q (2 * tok.1 + k.1) = (values q tok k 0 : ℝ))
    (hfin : ∀ (q tok k : Fin 2), (words q tok k 0).toRat? = some (values q tok k 0))
    (hlocal : ∀ (q tok : Fin 2),
      ExactOrderFP16 ((List.finRange 2).map fun k => values q tok k 0))
    (hcross : ∀ (r : Fin 2),
      ExactOrderFP16 ((ringRankOrder r (0, 0)).map fun q =>
        ∑ k : Fin 2, values q (finProdFinEquiv (r, (0 : Fin 1))) k 0)) :
    ImplementsAll (RingConsumerSound.launch keep w) init
      (fun f =>
        RingConsumerImplements.RingPost init f ∧
        (∀ r : Fin 2,
          ∃ z : Rat,
            (d4ReduceScatterFP16 ringRankOrder words r (0, 0)).toRat? = some z ∧
            f.mem.cell (RingConsumerFoot.outAddr r 0) = RingConsumerImplements.fp16Cell (z : ℝ) ∧
            RingConsumerImplements.fp16Val (f.mem.cell (RingConsumerFoot.outAddr r 0)) = (z : ℝ))) := by
  obtain ⟨hsafe, hpost⟩ :=
    RingConsumerImplements.ring_implements_all (w := w) hstart hz hrs hr hs fsrc wsrc
  refine ⟨hsafe, fun sched f hrun hdone => ?_⟩
  have hp := hpost sched f hrun hdone
  refine ⟨hp, fun r => ?_⟩
  obtain ⟨z, hzRat, hzReal⟩ := d4ReduceScatterFP16_eq_reference_exact
    RingConsumerImplements.ringOrder ringRankOrder words values r 0 0
    (ringOrder_covers r (0, 0)) (ringRankOrder_perm r (0, 0))
    (fun q k => hfin q (finProdFinEquiv (r, (0 : Fin 1))) k)
    (fun q => hlocal q (finProdFinEquiv (r, (0 : Fin 1))))
    (hcross r)
  have hrows : RingConsumerImplements.rowsOf init = fun q tok k c => (values q tok k c : ℝ) := by
    funext q tok k c
    fin_cases c
    exact hgemm q tok k
  have hval : RingConsumerImplements.fp16Val (f.mem.cell (RingConsumerFoot.outAddr r 0)) = (z : ℝ) := by
    rw [hp.2.1 r, hrows, ← hzReal]
  have hcell : f.mem.cell (RingConsumerFoot.outAddr r 0) = RingConsumerImplements.fp16Cell (z : ℝ) := by
    have h1 := hp.1 r
    have h2 : RingConsumerImplements.fp16Val (f.mem.cell (RingConsumerFoot.outAddr r 0)) =
        ((RingConsumerImplements.gv init r (2 * r) + RingConsumerImplements.gv init r (2 * r + 1)) +
         (RingConsumerImplements.gv init (RingConsumerHist.peerFin r) (2 * r) +
          RingConsumerImplements.gv init (RingConsumerHist.peerFin r) (2 * r + 1))) := by
      rw [h1, RingConsumerImplements.fp16Val_cell]
    rw [h1, ← h2, hval]
  exact ⟨z, hzRat, hcell, hval⟩

/-! ### Section 4: Helper builders for concrete host states on signed A2A and Ring launches -/

/-- Build a first-call A2A host state whose `gemm_out` cells hold `values` (all other cells
and contexts identical to `symmInstalled firstCall`). -/
noncomputable def mkA2ACall (values : Fin 2 → Fin 2 → Fin 2 → Fin 1 → Rat) : DistState where
  numRanks := 2
  cell
    | ⟨.global 0, ⟨"gemm_out"⟩, 0⟩ => A2AConsumerPayload.fp16Cell (values 0 0 0 0 : ℝ)
    | ⟨.global 0, ⟨"gemm_out"⟩, 1⟩ => A2AConsumerPayload.fp16Cell (values 0 0 1 0 : ℝ)
    | ⟨.global 0, ⟨"gemm_out"⟩, 2⟩ => A2AConsumerPayload.fp16Cell (values 0 1 0 0 : ℝ)
    | ⟨.global 0, ⟨"gemm_out"⟩, 3⟩ => A2AConsumerPayload.fp16Cell (values 0 1 1 0 : ℝ)
    | ⟨.global 1, ⟨"gemm_out"⟩, 0⟩ => A2AConsumerPayload.fp16Cell (values 1 0 0 0 : ℝ)
    | ⟨.global 1, ⟨"gemm_out"⟩, 1⟩ => A2AConsumerPayload.fp16Cell (values 1 0 1 0 : ℝ)
    | ⟨.global 1, ⟨"gemm_out"⟩, 2⟩ => A2AConsumerPayload.fp16Cell (values 1 1 0 0 : ℝ)
    | ⟨.global 1, ⟨"gemm_out"⟩, 3⟩ => A2AConsumerPayload.fp16Cell (values 1 1 1 0 : ℝ)
    | q => (A2AConsumerComplete.symmInstalled A2AConsumerComplete.firstCall).cell q
  context := (A2AConsumerComplete.symmInstalled A2AConsumerComplete.firstCall).context

/-- Build a first-call Ring host state whose `gemm_out` cells hold `values` (all signal cells
`.of .int 0`, contexts identical to `RingConsumerComplete.firstCall`). -/
noncomputable def mkRingCall (values : Fin 2 → Fin 2 → Fin 2 → Fin 1 → Rat) : DistState where
  numRanks := 2
  cell
    | ⟨.global 0, ⟨"gemm_out"⟩, 0⟩ => RingConsumerImplements.fp16Cell (values 0 0 0 0 : ℝ)
    | ⟨.global 0, ⟨"gemm_out"⟩, 1⟩ => RingConsumerImplements.fp16Cell (values 0 0 1 0 : ℝ)
    | ⟨.global 0, ⟨"gemm_out"⟩, 2⟩ => RingConsumerImplements.fp16Cell (values 0 1 0 0 : ℝ)
    | ⟨.global 0, ⟨"gemm_out"⟩, 3⟩ => RingConsumerImplements.fp16Cell (values 0 1 1 0 : ℝ)
    | ⟨.global 1, ⟨"gemm_out"⟩, 0⟩ => RingConsumerImplements.fp16Cell (values 1 0 0 0 : ℝ)
    | ⟨.global 1, ⟨"gemm_out"⟩, 1⟩ => RingConsumerImplements.fp16Cell (values 1 0 1 0 : ℝ)
    | ⟨.global 1, ⟨"gemm_out"⟩, 2⟩ => RingConsumerImplements.fp16Cell (values 1 1 0 0 : ℝ)
    | ⟨.global 1, ⟨"gemm_out"⟩, 3⟩ => RingConsumerImplements.fp16Cell (values 1 1 1 0 : ℝ)
    | _ => .of .int 0
  context := RingConsumerComplete.firstCall.context

theorem mkA2ACall_gv (values : Fin 2 → Fin 2 → Fin 2 → Fin 1 → Rat) (q tok k : Fin 2) :
    A2AConsumerPayload.gv (mkA2ACall values) q (2 * tok.1 + k.1) = (values q tok k 0 : ℝ) := by
  fin_cases q <;> fin_cases tok <;> fin_cases k <;>
    exact A2AConsumerPayload.fp16Val_cell _

theorem mkRingCall_gv (values : Fin 2 → Fin 2 → Fin 2 → Fin 1 → Rat) (q tok k : Fin 2) :
    RingConsumerImplements.gv (mkRingCall values) q (2 * tok.1 + k.1) = (values q tok k 0 : ℝ) := by
  fin_cases q <;> fin_cases tok <;> fin_cases k <;>
    exact RingConsumerImplements.fp16Val_cell _

theorem mkA2ACall_start (values : Fin 2 → Fin 2 → Fin 2 → Fin 1 → Rat) (keep : Bool) :
    ∀ x : A2AConsumerSound.Who,
      A2AConsumerGuards.Inv keep x (A2AConsumerSound.startOf x) ((mkA2ACall values).view x.agent) := by
  intro x
  have hsame : DistState.SameLocal x.agent
      (A2AConsumerComplete.symmInstalled A2AConsumerComplete.firstCall) (mkA2ACall values) := by
    unfold DistState.SameLocal; cases x <;> rfl
  exact (A2AConsumerGuards.inv_memFree keep x (A2AConsumerSound.startOf x)).sameLocal
    hsame (A2AConsumerComplete.firstCall_start keep x)

theorem mkA2ACall_wordsZero (values : Fin 2 → Fin 2 → Fin 2 → Fin 1 → Rat) :
    A2AConsumerWords.WordsZero (mkA2ACall values) :=
  ⟨fun r => by fin_cases r <;> exact ⟨rfl, rfl⟩,
   fun q i => by
     fin_cases q <;> fin_cases i
     · exact A2AConsumerComplete.firstCall_wordsZero.2 0 0
     · exact A2AConsumerComplete.firstCall_wordsZero.2 0 1
     · exact A2AConsumerComplete.firstCall_wordsZero.2 1 0
     · exact A2AConsumerComplete.firstCall_wordsZero.2 1 1⟩

theorem mkRingCall_start (values : Fin 2 → Fin 2 → Fin 2 → Fin 1 → Rat) (keep : Bool) :
    ∀ x : RingConsumerSound.Who,
      RingConsumerGuards.Inv keep x (RingConsumerSound.startOf x) ((mkRingCall values).view x.agent) := by
  intro x
  have hsame : DistState.SameLocal x.agent RingConsumerComplete.firstCall (mkRingCall values) := by
    unfold DistState.SameLocal; cases x <;> rfl
  exact (RingConsumerGuards.inv_memFree keep x (RingConsumerSound.startOf x)).sameLocal
    hsame (RingConsumerComplete.firstCall_hstart keep x)

theorem mkA2ACall_host_implements_all (values : Fin 2 → Fin 2 → Fin 2 → Fin 1 → Rat)
    (keep : Bool) (w : CellWrites) :
    ImplementsAll (A2AConsumerSound.launch keep w)
      (A2AConsumerComplete.installed (mkA2ACall values))
      (A2AConsumerImplements.Post (mkA2ACall values)) ∧
    Completes (A2AConsumerSound.launch keep w)
      (A2AConsumerComplete.installed (mkA2ACall values)) :=
  (A2AConsumerImplements.a2a_implements_all_host (mkA2ACall values)
    rfl rfl rfl rfl (mkA2ACall_start values keep) (mkA2ACall_wordsZero values)).2

theorem mkRingCall_host_implements_all (values : Fin 2 → Fin 2 → Fin 2 → Fin 1 → Rat)
    (keep : Bool) (w : CellWrites)
    (fsrc : Assumption.d4_ring_signal_fence_cumulative)
    (wsrc : Assumption.d4_ring_signal_wait_acquire) :
    ImplementsAll (RingConsumerSound.launch keep w)
      (RingConsumerComplete.ringInstalled (mkRingCall values))
      (RingConsumerImplements.RingPost (mkRingCall values)) ∧
    Completes (RingConsumerSound.launch keep w)
      (RingConsumerComplete.ringInstalled (mkRingCall values)) :=
  (RingConsumerImplements.ring_implements_all_host (mkRingCall values)
    (fun r => by fin_cases r <;> rfl)
    (fun r => by fin_cases r <;> rfl)
    (fun r seg => by fin_cases r <;> fin_cases seg <;> rfl)
    (fun r seg => by fin_cases r <;> fin_cases seg <;> rfl)
    (mkRingCall_start values keep) fsrc wsrc).2

/-! ### Section 5: Two distinct live negative FP16 rounding examples on signed D4 launches -/

/-- **Negative Example 1 inputs (local top-k FP16 rounding, `D4:615–616` / `moe_utils.py:432`):**
Rank 0 token 0 has slots `(2048, 1)` (each FP16-exact, sum `2049` rounds to `2048` in FP16);
rank 1 token 0 has `(0, 0)`. Token 1 has exact entries `(3, 5)` and `(7, 9)`. -/
def localRoundNegVals : Fin 2 → Fin 2 → Fin 2 → Fin 1 → Rat :=
  ![ ![ ![![2048], ![1]], ![![3], ![5]] ],
     ![ ![![0], ![0]],    ![![7], ![9]] ] ]

def localRoundNegWords : Fin 2 → Fin 2 → Fin 2 → Fin 1 → FP16Word :=
  fun q tok k c => roundFP16 (localRoundNegVals q tok k c)

/-- Every input word of Negative Example 1 is exact in FP16, yet rank 0's local top-k FP16
sum `2048 + 1 = 2049` rounds to `2048` (not representable in FP16), so both `a2aRankOrder`
and `ringRankOrder` yield `some 2048` instead of exact `2049`. -/
theorem localRoundNeg_fp16_facts :
    (∀ q tok k : Fin 2, (localRoundNegWords q tok k 0).toRat? = some (localRoundNegVals q tok k 0)) ∧
    ¬ RepresentableFP16 (2048 + 1) ∧
    (d4LocalTopkFP16 (fun k => localRoundNegWords 0 0 k 0)).toRat? = some (2048 : Rat) ∧
    (d4ReduceScatterFP16 a2aRankOrder localRoundNegWords 0 (0, 0)).toRat? = some (2048 : Rat) ∧
    (d4ReduceScatterFP16 ringRankOrder localRoundNegWords 0 (0, 0)).toRat? = some (2048 : Rat) := by
  refine ⟨?_, ?_, by decide +kernel, by decide +kernel, by decide +kernel⟩
  · intro q tok k; fin_cases q <;> fin_cases tok <;> fin_cases k <;> decide +kernel
  · intro h
    exact (by decide +kernel : (roundFP16 (2048 + 1) Bool.false).toRat? ≠ some (2048 + 1)) (h Bool.false)

/-- **Negative Example 1 on live signed A2A launch (`d4_neg_local_topk_rounding_a2a`):**
On a live race-free completed run of signed `A2AConsumerSound.launch keep w`, every input in
`localRoundNegVals` is FP16-exact, yet rank 0's local top-k FP16 sum `2048 + 1` rounds to
`2048`, so `d4ReduceScatterFP16 a2aRankOrder localRoundNegWords 0 (0, 0)` evaluates to `2048`
which differs from the signed launch's exact real `hostSum` (`2049`). -/
theorem d4_neg_local_topk_rounding_a2a (keep : Bool) (w : CellWrites) :
    (∀ q tok k : Fin 2, (localRoundNegWords q tok k 0).toRat? = some (localRoundNegVals q tok k 0)) ∧
    (d4LocalTopkFP16 (fun k => localRoundNegWords 0 0 k 0)).toRat? = some (2048 : Rat) ∧
    (d4ReduceScatterFP16 a2aRankOrder localRoundNegWords 0 (0, 0)).toRat? = some (2048 : Rat) ∧
    ∃ sched f,
      Run (A2AConsumerSound.launch keep w)
        ((A2AConsumerSound.launch keep w).initial (A2AConsumerComplete.installed (mkA2ACall localRoundNegVals)))
        sched f ∧
      Complete f ∧
      ¬ DataRace (A2AConsumerSound.launch keep w) f.history ∧
      A2AConsumerImplements.Post (mkA2ACall localRoundNegVals) f ∧
      A2AConsumerPayload.hostSum f.mem 0 = (2049 : ℝ) ∧
      ((2048 : Rat) : ℝ) ≠ A2AConsumerPayload.hostSum f.mem 0 := by
  have hfp := localRoundNeg_fp16_facts
  obtain ⟨⟨_, hpost⟩, sched, f, hrun, hdone, hnr⟩ :=
    mkA2ACall_host_implements_all localRoundNegVals keep w
  have hp := hpost sched f hrun hdone
  have hsum : A2AConsumerPayload.hostSum f.mem 0 = (2049 : ℝ) := by
    have h := hp.2 0
    simp only [Fin.val_zero] at h
    rw [h]
    unfold Reference.output A2AConsumerPayload.hostOrder A2AConsumerPayload.rowsOf
    rw [reduceScatter_twoRanks]
    simp only [Fin.sum_univ_two, finProdFinEquiv, Equiv.coe_fn_mk, Fin.val_zero, Fin.val_one, mul_zero, zero_add]
    have h00 := mkA2ACall_gv localRoundNegVals 0 0 0
    have h01 := mkA2ACall_gv localRoundNegVals 0 0 1
    have h10 := mkA2ACall_gv localRoundNegVals 1 0 0
    have h11 := mkA2ACall_gv localRoundNegVals 1 0 1
    simp only [Fin.val_zero, Fin.val_one, mul_zero, zero_add] at h00 h01 h10 h11
    rw [h00, h01, h10, h11]
    norm_num [localRoundNegVals]
  refine ⟨hfp.1, hfp.2.2.1, hfp.2.2.2.1, sched, f, hrun, hdone, hnr, hp, hsum, ?_⟩
  rw [hsum]; norm_num

/-- **Negative Example 1 on live signed Ring launch (`d4_neg_local_topk_rounding_ring`):**
On a live race-free completed run of signed `RingConsumerSound.launch keep w`, every input in
`localRoundNegVals` is FP16-exact, yet rank 0's local top-k FP16 sum `2048 + 1` rounds to
`2048`, so `d4ReduceScatterFP16 ringRankOrder localRoundNegWords 0 (0, 0)` evaluates to `2048`
which differs from the signed launch's exact real `output[0]` (`2049`). -/
theorem d4_neg_local_topk_rounding_ring (keep : Bool) (w : CellWrites)
    (fsrc : Assumption.d4_ring_signal_fence_cumulative)
    (wsrc : Assumption.d4_ring_signal_wait_acquire) :
    (∀ q tok k : Fin 2, (localRoundNegWords q tok k 0).toRat? = some (localRoundNegVals q tok k 0)) ∧
    (d4LocalTopkFP16 (fun k => localRoundNegWords 0 0 k 0)).toRat? = some (2048 : Rat) ∧
    (d4ReduceScatterFP16 ringRankOrder localRoundNegWords 0 (0, 0)).toRat? = some (2048 : Rat) ∧
    ∃ sched f,
      Run (RingConsumerSound.launch keep w)
        ((RingConsumerSound.launch keep w).initial (RingConsumerComplete.ringInstalled (mkRingCall localRoundNegVals)))
        sched f ∧
      Complete f ∧
      ¬ DataRace (RingConsumerSound.launch keep w) f.history ∧
      RingConsumerImplements.RingPost (mkRingCall localRoundNegVals) f ∧
      Reference.output RingConsumerImplements.ringOrder
        (RingConsumerImplements.rowsOf (mkRingCall localRoundNegVals)) 0 (0, 0) = (2049 : ℝ) ∧
      ((2048 : Rat) : ℝ) ≠ RingConsumerImplements.fp16Val (f.mem.cell (RingConsumerFoot.outAddr 0 0)) := by
  have hfp := localRoundNeg_fp16_facts
  obtain ⟨⟨_, hpost⟩, sched, f, hrun, hdone, hnr⟩ :=
    mkRingCall_host_implements_all localRoundNegVals keep w fsrc wsrc
  have hp := hpost sched f hrun hdone
  have href : Reference.output RingConsumerImplements.ringOrder
      (RingConsumerImplements.rowsOf (mkRingCall localRoundNegVals)) 0 (0, 0) = (2049 : ℝ) := by
    rw [RingConsumerImplements.ref_ringOrder_eq]
    have h00 := mkRingCall_gv localRoundNegVals 0 0 0
    have h01 := mkRingCall_gv localRoundNegVals 0 0 1
    have h10 := mkRingCall_gv localRoundNegVals 1 0 0
    have h11 := mkRingCall_gv localRoundNegVals 1 0 1
    simp only [Fin.val_zero, Fin.val_one, mul_zero, zero_add] at h00 h01 h10 h11
    change (RingConsumerImplements.gv (mkRingCall localRoundNegVals) 0 0 +
            RingConsumerImplements.gv (mkRingCall localRoundNegVals) 0 1) +
           (RingConsumerImplements.gv (mkRingCall localRoundNegVals) 1 0 +
            RingConsumerImplements.gv (mkRingCall localRoundNegVals) 1 1) = (2049 : ℝ)
    rw [h00, h01, h10, h11]
    norm_num [localRoundNegVals]
  refine ⟨hfp.1, hfp.2.2.1, hfp.2.2.2.2, sched, f, hrun, hdone, hnr, hp, href, ?_⟩
  have hval := hp.2.1 0
  simp only [Fin.val_zero] at hval
  rw [hval, href]; norm_num

/-- **Negative Example 2 inputs (cross-rank FP16 rounding):**
Rank 0 token 0 has `(512, 512)` (local top-k FP16 sum `1024`, exact in FP16);
rank 1 token 0 has `(512, 513)` (local top-k FP16 sum `1025`, exact in FP16).
Every input and every rank's local top-k sum is FP16-exact, yet the cross-rank FP16 sum
`1024 + 1025 = 2049` rounds to `2048`. Token 1 has exact entries `(2, 3)` and `(5, 7)`. -/
def crossRankNegVals : Fin 2 → Fin 2 → Fin 2 → Fin 1 → Rat :=
  ![ ![ ![![512], ![512]], ![![2], ![3]] ],
     ![ ![![512], ![513]], ![![5], ![7]] ] ]

def crossRankNegWords : Fin 2 → Fin 2 → Fin 2 → Fin 1 → FP16Word :=
  fun q tok k c => roundFP16 (crossRankNegVals q tok k c)

/-- Every input word and every rank's local top-k FP16 sum in Negative Example 2 is exact
in FP16 (`1024` on rank 0, `1025` on rank 1), yet the cross-rank FP16 sum `1024 + 1025 = 2049`
is not representable in FP16 and rounds to `2048` in both `a2aRankOrder` and `ringRankOrder`. -/
theorem crossRankNeg_fp16_facts :
    (∀ q tok k : Fin 2, (crossRankNegWords q tok k 0).toRat? = some (crossRankNegVals q tok k 0)) ∧
    (d4LocalTopkFP16 (fun k => crossRankNegWords 0 0 k 0)).toRat? = some (1024 : Rat) ∧
    (d4LocalTopkFP16 (fun k => crossRankNegWords 1 0 k 0)).toRat? = some (1025 : Rat) ∧
    ¬ RepresentableFP16 (1024 + 1025) ∧
    (d4ReduceScatterFP16 a2aRankOrder crossRankNegWords 0 (0, 0)).toRat? = some (2048 : Rat) ∧
    (d4ReduceScatterFP16 ringRankOrder crossRankNegWords 0 (0, 0)).toRat? = some (2048 : Rat) := by
  refine ⟨?_, by decide +kernel, by decide +kernel, ?_, by decide +kernel, by decide +kernel⟩
  · intro q tok k; fin_cases q <;> fin_cases tok <;> fin_cases k <;> decide +kernel
  · intro h
    exact (by decide +kernel : (roundFP16 (1024 + 1025) Bool.false).toRat? ≠ some (1024 + 1025)) (h Bool.false)

/-- **Negative Example 2 on live signed A2A launch (`d4_neg_cross_rank_rounding_a2a`):**
On a live race-free completed run of signed `A2AConsumerSound.launch keep w`, every input and
both ranks' local top-k FP16 sums (`1024` and `1025`, stored exactly in `symm[0, 0]` and
`symm[0, 1]`) are FP16-exact, yet the cross-rank FP16 sum `1024 + 1025` rounds to `2048`,
diverging from the signed launch's exact real `hostSum` (`2049`). -/
theorem d4_neg_cross_rank_rounding_a2a (keep : Bool) (w : CellWrites) :
    (∀ q tok k : Fin 2, (crossRankNegWords q tok k 0).toRat? = some (crossRankNegVals q tok k 0)) ∧
    (d4LocalTopkFP16 (fun k => crossRankNegWords 0 0 k 0)).toRat? = some (1024 : Rat) ∧
    (d4LocalTopkFP16 (fun k => crossRankNegWords 1 0 k 0)).toRat? = some (1025 : Rat) ∧
    (d4ReduceScatterFP16 a2aRankOrder crossRankNegWords 0 (0, 0)).toRat? = some (2048 : Rat) ∧
    ∃ sched f,
      Run (A2AConsumerSound.launch keep w)
        ((A2AConsumerSound.launch keep w).initial (A2AConsumerComplete.installed (mkA2ACall crossRankNegVals)))
        sched f ∧
      Complete f ∧
      ¬ DataRace (A2AConsumerSound.launch keep w) f.history ∧
      A2AConsumerImplements.Post (mkA2ACall crossRankNegVals) f ∧
      f.mem.cell (A2AConsumerPayload.symAddr 0 0) = A2AConsumerPayload.fp16Cell (1024 : ℝ) ∧
      f.mem.cell (A2AConsumerPayload.symAddr 0 1) = A2AConsumerPayload.fp16Cell (1025 : ℝ) ∧
      A2AConsumerPayload.hostSum f.mem 0 = (2049 : ℝ) ∧
      ((2048 : Rat) : ℝ) ≠ A2AConsumerPayload.hostSum f.mem 0 := by
  have hfp := crossRankNeg_fp16_facts
  obtain ⟨⟨_, hpost⟩, sched, f, hrun, hdone, hnr⟩ :=
    mkA2ACall_host_implements_all crossRankNegVals keep w
  have hp := hpost sched f hrun hdone
  have h00 := mkA2ACall_gv crossRankNegVals 0 0 0
  have h01 := mkA2ACall_gv crossRankNegVals 0 0 1
  have h10 := mkA2ACall_gv crossRankNegVals 1 0 0
  have h11 := mkA2ACall_gv crossRankNegVals 1 0 1
  simp only [Fin.val_zero, Fin.val_one, mul_zero, zero_add] at h00 h01 h10 h11
  have hsym0 : f.mem.cell (A2AConsumerPayload.symAddr 0 0) = A2AConsumerPayload.fp16Cell (1024 : ℝ) := by
    have h := hp.1 0 0
    simp only [Fin.val_zero, mul_zero, zero_add] at h
    rw [h, h00, h01]
    congr 1; norm_num [crossRankNegVals]
  have hsym1 : f.mem.cell (A2AConsumerPayload.symAddr 0 1) = A2AConsumerPayload.fp16Cell (1025 : ℝ) := by
    have h := hp.1 0 1
    simp only [Fin.val_zero, Fin.val_one, mul_zero, zero_add] at h
    rw [h, h10, h11]
    congr 1; norm_num [crossRankNegVals]
  have hsum : A2AConsumerPayload.hostSum f.mem 0 = (2049 : ℝ) := by
    unfold A2AConsumerPayload.hostSum
    rw [hsym0, hsym1, A2AConsumerPayload.fp16Val_cell, A2AConsumerPayload.fp16Val_cell]
    norm_num
  refine ⟨hfp.1, hfp.2.1, hfp.2.2.1, hfp.2.2.2.2.1, sched, f, hrun, hdone, hnr, hp, hsym0, hsym1, hsum, ?_⟩
  rw [hsum]; norm_num

/-- **Negative Example 2 on live signed Ring launch (`d4_neg_cross_rank_rounding_ring`):**
On a live race-free completed run of signed `RingConsumerSound.launch keep w`, every input and
both ranks' local top-k FP16 sums (`1024` and `1025`) are FP16-exact, yet the cross-rank FP16
sum `1024 + 1025` rounds to `2048`, diverging from the signed launch's exact real `output[0]`
(`2049`). -/
theorem d4_neg_cross_rank_rounding_ring (keep : Bool) (w : CellWrites)
    (fsrc : Assumption.d4_ring_signal_fence_cumulative)
    (wsrc : Assumption.d4_ring_signal_wait_acquire) :
    (∀ q tok k : Fin 2, (crossRankNegWords q tok k 0).toRat? = some (crossRankNegVals q tok k 0)) ∧
    (d4LocalTopkFP16 (fun k => crossRankNegWords 0 0 k 0)).toRat? = some (1024 : Rat) ∧
    (d4LocalTopkFP16 (fun k => crossRankNegWords 1 0 k 0)).toRat? = some (1025 : Rat) ∧
    (d4ReduceScatterFP16 ringRankOrder crossRankNegWords 0 (0, 0)).toRat? = some (2048 : Rat) ∧
    ∃ sched f,
      Run (RingConsumerSound.launch keep w)
        ((RingConsumerSound.launch keep w).initial (RingConsumerComplete.ringInstalled (mkRingCall crossRankNegVals)))
        sched f ∧
      Complete f ∧
      ¬ DataRace (RingConsumerSound.launch keep w) f.history ∧
      RingConsumerImplements.RingPost (mkRingCall crossRankNegVals) f ∧
      Reference.output RingConsumerImplements.ringOrder
        (RingConsumerImplements.rowsOf (mkRingCall crossRankNegVals)) 0 (0, 0) = (2049 : ℝ) ∧
      ((2048 : Rat) : ℝ) ≠ RingConsumerImplements.fp16Val (f.mem.cell (RingConsumerFoot.outAddr 0 0)) := by
  have hfp := crossRankNeg_fp16_facts
  obtain ⟨⟨_, hpost⟩, sched, f, hrun, hdone, hnr⟩ :=
    mkRingCall_host_implements_all crossRankNegVals keep w fsrc wsrc
  have hp := hpost sched f hrun hdone
  have href : Reference.output RingConsumerImplements.ringOrder
      (RingConsumerImplements.rowsOf (mkRingCall crossRankNegVals)) 0 (0, 0) = (2049 : ℝ) := by
    rw [RingConsumerImplements.ref_ringOrder_eq]
    have h00 := mkRingCall_gv crossRankNegVals 0 0 0
    have h01 := mkRingCall_gv crossRankNegVals 0 0 1
    have h10 := mkRingCall_gv crossRankNegVals 1 0 0
    have h11 := mkRingCall_gv crossRankNegVals 1 0 1
    simp only [Fin.val_zero, Fin.val_one, mul_zero, zero_add] at h00 h01 h10 h11
    change (RingConsumerImplements.gv (mkRingCall crossRankNegVals) 0 0 +
            RingConsumerImplements.gv (mkRingCall crossRankNegVals) 0 1) +
           (RingConsumerImplements.gv (mkRingCall crossRankNegVals) 1 0 +
            RingConsumerImplements.gv (mkRingCall crossRankNegVals) 1 1) = (2049 : ℝ)
    rw [h00, h01, h10, h11]
    norm_num [crossRankNegVals]
  refine ⟨hfp.1, hfp.2.1, hfp.2.2.1, hfp.2.2.2.2.2, sched, f, hrun, hdone, hnr, hp, href, ?_⟩
  have hval := hp.2.1 0
  simp only [Fin.val_zero] at hval
  rw [hval, href]; norm_num

/-! ### Axiom and trust-assumption checks -/

#axiomsClean fp16Add_exact
#axiomsClean fp16Sum_exact
#axiomsClean d4LocalTopkFP16_exact
#axiomsClean d4ReduceScatterFP16_eq_reference_exact
#axiomsClean d4_a2a_fp16_exact
#axiomsClean d4_ring_fp16_exact
#axiomsClean localRoundNeg_fp16_facts
#axiomsClean d4_neg_local_topk_rounding_a2a
#axiomsClean d4_neg_local_topk_rounding_ring
#axiomsClean crossRankNeg_fp16_facts
#axiomsClean d4_neg_cross_rank_rounding_a2a
#axiomsClean d4_neg_cross_rank_rounding_ring

#print_trust_assumptions d4ReduceScatterFP16_eq_reference_exact
#print_trust_assumptions d4_a2a_fp16_exact
#print_trust_assumptions d4_ring_fp16_exact
#print_trust_assumptions d4_neg_local_topk_rounding_a2a
#print_trust_assumptions d4_neg_local_topk_rounding_ring
#print_trust_assumptions d4_neg_cross_rank_rounding_a2a
#print_trust_assumptions d4_neg_cross_rank_rounding_ring

end VeriTile.Bench.MoeReduceRS.FP16Rounding
