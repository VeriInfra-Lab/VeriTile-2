import VeriTile.Triton.Float.ScalarOps
import VeriTile.Triton.Float.CastExact.RoundTrip
import VeriTile.Dist.Spec.AllReduce
import bench.dist.moe.moe_reduce_ar.Proofs.Reference
import bench.dist.moe.moe_reduce_ar.Proofs.UnifiedCompiled
import bench.dist.moe.moe_reduce_ar.Proofs.ScaledRawTransfer
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! # Two-Stage Software Nearest-Even Rounding Model for D5 `moe_reduce_ar` (`#1517`, Part 7)

Models the two-stage mixed-precision arithmetic of `reduce_topk_allreduce_kernel`
(`bench/dist/moe/moe_reduce_ar/moe_reduce_ar.py`, pinned
`ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a`):

1. **Local top-k reduction (`moe_reduce_ar.py:610-617`, pinned `607-614`):**
   initializes `reduced_vals = tl.zeros(..., dtype=tl.float32)`, widens each BF16
   `expert_vals` to FP32, accumulates `for k in range(TOPK): reduced_vals += expert_vals`
   in **FP32** (`fp32Add` / `fp32Sum`), and narrows FP32 → **BF16** (`narrowF32ToBF16`)
   when storing to `symm_reduce_buffer`.
2. **Cross-rank allreduce (`moe_reduce_ar.py:640-645`, pinned `637-642`):**
   initializes `final_vals = tl.zeros(..., dtype=symm_reduce_buffer.dtype.element_ty)`
   (**BF16**), accumulates `for r in range(num_ranks): final_vals += peer_vals` in
   **BF16** (`bf16Add` / `bf16Sum` / `bf16Eval`), and stores to `symm_output_buffer`.

## Boundaries (honest scope)
- Uses the software IEEE-754 round-to-nearest-even model `VeriTile.Triton.FP`
  (`FP.Config.ieeeValue`: nearest-even, no subnormal flushing, canonical quiet NaN).
  This is **not** a hardware PTX/CUDA rounding or Triton lowering claim.
- The signed D5 launches (`UnifiedCompiled.unifiedLaunch`, `ScaledRawTransfer.scaledSourceLaunch`)
  execute over the dtype-erased S3 mathematical real carrier (`ℝ`). The exact-case bridges
  (`d5_unified_twoStageFP_exact`, `d5_scaledSource_twoStageFP_exact`) show agreement between
  the signed launches' S3 readbacks and `d5TwoStageFP` whenever every input, FP32 local
  partial sum, narrowed BF16 local sum, and BF16 cross-rank partial sum is representable
  without rounding.
- Three distinct live negative controls isolate genuine rounding divergence from `ℝ` at each
  of the three stages (narrowing-on-store at `L617`, FP32 local accumulation at `L615`, and
  cross-rank BF16 accumulation at `L644`), each demonstrated both arithmetically and on live
  completed race-free runs of `unifiedLaunch` and `scaledSourceLaunch`.
- Unsigned and gate-checked; zero new trust assumptions (`#print_trust_assumptions: none`). -/

namespace VeriTile.Bench.MoeReduceAR.Rounding

open VeriTile VeriTile.Triton VeriTile.Dist
open scoped BigOperators

/-! ### Section 1: Two-stage software IEEE-754 nearest-even FP32 → BF16 → BF16 definitions -/

/-- Exact representability of a rational `q` in format `f` under software IEEE-754
nearest-even (`FP.Config.ieeeValue`), invariant to the signed-zero bit. -/
def Representable (f : FP.Format) (q : Rat) : Prop :=
  ∀ zeroSign, (FP.round f .ieeeValue q zeroSign).toRat? = some q

/-- Exact FP32 representability under `FP.Config.ieeeValue`. -/
abbrev FP32Representable (q : Rat) : Prop := Representable .fp32 q

/-- Exact BF16 representability under `FP.Config.ieeeValue`. -/
abbrev BF16Representable (q : Rat) : Prop := Representable .bf16 q

/-- Every left-folded prefix sum starting from `acc` is exactly representable in format `f`. -/
def ExactPrefix (f : FP.Format) (acc : Rat) : List Rat → Prop
  | [] => True
  | x :: xs => Representable f (acc + x) ∧ ExactPrefix f (acc + x) xs

/-- Every addition node in a `ReduceOrder` tree produces a BF16-representable rational sum. -/
def ExactOrderBF16 {ι : Type} (vals : ι → Rat) : ReduceOrder ι → Prop
  | .zero => True
  | .input _ => True
  | .add l r =>
      ExactOrderBF16 vals l ∧ ExactOrderBF16 vals r ∧
        BF16Representable (l.eval vals + r.eval vals)

/-- Widening a BF16 `expert_vals` load into the FP32 accumulator (`D5:615`). -/
def widenBF16ToF32 (x : FP.Value .bf16) : FP.Value .fp32 :=
  FP.cast .fp32 .ieeeValue x

/-- Software IEEE-754 nearest-even FP32 addition (`D5:615`). -/
def fp32Add (x y : FP.Value .fp32) : FP.Value .fp32 :=
  FP.add .ieeeValue x y

/-- Sequential FP32 accumulation initialized from `+0.0f` (`tl.zeros(..., dtype=tl.float32)`,
`D5:610-615`). -/
def fp32Sum (xs : List (FP.Value .fp32)) : FP.Value .fp32 :=
  xs.foldl fp32Add (FP.Value.zero .fp32)

/-- Narrowing FP32 → BF16 on store to `symm_reduce_buffer` (`D5:617`). -/
def narrowF32ToBF16 (x : FP.Value .fp32) : FP.Value .bf16 :=
  FP.cast .bf16 .ieeeValue x

/-- Local top-k FP32 accumulation stage over a slot list (`D5:610-615`). -/
def localReduceF32 {slots : Nat} (slotList : List (Fin slots))
    (words : Fin slots → FP.Value .bf16) : FP.Value .fp32 :=
  fp32Sum (slotList.map fun k => widenBF16ToF32 (words k))

/-- Local top-k stage including the FP32 → BF16 narrowing store into `symm_reduce_buffer`
(`D5:610-617`). -/
def localReduceNarrowBF16 {slots : Nat} (slotList : List (Fin slots))
    (words : Fin slots → FP.Value .bf16) : FP.Value .bf16 :=
  narrowF32ToBF16 (localReduceF32 slotList words)

/-- Software IEEE-754 nearest-even BF16 addition (`D5:644`). -/
def bf16Add (x y : FP.Value .bf16) : FP.Value .bf16 :=
  FP.add .ieeeValue x y

/-- Sequential BF16 cross-rank accumulation initialized from `+0.0bf16`
(`tl.zeros(..., dtype=symm_reduce_buffer.dtype.element_ty)`, `D5:640-644`). -/
def bf16Sum (xs : List (FP.Value .bf16)) : FP.Value .bf16 :=
  xs.foldl bf16Add (FP.Value.zero .bf16)

/-- BF16 evaluation of an arbitrary `ReduceOrder` tree (`D5:640-644`). -/
def bf16Eval {ι : Type} (vals : ι → FP.Value .bf16) : ReduceOrder ι → FP.Value .bf16
  | .zero => FP.Value.zero .bf16
  | .input i => vals i
  | .add l r => bf16Add (bf16Eval vals l) (bf16Eval vals r)

/-- Full two-stage D5 software IEEE nearest-even reference:
per-rank FP32 local top-k reduction (`D5:610-615`), FP32 → BF16 narrowing on store
(`D5:617`), and cross-rank BF16 allreduce in an arbitrary `rankOrder` (`D5:640-645`). -/
def d5TwoStageFP {ranks slots : Nat}
    (rankOrder : ReduceOrder (Fin ranks))
    (slotList : List (Fin slots))
    (words : Fin ranks → Fin slots → FP.Value .bf16) : FP.Value .bf16 :=
  bf16Eval (fun r => localReduceNarrowBF16 slotList (words r)) rankOrder

/-- Sequential kernel-order specialization (`for k in range(TOPK)` and `for r in range(num_ranks)`,
both initialized from `tl.zeros`). -/
def d5TwoStageFPSeq {ranks slots : Nat}
    (words : Fin ranks → Fin slots → FP.Value .bf16) : FP.Value .bf16 :=
  bf16Sum ((List.finRange ranks).map fun r =>
    localReduceNarrowBF16 (List.finRange slots) (words r))

/-! ### Section 2: Structural and exact-case lemmas -/

private theorem bf16Eval_foldl_ofList {ι : Type} (vals : ι → FP.Value .bf16)
    (rs : List ι) (acc : ReduceOrder ι) :
    bf16Eval vals (rs.foldl (fun o i => .add o (.input i)) acc) =
      (rs.map vals).foldl bf16Add (bf16Eval vals acc) := by
  induction rs generalizing acc with
  | nil => rfl
  | cons r rest ih =>
    simpa [List.foldl, bf16Eval] using ih (.add acc (.input r))

/-- `bf16Eval` on `ReduceOrder.ofList rs` is identically the zero-initialized left fold
`bf16Sum (rs.map vals)`. -/
theorem bf16Eval_ofList {ι : Type} (vals : ι → FP.Value .bf16) (rs : List ι) :
    bf16Eval vals (ReduceOrder.ofList rs) = bf16Sum (rs.map vals) :=
  bf16Eval_foldl_ofList vals rs .zero

/-- The sequential kernel-order model equals `d5TwoStageFP` instantiated at
`ReduceOrder.ofList (List.finRange ranks)`. -/
theorem d5TwoStageFPSeq_eq {ranks slots : Nat}
    (words : Fin ranks → Fin slots → FP.Value .bf16) :
    d5TwoStageFPSeq words =
      d5TwoStageFP (ReduceOrder.ofList (List.finRange ranks)) (List.finRange slots) words := by
  unfold d5TwoStageFPSeq d5TwoStageFP
  rw [bf16Eval_ofList]

private theorem exactOrderBF16_foldl_ofList {ι : Type} (vals : ι → Rat)
    (rs : List ι) (acc : ReduceOrder ι) :
    ExactOrderBF16 vals (rs.foldl (fun o i => .add o (.input i)) acc) ↔
      ExactOrderBF16 vals acc ∧ ExactPrefix .bf16 (acc.eval vals) (rs.map vals) := by
  induction rs generalizing acc with
  | nil => simp [ExactPrefix]
  | cons r rest ih =>
    simp only [List.foldl_cons, List.map_cons, ExactPrefix]
    rw [ih (.add acc (.input r))]
    simp [ExactOrderBF16, ReduceOrder.eval, BF16Representable, and_assoc]

/-- For sequential `ReduceOrder.ofList rs`, `ExactOrderBF16` reduces to `ExactPrefix .bf16 0`. -/
theorem exactOrderBF16_ofList_iff {ι : Type} (vals : ι → Rat) (rs : List ι) :
    ExactOrderBF16 vals (ReduceOrder.ofList rs) ↔ ExactPrefix .bf16 0 (rs.map vals) := by
  have h := exactOrderBF16_foldl_ofList vals rs .zero
  simpa [ReduceOrder.ofList, ExactOrderBF16, ReduceOrder.eval] using h

/-- Positive zero decodes to `some 0` in both formats. -/
theorem zero_toRat? (f : FP.Format) : (FP.Value.zero f).toRat? = some 0 := by
  have ex : (FP.Value.zero f).exponent = 0 := by cases f <;> rfl
  have fr : (FP.Value.zero f).fraction = 0 := by cases f <;> rfl
  have sg : (FP.Value.zero f).sign = Bool.false := by cases f <;> rfl
  simp [FP.Value.toRat?, FP.Value.decode, ex, fr, sg]

private theorem toRat?_of_decode_finite {f : FP.Format} (y : FP.Value f) (s : Bool) (m : Rat)
    (h : y.decode = .finite s m) : y.toRat? = some (if s then -m else m) := by
  unfold FP.Value.toRat?
  rw [h]

/-- Widening any finite BF16 word to FP32 preserves its exact rational value unconditionally. -/
theorem widenBF16ToF32_exact (x : FP.Value .bf16) (q : Rat)
    (hx : x.toRat? = some q) :
    (widenBF16ToF32 x).toRat? = some q := by
  cases hd : x.decode with
  | nan _ _ _ => simp [FP.Value.toRat?, hd] at hx
  | infinity _ => simp [FP.Value.toRat?, hd] at hx
  | finite s m =>
    simp only [FP.Value.toRat?, hd, Option.some.injEq] at hx
    have hcast : widenBF16ToF32 x = FP.CastExact.widenBits x :=
      FP.CastExact.cast_widen_of_decode_finite x s m hd
    have hdec : (widenBF16ToF32 x).decode = .finite s m :=
      (congrArg FP.Value.decode hcast).trans (FP.CastExact.widenBits_decode_finite x s m hd)
    exact (toRat?_of_decode_finite (widenBF16ToF32 x) s m hdec).trans (congrArg some hx)

/-- Narrowing a finite FP32 word to BF16 preserves its exact rational value whenever that
rational is BF16-representable. -/
theorem narrowF32ToBF16_exact (x : FP.Value .fp32) (q : Rat)
    (hx : x.toRat? = some q) (hb : BF16Representable q) :
    (narrowF32ToBF16 x).toRat? = some q := by
  cases hd : x.decode with
  | nan _ _ _ => simp [FP.Value.toRat?, hd] at hx
  | infinity _ => simp [FP.Value.toRat?, hd] at hx
  | finite s m =>
    simp only [FP.Value.toRat?, hd, Option.some.injEq] at hx
    unfold narrowF32ToBF16 FP.cast
    rw [FP.CastExact.prepare_ieee, hd]
    dsimp only
    rw [hx]
    exact hb s

/-- Narrowing a finite FP32 word is explicitly `FP.round .bf16 .ieeeValue`. -/
theorem narrowF32ToBF16_of_decode_finite (x : FP.Value .fp32) (s : Bool) (m : Rat)
    (hd : x.decode = .finite s m) :
    narrowF32ToBF16 x = FP.round .bf16 .ieeeValue (if s then -m else m) s := by
  unfold narrowF32ToBF16 FP.cast
  rw [FP.CastExact.prepare_ieee, hd]

open private finiteAdd signed from VeriTile.Triton.Float.ScalarOps in
/-- Software IEEE-754 nearest-even addition in either format (`bf16` or `fp32`) is exact
when both operands decode finitely and their mathematical sum is representable in `f`. -/
theorem fpAdd_exact {f : FP.Format} (x y : FP.Value f) (a b : Rat)
    (hx : x.toRat? = some a) (hy : y.toRat? = some b)
    (hab : Representable f (a + b)) :
    (FP.add .ieeeValue x y).toRat? = some (a + b) := by
  cases dx : x.decode with
  | nan _ _ _ => simp [FP.Value.toRat?, dx] at hx
  | infinity _ => simp [FP.Value.toRat?, dx] at hx
  | finite sx ax =>
    cases dy : y.decode with
    | nan _ _ _ => simp [FP.Value.toRat?, dy] at hy
    | infinity _ => simp [FP.Value.toRat?, dy] at hy
    | finite sy ay =>
      simp only [FP.Value.toRat?, dx, Option.some.injEq] at hx
      simp only [FP.Value.toRat?, dy, Option.some.injEq] at hy
      subst hx; subst hy
      unfold FP.add
      rw [FP.CastExact.prepare_ieee, FP.CastExact.prepare_ieee, dx, dy]
      simp only [finiteAdd, signed]
      exact hab _

private theorem fpSum_foldl_exact {f : FP.Format} {ι : Type}
    (words : ι → FP.Value f) (vals : ι → Rat) (xs : List ι)
    (accW : FP.Value f) (accV : Rat)
    (hacc : accW.toRat? = some accV)
    (hwords : ∀ i ∈ xs, (words i).toRat? = some (vals i))
    (hexact : ExactPrefix f accV (xs.map vals)) :
    ((xs.map words).foldl (FP.add .ieeeValue) accW).toRat? =
      some (accV + (xs.map vals).sum) := by
  induction xs generalizing accW accV with
  | nil =>
    simpa [List.sum_nil] using hacc
  | cons i rest ih =>
    simp only [List.map_cons, List.foldl_cons, List.sum_cons]
    have hi : (words i).toRat? = some (vals i) := hwords i List.mem_cons_self
    have hrest : ∀ j ∈ rest, (words j).toRat? = some (vals j) :=
      fun j hj => hwords j (List.mem_cons_of_mem i hj)
    have hstep : (FP.add .ieeeValue accW (words i)).toRat? = some (accV + vals i) :=
      fpAdd_exact accW (words i) accV (vals i) hacc hi hexact.1
    rw [ih (FP.add .ieeeValue accW (words i)) (accV + vals i) hstep hrest hexact.2, add_assoc]

/-- Exactness of sequential FP32 accumulation (`D5:610-615`). -/
theorem fp32Sum_exact {ι : Type} (words : ι → FP.Value .fp32) (vals : ι → Rat) (ks : List ι)
    (hwords : ∀ k ∈ ks, (words k).toRat? = some (vals k))
    (hexact : ExactPrefix .fp32 0 (ks.map vals)) :
    (fp32Sum (ks.map words)).toRat? = some (ks.map vals).sum := by
  have h := fpSum_foldl_exact words vals ks (FP.Value.zero .fp32) 0 (zero_toRat? .fp32) hwords hexact
  simpa [fp32Sum, fp32Add] using h

/-- Exactness of sequential BF16 accumulation (`D5:640-644`). -/
theorem bf16Sum_exact {ι : Type} (words : ι → FP.Value .bf16) (vals : ι → Rat) (rs : List ι)
    (hwords : ∀ r ∈ rs, (words r).toRat? = some (vals r))
    (hexact : ExactPrefix .bf16 0 (rs.map vals)) :
    (bf16Sum (rs.map words)).toRat? = some (rs.map vals).sum := by
  have h := fpSum_foldl_exact words vals rs (FP.Value.zero .bf16) 0 (zero_toRat? .bf16) hwords hexact
  simpa [bf16Sum, bf16Add] using h

/-- Exactness of BF16 evaluation over an arbitrary `ReduceOrder` tree (`D5:640-644`). -/
theorem bf16Eval_exact {ι : Type} (words : ι → FP.Value .bf16) (vals : ι → Rat)
    (ord : ReduceOrder ι)
    (hwords : ∀ i ∈ ord.leaves, (words i).toRat? = some (vals i))
    (hexact : ExactOrderBF16 vals ord) :
    (bf16Eval words ord).toRat? = some (ord.eval vals) := by
  induction ord with
  | zero => exact zero_toRat? .bf16
  | input i => exact hwords i (by simp [ReduceOrder.leaves])
  | add l r ihl ihr =>
    have hl := ihl (fun i hi => hwords i (by simp [ReduceOrder.leaves, hi])) hexact.1
    have hr := ihr (fun i hi => hwords i (by simp [ReduceOrder.leaves, hi])) hexact.2.1
    exact fpAdd_exact (bf16Eval words l) (bf16Eval words r) (l.eval vals) (r.eval vals)
      hl hr hexact.2.2

private theorem list_finRange_map_sum {n : Nat} (f : Fin n → Rat) :
    ((List.finRange n).map f).sum = ∑ k : Fin n, f k := by
  have h := ReduceOrder.eval_eq_sum_of_covers f
    (order := ReduceOrder.ofList (List.finRange n))
    (by rw [ReduceOrder.covers_iff_perm_finRange, ReduceOrder.leaves_ofList])
  rw [ReduceOrder.eval_eq_sum_leaves, ReduceOrder.leaves_ofList] at h
  exact h

private theorem reduceOrder_eval_ratCast {ι : Type} (f : ι → Rat) (ord : ReduceOrder ι) :
    ((ord.eval f : Rat) : ℝ) = ord.eval (fun i => (f i : ℝ)) := by
  induction ord with
  | zero => simp [ReduceOrder.eval]
  | input i => rfl
  | add l r ihl ihr => simp [ReduceOrder.eval, ihl, ihr]

/-- Exactness of the local top-k FP32 reduction + FP32 → BF16 narrowing stage (`D5:610-617`). -/
theorem localReduceNarrowBF16_exact {slots : Nat}
    (words : Fin slots → FP.Value .bf16) (vals : Fin slots → Rat)
    (hwords : ∀ k, (words k).toRat? = some (vals k))
    (hLocalF32 : ExactPrefix .fp32 0 ((List.finRange slots).map vals))
    (hNarrowBF16 : BF16Representable (∑ k : Fin slots, vals k)) :
    (localReduceNarrowBF16 (List.finRange slots) words).toRat? =
      some (∑ k : Fin slots, vals k) := by
  have hf32 : (localReduceF32 (List.finRange slots) words).toRat? =
      some (∑ k : Fin slots, vals k) := by
    unfold localReduceF32
    rw [fp32Sum_exact (fun k => widenBF16ToF32 (words k)) vals (List.finRange slots)
      (fun k _ => widenBF16ToF32_exact (words k) (vals k) (hwords k)) hLocalF32]
    rw [list_finRange_map_sum]
  exact narrowF32ToBF16_exact _ _ hf32 hNarrowBF16

/-! ### Section 3: General exact-case theorem against signed S7.3 `Reference.output` -/

/-- General two-stage FP32 → BF16 → BF16 exactness theorem against signed S7.3
`Reference.output` for arbitrary `ranks`, `tokens`, `slots`, `cols`, and any covering
cross-rank `ReduceOrder`.

When every BF16 input decodes finitely, every local FP32 partial sum is FP32-representable,
every per-rank local sum narrows losslessly to BF16, and every cross-rank BF16 addition
node in `order dst (t, c)` is BF16-representable, `d5TwoStageFP` decodes to a rational `z`
whose real cast equals `Reference.output order rows dst (t, c)`. -/
theorem d5TwoStageFP_eq_reference_exact {ranks tokens slots cols : Nat}
    (order : Fin ranks → Fin tokens × Fin cols → ReduceOrder (Fin ranks))
    (values : Fin ranks → Fin tokens → Fin slots → Fin cols → Rat)
    (dst : Fin ranks) (t : Fin tokens) (c : Fin cols)
    (words : Fin ranks → Fin slots → FP.Value .bf16)
    (hcover : (order dst (t, c)).Covers)
    (hwords : ∀ r k, (words r k).toRat? = some (values r t k c))
    (hLocalF32 : ∀ r, ExactPrefix .fp32 0 ((List.finRange slots).map fun k => values r t k c))
    (hNarrowBF16 : ∀ r, BF16Representable (∑ k : Fin slots, values r t k c))
    (hRankBF16 : ExactOrderBF16 (fun r => ∑ k : Fin slots, values r t k c) (order dst (t, c))) :
    ∃ z : Rat,
      (d5TwoStageFP (order dst (t, c)) (List.finRange slots) words).toRat? = some z ∧
      (z : ℝ) = Reference.output order (fun r tok k col => (values r tok k col : ℝ)) dst (t, c) := by
  let sub : Fin ranks → Rat := fun r => ∑ k : Fin slots, values r t k c
  have hlocal : ∀ r, (localReduceNarrowBF16 (List.finRange slots) (words r)).toRat? = some (sub r) :=
    fun r => localReduceNarrowBF16_exact (words r) (fun k => values r t k c)
      (hwords r) (hLocalF32 r) (hNarrowBF16 r)
  have hcross : (d5TwoStageFP (order dst (t, c)) (List.finRange slots) words).toRat? =
      some ((order dst (t, c)).eval sub) :=
    bf16Eval_exact (fun r => localReduceNarrowBF16 (List.finRange slots) (words r))
      sub (order dst (t, c)) (fun r _ => hlocal r) hRankBF16
  refine ⟨(order dst (t, c)).eval sub, hcross, ?_⟩
  rw [reduceOrder_eval_ratCast, ReduceOrder.eval_eq_sum_of_covers _ hcover,
    Reference.output_of_covers _ _ _ _ _ hcover]
  simp [sub, Rat.cast_sum]

/-- Sequential kernel-order corollary (`for k in range(TOPK)` in FP32, narrow to BF16,
`for r in range(num_ranks)` in BF16) against signed S7.3 `Reference.output`. -/
theorem d5TwoStageFPSeq_eq_reference_exact {ranks tokens slots cols : Nat}
    (order : Fin ranks → Fin tokens × Fin cols → ReduceOrder (Fin ranks))
    (values : Fin ranks → Fin tokens → Fin slots → Fin cols → Rat)
    (dst : Fin ranks) (t : Fin tokens) (c : Fin cols)
    (words : Fin ranks → Fin slots → FP.Value .bf16)
    (hcover : (order dst (t, c)).Covers)
    (hwords : ∀ r k, (words r k).toRat? = some (values r t k c))
    (hLocalF32 : ∀ r, ExactPrefix .fp32 0 ((List.finRange slots).map fun k => values r t k c))
    (hNarrowBF16 : ∀ r, BF16Representable (∑ k : Fin slots, values r t k c))
    (hRankBF16 : ExactPrefix .bf16 0 ((List.finRange ranks).map fun r => ∑ k : Fin slots, values r t k c)) :
    ∃ z : Rat,
      (d5TwoStageFPSeq words).toRat? = some z ∧
      (z : ℝ) = Reference.output order (fun r tok k col => (values r tok k col : ℝ)) dst (t, c) := by
  let seqOrd : ReduceOrder (Fin ranks) := ReduceOrder.ofList (List.finRange ranks)
  have hseqCover : seqOrd.Covers := by
    rw [ReduceOrder.covers_iff_perm_finRange, ReduceOrder.leaves_ofList]
  have hseqExact : ExactOrderBF16 (fun r => ∑ k : Fin slots, values r t k c) seqOrd :=
    (exactOrderBF16_ofList_iff _ _).mpr hRankBF16
  obtain ⟨z, hz, hreal⟩ := d5TwoStageFP_eq_reference_exact (fun _ _ => seqOrd) values
    dst t c words hseqCover hwords hLocalF32 hNarrowBF16 hseqExact
  refine ⟨z, ?_, ?_⟩
  · simpa [d5TwoStageFPSeq_eq] using hz
  · rw [hreal, Reference.output_of_covers _ _ _ _ _ hseqCover,
      Reference.output_of_covers _ _ _ _ _ hcover]

/-! ### Section 4: Direct bridges into the signed D5 launches -/

/-- Exact-case bridge into signed `UnifiedCompiled.unified_implements_all` (compiled producers +
compiled consumer in ONE `Dist.Launch`, both `persistent = false` and `persistent = true`):
on any completed run with representable rational inputs, BOTH the intermediate
`symm_reduce_buffer` cells (after FP32 local reduction + FP32 → BF16 narrowing) AND the final
`symm_output_buffer` cell match the exact two-stage software IEEE nearest-even model
`d5TwoStageFP` under any covering `rankOrder`. -/
theorem d5_unified_twoStageFP_exact (persistent : Bool)
    (values : Fin 2 → Fin 2 → Fin 2 → Rat) (w : CellWrites)
    {init : DistState} (hv : UnifiedCompiled.UnifiedValidInit init)
    {sched : Schedule} {final : Config UnifiedCompiled.UnifiedPC}
    (hrun : Run (UnifiedCompiled.unifiedLaunch persistent (fun r k c => (values r k c : ℝ)) w)
      ((UnifiedCompiled.unifiedLaunch persistent (fun r k c => (values r k c : ℝ)) w).initial init)
      sched final)
    (hcomp : Complete final)
    (dst c : Fin 2)
    (rankOrder : ReduceOrder (Fin 2)) (hcover : rankOrder.Covers)
    (words : Fin 2 → Fin 2 → FP.Value .bf16)
    (hwords : ∀ r k, (words r k).toRat? = some (values r k c))
    (hLocalF32 : ∀ r, ExactPrefix .fp32 0 ((List.finRange 2).map fun k => values r k c))
    (hNarrowBF16 : ∀ r, BF16Representable (∑ k : Fin 2, values r k c))
    (hRankBF16 : ExactOrderBF16 (fun r => ∑ k : Fin 2, values r k c) rankOrder) :
    (∀ r : Fin 2, ∃ y : Rat,
      (localReduceNarrowBF16 (List.finRange 2) (words r)).toRat? = some y ∧
      final.mem.cell (RepairedSourceConsumer.reduceCell r.val c.val) = .of .bf16 (some (y : ℝ))) ∧
    ∃ z : Rat,
      (d5TwoStageFP rankOrder (List.finRange 2) words).toRat? = some z ∧
      final.mem.cell (RepairedSourceConsumer.outCell dst.val c.val) = .of .bf16 (some (z : ℝ)) := by
  obtain ⟨hout, hred, _, _, _⟩ :=
    (UnifiedCompiled.unified_implements_all persistent (fun r k col => (values r k col : ℝ)) w hv).2
      sched final hrun hcomp
  refine ⟨fun r => ?_, ?_⟩
  · refine ⟨∑ k : Fin 2, values r k c,
      localReduceNarrowBF16_exact (words r) (fun k => values r k c)
        (hwords r) (hLocalF32 r) (hNarrowBF16 r), ?_⟩
    rw [hred r c]
    simp [Fin.sum_univ_two]
  · obtain ⟨z, hz, hreal⟩ := d5TwoStageFP_eq_reference_exact
      (tokens := 1) (cols := 2) (fun _ _ => rankOrder)
      (fun r _ k col => values r k col) dst 0 c words hcover hwords hLocalF32 hNarrowBF16 hRankBF16
    refine ⟨z, hz, ?_⟩
    rw [hout dst c]
    congr 1; congr 1
    rw [hreal, Reference.output_of_covers _ _ _ _ _ hcover]
    rw [RepairedSourceConsumer.expectedOutput_eq]
    simp [Fin.sum_univ_two]

/-- Exact-case bridge into signed `ScaledRawTransfer.scaledSource_post` (raw `agentProgram`
launch `scaledSourceLaunch P hP twoChunks w` for arbitrary `P ≥ 1` and `N_CHUNKS ∈ {1, 2}`):
on any completed run with representable rational inputs, BOTH the intermediate
`symm_reduce_buffer` cells AND the final `symm_output_buffer` cell match `d5TwoStageFP` under
any covering `rankOrder`. -/
theorem d5_scaledSource_twoStageFP_exact (P : Nat) (hP : 0 < P) (twoChunks : Bool)
    (values : Fin 2 → Fin 2 → Fin (ScaledConsumer.totalCols P twoChunks) → Rat)
    (w : CellWrites)
    (hw : ∀ σ q v, (w.put σ q v).numRanks = σ.numRanks)
    {init : DistState}
    (hv : ScaledConsumer.ScaledValidInit P twoChunks (fun r k c => (values r k c : ℝ)) init)
    {sched : Schedule} {final : Config VeriTile.Dist.Frontend.TritonDist.Cursor}
    (hrun : Run (ScaledRawTransfer.scaledSourceLaunch P hP twoChunks w)
      ((ScaledRawTransfer.scaledSourceLaunch P hP twoChunks w).initial init) sched final)
    (hcomp : Complete final)
    (dst : Fin 2) (c : Fin (ScaledConsumer.totalCols P twoChunks))
    (rankOrder : ReduceOrder (Fin 2)) (hcover : rankOrder.Covers)
    (words : Fin 2 → Fin 2 → FP.Value .bf16)
    (hwords : ∀ r k, (words r k).toRat? = some (values r k c))
    (hLocalF32 : ∀ r, ExactPrefix .fp32 0 ((List.finRange 2).map fun k => values r k c))
    (hNarrowBF16 : ∀ r, BF16Representable (∑ k : Fin 2, values r k c))
    (hRankBF16 : ExactOrderBF16 (fun r => ∑ k : Fin 2, values r k c) rankOrder) :
    (∀ r : Fin 2, ∃ y : Rat,
      (localReduceNarrowBF16 (List.finRange 2) (words r)).toRat? = some y ∧
      final.mem.cell (ScaledConsumer.reduceCell r.val c.val) = .of .bf16 (some (y : ℝ))) ∧
    ∃ z : Rat,
      (d5TwoStageFP rankOrder (List.finRange 2) words).toRat? = some z ∧
      final.mem.cell (ScaledConsumer.outCell dst.val c.val) = .of .bf16 (some (z : ℝ)) := by
  obtain ⟨hout, hred, _⟩ :=
    ScaledRawTransfer.scaledSource_post P hP twoChunks w hw hv sched final hrun hcomp
  refine ⟨fun r => ?_, ?_⟩
  · refine ⟨∑ k : Fin 2, values r k c,
      localReduceNarrowBF16_exact (words r) (fun k => values r k c)
        (hwords r) (hLocalF32 r) (hNarrowBF16 r), ?_⟩
    rw [hred r c]
    simp [Fin.sum_univ_two]
  · obtain ⟨z, hz, hreal⟩ := d5TwoStageFP_eq_reference_exact
      (tokens := 1) (cols := ScaledConsumer.totalCols P twoChunks) (fun _ _ => rankOrder)
      (fun r _ k col => values r k col) dst 0 c words hcover hwords hLocalF32 hNarrowBF16 hRankBF16
    refine ⟨z, hz, ?_⟩
    rw [hout dst c]
    congr 1; congr 1
    rw [hreal, Reference.output_of_covers _ _ _ _ _ hcover]
    rw [ScaledConsumer.expectedOutput_eq]
    simp [Fin.sum_univ_two]

/-! ### Section 5: Three distinct live negative examples (isolating each rounding stage) -/

/-- Negative Example 1 inputs (narrowing-on-store rounding at `D5:617`):
rank 0 holds `(128, 129)` (both BF16-exact; FP32 sum `257` is FP32-exact, but narrowing to
BF16 rounds `257 → 256`), rank 1 holds `(0, 0)`. -/
def negNarrowRats : Fin 2 → Fin 2 → Rat :=
  ![ ![128, 129], ![0, 0] ]

/-- BF16 words for Negative Example 1. -/
def negNarrowWords : Fin 2 → Fin 2 → FP.Value .bf16 :=
  fun r k => FP.round .bf16 .ieeeValue (negNarrowRats r k) Bool.false

/-- **Negative Example 1 (arithmetic isolation — narrowing-on-store `D5:617`):**
- All four BF16 inputs decode exactly (`128, 129, 0, 0`).
- Stage 1 (FP32 local top-k sum on rank 0) is **exact** (`some 257`).
- Stage 2 (FP32 → BF16 narrowing on store to `symm_reduce_buffer`) rounds `257 → 256`
  (`¬ BF16Representable 257`).
- Stage 3 (cross-rank BF16 sum `256 + 0`) is exact (`some 256`).
- Final two-stage FP value `256` differs from exact real `Reference.output` (`257`). -/
theorem neg_narrow_stage_diverges (dst : Fin 2) :
    (∀ r k : Fin 2, (negNarrowWords r k).toRat? = some (negNarrowRats r k)) ∧
    (localReduceF32 (List.finRange 2) (negNarrowWords 0)).toRat? = some 257 ∧
    (localReduceNarrowBF16 (List.finRange 2) (negNarrowWords 0)).toRat? = some 256 ∧
    ¬ BF16Representable 257 ∧
    (d5TwoStageFPSeq negNarrowWords).toRat? = some 256 ∧
    (256 : ℝ) ≠ Reference.output (tokens := 1) (cols := 1)
      (fun _ _ => ReduceOrder.ofList (List.finRange 2))
      (fun r _ k _ => (negNarrowRats r k : ℝ)) dst (0, 0) := by
  refine ⟨?_, by decide +kernel, by decide +kernel, ?_, by decide +kernel, ?_⟩
  · intro r k; fin_cases r <;> fin_cases k <;> decide +kernel
  · intro h
    exact (by decide +kernel :
      (FP.round .bf16 .ieeeValue 257 Bool.false).toRat? ≠ some 257) (h Bool.false)
  · rw [Reference.output_of_covers _ _ _ _ _
      (by rw [ReduceOrder.covers_iff_perm_finRange, ReduceOrder.leaves_ofList])]
    simp [Fin.sum_univ_two, negNarrowRats]
    norm_num

private theorem bf16_cell_ne_of_real_ne {a b : ℝ} (h : a ≠ b) :
    MemCell.of .bf16 (some a) ≠ MemCell.of .bf16 (some b) := by
  intro heq
  have hread := congrArg (fun c : MemCell => c.readAs .bf16) heq
  simp [MemCell.readAs, MemCell.of] at hread
  exact h (Option.some.inj hread)

/-- **Negative Example 1 on a live completed run of signed `unifiedLaunch`:**
for any `persistent : Bool`, `w : CellWrites`, `init` satisfying `UnifiedValidInit init`,
and any `inp` whose column 0 equals `negNarrowRats`, there exists a live completed race-free
run of `unifiedLaunch` where BOTH `symm_reduce_buffer` (`reduceCell 0 0`) and every rank's
`symm_output_buffer` (`outCell dst 0`) diverge from the two-stage rounded value `256`. -/
theorem neg_narrow_live_unified (persistent : Bool) (inp : RepairedSourceConsumer.Inputs)
    (hinp : ∀ r k : Fin 2, inp r k 0 = (negNarrowRats r k : ℝ))
    (w : CellWrites) {init : DistState} (hv : UnifiedCompiled.UnifiedValidInit init) :
    ∃ sched final,
      Run (UnifiedCompiled.unifiedLaunch persistent inp w)
        ((UnifiedCompiled.unifiedLaunch persistent inp w).initial init) sched final ∧
      Complete final ∧
      ¬ DataRace (UnifiedCompiled.unifiedLaunch persistent inp w) final.history ∧
      (d5TwoStageFPSeq negNarrowWords).toRat? = some 256 ∧
      final.mem.cell (RepairedSourceConsumer.reduceCell 0 0) ≠ .of .bf16 (some (256 : ℝ)) ∧
      ∀ dst : Fin 2, final.mem.cell (RepairedSourceConsumer.outCell dst.val 0) ≠
        .of .bf16 (some (256 : ℝ)) := by
  obtain ⟨sched, final, hrun, hcomp, hnd⟩ := UnifiedCompiled.unified_completes persistent inp w hv
  obtain ⟨hout, hred, _, _, _⟩ :=
    (UnifiedCompiled.unified_implements_all persistent inp w hv).2 sched final hrun hcomp
  refine ⟨sched, final, hrun, hcomp, hnd, by decide +kernel, ?_, fun dst => ?_⟩
  · have h := hred 0 0
    simp only [Fin.val_zero, hinp, negNarrowRats] at h
    rw [h]
    exact bf16_cell_ne_of_real_ne (by norm_num)
  · have h := hout dst 0
    simp only [Fin.val_zero, RepairedSourceConsumer.expectedOutput_eq, hinp, negNarrowRats] at h
    rw [h]
    exact bf16_cell_ne_of_real_ne (by norm_num)

/-- **Negative Example 1 on a live completed run of signed raw `scaledSourceLaunch`:**
for arbitrary `P ≥ 1`, `twoChunks : Bool`, and any `inp` whose column 0 equals `negNarrowRats`,
a live completed race-free run diverges from the two-stage rounded value `256` at both
`reduceCell 0 0` and `outCell dst 0`. -/
theorem neg_narrow_live_scaledSource (P : Nat) (hP : 0 < P) (twoChunks : Bool)
    (inp : ScaledConsumer.Inputs P twoChunks)
    (hNpos : 0 < ScaledConsumer.totalCols P twoChunks)
    (hinp : ∀ r k : Fin 2, inp r k ⟨0, hNpos⟩ = (negNarrowRats r k : ℝ))
    (w : CellWrites)
    (hw : ∀ σ q v, (w.put σ q v).numRanks = σ.numRanks)
    {init : DistState} (hv : ScaledConsumer.ScaledValidInit P twoChunks inp init) :
    ∃ sched final,
      Run (ScaledRawTransfer.scaledSourceLaunch P hP twoChunks w)
        ((ScaledRawTransfer.scaledSourceLaunch P hP twoChunks w).initial init) sched final ∧
      Complete final ∧
      ¬ DataRace (ScaledRawTransfer.scaledSourceLaunch P hP twoChunks w) final.history ∧
      (d5TwoStageFPSeq negNarrowWords).toRat? = some 256 ∧
      final.mem.cell (ScaledConsumer.reduceCell 0 0) ≠ .of .bf16 (some (256 : ℝ)) ∧
      ∀ dst : Fin 2, final.mem.cell (ScaledConsumer.outCell dst.val 0) ≠
        .of .bf16 (some (256 : ℝ)) := by
  obtain ⟨sched, final, hrun, hcomp, hnd⟩ :=
    ScaledRawTransfer.scaledSource_completes P hP twoChunks w hw hv
  obtain ⟨hout, hred, _⟩ :=
    ScaledRawTransfer.scaledSource_post P hP twoChunks w hw hv sched final hrun hcomp
  refine ⟨sched, final, hrun, hcomp, hnd, by decide +kernel, ?_, fun dst => ?_⟩
  · have h := hred 0 ⟨0, hNpos⟩
    simp only [Fin.val_zero, hinp, negNarrowRats] at h
    rw [h]
    exact bf16_cell_ne_of_real_ne (by norm_num)
  · have h := hout dst ⟨0, hNpos⟩
    simp only [ScaledConsumer.expectedOutput_eq, hinp, negNarrowRats] at h
    rw [h]
    exact bf16_cell_ne_of_real_ne (by norm_num)

/-- Negative Example 2 inputs (local FP32 accumulation rounding at `D5:615`):
rank 0 holds `(16777216, 1) = (2^24, 1)` (both BF16-exact and FP32-exact; FP32 sum rounds
`2^24 + 1 → 2^24`), rank 1 holds `(0, 0)`. -/
def negFP32Rats : Fin 2 → Fin 2 → Rat :=
  ![ ![16777216, 1], ![0, 0] ]

/-- BF16 words for Negative Example 2. -/
def negFP32Words : Fin 2 → Fin 2 → FP.Value .bf16 :=
  fun r k => FP.round .bf16 .ieeeValue (negFP32Rats r k) Bool.false

/-- **Negative Example 2 (arithmetic isolation — local FP32 accumulation `D5:615`):**
- All four BF16 inputs decode exactly (`16777216, 1, 0, 0`).
- Stage 1 (FP32 local top-k sum on rank 0) rounds `16777216 + 1 → 16777216`
  (`¬ FP32Representable (16777216 + 1)`).
- Stage 2 (narrowing `16777216` from FP32 to BF16) is **exact** (`BF16Representable 16777216`).
- Stage 3 (cross-rank BF16 sum `16777216 + 0`) is exact (`some 16777216`).
- Final two-stage FP value `16777216` differs from exact real `Reference.output` (`16777217`). -/
theorem neg_fp32_stage_diverges (dst : Fin 2) :
    (∀ r k : Fin 2, (negFP32Words r k).toRat? = some (negFP32Rats r k)) ∧
    (localReduceF32 (List.finRange 2) (negFP32Words 0)).toRat? = some 16777216 ∧
    ¬ FP32Representable (16777216 + 1) ∧
    BF16Representable 16777216 ∧
    (localReduceNarrowBF16 (List.finRange 2) (negFP32Words 0)).toRat? = some 16777216 ∧
    (d5TwoStageFPSeq negFP32Words).toRat? = some 16777216 ∧
    (16777216 : ℝ) ≠ Reference.output (tokens := 1) (cols := 1)
      (fun _ _ => ReduceOrder.ofList (List.finRange 2))
      (fun r _ k _ => (negFP32Rats r k : ℝ)) dst (0, 0) := by
  refine ⟨?_, by decide +kernel, ?_, ?_, by decide +kernel, by decide +kernel, ?_⟩
  · intro r k; fin_cases r <;> fin_cases k <;> decide +kernel
  · intro h
    exact (by decide +kernel :
      (FP.round .fp32 .ieeeValue (16777216 + 1) Bool.false).toRat? ≠ some (16777216 + 1)) (h Bool.false)
  · intro b; cases b <;> decide +kernel
  · rw [Reference.output_of_covers _ _ _ _ _
      (by rw [ReduceOrder.covers_iff_perm_finRange, ReduceOrder.leaves_ofList])]
    simp [Fin.sum_univ_two, negFP32Rats]

/-- **Negative Example 2 on a live completed run of signed `unifiedLaunch`:**
a live completed race-free run diverges from the FP32-rounded value `16777216` at both
`reduceCell 0 0` and `outCell dst 0`. -/
theorem neg_fp32_live_unified (persistent : Bool) (inp : RepairedSourceConsumer.Inputs)
    (hinp : ∀ r k : Fin 2, inp r k 0 = (negFP32Rats r k : ℝ))
    (w : CellWrites) {init : DistState} (hv : UnifiedCompiled.UnifiedValidInit init) :
    ∃ sched final,
      Run (UnifiedCompiled.unifiedLaunch persistent inp w)
        ((UnifiedCompiled.unifiedLaunch persistent inp w).initial init) sched final ∧
      Complete final ∧
      ¬ DataRace (UnifiedCompiled.unifiedLaunch persistent inp w) final.history ∧
      (d5TwoStageFPSeq negFP32Words).toRat? = some 16777216 ∧
      final.mem.cell (RepairedSourceConsumer.reduceCell 0 0) ≠ .of .bf16 (some (16777216 : ℝ)) ∧
      ∀ dst : Fin 2, final.mem.cell (RepairedSourceConsumer.outCell dst.val 0) ≠
        .of .bf16 (some (16777216 : ℝ)) := by
  obtain ⟨sched, final, hrun, hcomp, hnd⟩ := UnifiedCompiled.unified_completes persistent inp w hv
  obtain ⟨hout, hred, _, _, _⟩ :=
    (UnifiedCompiled.unified_implements_all persistent inp w hv).2 sched final hrun hcomp
  refine ⟨sched, final, hrun, hcomp, hnd, by decide +kernel, ?_, fun dst => ?_⟩
  · have h := hred 0 0
    simp only [Fin.val_zero, hinp, negFP32Rats] at h
    rw [h]
    exact bf16_cell_ne_of_real_ne (by norm_num)
  · have h := hout dst 0
    simp only [Fin.val_zero, RepairedSourceConsumer.expectedOutput_eq, hinp, negFP32Rats] at h
    rw [h]
    exact bf16_cell_ne_of_real_ne (by norm_num)

/-- **Negative Example 2 on a live completed run of signed raw `scaledSourceLaunch`.** -/
theorem neg_fp32_live_scaledSource (P : Nat) (hP : 0 < P) (twoChunks : Bool)
    (inp : ScaledConsumer.Inputs P twoChunks)
    (hNpos : 0 < ScaledConsumer.totalCols P twoChunks)
    (hinp : ∀ r k : Fin 2, inp r k ⟨0, hNpos⟩ = (negFP32Rats r k : ℝ))
    (w : CellWrites)
    (hw : ∀ σ q v, (w.put σ q v).numRanks = σ.numRanks)
    {init : DistState} (hv : ScaledConsumer.ScaledValidInit P twoChunks inp init) :
    ∃ sched final,
      Run (ScaledRawTransfer.scaledSourceLaunch P hP twoChunks w)
        ((ScaledRawTransfer.scaledSourceLaunch P hP twoChunks w).initial init) sched final ∧
      Complete final ∧
      ¬ DataRace (ScaledRawTransfer.scaledSourceLaunch P hP twoChunks w) final.history ∧
      (d5TwoStageFPSeq negFP32Words).toRat? = some 16777216 ∧
      final.mem.cell (ScaledConsumer.reduceCell 0 0) ≠ .of .bf16 (some (16777216 : ℝ)) ∧
      ∀ dst : Fin 2, final.mem.cell (ScaledConsumer.outCell dst.val 0) ≠
        .of .bf16 (some (16777216 : ℝ)) := by
  obtain ⟨sched, final, hrun, hcomp, hnd⟩ :=
    ScaledRawTransfer.scaledSource_completes P hP twoChunks w hw hv
  obtain ⟨hout, hred, _⟩ :=
    ScaledRawTransfer.scaledSource_post P hP twoChunks w hw hv sched final hrun hcomp
  refine ⟨sched, final, hrun, hcomp, hnd, by decide +kernel, ?_, fun dst => ?_⟩
  · have h := hred 0 ⟨0, hNpos⟩
    simp only [Fin.val_zero, hinp, negFP32Rats] at h
    rw [h]
    exact bf16_cell_ne_of_real_ne (by norm_num)
  · have h := hout dst ⟨0, hNpos⟩
    simp only [ScaledConsumer.expectedOutput_eq, hinp, negFP32Rats] at h
    rw [h]
    exact bf16_cell_ne_of_real_ne (by norm_num)

/-- Negative Example 3 inputs (cross-rank BF16 accumulation rounding at `D5:644`):
rank 0 holds `(64, 64)` → local sum `128` (BF16-exact);
rank 1 holds `(64, 65)` → local sum `129` (BF16-exact);
cross-rank BF16 sum `128 + 129 = 257` rounds to `256`. -/
def negCrossRankRats : Fin 2 → Fin 2 → Rat :=
  ![ ![64, 64], ![64, 65] ]

/-- BF16 words for Negative Example 3. -/
def negCrossRankWords : Fin 2 → Fin 2 → FP.Value .bf16 :=
  fun r k => FP.round .bf16 .ieeeValue (negCrossRankRats r k) Bool.false

/-- **Negative Example 3 (arithmetic isolation — cross-rank BF16 accumulation `D5:644`):**
- All four BF16 inputs decode exactly (`64, 64, 64, 65`).
- Stage 1 (FP32 local sums) and Stage 2 (FP32 → BF16 narrowing on store) are BOTH **exact**
  on every rank (`128` on rank 0, `129` on rank 1; both `BF16Representable`).
- Stage 3 (cross-rank BF16 allreduce `128 + 129`) rounds `257 → 256`
  (`¬ BF16Representable (128 + 129)`).
- Final two-stage FP value `256` differs from exact real `Reference.output` (`257`). -/
theorem neg_crossRank_stage_diverges (dst : Fin 2) :
    (∀ r k : Fin 2, (negCrossRankWords r k).toRat? = some (negCrossRankRats r k)) ∧
    (localReduceNarrowBF16 (List.finRange 2) (negCrossRankWords 0)).toRat? = some 128 ∧
    (localReduceNarrowBF16 (List.finRange 2) (negCrossRankWords 1)).toRat? = some 129 ∧
    BF16Representable 128 ∧
    BF16Representable 129 ∧
    ¬ BF16Representable (128 + 129) ∧
    (d5TwoStageFPSeq negCrossRankWords).toRat? = some 256 ∧
    (256 : ℝ) ≠ Reference.output (tokens := 1) (cols := 1)
      (fun _ _ => ReduceOrder.ofList (List.finRange 2))
      (fun r _ k _ => (negCrossRankRats r k : ℝ)) dst (0, 0) := by
  refine ⟨?_, by decide +kernel, by decide +kernel, ?_, ?_, ?_, by decide +kernel, ?_⟩
  · intro r k; fin_cases r <;> fin_cases k <;> decide +kernel
  · intro b; cases b <;> decide +kernel
  · intro b; cases b <;> decide +kernel
  · intro h
    exact (by decide +kernel :
      (FP.round .bf16 .ieeeValue (128 + 129) Bool.false).toRat? ≠ some (128 + 129)) (h Bool.false)
  · rw [Reference.output_of_covers _ _ _ _ _
      (by rw [ReduceOrder.covers_iff_perm_finRange, ReduceOrder.leaves_ofList])]
    simp [Fin.sum_univ_two, negCrossRankRats]
    norm_num

/-- **Negative Example 3 on a live completed run of signed `unifiedLaunch`:**
BOTH per-rank `symm_reduce_buffer` cells (`128` on rank 0, `129` on rank 1) match the
narrowed BF16 local sums exactly, yet every rank's final `symm_output_buffer` cell diverges
from the cross-rank BF16-rounded value `256`. -/
theorem neg_crossRank_live_unified (persistent : Bool) (inp : RepairedSourceConsumer.Inputs)
    (hinp : ∀ r k : Fin 2, inp r k 0 = (negCrossRankRats r k : ℝ))
    (w : CellWrites) {init : DistState} (hv : UnifiedCompiled.UnifiedValidInit init) :
    ∃ sched final,
      Run (UnifiedCompiled.unifiedLaunch persistent inp w)
        ((UnifiedCompiled.unifiedLaunch persistent inp w).initial init) sched final ∧
      Complete final ∧
      ¬ DataRace (UnifiedCompiled.unifiedLaunch persistent inp w) final.history ∧
      final.mem.cell (RepairedSourceConsumer.reduceCell 0 0) = .of .bf16 (some (128 : ℝ)) ∧
      final.mem.cell (RepairedSourceConsumer.reduceCell 1 0) = .of .bf16 (some (129 : ℝ)) ∧
      (d5TwoStageFPSeq negCrossRankWords).toRat? = some 256 ∧
      ∀ dst : Fin 2, final.mem.cell (RepairedSourceConsumer.outCell dst.val 0) ≠
        .of .bf16 (some (256 : ℝ)) := by
  obtain ⟨sched, final, hrun, hcomp, hnd⟩ := UnifiedCompiled.unified_completes persistent inp w hv
  obtain ⟨hout, hred, _, _, _⟩ :=
    (UnifiedCompiled.unified_implements_all persistent inp w hv).2 sched final hrun hcomp
  refine ⟨sched, final, hrun, hcomp, hnd, ?_, ?_, by decide +kernel, fun dst => ?_⟩
  · have h := hred 0 0
    simp only [Fin.val_zero, hinp, negCrossRankRats] at h
    rw [h]; congr 1; congr 1; norm_num
  · have h := hred 1 0
    simp only [Fin.val_one, Fin.val_zero, hinp, negCrossRankRats] at h
    rw [h]; congr 1; congr 1; norm_num
  · have h := hout dst 0
    simp only [Fin.val_zero, RepairedSourceConsumer.expectedOutput_eq, hinp, negCrossRankRats] at h
    rw [h]
    exact bf16_cell_ne_of_real_ne (by norm_num)

/-- **Negative Example 3 on a live completed run of signed raw `scaledSourceLaunch`:**
BOTH per-rank `symm_reduce_buffer` cells (`128` on rank 0, `129` on rank 1) match the
narrowed BF16 local sums exactly, yet every rank's final `symm_output_buffer` cell diverges
from the cross-rank BF16-rounded value `256`. -/
theorem neg_crossRank_live_scaledSource (P : Nat) (hP : 0 < P) (twoChunks : Bool)
    (inp : ScaledConsumer.Inputs P twoChunks)
    (hNpos : 0 < ScaledConsumer.totalCols P twoChunks)
    (hinp : ∀ r k : Fin 2, inp r k ⟨0, hNpos⟩ = (negCrossRankRats r k : ℝ))
    (w : CellWrites)
    (hw : ∀ σ q v, (w.put σ q v).numRanks = σ.numRanks)
    {init : DistState} (hv : ScaledConsumer.ScaledValidInit P twoChunks inp init) :
    ∃ sched final,
      Run (ScaledRawTransfer.scaledSourceLaunch P hP twoChunks w)
        ((ScaledRawTransfer.scaledSourceLaunch P hP twoChunks w).initial init) sched final ∧
      Complete final ∧
      ¬ DataRace (ScaledRawTransfer.scaledSourceLaunch P hP twoChunks w) final.history ∧
      final.mem.cell (ScaledConsumer.reduceCell 0 0) = .of .bf16 (some (128 : ℝ)) ∧
      final.mem.cell (ScaledConsumer.reduceCell 1 0) = .of .bf16 (some (129 : ℝ)) ∧
      (d5TwoStageFPSeq negCrossRankWords).toRat? = some 256 ∧
      ∀ dst : Fin 2, final.mem.cell (ScaledConsumer.outCell dst.val 0) ≠
        .of .bf16 (some (256 : ℝ)) := by
  obtain ⟨sched, final, hrun, hcomp, hnd⟩ :=
    ScaledRawTransfer.scaledSource_completes P hP twoChunks w hw hv
  obtain ⟨hout, hred, _⟩ :=
    ScaledRawTransfer.scaledSource_post P hP twoChunks w hw hv sched final hrun hcomp
  refine ⟨sched, final, hrun, hcomp, hnd, ?_, ?_, by decide +kernel, fun dst => ?_⟩
  · have h := hred 0 ⟨0, hNpos⟩
    simp only [Fin.val_zero, hinp, negCrossRankRats] at h
    rw [h]; congr 1; congr 1; norm_num
  · have h := hred 1 ⟨0, hNpos⟩
    simp only [Fin.val_one, hinp, negCrossRankRats] at h
    rw [h]; congr 1; congr 1; norm_num
  · have h := hout dst ⟨0, hNpos⟩
    simp only [ScaledConsumer.expectedOutput_eq, hinp, negCrossRankRats] at h
    rw [h]
    exact bf16_cell_ne_of_real_ne (by norm_num)

/-! ### Section 6: Axiom and trust audits -/

#axiomsClean bf16Eval_ofList
#axiomsClean d5TwoStageFPSeq_eq
#axiomsClean exactOrderBF16_ofList_iff
#axiomsClean zero_toRat?
#axiomsClean widenBF16ToF32_exact
#axiomsClean narrowF32ToBF16_exact
#axiomsClean narrowF32ToBF16_of_decode_finite
#axiomsClean fpAdd_exact
#axiomsClean fp32Sum_exact
#axiomsClean bf16Sum_exact
#axiomsClean bf16Eval_exact
#axiomsClean localReduceNarrowBF16_exact
#axiomsClean d5TwoStageFP_eq_reference_exact
#axiomsClean d5TwoStageFPSeq_eq_reference_exact
#axiomsClean d5_unified_twoStageFP_exact
#axiomsClean d5_scaledSource_twoStageFP_exact
#axiomsClean neg_narrow_stage_diverges
#axiomsClean neg_narrow_live_unified
#axiomsClean neg_narrow_live_scaledSource
#axiomsClean neg_fp32_stage_diverges
#axiomsClean neg_fp32_live_unified
#axiomsClean neg_fp32_live_scaledSource
#axiomsClean neg_crossRank_stage_diverges
#axiomsClean neg_crossRank_live_unified
#axiomsClean neg_crossRank_live_scaledSource

#print_trust_assumptions d5TwoStageFP_eq_reference_exact
#print_trust_assumptions d5TwoStageFPSeq_eq_reference_exact
#print_trust_assumptions d5_unified_twoStageFP_exact
#print_trust_assumptions d5_scaledSource_twoStageFP_exact
#print_trust_assumptions neg_narrow_stage_diverges
#print_trust_assumptions neg_narrow_live_unified
#print_trust_assumptions neg_narrow_live_scaledSource
#print_trust_assumptions neg_fp32_stage_diverges
#print_trust_assumptions neg_fp32_live_unified
#print_trust_assumptions neg_fp32_live_scaledSource
#print_trust_assumptions neg_crossRank_stage_diverges
#print_trust_assumptions neg_crossRank_live_unified
#print_trust_assumptions neg_crossRank_live_scaledSource

end VeriTile.Bench.MoeReduceAR.Rounding
