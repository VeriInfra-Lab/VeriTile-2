import VeriTile.TileLang
import VeriTile.TileLang.Ops.Reduce
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! A5.5 (#99) worked examples. Each reduction, the scan in both directions, `T.fill` and
`T.clear` on one example, with the values they compute; a reduction along each axis of a 2×3
buffer and into a one-element output; the old output combined when `clear=False`. A reduction
with a mismatched output shape, an integer reduction, a reduction on global memory, a fill of
another dtype, an integer fill outside the buffer dtype's range (`int32`, `int64`, `fp16`, `bf16`,
`fp32`, `f8e4`, `f8e5`), a scan along a missing `dim`, and a reduction or scan reading another CTA's
shared memory fail (with same-CTA shared input controls succeeding). Quoted calls run through
`reduceLibrary` with the pinned defaults. -/
namespace TileLangReduceTests
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Ops
open VeriTile.Triton (MemCell FloatDType TileDType)

private def cta : Cta := ⟨0, [0]⟩
private def otherCta : Cta := ⟨0, [1]⟩
private def agent : Agent := .cta cta

/-- An `fp32` fragment buffer of CTA `cta` with the given axes. -/
private def frag (name : String) (axes : List Expr.Axis) (dtype : TileDType := .fp32) :
    Expr.Region :=
  { base := ⟨.fragment cta, ⟨name⟩, 0⟩, axes := axes, dtype := dtype }

/-- A shared-memory buffer of CTA `c` with the given axes. -/
private def shared (c : Cta) (name : String) (axes : List Expr.Axis) (dtype : TileDType := .fp32) :
    Expr.Region :=
  { base := ⟨.shared c, ⟨name⟩, 0⟩, axes := axes, dtype := dtype }

/-- `A = [1, -3, 2]`. -/
private def A : Expr.Region := frag "A" [⟨3, 1⟩]
/-- `M = [[1, 2, 3], [4, 5, 6]]`, row-major. -/
private def M : Expr.Region := frag "M" [⟨2, 3⟩, ⟨3, 1⟩]
/-- A scalar output (holding 5), a one-element output and the outputs of `M` along each axis. -/
private def S : Expr.Region := frag "S" []
private def S1 : Expr.Region := frag "S1" [⟨1, 1⟩]
private def R : Expr.Region := frag "R" [⟨2, 1⟩]
private def C : Expr.Region := frag "C" [⟨3, 1⟩]
/-- The scan output. -/
private def B : Expr.Region := frag "B" [⟨3, 1⟩]

private def val : String → Nat → ℝ
  | "A", 0 => 1 | "A", 1 => -3 | "A", 2 => 2
  | "M", n => n + 1
  | "S", _ => 5
  | _, _ => 0

/-- Every cell holds an `fp32` value: `A` and `M` as above, `S` holds 5, the rest 0. -/
private def σ₀ : DistState :=
  { DistState.single default with cell := fun p => floatCell .fp32 (some (val p.region.name p.offset)) }

/-! ## Values -/

private theorem read_σ₀ (p : Addr) :
    readFloat .fp32 (σ₀.cell p) = some (val p.region.name p.offset) := rfl

-- The definitions `simp` unfolds to evaluate `reduceValue` and `cumsumValue` on the examples.
attribute [local simp] reduceValue reduceInputs cumsumValue cumsumOrder ReduceKind.fold
  ReduceKind.op ReduceKind.pre lift₂ reduceSrcIdx Expr.Region.pointAddr Expr.Region.extents A M S
  S1 R C B frag read_σ₀ val floatDType? List.range_succ List.insertIdx WithBot.map

/-- `reduce_sum`: 1 - 3 + 2 = 0. -/
theorem sum_A : reduceValue .sum A S 0 true σ₀.cell [] = floatCell .fp32 (some 0) := by norm_num
/-- `reduce_max`: 2. -/
theorem max_A : reduceValue .max A S 0 true σ₀.cell [] = floatCell .fp32 (some 2) := by norm_num
/-- `reduce_min`: -3. -/
theorem min_A : reduceValue .min A S 0 true σ₀.cell [] = floatCell .fp32 (some (-3)) := by norm_num
/-- `reduce_abssum`: 1 + 3 + 2 = 6. -/
theorem abssum_A : reduceValue .abssum A S 0 true σ₀.cell [] = floatCell .fp32 (some 6) := by
  norm_num
/-- `reduce_absmax`: 3. -/
theorem absmax_A : reduceValue .absmax A S 0 true σ₀.cell [] = floatCell .fp32 (some 3) := by
  norm_num
/-- `clear=False` combines the old output 5 with the result: 5 + 0 and max 5 2. -/
theorem sum_A_accumulate :
    reduceValue .sum A S 0 false σ₀.cell [] = floatCell .fp32 (some 5) := by norm_num
theorem max_A_accumulate :
    reduceValue .max A S 0 false σ₀.cell [] = floatCell .fp32 (some 5) := by norm_num
/-- The one-element output (`dim` set to 1) holds the same sum. -/
theorem sum_A_keepdim : reduceValue .sum A S1 0 true σ₀.cell [0] = floatCell .fp32 (some 0) := by
  norm_num
/-- Along `dim = 1` the rows of `M` sum to 6 and 15. -/
theorem sum_M_rows :
    reduceValue .sum M R 1 true σ₀.cell [0] = floatCell .fp32 (some 6) ∧
      reduceValue .sum M R 1 true σ₀.cell [1] = floatCell .fp32 (some 15) := by
  constructor <;> norm_num
/-- Along `dim = 0` the columns of `M` sum to 5, 7 and 9. -/
theorem sum_M_cols :
    reduceValue .sum M C 0 true σ₀.cell [0] = floatCell .fp32 (some 5) ∧
      reduceValue .sum M C 0 true σ₀.cell [2] = floatCell .fp32 (some 9) := by
  constructor <;> norm_num
/-- `T.cumsum(A, B)`: `[1, -2, 0]`. -/
theorem cumsum_A :
    cumsumValue A B 0 false σ₀.cell [0] = floatCell .fp32 (some 1) ∧
      cumsumValue A B 0 false σ₀.cell [1] = floatCell .fp32 (some (-2)) ∧
      cumsumValue A B 0 false σ₀.cell [2] = floatCell .fp32 (some 0) := by
  refine ⟨?_, ?_, ?_⟩ <;> norm_num
/-- `T.cumsum(A, B, reverse=True)`: `[0, -1, 2]`. -/
theorem cumsum_A_reverse :
    cumsumValue A B 0 true σ₀.cell [0] = floatCell .fp32 (some 0) ∧
      cumsumValue A B 0 true σ₀.cell [1] = floatCell .fp32 (some (-1)) ∧
      cumsumValue A B 0 true σ₀.cell [2] = floatCell .fp32 (some 2) := by
  refine ⟨?_, ?_, ?_⟩ <;> norm_num

/-! ## Runs: the calls succeed and their outputs hold those values -/

private theorem reduceA_ok : ReduceOk agent A S 0 := by decide
private theorem reduceM_ok : ReduceOk agent M R 1 := by decide
private theorem cumsumA_inplace_ok : CumsumOk agent A A 0 := by decide

/-- `T.reduce_sum(A, S)` succeeds and writes 0 into `S`. -/
theorem run_sum_A : ∃ σ', (reduceContract .sum agent A S 0 true).run σ₀ = some σ' ∧
    σ'.cell (S.pointAddr []) = floatCell .fp32 (some 0) :=
  have h := (reduceContract .sum agent A S 0 true).run_eq_some_of_pre (σ := σ₀) reduceA_ok
  ⟨_, h, (reduceContract_read .sum agent h (by decide)).trans sum_A⟩

/-- `T.reduce_sum(M, R, 1)` succeeds and writes 15 into `R[1]`. -/
theorem run_sum_M : ∃ σ', (reduceContract .sum agent M R 1 true).run σ₀ = some σ' ∧
    σ'.cell (R.pointAddr [1]) = floatCell .fp32 (some 15) :=
  have h := (reduceContract .sum agent M R 1 true).run_eq_some_of_pre (σ := σ₀) reduceM_ok
  ⟨_, h, (reduceContract_read .sum agent h (by decide)).trans sum_M_rows.2⟩

/-- The in-place scan `T.cumsum(A)` reads the old contents: `A[2]` becomes 0. -/
theorem run_cumsum_inplace : ∃ σ', (cumsumContract agent A A 0 false).run σ₀ = some σ' ∧
    σ'.cell (A.pointAddr [2]) = floatCell .fp32 (some 0) := by
  have h := (cumsumContract agent A A 0 false).run_eq_some_of_pre (σ := σ₀) cumsumA_inplace_ok
  refine ⟨_, h, (cumsumContract_read agent h (by decide)).trans ?_⟩
  norm_num

private theorem A1_mem : A.pointAddr [1] ∈ A.cells := ⟨[1], _, rfl, rfl⟩

/-- `T.fill(A, 7)` succeeds and `A[1]` holds 7; `T.clear(A)` leaves 0 there. -/
theorem run_fill_clear :
    (∃ σ', (fillContract agent A (floatCell .fp32 (some 7))).run σ₀ = some σ' ∧
      σ'.cell (A.pointAddr [1]) = floatCell .fp32 (some 7)) ∧
    ∃ σ', (clearContract agent A).run σ₀ = some σ' ∧
      σ'.cell (A.pointAddr [1]) = floatCell .fp32 (some 0) := by
  have hf := (fillContract agent A (floatCell .fp32 (some 7))).run_eq_some_of_pre (σ := σ₀)
    (show FillOk agent A _ by decide)
  have hc := (clearContract agent A).run_eq_some_of_pre (σ := σ₀)
    (show FillOk agent A _ by decide)
  exact ⟨⟨_, hf, fillContract_read agent hf A1_mem⟩, _, hc, clearContract_read agent hc A1_mem⟩

/-! ## Failures -/

/-- An output of shape `[2]` is neither `[]` nor `[1]` for an input of shape `[3]`. -/
theorem shape_fails (kind : ReduceKind) (clear : Bool) (σ : DistState) :
    (reduceContract kind agent A R 0 clear).run σ = none :=
  reduceContract_shape_fails kind agent clear (by decide) (by decide) σ

/-- An integer reduction fails. -/
theorem int_fails (σ : DistState) :
    (reduceContract .sum agent (frag "A" [⟨3, 1⟩] .int) (frag "S" [] .int) 0 true).run σ = none :=
  Contract.run_eq_none_of_not_pre _ (show ¬ ReduceOk agent _ _ 0 by decide)

/-- A reduction of global memory fails, as the pinned macro raises on its scopes. -/
theorem global_fails (σ : DistState) :
    (reduceContract .sum agent
      { base := ⟨.global 0, ⟨"G"⟩, 0⟩, axes := [⟨3, 1⟩], dtype := .fp32 } S 0 true).run σ = none :=
  Contract.run_eq_none_of_not_pre _ (show ¬ ReduceOk agent _ _ 0 by decide)

/-- A fill with an `int` value of an `fp32` buffer fails (the builder converts literals). -/
theorem fill_dtype_fails (σ : DistState) :
    (fillContract agent A (.of .int 7)).run σ = none :=
  Contract.run_eq_none_of_not_pre _ (show ¬ FillOk agent A _ by decide)

/-- A scan along `dim = 1` of a rank-1 buffer fails. -/
theorem cumsum_dim_fails (reverse : Bool) (σ : DistState) :
    (cumsumContract agent A B 1 reverse).run σ = none :=
  Contract.run_eq_none_of_not_pre _ (show ¬ CumsumOk agent A B 1 by decide)

/-- A reduction over an empty `dim` fails. -/
theorem empty_fails (σ : DistState) :
    (reduceContract .max agent (frag "E" [⟨0, 1⟩]) S 0 true).run σ = none :=
  Contract.run_eq_none_of_not_pre _ (show ¬ ReduceOk agent _ _ 0 by decide)

/-- A reduction whose input lies in another CTA's shared memory fails (#99 O1). -/
theorem reduce_other_cta_shared_src_fails (kind : ReduceKind) (clear : Bool) (σ : DistState) :
    (reduceContract kind agent (shared otherCta "A" [⟨3, 1⟩]) S 0 clear).run σ = none :=
  Contract.run_eq_none_of_not_pre _ (show ¬ ReduceOk agent _ _ 0 by decide)

/-- A scan whose input lies in another CTA's shared memory fails (#99 O1). -/
theorem cumsum_other_cta_shared_src_fails (reverse : Bool) (σ : DistState) :
    (cumsumContract agent (shared otherCta "A" [⟨3, 1⟩]) B 0 reverse).run σ = none :=
  Contract.run_eq_none_of_not_pre _ (show ¬ CumsumOk agent _ _ 0 by decide)

/-- Reverse control: the same reduction with `src` in the agent's own CTA shared memory succeeds. -/
theorem reduce_same_cta_shared_src_ok (kind : ReduceKind) (clear : Bool) (σ : DistState) :
    ((reduceContract kind agent (shared cta "A" [⟨3, 1⟩]) S 0 clear).run σ).isSome :=
  (reduceContract_run_isSome kind agent _ S 0 clear σ).2 (by decide)

/-- Reverse control: the same scan with `src` in the agent's own CTA shared memory succeeds. -/
theorem cumsum_same_cta_shared_src_ok (reverse : Bool) (σ : DistState) :
    ((cumsumContract agent (shared cta "A" [⟨3, 1⟩]) B 0 reverse).run σ).isSome :=
  (cumsumContract_run_isSome agent _ B 0 reverse σ).2 (by decide)

/-! ## Quoted calls through the library -/

private def quoted : Program := tilelang {
  @tilelang.jit def reduces(X, Y): {
    Out = T.empty([1], T.float32);
    with T.Kernel(1, threads=128) as b: {
      T.reduce_sum(A, S);
      T.reduce_max(M, R, dim=-1, clear=False);
      T.cumsum(A, reverse=True);
      T.fill(A, 7)
    }; return Out
  }
}

private def sumCall : TileOpCall :=
  ⟨`T.reduce_sum, [(`buffer, some (.ident `A)), (`out, some (.ident `S)), (`dim, none), (`clear, none)]⟩
private def maxCall : TileOpCall :=
  ⟨`T.reduce_max, [(`buffer, some (.ident `M)), (`out, some (.ident `R)),
    (`dim, some (.neg (.integer 1))), (`clear, some (.boolean false))]⟩
private def cumsumCall : TileOpCall :=
  ⟨`T.cumsum, [(`src, some (.ident `A)), (`dst, none), (`dim, none), (`reverse, some (.boolean true))]⟩
private def fillCall : TileOpCall :=
  ⟨`T.fill, [(`buffer, some (.ident `A)), (`value, some (.integer 7))]⟩

#guard quoted.accepted
#guard quoted.tileOps.toOption == some [sumCall, maxCall, cumsumCall, fillCall]

private def names : List (Name × Expr.Scalar) :=
  [(`A, .region A), (`M, .region M), (`S, .region S), (`R, .region R)]

/-- The defaults: `dim = -1` is the last axis, `clear` is true. -/
theorem call_sum : TileOpCall.run reduceLibrary agent names sumCall σ₀ =
    (reduceContract .sum agent A S 0 true).run σ₀ :=
  TileOpCall.run_of_build rfl rfl σ₀

/-- `dim=-1` of a rank-2 buffer is axis 1. -/
theorem call_max : TileOpCall.run reduceLibrary agent names maxCall σ₀ =
    (reduceContract .max agent M R 1 false).run σ₀ :=
  TileOpCall.run_of_build rfl rfl σ₀

/-- Without `dst` the scan is in place, along axis 0. -/
theorem call_cumsum : TileOpCall.run reduceLibrary agent names cumsumCall σ₀ =
    (cumsumContract agent A A 0 true).run σ₀ :=
  TileOpCall.run_of_build rfl rfl σ₀

/-- The literal 7 is converted to the buffer's `fp32`. -/
theorem call_fill : TileOpCall.run reduceLibrary agent names fillCall σ₀ =
    (fillContract agent A (floatCell .fp32 (some 7))).run σ₀ :=
  TileOpCall.run_of_build rfl rfl σ₀

/-- An `int32` and an `int64` fragment buffer. -/
private def I : Expr.Region := frag "I" [⟨3, 1⟩] .int
private def L : Expr.Region := { frag "L" [⟨3, 1⟩] .int with int64 := true }
private def intNames : List (Name × Expr.Scalar) := [(`I, .region I), (`L, .region L)]
private def fillInt (buf : Name) (v : Value) : TileOpCall :=
  ⟨`T.fill, [(`buffer, some (.ident buf)), (`value, some v)]⟩

/-- Control: the int32 maximum fills an `int32` buffer unchanged. -/
theorem call_fill_int32_max : TileOpCall.run reduceLibrary agent intNames
    (fillInt `I (.integer 2147483647)) σ₀ = (fillContract agent I (.of .int 2147483647)).run σ₀ :=
  TileOpCall.run_of_build rfl rfl σ₀

/-- 2^31 into an `int32` buffer fails: the pinned `Fill` casts the literal to int32 and the
constant fold raises "Literal value 2147483648 exceeds maximum of int32". -/
theorem call_fill_int32_over : TileOpCall.run reduceLibrary agent intNames
    (fillInt `I (.integer 2147483648)) σ₀ = none :=
  TileOpCall.run_of_build_error rfl rfl σ₀

/-- -2^31 - 1 into an `int32` buffer fails the same way, below the minimum. -/
theorem call_fill_int32_under : TileOpCall.run reduceLibrary agent intNames
    (fillInt `I (.neg (.integer 2147483649))) σ₀ = none :=
  TileOpCall.run_of_build_error rfl rfl σ₀

/-- Control: the int32 minimum (-2^31) fills an `int32` buffer unchanged. -/
theorem call_fill_int32_min : TileOpCall.run reduceLibrary agent intNames
    (fillInt `I (.neg (.integer 2147483648))) σ₀ =
      (fillContract agent I (.of .int (-2147483648))).run σ₀ :=
  TileOpCall.run_of_build rfl rfl σ₀

/-- An `int64` buffer takes 2^31 unchanged. -/
theorem call_fill_int64 : TileOpCall.run reduceLibrary agent intNames
    (fillInt `L (.integer 2147483648)) σ₀ = (fillContract agent L (.of .int 2147483648)).run σ₀ :=
  TileOpCall.run_of_build rfl rfl σ₀

/-- Control: `int64` maximum (2^63 - 1) fills an `int64` buffer unchanged. -/
theorem call_fill_int64_max : TileOpCall.run reduceLibrary agent intNames
    (fillInt `L (.integer 9223372036854775807)) σ₀ =
      (fillContract agent L (.of .int 9223372036854775807)).run σ₀ :=
  TileOpCall.run_of_build rfl rfl σ₀

/-- Control: `int64` minimum (-2^63) fills an `int64` buffer unchanged. -/
theorem call_fill_int64_min : TileOpCall.run reduceLibrary agent intNames
    (fillInt `L (.neg (.integer 9223372036854775808))) σ₀ =
      (fillContract agent L (.of .int (-9223372036854775808))).run σ₀ :=
  TileOpCall.run_of_build rfl rfl σ₀

/-- 2^63 into an `int64` buffer fails: pinned `tvm_ffi` raises `OverflowError`. -/
theorem call_fill_int64_over : TileOpCall.run reduceLibrary agent intNames
    (fillInt `L (.integer 9223372036854775808)) σ₀ = none :=
  TileOpCall.run_of_build_error rfl rfl σ₀

/-- -2^63 - 1 into an `int64` buffer fails: pinned `tvm_ffi` raises `OverflowError`. -/
theorem call_fill_int64_under : TileOpCall.run reduceLibrary agent intNames
    (fillInt `L (.neg (.integer 9223372036854775809))) σ₀ = none :=
  TileOpCall.run_of_build_error rfl rfl σ₀

/-- Floating fragment buffers for range checks (`fp16`, `bf16`, `fp32`, `f8e4`, `f8e5`). -/
private def F16 : Expr.Region := frag "F16" [⟨3, 1⟩] .fp16
private def BF16 : Expr.Region := frag "BF16" [⟨3, 1⟩] .bf16
private def F32 : Expr.Region := frag "F32" [⟨3, 1⟩] .fp32
private def F8E4 : Expr.Region := frag "F8E4" [⟨3, 1⟩] .f8e4
private def F8E5 : Expr.Region := frag "F8E5" [⟨3, 1⟩] .f8e5
private def floatNames : List (Name × Expr.Scalar) :=
  [(`F16, .region F16), (`BF16, .region BF16), (`F32, .region F32),
   (`F8E4, .region F8E4), (`F8E5, .region F8E5)]

/-- Control: `fp16` maximum (65504) fills an `fp16` buffer. -/
theorem call_fill_fp16_max : TileOpCall.run reduceLibrary agent floatNames
    (fillInt `F16 (.integer 65504)) σ₀ =
      (fillContract agent F16 (floatCell .fp16 (some (65504 : ℝ)))).run σ₀ :=
  TileOpCall.run_of_build rfl rfl σ₀

/-- Control: `fp16` minimum (-65504) fills an `fp16` buffer. -/
theorem call_fill_fp16_min : TileOpCall.run reduceLibrary agent floatNames
    (fillInt `F16 (.neg (.integer 65504))) σ₀ =
      (fillContract agent F16 (floatCell .fp16 (some (-65504 : ℝ)))).run σ₀ := by
  have h : TileOpCall.run reduceLibrary agent floatNames
      (fillInt `F16 (.neg (.integer 65504))) σ₀ =
        (fillContract agent F16 (floatCell .fp16 (some ((-65504 : Int) : ℝ)))).run σ₀ :=
    TileOpCall.run_of_build rfl rfl σ₀
  simpa using h

/-- 65505 into an `fp16` buffer fails (exceeds `kMaxFloat16 = 65504`). -/
theorem call_fill_fp16_over : TileOpCall.run reduceLibrary agent floatNames
    (fillInt `F16 (.integer 65505)) σ₀ = none :=
  TileOpCall.run_of_build_error rfl rfl σ₀

/-- 70000 into an `fp16` buffer fails (the concrete case from #1630). -/
theorem call_fill_fp16_70000 : TileOpCall.run reduceLibrary agent floatNames
    (fillInt `F16 (.integer 70000)) σ₀ = none :=
  TileOpCall.run_of_build_error rfl rfl σ₀

/-- -65505 into an `fp16` buffer fails (below `-kMaxFloat16 = -65504`). -/
theorem call_fill_fp16_under : TileOpCall.run reduceLibrary agent floatNames
    (fillInt `F16 (.neg (.integer 65505))) σ₀ = none :=
  TileOpCall.run_of_build_error rfl rfl σ₀

/-- Control: `2^63 - 1` fits in both `tvm_ffi` `int64` and `bf16` (`< kMaxBFloat16`). -/
theorem call_fill_bf16_int64_max : TileOpCall.run reduceLibrary agent floatNames
    (fillInt `BF16 (.integer 9223372036854775807)) σ₀ =
      (fillContract agent BF16 (floatCell .bf16 (some (9223372036854775807 : ℝ)))).run σ₀ :=
  TileOpCall.run_of_build rfl rfl σ₀

/-- `2^63` into a `bf16` buffer fails (rejected by `tvm_ffi` `OverflowError`). -/
theorem call_fill_bf16_over : TileOpCall.run reduceLibrary agent floatNames
    (fillInt `BF16 (.integer 9223372036854775808)) σ₀ = none :=
  TileOpCall.run_of_build_error rfl rfl σ₀

/-- `-2^63 - 1` into a `bf16` buffer fails (rejected by `tvm_ffi` `OverflowError`). -/
theorem call_fill_bf16_under : TileOpCall.run reduceLibrary agent floatNames
    (fillInt `BF16 (.neg (.integer 9223372036854775809))) σ₀ = none :=
  TileOpCall.run_of_build_error rfl rfl σ₀

/-- Control: `2^63 - 1` fits in both `tvm_ffi` `int64` and `fp32` (`< FLT_MAX`). -/
theorem call_fill_fp32_int64_max : TileOpCall.run reduceLibrary agent floatNames
    (fillInt `F32 (.integer 9223372036854775807)) σ₀ =
      (fillContract agent F32 (floatCell .fp32 (some (9223372036854775807 : ℝ)))).run σ₀ :=
  TileOpCall.run_of_build rfl rfl σ₀

/-- `2^63` into an `fp32` buffer fails (rejected by `tvm_ffi` `OverflowError`). -/
theorem call_fill_fp32_over : TileOpCall.run reduceLibrary agent floatNames
    (fillInt `F32 (.integer 9223372036854775808)) σ₀ = none :=
  TileOpCall.run_of_build_error rfl rfl σ₀

/-- `-2^63 - 1` into an `fp32` buffer fails (rejected by `tvm_ffi` `OverflowError`). -/
theorem call_fill_fp32_under : TileOpCall.run reduceLibrary agent floatNames
    (fillInt `F32 (.neg (.integer 9223372036854775809))) σ₀ = none :=
  TileOpCall.run_of_build_error rfl rfl σ₀

/-- Control & boundary for `f8e4` (`kMaxE4M3 = 448`) and `f8e5` (`kMaxE5M2 = 57344`). -/
theorem call_fill_f8e4_max : TileOpCall.run reduceLibrary agent floatNames
    (fillInt `F8E4 (.integer 448)) σ₀ =
      (fillContract agent F8E4 (floatCell .f8e4 (some (448 : ℝ)))).run σ₀ :=
  TileOpCall.run_of_build rfl rfl σ₀

theorem call_fill_f8e4_over : TileOpCall.run reduceLibrary agent floatNames
    (fillInt `F8E4 (.integer 449)) σ₀ = none :=
  TileOpCall.run_of_build_error rfl rfl σ₀

theorem call_fill_f8e5_max : TileOpCall.run reduceLibrary agent floatNames
    (fillInt `F8E5 (.integer 57344)) σ₀ =
      (fillContract agent F8E5 (floatCell .f8e5 (some (57344 : ℝ)))).run σ₀ :=
  TileOpCall.run_of_build rfl rfl σ₀

theorem call_fill_f8e5_over : TileOpCall.run reduceLibrary agent floatNames
    (fillInt `F8E5 (.integer 57345)) σ₀ = none :=
  TileOpCall.run_of_build_error rfl rfl σ₀

/-- Decimal literals (including out-of-range float literals like `4.0e38`) remain refused. -/
theorem call_fill_decimal_fails : TileOpCall.run reduceLibrary agent floatNames
    (fillInt `F32 (.decimal "4.0e38")) σ₀ = none :=
  TileOpCall.run_of_build_error rfl rfl σ₀

/-- A buffer name not in scope does not resolve, so the call fails. -/
theorem call_unresolved :
    TileOpCall.run reduceLibrary agent [] sumCall σ₀ = none :=
  TileOpCall.run_of_build_error rfl rfl σ₀

#axiomsClean VeriTile.TileLang.Ops.writeContract_sound
#axiomsClean VeriTile.TileLang.Ops.reduceContract_sound
#axiomsClean VeriTile.TileLang.Ops.cumsumContract_sound
#axiomsClean VeriTile.TileLang.Ops.fillContract_sound
#axiomsClean VeriTile.TileLang.Ops.clearContract_sound
#axiomsClean VeriTile.TileLang.Ops.reduceContract_shape_fails
#axiomsClean VeriTile.TileLang.Ops.reduceContract_read
#axiomsClean VeriTile.TileLang.Ops.cumsumContract_read
#axiomsClean VeriTile.TileLang.Ops.fillContract_read
#axiomsClean VeriTile.TileLang.Ops.clearContract_read
#axiomsClean VeriTile.TileLang.Ops.reduceContract_run_isSome
#axiomsClean VeriTile.TileLang.Ops.cumsumContract_run_isSome
#axiomsClean run_sum_A
#axiomsClean run_sum_M
#axiomsClean run_cumsum_inplace
#axiomsClean run_fill_clear
#axiomsClean reduce_other_cta_shared_src_fails
#axiomsClean cumsum_other_cta_shared_src_fails
#axiomsClean reduce_same_cta_shared_src_ok
#axiomsClean cumsum_same_cta_shared_src_ok
#axiomsClean call_max
#axiomsClean call_fill_int32_max
#axiomsClean call_fill_int32_min
#axiomsClean call_fill_int32_over
#axiomsClean call_fill_int32_under
#axiomsClean call_fill_int64
#axiomsClean call_fill_int64_max
#axiomsClean call_fill_int64_min
#axiomsClean call_fill_int64_over
#axiomsClean call_fill_int64_under
#axiomsClean call_fill_fp16_max
#axiomsClean call_fill_fp16_min
#axiomsClean call_fill_fp16_over
#axiomsClean call_fill_fp16_70000
#axiomsClean call_fill_fp16_under
#axiomsClean call_fill_bf16_int64_max
#axiomsClean call_fill_bf16_over
#axiomsClean call_fill_bf16_under
#axiomsClean call_fill_fp32_int64_max
#axiomsClean call_fill_fp32_over
#axiomsClean call_fill_fp32_under
#axiomsClean call_fill_f8e4_max
#axiomsClean call_fill_f8e4_over
#axiomsClean call_fill_f8e5_max
#axiomsClean call_fill_f8e5_over
#axiomsClean call_fill_decimal_fails
#print_trust_assumptions VeriTile.TileLang.Ops.reduceContract_sound
#print_trust_assumptions run_sum_M


/-! ## #2275. Unsigned candidate for A5.5 reduction and scan writes

For a nonempty FP32 row without NaNs, a typed bottom denotes −∞. An outer
`none` refuses an invalid read before any value can be written. The signed
contracts still use total value functions. The candidate guards every
reduction and scan so that a mismatch cannot be stored as a typed bottom
and subsequently consumed as a legal masked input. -/
namespace MaxCandidate
noncomputable section

private def read (d : FloatDType) (x : MemCell) : Option (WithBot ℝ) :=
  (x.readAs d.toTileDType).map d.toWithBot

/-- Check every input before folding. When accumulating, also check and include
the previous output. A typed bottom anywhere in the list is a valid operand. -/
private def operands (src dst : Expr.Region) (dim : Nat) (clear : Bool)
    (f : Addr → MemCell) (o : List Nat) :
    Option (FloatDType × WithBot ℝ × List (WithBot ℝ)) := do
  let ds ← floatDType? src.dtype
  let dd ← floatDType? dst.dtype
  let inputs ← (List.range (src.extents.getD dim 0)).mapM fun j =>
    read ds (f (src.pointAddr (reduceSrcIdx src dst dim o j)))
  let x :: xs := inputs | none
  if clear then return (dd, x, xs)
  let old ← read dd (f (dst.pointAddr o))
  return (dd, old, inputs)

def value (kind : ReduceKind) (src dst : Expr.Region) (dim : Nat) (clear : Bool)
    (f : Addr → MemCell) (o : List Nat) : Option MemCell :=
  (operands src dst dim clear f o).map fun (dd, x, xs) =>
    if kind = .max then floatCell dd (xs.foldl max x)
    else reduceValue kind src dst dim clear f o

theorem unchanged (kind : ReduceKind) (h : kind ≠ .max) (src dst : Expr.Region)
    (dim : Nat) (clear : Bool) (f : Addr → MemCell) (o : List Nat)
    (ht : (operands src dst dim clear f o).isSome) :
    value kind src dst dim clear f o = some (reduceValue kind src dst dim clear f o) := by
  obtain ⟨v, hv⟩ := Option.isSome_iff_exists.mp ht
  simp [value, h, hv]

/-- Every kind checks all reads before writing any output. -/
def typedInputs (src dst : Expr.Region) (dim : Nat) (clear : Bool) (f : Addr → MemCell) : Bool :=
  (Expr.indices dst.extents).all fun o => (operands src dst dim clear f o).isSome

def contract (kind : ReduceKind) (a : Agent) (src dst : Expr.Region) (dim : Nat) (clear : Bool) : Contract where
  agent := a
  pre σ := ReduceOk a src dst dim ∧ typedInputs src dst dim clear σ.cell
  reads _ := reduceReads src dst dim clear
  writes _ := regionCells dst
  effect σ := overlay σ (regionCells dst) fun p =>
    ((pointIndex? dst p).bind (value kind src dst dim clear σ.cell)).getD (σ.cell p)

theorem run_isSome (kind : ReduceKind) (a : Agent) (src dst : Expr.Region) (dim : Nat) (clear : Bool) (σ : DistState) :
    ((contract kind a src dst dim clear).run σ).isSome ↔
      ReduceOk a src dst dim ∧ typedInputs src dst dim clear σ.cell := by
  simp [Contract.run, contract]

/-- No successful call can use the fallback in the overlay, even on a masked row. -/
theorem readback {kind : ReduceKind} {a : Agent} {src dst : Expr.Region} {dim : Nat} {clear : Bool} {σ σ' : DistState}
    (h : (contract kind a src dst dim clear).run σ = some σ')
    {o : List Nat} (ho : o ∈ Expr.indices dst.extents) :
    value kind src dst dim clear σ.cell o = some (σ'.cell (dst.pointAddr o)) := by
  obtain ⟨⟨hok, ht⟩, rfl⟩ := (contract kind a src dst dim clear).run_eq_some_iff.mp h
  have hv := List.all_eq_true.mp ht o ho
  simp only [contract, overlay_cell_of_mem σ _
    (show dst.pointAddr o ∈ regionCells dst from ⟨o, ho, rfl⟩),
    pointIndex?_pointAddr hok.2.2.2.2.2.2.2.2.2 ho, Option.bind_some]
  cases he : operands src dst dim clear σ.cell o <;> simp [value, he] at hv ⊢

/-- Check exactly the scan's inclusive read footprint. The guarded scan
uses the signed effect unchanged, including for a reverse or in-place scan. -/
def scanTyped (src dst : Expr.Region) (dim : Nat) (reverse : Bool) (f : Addr → MemCell) : Bool :=
  (Expr.indices dst.extents).all fun o =>
    (cumsumOrder (src.extents.getD dim 0) (o.getD dim 0) reverse).all fun j =>
      ((f (src.pointAddr (o.set dim j))).readAs src.dtype).isSome

def scan (a : Agent) (src dst : Expr.Region) (dim : Nat) (reverse : Bool) : Contract where
  agent := a
  pre σ := CumsumOk a src dst dim ∧ scanTyped src dst dim reverse σ.cell
  reads _ := cumsumReads src dst dim reverse
  writes _ := regionCells dst
  effect := (cumsumContract a src dst dim reverse).effect

theorem scan_run (a : Agent) (src dst : Expr.Region) (dim : Nat) (reverse : Bool) (σ : DistState) :
    (scan a src dst dim reverse).run σ =
      if scanTyped src dst dim reverse σ.cell then (cumsumContract a src dst dim reverse).run σ
      else none := by
  by_cases h : scanTyped src dst dim reverse σ.cell <;>
    simp [Contract.run, scan, h, cumsumContract, writeContract]

theorem scan_readback {a : Agent} {src dst : Expr.Region} {dim : Nat} {reverse : Bool}
    {σ σ' : DistState} (h : (scan a src dst dim reverse).run σ = some σ')
    {o : List Nat} (ho : o ∈ Expr.indices dst.extents) :
    σ'.cell (dst.pointAddr o) = cumsumValue src dst dim reverse σ.cell o := by
  rw [scan_run] at h
  split at h
  · exact cumsumContract_read a h ho
  · contradiction

private theorem mapReads {α : Type} {f g : Nat → Option α} (js : List Nat)
    (h : ∀ j ∈ js, f j = g j) : js.mapM f = js.mapM g := by
  induction js with
  | nil => rfl
  | cons j js ih =>
    rw [List.mapM_cons, List.mapM_cons, h j (by simp), ih (fun k hk => h k (by simp [hk]))]

private theorem operands_agree {src dst : Expr.Region} {dim : Nat} {clear : Bool}
    {f g : Addr → MemCell} (hf : ∀ p ∈ reduceReads src dst dim clear, f p = g p)
    {o : List Nat} (ho : o ∈ Expr.indices dst.extents) :
    operands src dst dim clear f o = operands src dst dim clear g o := by
  have he (ds : FloatDType) :
      (List.range (src.extents.getD dim 0)).mapM (fun j =>
        read ds (f (src.pointAddr (reduceSrcIdx src dst dim o j)))) =
      (List.range (src.extents.getD dim 0)).mapM (fun j =>
        read ds (g (src.pointAddr (reduceSrcIdx src dst dim o j)))) :=
    mapReads _ fun j hj => congrArg (read ds) (hf _ ⟨o, ho, Or.inl ⟨j, hj, rfl⟩⟩)
  cases clear
  · simp only [operands, he, hf _ ⟨o, ho, Or.inr ⟨rfl, rfl⟩⟩]
  · simp only [operands, he, ↓reduceIte]

open private sameLocal_symm sameLocal_trans sameLocal_overlay setView_overlay from VeriTile.TileLang.Ops.Write
open private cta_of_isSome visible_pointAddr from VeriTile.TileLang.Ops.Reduce

/-- UNSIGNED. Both the row guard and the value use only the declared reads. -/
theorem contract_sound (kind : ReduceKind) (a : Agent) (src dst : Expr.Region)
    (dim : Nat) (clear : Bool) : (contract kind a src dst dim clear).Sound where
  frame σ σ' h p hp := by
    obtain ⟨-, rfl⟩ := (contract kind a src dst dim clear).run_eq_some_iff.mp h
    exact overlay_cell_of_not_mem σ _ hp
  confined σ σ' h := by
    obtain ⟨⟨hok, -⟩, rfl⟩ := (contract kind a src dst dim clear).run_eq_some_iff.mp h
    obtain ⟨c, hc⟩ := cta_of_isSome hok.2.2.2.2.2.2.1
    have hvis : ∀ p ∈ regionCells dst, ViewName.Visible a p := by
      rintro _ ⟨o, -, rfl⟩
      exact visible_pointAddr hok.2.2.2.2.2.2.2.2.1 o
    exact ⟨⟨_, (setView_overlay hc hvis σ _).symm⟩,
      fun b _ _ => sameLocal_overlay σ (regionCells dst) _ b⟩
  reads_determine σ τ hf hl := by
    refine ⟨rfl, rfl, fun σ' h => ?_⟩
    change ∀ p ∈ reduceReads src dst dim clear, σ.cell p = τ.cell p at hf
    obtain ⟨⟨hok, ht⟩, rfl⟩ := (contract kind a src dst dim clear).run_eq_some_iff.mp h
    have ht' : typedInputs src dst dim clear τ.cell := by
      apply List.all_eq_true.mpr
      intro o ho
      rw [← operands_agree hf ho]
      exact List.all_eq_true.mp ht o ho
    have h' := (contract kind a src dst dim clear).run_eq_some_of_pre (σ := τ) ⟨hok, ht'⟩
    refine ⟨_, h', ?_, ?_⟩
    · rintro _ ⟨o, ho, rfl⟩
      apply Option.some.inj
      rw [← readback h ho, ← readback h' ho]
      simp only [value, operands_agree hf ho, reduceValue, reduceInputs]
      have hin : ∀ j ∈ List.range (src.extents.getD dim 0),
          σ.cell (src.pointAddr (reduceSrcIdx src dst dim o j)) =
          τ.cell (src.pointAddr (reduceSrcIdx src dst dim o j)) :=
        fun j hj => hf _ ⟨o, ho, Or.inl ⟨j, hj, rfl⟩⟩
      rw [List.map_congr_left fun j hj => congrArg _ (hin j hj)]
      cases clear
      · simp only [hf _ ⟨o, ho, Or.inr ⟨rfl, rfl⟩⟩]
      · rfl
    · exact sameLocal_trans (sameLocal_symm (sameLocal_overlay σ (regionCells dst) _ a))
        (sameLocal_trans hl (sameLocal_overlay τ (regionCells dst) _ a))

/-- UNSIGNED. The scan guard consults only the inclusive scan footprint. -/
theorem scan_sound (a : Agent) (src dst : Expr.Region) (dim : Nat) (reverse : Bool) :
    (scan a src dst dim reverse).Sound := by
  have hs : (cumsumContract a src dst dim reverse).segment.FootprintSound := cumsumContract_sound a src dst dim reverse
  have forget {σ τ : DistState} (h : (scan a src dst dim reverse).run σ = some τ) :
      (cumsumContract a src dst dim reverse).run σ = some τ := by
    rw [scan_run] at h
    split at h
    · exact h
    · contradiction
  refine ⟨fun σ τ h => hs.frame σ τ (forget h), fun σ τ h => hs.confined σ τ (forget h), ?_⟩
  intro σ τ hf hl
  refine ⟨rfl, rfl, fun σ' h => ?_⟩
  obtain ⟨τ', hr, hw⟩ := (hs.reads_determine σ τ hf hl).2.2 σ' (forget h)
  refine ⟨τ', ?_, hw⟩
  have ht : scanTyped src dst dim reverse σ.cell :=
    ((scan a src dst dim reverse).run_eq_some_iff.mp h).1.2
  change (scan a src dst dim reverse).run τ = some τ'
  rw [scan_run, if_pos _]
  · exact hr
  · simp only [scanTyped, List.all_eq_true] at ht ⊢
    intro o ho j hj
    rw [← hf _ ⟨o, ho, j, hj, rfl⟩]
    exact ht o ho j hj

private def pair := frag "pair" [⟨2, 1⟩]
private def cells (a b old : MemCell) (p : Addr) : MemCell :=
  if p.region.name = "S" then old else if p.offset = 0 then a else b

private def row (a b old : MemCell) (clear : Bool := true) :=
  value .max pair S 0 clear (cells a b old) []

private def negInf := floatCell .fp32 ⊥
private def negThree := floatCell .fp32 (some (-3))
private def invalid := floatCell .fp16 (some 9)

/-- The signed input projection has already erased the distinction before the fold. -/
theorem collision :
    reduceInputs pair S 0 (cells negInf negThree invalid) [] =
      reduceInputs pair S 0 (cells invalid negThree invalid) [] := rfl

theorem mixed : row negInf negThree invalid = some negThree ∧
    row negThree negInf invalid = some negThree := by constructor <;> rfl

theorem allMasked : row negInf negInf invalid = some negInf := by rfl

theorem wrongDtype : row invalid negThree negInf = none ∧
    row negThree invalid negInf = none := by constructor <;> rfl

theorem accumulate : row negInf negThree invalid false = none ∧
    row negInf negThree negInf false = some negThree ∧
    row negInf negInf negThree false = some negThree := by
  exact ⟨rfl, rfl, rfl⟩

theorem finite :
    row negThree (floatCell .fp32 (some (-4))) invalid = some negThree := by
  change some (floatCell .fp32 (max (↑(-3 : ℝ) : WithBot ℝ) ↑(-4 : ℝ))) = _
  rw [max_eq_left (WithBot.coe_le_coe.mpr (by norm_num : (-4 : ℝ) ≤ -3))]
  rfl

private def state (a b old : MemCell) : DistState := { σ₀ with cell := cells a b old }

/-- A wrong old dtype is irrelevant when clearing. Read back the actual written cell. -/
theorem writeMixed : ∃ σ', (contract .max agent pair S 0 true).run (state negInf negThree invalid) =
    some σ' ∧ σ'.cell (S.pointAddr []) = negThree := by
  have h := (contract .max agent pair S 0 true).run_eq_some_of_pre
    (σ := state negInf negThree invalid) ⟨by decide, rfl⟩
  exact ⟨_, h, Option.some.inj ((readback h (o := []) (by decide)).symm.trans mixed.1)⟩

theorem writeMasked : ∃ σ', (contract .max agent pair S 0 true).run (state negInf negInf invalid) =
    some σ' ∧ σ'.cell (S.pointAddr []) = negInf := by
  have h := (contract .max agent pair S 0 true).run_eq_some_of_pre
    (σ := state negInf negInf invalid) ⟨by decide, rfl⟩
  exact ⟨_, h, Option.some.inj ((readback h (o := []) (by decide)).symm.trans allMasked)⟩

theorem refuseSeed :
    (contract .max agent pair S 0 false).run (state negInf negThree invalid) = none := by rfl

/-- Same shape as the rejection below, with two valid rows. -/
theorem writeBoth : ∃ σ', (contract .max agent M R 1 true).run
    { σ₀ with cell := fun p => if p.offset = 5 then negThree else negInf } = some σ' ∧
    σ'.cell (R.pointAddr [0]) = negInf ∧ σ'.cell (R.pointAddr [1]) = negThree := by
  have h := (contract .max agent M R 1 true).run_eq_some_of_pre
    (σ := { σ₀ with cell := fun p => if p.offset = 5 then negThree else negInf }) ⟨by decide, rfl⟩
  refine ⟨_, h, ?_, ?_⟩
  · exact Option.some.inj (readback h (o := [0]) (by decide)).symm
  · exact Option.some.inj (readback h (o := [1]) (by decide)).symm

/-- Only the last input of the second row has the wrong dtype. Even the valid
first row cannot be committed on its own. -/
theorem refuseLast (kind : ReduceKind) :
    (contract kind agent M R 1 true).run
      { σ₀ with cell := fun p => if p.offset = 5 then invalid else negInf } = none := by rfl

theorem writeReversed : ∃ σ', (contract .max agent pair S 0 true).run
    (state negThree negInf invalid) = some σ' ∧ σ'.cell (S.pointAddr []) = negThree := by
  have h := (contract .max agent pair S 0 true).run_eq_some_of_pre
    (σ := state negThree negInf invalid) ⟨by decide, rfl⟩
  exact ⟨_, h, Option.some.inj ((readback h (o := []) (by decide)).symm.trans mixed.2)⟩

theorem refuseFirst (kind : ReduceKind) :
    (contract kind agent pair S 0 true).run (state invalid negThree invalid) = none := by rfl

/-- Before guarding the other writers, both of these mismatches become a typed bottom. -/
theorem oldBypass :
    reduceValue .sum pair S 0 true (cells invalid negThree invalid) [] = negInf ∧
    reduceValue .min pair S 0 true (cells invalid negThree invalid) [] = negInf := ⟨rfl, rfl⟩

theorem bypassSum :
    value .sum pair S 0 true (cells invalid negThree invalid) [] = none ∧
    (contract .sum agent pair S 0 true).run (state invalid negThree invalid) = none :=
  ⟨rfl, rfl⟩

theorem bypassMin :
    value .min pair S 0 true (cells invalid negThree invalid) [] = none ∧
    (contract .min agent pair S 0 true).run (state invalid negThree invalid) = none :=
  ⟨rfl, rfl⟩

/-- One column per row. The first writer would convert the bad first input
to bottom, leaving a finite second lane for the downstream maximum. -/
private def column := frag "column" [⟨2, 1⟩, ⟨1, 1⟩]

theorem bypassMax (kind : ReduceKind) :
    ((contract kind agent column R 1 true).run (state invalid negThree invalid)).bind
      (contract .max agent R S 0 true).run = none := by rfl

theorem refuseOld (kind : ReduceKind) :
    (contract kind agent pair S 0 false).run (state negThree negThree invalid) = none := by rfl

theorem bypassScan :
    ((scan agent pair R 0 false).run (state invalid negThree invalid)).bind
      (contract .max agent R S 0 true).run = none ∧
    ((scan agent pair R 0 true).run (state negThree invalid invalid)).bind
      (contract .max agent R S 0 true).run = none := ⟨rfl, rfl⟩

theorem validScan : ∃ σ', (scan agent pair R 0 true).run (state negInf negThree invalid) =
    some σ' ∧ σ'.cell (R.pointAddr [1]) = negThree := by
  have h := (scan agent pair R 0 true).run_eq_some_of_pre
    (σ := state negInf negThree invalid) ⟨by decide, rfl⟩
  exact ⟨_, h, scan_readback h (o := [1]) (by decide)⟩

theorem validSum : ∃ σ', (contract .sum agent pair S 0 true).run (state negThree negThree invalid) =
    some σ' ∧ σ'.cell (S.pointAddr []) = floatCell .fp32 (some (-6)) := by
  have h := (contract .sum agent pair S 0 true).run_eq_some_of_pre
    (σ := state negThree negThree invalid) ⟨by decide, rfl⟩
  refine ⟨_, h, ?_⟩
  have eq := readback h (o := []) (by decide)
  change some (floatCell .fp32 (some ((-3 : ℝ) + -3))) = _ at eq
  norm_num at eq
  exact eq.symm

private theorem mapReads_valid {α : Type} {f : Nat → Option α} {js : List Nat}
    (h : (js.mapM f).isSome) : ∀ j ∈ js, (f j).isSome := by
  induction js with
  | nil => simp
  | cons i js ih =>
    rw [List.mapM_cons] at h
    cases hi : f i <;> cases ht : js.mapM f <;> simp [hi, ht] at h
    intro j hj
    rcases List.mem_cons.mp hj with rfl | hj
    · simp [hi]
    · exact ih (by simp [ht]) _ hj

private theorem dtype_of_float {d : TileDType} {f : FloatDType}
    (h : floatDType? d = some f) : f.toTileDType = d := by
  cases d <;> simp [floatDType?] at h <;> subst f <;> rfl

/-- UNSIGNED. Every source read succeeded at the source dtype. Accumulation
also read each old output at its own dtype, even when the two dtypes differ. -/
theorem valid_reads {kind : ReduceKind} {a : Agent} {src dst : Expr.Region} {dim : Nat}
    {clear : Bool} {σ τ : DistState} (h : (contract kind a src dst dim clear).run σ = some τ)
    {o : List Nat} (ho : o ∈ Expr.indices dst.extents) :
    (∀ j ∈ List.range (src.extents.getD dim 0),
      ((σ.cell (src.pointAddr (reduceSrcIdx src dst dim o j))).readAs src.dtype).isSome) ∧
    (clear = false → ((σ.cell (dst.pointAddr o)).readAs dst.dtype).isSome) := by
  have ht := List.all_eq_true.mp ((contract kind a src dst dim clear).run_eq_some_iff.mp h).1.2 o ho
  obtain ⟨ds, es⟩ := Option.isSome_iff_exists.mp
    ((contract kind a src dst dim clear).run_eq_some_iff.mp h).1.1.2.2.2.1
  obtain ⟨dd, ed⟩ := Option.isSome_iff_exists.mp
    ((contract kind a src dst dim clear).run_eq_some_iff.mp h).1.1.2.2.2.2.1
  let f := fun j => read ds (σ.cell (src.pointAddr (reduceSrcIdx src dst dim o j)))
  cases he : (List.range (src.extents.getD dim 0)).mapM f with
  | none =>
    unfold f at he
    simp only [operands, es, ed, Option.bind_eq_bind, Option.bind_some, he] at ht
    contradiction
  | some xs =>
    constructor
    · intro j hj
      have ok := mapReads_valid (f := f) (js := List.range (src.extents.getD dim 0))
        (by rw [he]; rfl) j hj
      simp only [f, read, Option.isSome_map] at ok
      rw [← dtype_of_float es]
      exact ok
    · intro ec
      subst clear
      unfold f at he
      rw [← dtype_of_float ed]
      cases hr : (σ.cell (dst.pointAddr o)).readAs dd.toTileDType with
      | some _ => rfl
      | none =>
        have bad : read dd (σ.cell (dst.pointAddr o)) = none := by simp only [read, hr, Option.map_none]
        cases xs <;> simp only [operands, es, ed, Option.bind_eq_bind, Option.bind_some, he,
          Bool.false_eq_true, ↓reduceIte, pure_bind, bad] at ht <;> contradiction

theorem scan_valid_reads {a : Agent} {src dst : Expr.Region} {dim : Nat} {reverse : Bool}
    {σ τ : DistState} (h : (scan a src dst dim reverse).run σ = some τ)
    {p : Addr} (hp : p ∈ cumsumReads src dst dim reverse) :
    ((σ.cell p).readAs src.dtype).isSome := by
  obtain ⟨o, ho, j, hj, rfl⟩ := hp
  have ht := ((scan a src dst dim reverse).run_eq_some_iff.mp h).1.2
  exact List.all_eq_true.mp (List.all_eq_true.mp ht o ho) j hj

theorem scan_refused :
    (scan agent pair R 0 false).run (state invalid negThree invalid) = none ∧
    (scan agent pair R 0 true).run (state negThree invalid invalid) = none := ⟨rfl, rfl⟩

private theorem write_A (kind : ReduceKind) (hk : kind ≠ .max) (x : ℝ)
    (hx : reduceValue kind A S 0 true σ₀.cell [] = floatCell .fp32 (some x)) :
    ∃ τ, (contract kind agent A S 0 true).run σ₀ = some τ ∧
      τ.cell (S.pointAddr []) = floatCell .fp32 (some x) := by
  have h := (contract kind agent A S 0 true).run_eq_some_of_pre (σ := σ₀) ⟨by decide, rfl⟩
  refine ⟨_, h, Option.some.inj ?_⟩
  rw [← readback h (by decide), unchanged kind hk _ _ _ _ _ _ (by rfl), hx]

theorem writeMin : ∃ τ, (contract .min agent A S 0 true).run σ₀ = some τ ∧
    τ.cell (S.pointAddr []) = floatCell .fp32 (some (-3)) :=
  write_A .min (by decide) (-3) min_A
theorem writeAbssum : ∃ τ, (contract .abssum agent A S 0 true).run σ₀ = some τ ∧
    τ.cell (S.pointAddr []) = floatCell .fp32 (some 6) :=
  write_A .abssum (by decide) 6 abssum_A
theorem writeAbsmax : ∃ τ, (contract .absmax agent A S 0 true).run σ₀ = some τ ∧
    τ.cell (S.pointAddr []) = floatCell .fp32 (some 3) :=
  write_A .absmax (by decide) 3 absmax_A

theorem scan_inplace : ∃ τ, (scan agent A A 0 false).run σ₀ = some τ ∧
    τ.cell (A.pointAddr [2]) = floatCell .fp32 (some 0) := by
  rw [scan_run, if_pos (by rfl)]
  exact run_cumsum_inplace

/-- FP16 sources and a previous FP32 output are each checked at their own dtype. -/
theorem mixedDtypes :
    ((contract .max agent { pair with dtype := .fp16 } S 0 false).run
      (state invalid invalid negThree)).isSome := by
  rw [run_isSome]
  exact ⟨by decide, rfl⟩

#axiomsClean valid_reads
#axiomsClean scan_valid_reads
#axiomsClean scan_refused
#axiomsClean writeMin
#axiomsClean writeAbssum
#axiomsClean writeAbsmax
#axiomsClean scan_inplace
#axiomsClean mixedDtypes
#axiomsClean contract_sound
#axiomsClean scan_sound
#print_trust_assumptions contract_sound
#print_trust_assumptions scan_sound
#axiomsClean scan_run
#axiomsClean scan_readback
#axiomsClean writeReversed
#axiomsClean refuseFirst
#axiomsClean oldBypass
#axiomsClean bypassSum
#axiomsClean bypassMin
#axiomsClean bypassMax
#axiomsClean refuseOld
#axiomsClean bypassScan
#axiomsClean validScan
#axiomsClean validSum
#axiomsClean run_isSome
#axiomsClean readback
#axiomsClean writeMixed
#axiomsClean writeMasked
#axiomsClean refuseSeed
#axiomsClean writeBoth
#axiomsClean refuseLast
#axiomsClean collision
#axiomsClean finite
#axiomsClean unchanged
#axiomsClean mixed
#axiomsClean allMasked
#axiomsClean wrongDtype
#axiomsClean accumulate
end
end MaxCandidate

end TileLangReduceTests
