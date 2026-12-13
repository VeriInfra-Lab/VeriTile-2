import VeriTile.TileLang
import VeriTile.TileLang.Ops.Reduce
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! A5.5 (#99) worked examples. Each reduction, the scan in both directions, `T.fill` and
`T.clear` on one example, with the values they compute; a reduction along each axis of a 2×3
buffer and into a one-element output; the old output combined when `clear=False`. A reduction
with a mismatched output shape, an integer reduction, a reduction on global memory, a fill of
another dtype, an integer fill outside the int32 range of an `int32` buffer and a scan along a
missing `dim` fail. Quoted calls run through `reduceLibrary`
with the pinned defaults. -/
namespace TileLangReduceTests
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Ops
open VeriTile.Triton (MemCell FloatDType TileDType)

private def cta : Cta := ⟨0, [0]⟩
private def agent : Agent := .cta cta

/-- An `fp32` fragment buffer of CTA `cta` with the given axes. -/
private def frag (name : String) (axes : List Expr.Axis) (dtype : TileDType := .fp32) :
    Expr.Region :=
  { base := ⟨.fragment cta, ⟨name⟩, 0⟩, axes := axes, dtype := dtype }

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

/-- An `int64` buffer takes 2^31 unchanged. -/
theorem call_fill_int64 : TileOpCall.run reduceLibrary agent intNames
    (fillInt `L (.integer 2147483648)) σ₀ = (fillContract agent L (.of .int 2147483648)).run σ₀ :=
  TileOpCall.run_of_build rfl rfl σ₀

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
#axiomsClean call_max
#axiomsClean call_fill_int32_max
#axiomsClean call_fill_int32_over
#axiomsClean call_fill_int32_under
#axiomsClean call_fill_int64
#print_trust_assumptions VeriTile.TileLang.Ops.reduceContract_sound
#print_trust_assumptions run_sum_M

end TileLangReduceTests
