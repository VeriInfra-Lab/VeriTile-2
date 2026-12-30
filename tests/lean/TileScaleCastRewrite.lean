import VeriTile.TileLang.Scale.CastRewrite
import VeriTile.TileLang.Ops.GemmSupportConservative
import VeriTile.Meta.StatementAudit

/-! UNSIGNED (#2596). Tests for `VeriTile.TileLang.Scale.CastRewrite` (P3 rem. `T.cast` /
`T.Cast` source-to-source rewrite pass and `Nested` / `Unroll` launch composition).

Covers:
1. **K25 `DD:385` exact expression** (after P2 chained-comparison split):
   `recv_expert_begin <= T.cast(idx_value, "int32") and T.cast(idx_value, "int32") < recv_expert_end`
   on `.int64` `idx_value`: in-range match (`true`), in-range miss (`false`), boundary values
   `-2^31` and `2^31 - 1` succeed, while raw unrewritten expression fails closed.
2. **Comparison-operand `int32` spellings and `int64` casts**:
   `T.cast(x, "int32")`, `T.Cast(T.int32, x)`, `T.cast(x, T.int32)`, `T.Cast("int32", x)` across
   all six comparisons (`==`, `!=`, `<`, `<=`, `>`, `>=`), plus `int64` casts (`T.cast(x, "int64")`,
   `T.Cast(T.int64, x)`) including conservative fail-closed overflow on `.integer` multiplication.
3. **Negative controls (exact error strings):**
   - Non-comparison `int32` casts stay untouched and fail closed with
     `.error "unsupported scalar expression"`:
     - `T.cast(idx_value, "int32") + 2147483647` on `idx_value := .int64 1` (proved theorem).
     - `T.Cast(T.int32, idx_value) * 2` on `idx_value := .int64 1` (proved theorem).
     - Standalone `T.cast(idx_value, "int32")`, arithmetic nested inside comparison
       (`T.cast(idx_value, "int32") + 1 < 10`), and `-`, `//`, `%`.
   - Floating-point casts (`T.cast(x, "float32")`, `T.Cast(T.float32, x)`, `"float16"`,
     `"bfloat16"`) stay untouched and fail closed with `.error "unsupported scalar expression"`
     (proved theorems for `"float32"` and `T.float32`).
   - Extra keyword arguments (`T.cast(idx_value, "int32", sat=False)`) and variable dtype aliases
     (`accum_dtype`, `unknown_dtype`) stay untouched even in comparison positions and fail closed
     with `.error "unsupported scalar expression"`.
   - `idx_value = 2^31` and `idx_value = -2^31 - 1` in comparisons ->
     `.error "signed int32 overflow"`.
   - `0 <= T.cast(bf16_val, "int32")` -> `.error "unsupported operator on floating operands"`.
   - `0 <= T.cast(true, "int32")` -> `.error "incompatible scalar operands"`.
   - `0 <= T.cast(val[0], "int32")` on a `TileDType.nat` (`uint32`) buffer fails closed with
     `.error "unsupported buffer element dtype"`.
4. **End-to-end launch witnesses:** `rewrittenLaunchAtWithCast` and `unrollThreadLaunchLibWithCast`
   on a K25-style branch guard with `T.cast(idx_value, "int32")` + `T.st` (both taken and untaken
   branches, exact emitted store event, plus refusal without cast rewrite), cast-free definitional
   equality, and concrete `FootprintSound` / `program_frame` witnesses.
5. **Audits:** `#axiomsClean` on every `CastRewrite` theorem and key test witnesses, plus
   `#guard_msgs in #print_trust_assumptions` = `none`. -/

namespace TileScaleCastRewriteTests
open Lean VeriTile.Dist VeriTile.Triton VeriTile.TileLang VeriTile.TileLang.Exec
open VeriTile.TileLang.Scale

/-! ## 1. Positive witness: K25 `DD:385` exact expression -/

private def dd385Cast : Value :=
  .call `T.cast [.pos (.ident `idx_value), .pos (.string "int32")]

private def dd385Guard : Value :=
  .binary .and
    (.binary .le (.ident `recv_expert_begin) dd385Cast)
    (.binary .lt dd385Cast (.ident `recv_expert_end))

private def dd385GuardRewritten : Value :=
  CastRewrite.rewriteCastV dd385Guard

private def dd385Frame (lo hi idxVal : Int) : Expr.Frame :=
  { names := [(`recv_expert_begin, .integer lo), (`recv_expert_end, .integer hi),
              (`idx_value, .int64 idxVal), (`flag_b, .boolean Bool.true)]
    fixed := []
    memory := DistState.single default
    floats := none }

private def evalBool (f : Expr.Frame) (v : Value) : Except String Bool := do
  match ← Expr.eval f v with
  | .boolean b => .ok b
  | _ => .error "expected boolean"

private def evalInt64 (f : Expr.Frame) (v : Value) : Except String Int := do
  match ← Expr.eval f v with
  | .int64 i => .ok i
  | _ => .error "expected int64"

private def evalInt32 (f : Expr.Frame) (v : Value) : Except String Int := do
  match ← Expr.eval f v with
  | .integer i => .ok i
  | _ => .error "expected int32"

-- Raw unrewritten K25 DD:385 fails closed.
#guard decide (evalBool (dd385Frame 8 16 10) dd385Guard = .error "unsupported scalar expression")

-- After cast rewrite: in-range match -> true, in-range miss -> false.
#guard decide (evalBool (dd385Frame 8 16 10) dd385GuardRewritten = .ok Bool.true)
#guard decide (evalBool (dd385Frame 8 16 20) dd385GuardRewritten = .ok Bool.false)
#guard decide (evalBool (dd385Frame 8 16 8) dd385GuardRewritten = .ok Bool.true)
#guard decide (evalBool (dd385Frame 8 16 16) dd385GuardRewritten = .ok Bool.false)

-- Signed int32 boundary values `-2^31` and `2^31 - 1` succeed in comparisons.
#guard decide (evalBool (dd385Frame (-2147483648) 2147483647 (-2147483648)) dd385GuardRewritten =
  .ok Bool.true)
#guard decide (evalBool (dd385Frame (-2147483648) 2147483647 2147483647) dd385GuardRewritten =
  .ok Bool.false)
#guard decide (evalBool (dd385Frame 0 10 (-2147483648))
    (CastRewrite.rewriteCastV (.binary .eq dd385Cast (.binary .sub (.neg (.integer 2147483647)) (.integer 1)))) =
  .ok Bool.true)
#guard decide (evalBool (dd385Frame 0 10 2147483647)
    (CastRewrite.rewriteCastV (.binary .eq dd385Cast (.integer 2147483647))) =
  .ok Bool.true)

/-! ## 2. Positive witness: comparison-operand `int32` spellings and `int64` casts -/

private def capCastInt32 : Value :=
  .call `T.Cast [.pos (.ident `T.int32), .pos (.ident `idx_value)]

private def identCastInt32 : Value :=
  .call `T.cast [.pos (.ident `idx_value), .pos (.ident `T.int32)]

private def capStrCastInt32 : Value :=
  .call `T.Cast [.pos (.string "int32"), .pos (.ident `idx_value)]

private def castInt64ExprTest : Value :=
  .call `T.cast [.pos (.ident `recv_expert_begin), .pos (.string "int64")]

private def capCastInt64ExprTest : Value :=
  .call `T.Cast [.pos (.ident `T.int64), .pos (.ident `idx_value)]

-- All 4 `int32` cast spellings lower cleanly as direct operands of all 6 comparisons.
#guard CastRewrite.rewriteCastV (.binary .lt capCastInt32 (.integer 16)) ==
  .binary .lt (CastRewrite.castInt32Expr (.ident `idx_value)) (.integer 16)
#guard decide (evalBool (dd385Frame 8 16 12)
    (CastRewrite.rewriteCastV (.binary .lt capCastInt32 (.integer 16))) = .ok Bool.true)
#guard decide (evalBool (dd385Frame 8 16 12)
    (CastRewrite.rewriteCastV (.binary .le (.integer 8) identCastInt32)) = .ok Bool.true)
#guard decide (evalBool (dd385Frame 8 16 12)
    (CastRewrite.rewriteCastV (.binary .gt capStrCastInt32 (.integer 10))) = .ok Bool.true)
#guard decide (evalBool (dd385Frame 8 16 12)
    (CastRewrite.rewriteCastV (.binary .ge dd385Cast (.integer 12))) = .ok Bool.true)
#guard decide (evalBool (dd385Frame 8 16 12)
    (CastRewrite.rewriteCastV (.binary .eq capCastInt32 dd385Cast)) = .ok Bool.true)
#guard decide (evalBool (dd385Frame 8 16 12)
    (CastRewrite.rewriteCastV (.binary .ne capCastInt32 (.integer 13))) = .ok Bool.true)

-- `int64` casts lower everywhere and retain conservative overflow refusal on `.integer` inputs.
#guard decide (evalInt32 (dd385Frame 8 16 12) (CastRewrite.rewriteCastV castInt64ExprTest) = .ok 8)
#guard decide (evalInt64 (dd385Frame 8 16 12) (CastRewrite.rewriteCastV capCastInt64ExprTest) = .ok 12)

private def int64MulOverflowProbe : Value :=
  .binary .mul
    (.call `T.cast [.pos (.ident `recv_expert_begin), .pos (.string "int64")])
    (.call `T.cast [.pos (.ident `recv_expert_end), .pos (.string "int64")])

-- Conservative fail-closed behavior: `T.cast(a, "int64") * T.cast(b, "int64")` on `.integer` values
-- overflowing `2^31` is refused with `"signed int32 overflow"` (over-refusal only).
#guard decide (evalInt32 (dd385Frame 100000 100000 0)
    (CastRewrite.rewriteCastV int64MulOverflowProbe) = .error "signed int32 overflow")

/-! ## 3. Negative controls (non-comparison `int32`, `float32`, kwargs, aliases, overflow, types) -/

-- Exact probe: `idx_value := .int64 1`, `T.cast(idx_value, "int32") + 2147483647` must stay
-- untouched and fail closed with `"unsupported scalar expression"`.
private def int32AddProbe : Value :=
  .binary .add dd385Cast (.integer 2147483647)

/-- Non-comparison `T.cast(idx_value, "int32") + 2147483647` stays untouched by `rewriteCastV` and
fails closed in `Expr.eval` with `"unsupported scalar expression"`. -/
theorem neg_int32_add_probe :
    CastRewrite.rewriteCastV int32AddProbe = int32AddProbe ∧
    Expr.eval (dd385Frame 0 10 1) (CastRewrite.rewriteCastV int32AddProbe) =
      .error "unsupported scalar expression" := by
  have hrew : CastRewrite.rewriteCastV int32AddProbe = int32AddProbe := by
    simp [int32AddProbe, dd385Cast, CastRewrite.rewriteCastV, CastRewrite.rewriteCastArgs,
      CastRewrite.isComparisonOp, CastRewrite.extractCast?, CastRewrite.targetDType?,
      CastRewrite.targetDTypeOfString]
  refine ⟨hrew, ?_⟩
  rw [hrew]
  have hcast : Expr.eval (dd385Frame 0 10 1) dd385Cast =
      .error "unsupported scalar expression" := by
    unfold dd385Cast dd385Frame
    with_unfolding_all rfl
  unfold int32AddProbe
  rw [Expr.eval]
  · rw [hcast]; rfl
  all_goals intro h; cases h

-- Second arithmetic probe: `T.Cast(T.int32, idx_value) * 2` must stay untouched and fail closed.
private def int32MulProbe : Value :=
  .binary .mul capCastInt32 (.integer 2)

/-- Non-comparison `T.Cast(T.int32, idx_value) * 2` stays untouched by `rewriteCastV` and fails
closed in `Expr.eval` with `"unsupported scalar expression"`. -/
theorem neg_int32_mul_probe :
    CastRewrite.rewriteCastV int32MulProbe = int32MulProbe ∧
    Expr.eval (dd385Frame 0 10 1) (CastRewrite.rewriteCastV int32MulProbe) =
      .error "unsupported scalar expression" := by
  have hrew : CastRewrite.rewriteCastV int32MulProbe = int32MulProbe := by
    simp [int32MulProbe, capCastInt32, CastRewrite.rewriteCastV, CastRewrite.rewriteCastArgs,
      CastRewrite.isComparisonOp, CastRewrite.extractCast?, CastRewrite.targetDType?]
  refine ⟨hrew, ?_⟩
  rw [hrew]
  unfold int32MulProbe capCastInt32 dd385Frame
  with_unfolding_all rfl

-- Other non-comparison positions for `int32` cast also stay untouched and fail closed.
#guard CastRewrite.rewriteCastV dd385Cast == dd385Cast
#guard CastRewrite.rewriteCastV capCastInt32 == capCastInt32
#guard decide (evalInt32 (dd385Frame 0 10 1) (CastRewrite.rewriteCastV dd385Cast) =
  .error "unsupported scalar expression")
#guard decide (evalBool (dd385Frame 0 10 1)
    (CastRewrite.rewriteCastV (.binary .lt (.binary .add dd385Cast (.integer 1)) (.integer 10))) =
  .error "unsupported scalar expression")
#guard decide (evalInt32 (dd385Frame 0 10 1)
    (CastRewrite.rewriteCastV (.binary .sub dd385Cast (.integer 1))) =
  .error "unsupported scalar expression")
#guard decide (evalInt32 (dd385Frame 0 10 1)
    (CastRewrite.rewriteCastV (.binary .floorDiv dd385Cast (.integer 2))) =
  .error "unsupported scalar expression")
#guard decide (evalInt32 (dd385Frame 0 10 1)
    (CastRewrite.rewriteCastV (.binary .mod dd385Cast (.integer 2))) =
  .error "unsupported scalar expression")

-- Floating-point casts (`"float32"`, `T.float32`, `"float16"`, `"bfloat16"`) are refused here.
private noncomputable def mixedFloatFrame (a b : ℝ) : Expr.Frame :=
  { names := [(`x16, .float .fp16 (some a)), (`y16, .float .bf16 (some b))]
    fixed := []
    memory := DistState.single default
    floats := some (Expr.Floats.real .triv) }

private def castFloat32Str : Value :=
  .call `T.cast [.pos (.ident `y16), .pos (.string "float32")]

private def capCastFloat32Ident : Value :=
  .call `T.Cast [.pos (.ident `T.float32), .pos (.ident `y16)]

/-- `T.cast(y16, "float32")` stays untouched by `rewriteCastV` and fails closed with
`"unsupported scalar expression"`. -/
theorem neg_castFloat32_str_refused (a b : ℝ) :
    CastRewrite.rewriteCastV castFloat32Str = castFloat32Str ∧
    Expr.eval (mixedFloatFrame a b) (CastRewrite.rewriteCastV castFloat32Str) =
      .error "unsupported scalar expression" := by
  have hrew : CastRewrite.rewriteCastV castFloat32Str = castFloat32Str := by
    simp [castFloat32Str, CastRewrite.rewriteCastV, CastRewrite.rewriteCastArgs,
      CastRewrite.extractCast?, CastRewrite.targetDType?, CastRewrite.targetDTypeOfString]
  refine ⟨hrew, ?_⟩
  rw [hrew]
  unfold castFloat32Str mixedFloatFrame
  with_unfolding_all rfl

/-- `T.Cast(T.float32, y16)` stays untouched by `rewriteCastV` and fails closed with
`"unsupported scalar expression"`. -/
theorem neg_capCastFloat32_ident_refused (a b : ℝ) :
    CastRewrite.rewriteCastV capCastFloat32Ident = capCastFloat32Ident ∧
    Expr.eval (mixedFloatFrame a b) (CastRewrite.rewriteCastV capCastFloat32Ident) =
      .error "unsupported scalar expression" := by
  have hrew : CastRewrite.rewriteCastV capCastFloat32Ident = capCastFloat32Ident := by
    simp [capCastFloat32Ident, CastRewrite.rewriteCastV, CastRewrite.rewriteCastArgs,
      CastRewrite.extractCast?, CastRewrite.targetDType?]
  refine ⟨hrew, ?_⟩
  rw [hrew]
  unfold capCastFloat32Ident mixedFloatFrame
  with_unfolding_all rfl

-- Extra keyword argument `sat=False` stays untouched even inside a comparison and fails closed.
private def castInt32SatFalse : Value :=
  .call `T.cast [.pos (.ident `idx_value), .pos (.string "int32"),
    .keyword `sat (.boolean Bool.false)]

private def cmpCastInt32SatFalse : Value :=
  .binary .le (.integer 0) castInt32SatFalse

#guard CastRewrite.rewriteCastV castInt32SatFalse == castInt32SatFalse
#guard CastRewrite.rewriteCastV cmpCastInt32SatFalse == cmpCastInt32SatFalse
#guard decide (evalBool (dd385Frame 0 10 1) (CastRewrite.rewriteCastV cmpCastInt32SatFalse) =
  .error "unsupported scalar expression")

-- Out-of-range `.int64` (`2^31` and `-2^31 - 1`) in comparisons fails closed with
-- `"signed int32 overflow"`.
#guard decide (evalBool (dd385Frame 0 10 2147483648) dd385GuardRewritten =
  .error "signed int32 overflow")
#guard decide (evalBool (dd385Frame 0 10 (-2147483649)) dd385GuardRewritten =
  .error "signed int32 overflow")
#guard decide (evalBool (dd385Frame 0 10 2147483648)
    (CastRewrite.rewriteCastV (.binary .lt capCastInt32 (.integer 10))) =
  .error "signed int32 overflow")
#guard decide (evalBool (dd385Frame 0 10 (-2147483649))
    (CastRewrite.rewriteCastV (.binary .lt capCastInt32 (.integer 10))) =
  .error "signed int32 overflow")

/-- `0 <= T.cast(bf16_val, "int32")` fails closed with `"unsupported operator on floating operands"`. -/
theorem neg_castInt32_bf16_in_cmp (a b : ℝ) :
    Expr.eval (mixedFloatFrame a b)
      (CastRewrite.rewriteCastV
        (.binary .le (.integer 0) (.call `T.cast [.pos (.ident `y16), .pos (.string "int32")]))) =
      .error "unsupported operator on floating operands" := by
  have hrew : CastRewrite.rewriteCastV
      (.binary .le (.integer 0) (.call `T.cast [.pos (.ident `y16), .pos (.string "int32")])) =
      .binary .le (.integer 0) (CastRewrite.castInt32Expr (.ident `y16)) := by
    simp [CastRewrite.rewriteCastV, CastRewrite.rewriteCastArgs, CastRewrite.isComparisonOp,
      CastRewrite.rewriteDirectInt32, CastRewrite.extractCast?, CastRewrite.targetDType?,
      CastRewrite.targetDTypeOfString]
  rw [hrew]
  have hy : Expr.eval (mixedFloatFrame a b) (.ident `y16) = .ok (.float .bf16 (some b)) := by
    unfold mixedFloatFrame; with_unfolding_all rfl
  have herr := CastRewrite.eval_castInt32_float_error rfl hy
  have h0 : Expr.eval (mixedFloatFrame a b) (.integer 0) = .ok (.integer 0) := by
    with_unfolding_all rfl
  rw [Expr.eval]
  · rw [h0, herr]; rfl
  all_goals intro h; cases h

-- `0 <= T.cast(true, "int32")` fails closed with `"incompatible scalar operands"`.
#guard decide (evalBool (dd385Frame 0 10 0)
    (CastRewrite.rewriteCastV
      (.binary .le (.integer 0) (.call `T.cast [.pos (.boolean Bool.true), .pos (.string "int32")]))) =
  .error "incompatible scalar operands")

-- Narrowing / unsupported casts and variable dtype aliases stay untouched and fail closed.
private def narrowFp16 : Value :=
  .call `T.cast [.pos (.ident `idx_value), .pos (.string "float16")]
private def narrowBf16 : Value :=
  .call `T.cast [.pos (.ident `idx_value), .pos (.string "bfloat16")]
private def castUint32 : Value :=
  .call `T.cast [.pos (.ident `idx_value), .pos (.string "uint32")]
private def castAccumAlias : Value :=
  .call `T.cast [.pos (.ident `idx_value), .pos (.ident `accum_dtype)]
private def castUnknownDType : Value :=
  .call `T.cast [.pos (.ident `idx_value), .pos (.ident `unknown_dtype)]

#guard CastRewrite.rewriteCastV narrowFp16 == narrowFp16
#guard CastRewrite.rewriteCastV narrowBf16 == narrowBf16
#guard CastRewrite.rewriteCastV castUint32 == castUint32
#guard CastRewrite.rewriteCastV castAccumAlias == castAccumAlias
#guard CastRewrite.rewriteCastV castUnknownDType == castUnknownDType

#guard decide (evalInt32 (dd385Frame 0 10 1) (CastRewrite.rewriteCastV narrowFp16) =
  .error "unsupported scalar expression")
#guard decide (evalInt32 (dd385Frame 0 10 1) (CastRewrite.rewriteCastV narrowBf16) =
  .error "unsupported scalar expression")
#guard decide (evalInt32 (dd385Frame 0 10 1) (CastRewrite.rewriteCastV castUint32) =
  .error "unsupported scalar expression")
#guard decide (evalBool (dd385Frame 0 10 1)
    (CastRewrite.rewriteCastV (.binary .le (.integer 0) castAccumAlias)) =
  .error "unsupported scalar expression")
#guard decide (evalInt32 (dd385Frame 0 10 1) (CastRewrite.rewriteCastV castUnknownDType) =
  .error "unsupported scalar expression")

-- Honest `uint32` (`TileDType.nat`) boundary: `Expr.read` refuses reading a `.nat` buffer cell.
private def natAddr : Addr := ⟨.global 0, ⟨"val"⟩, 0⟩

private def natBufFrame : Expr.Frame :=
  let mem := (DistState.single default).putCell natAddr (MemCell.of .nat 3)
  let reg : Expr.Region :=
    { base := natAddr, axes := Expr.denseAxes [1], dtype := .nat, int64 := Bool.false }
  { names := [(`val, .region reg)]
    fixed := [`val]
    memory := mem
    floats := none }

private def castNatCellCmp : Value :=
  .binary .le (.integer 0)
    (.call `T.cast [.pos (.index `val [.atIndex (.integer 0)]), .pos (.string "int32")])

#guard decide (evalBool natBufFrame (CastRewrite.rewriteCastV castNatCellCmp) =
  .error "unsupported buffer element dtype")

/-! ## 4. End-to-end launch witnesses (`rewrittenLaunchAtWithCast` and `unrollThreadLaunchLibWithCast`) -/

private def cta0 : Cta := ⟨0, [0]⟩
private def flagAddr : Addr := ⟨.global 0, ⟨"flag"⟩, 0⟩
private def idxAddr : Addr := ⟨.global 0, ⟨"idx_buf"⟩, 0⟩
private def flagRegion : Expr.Scalar :=
  .region { base := flagAddr, axes := Expr.denseAxes [1], dtype := .int, int64 := Bool.false }
private def idxRegion : Expr.Scalar :=
  .region { base := idxAddr, axes := Expr.denseAxes [1], dtype := .int, int64 := Bool.true }

private def k25Args : ScaleArgs :=
  { rank := 0
    numRanks := 1
    cta := cta0
    grid := [1]
    binders := [`bx]
    threads := [32, 1, 1]
    threadCoord := [0, 0, 0]
    tensors := [(`idx_buf, idxRegion), (`flag, flagRegion)]
    support := Ops.supportConservative }

#guard k25Args.valid

private def singleThread (a : ScaleArgs) : Agent → Option ScaleArgs :=
  fun actor => if actor = a.threadAgent then some a else none

private def stFlag : Statement :=
  .invoke `T.st [.pos (.index `flag [.atIndex (.integer 0)]), .pos (.integer 1),
    .keyword `sem (.string "release"), .keyword `scope (.string "sys")]

private def k25Prefix : List Statement :=
  [.assign (.variable `recv_expert_begin) (.integer 8),
   .assign (.variable `recv_expert_end) (.integer 16),
   .assign (.variable `idx_value) (.index `idx_buf [.atIndex (.integer 0)])]

private def k25BranchBody : List Statement :=
  k25Prefix ++ [.branch dd385Guard [stFlag] []]

private def k25BranchExpected : List Statement :=
  k25Prefix ++
    [.branch
      (.binary .and
        (.binary .le (.ident `recv_expert_begin) (CastRewrite.castInt32Expr (.ident `idx_value)))
        (.binary .lt (CastRewrite.castInt32Expr (.ident `idx_value)) (.ident `recv_expert_end)))
      [stFlag] []]

private theorem k25BranchRewritten_eq :
    CastRewrite.rewriteCastL k25BranchBody = k25BranchExpected := by
  simp [k25BranchBody, k25Prefix, dd385Guard, dd385Cast, k25BranchExpected, stFlag,
    CastRewrite.rewriteCastL, CastRewrite.rewriteCastS, CastRewrite.rewriteCastPlace,
    CastRewrite.rewriteCastV, CastRewrite.rewriteCastArgs, CastRewrite.rewriteCastIdx,
    CastRewrite.isComparisonOp, CastRewrite.rewriteDirectInt32,
    CastRewrite.extractCast?, CastRewrite.targetDType?, CastRewrite.targetDTypeOfString]

private def σTaken : DistState := (DistState.single default).putCell idxAddr (MemCell.of .int 10)
private def σUntaken : DistState := (DistState.single default).putCell idxAddr (MemCell.of .int 20)

private theorem k25BranchExpected_launchBody :
    Nested.launchBody [] k25BranchExpected = .ok (none, k25BranchExpected) := by
  rfl

private theorem k25BranchRewritten_launchBody :
    Nested.launchBody [] (CastRewrite.rewriteCastL k25BranchBody) =
      .ok (none, k25BranchExpected) := by
  rw [k25BranchRewritten_eq]
  exact k25BranchExpected_launchBody

private theorem k25BranchExpected_uniform :
    ThreadReturn.uniformCheck k25BranchExpected = .ok () := by
  decide +kernel

private theorem k25Branch_preLower_id (a : ScaleArgs) :
    Nested.preLowerBody a k25BranchExpected = .ok k25BranchExpected := by
  apply Nested.preLowerBodyWith_id_of_shadowed [] a (by decide +kernel)
  · have hempty : Nested.arithIdxNamesStmts k25BranchExpected = [] := by decide +kernel
    rw [hempty]
    rfl
  · decide +kernel

private def k25TakenStart : Except String Cursor :=
  k25Args.initialCursor σTaken k25BranchExpected []

private def k25UntakenStart : Except String Cursor :=
  k25Args.initialCursor σUntaken k25BranchExpected []

private def k25RawStart : Except String Cursor :=
  k25Args.initialCursor σTaken k25BranchBody []

-- Non-vacuity guards: all three start cursors are `.ok`.
#guard k25TakenStart.isOk
#guard k25UntakenStart.isOk
#guard k25RawStart.isOk

private def nextStoreInfo (n : Next (Except String Cursor)) :
    Option (Agent × Event × MemCell × Option (List Statement)) :=
  match n with
  | .emitGroup ⟨a, e, .store c⟩ [] k => some (a, e, c, (k []).toOption.map (·.todo))
  | _ => none

private def isFinish : Next (Except String Cursor) → Bool
  | .finish => Bool.true
  | _ => Bool.false

private theorem k25Taken_start (plan : Ops.FillPlan) (env : Launch Unit) :
    (CastRewrite.rewrittenLaunchAtWithCast plan env σTaken
      (singleThread k25Args) [] k25BranchBody []).start k25Args.threadAgent =
      some k25TakenStart := by
  have h := CastRewrite.rewrittenLaunchAtWithCast_start_pre
    (plan := plan) (env := env) (σ := σTaken)
    (threads := singleThread k25Args) (outer := []) (body := k25BranchBody)
    (signals := []) (floats := none) (a := k25Args)
    k25BranchRewritten_launchBody (by simp [singleThread]) k25BranchExpected_uniform
  rw [h]
  dsimp only [Nested.entry]
  rw [Nested.generatedStart_none (k25Branch_preLower_id k25Args)
    (by decide +kernel) (by decide +kernel) (by decide +kernel)]
  rfl

private theorem k25Untaken_start (plan : Ops.FillPlan) (env : Launch Unit) :
    (CastRewrite.rewrittenLaunchAtWithCast plan env σUntaken
      (singleThread k25Args) [] k25BranchBody []).start k25Args.threadAgent =
      some k25UntakenStart := by
  have h := CastRewrite.rewrittenLaunchAtWithCast_start_pre
    (plan := plan) (env := env) (σ := σUntaken)
    (threads := singleThread k25Args) (outer := []) (body := k25BranchBody)
    (signals := []) (floats := none) (a := k25Args)
    k25BranchRewritten_launchBody (by simp [singleThread]) k25BranchExpected_uniform
  rw [h]
  dsimp only [Nested.entry]
  rw [Nested.generatedStart_none (k25Branch_preLower_id k25Args)
    (by decide +kernel) (by decide +kernel) (by decide +kernel)]
  rfl

/-- **Taken branch on `rewrittenLaunchAtWithCast`**: launch starts at the cast-rewritten cursor,
segment succeeds, and `.next` emits the exact sys-release `T.st` store of `1` to `flag[0]`,
continuing with `[]`. -/
theorem k25_rewrittenLaunchAtWithCast_taken (plan : Ops.FillPlan) (env : Launch Unit) :
    let L := CastRewrite.rewrittenLaunchAtWithCast plan env σTaken
      (singleThread k25Args) [] k25BranchBody []
    let prog := L.program k25Args.threadAgent
    L.start k25Args.threadAgent = some k25TakenStart ∧
    (prog.segment k25TakenStart).run σTaken = some σTaken ∧
    nextStoreInfo (prog.next k25TakenStart σTaken) =
      some (k25Args.threadAgent, .access .store flagAddr (.atomic .sys .release),
        MemCell.of .int 1, some []) := by
  have hprog := CastRewrite.rewrittenLaunchAtWithCast_program
    (plan := plan) (env := env) (σ := σTaken)
    (threads := singleThread k25Args) (outer := []) (body := k25BranchBody)
    (signals := []) (floats := none) (a := k25Args)
    k25BranchRewritten_launchBody (by simp [singleThread])
  refine ⟨k25Taken_start plan env, ?_, ?_⟩
  · dsimp only; rw [hprog]; dsimp only [Nested.entry]; rfl'
  · dsimp only; rw [hprog]; dsimp only [Nested.entry]; rfl'

/-- **Untaken branch on `rewrittenLaunchAtWithCast`**: launch starts at the cast-rewritten cursor,
segment succeeds, and `.next` finishes without emitting a store. -/
theorem k25_rewrittenLaunchAtWithCast_untaken (plan : Ops.FillPlan) (env : Launch Unit) :
    let L := CastRewrite.rewrittenLaunchAtWithCast plan env σUntaken
      (singleThread k25Args) [] k25BranchBody []
    let prog := L.program k25Args.threadAgent
    L.start k25Args.threadAgent = some k25UntakenStart ∧
    (prog.segment k25UntakenStart).run σUntaken = some σUntaken ∧
    isFinish (prog.next k25UntakenStart σUntaken) = Bool.true := by
  have hprog := CastRewrite.rewrittenLaunchAtWithCast_program
    (plan := plan) (env := env) (σ := σUntaken)
    (threads := singleThread k25Args) (outer := []) (body := k25BranchBody)
    (signals := []) (floats := none) (a := k25Args)
    k25BranchRewritten_launchBody (by simp [singleThread])
  refine ⟨k25Untaken_start plan env, ?_, ?_⟩
  · dsimp only; rw [hprog]; dsimp only [Nested.entry]; rfl'
  · dsimp only; rw [hprog]; dsimp only [Nested.entry]; rfl'

/-- **Control without cast rewrite**: raw `k25BranchBody` under `Nested.rewrittenLaunchAt` fails
at the segment (`run σTaken = none`) because `T.cast` is refused by `Expr.eval`. -/
theorem k25_without_cast_fails (plan : Ops.FillPlan) (env : Launch Unit) :
    let L := Nested.rewrittenLaunchAt plan env σTaken
      (singleThread k25Args) [] k25BranchBody []
    ((L.program k25Args.threadAgent).segment k25RawStart).run σTaken = none := by
  have hb : Nested.launchBody [] k25BranchBody = .ok (none, k25BranchBody) := by rfl
  have hprog := Nested.rewrittenLaunchAt_program (plan := plan) (env := env)
    (σ := σTaken) (threads := singleThread k25Args) (outer := []) (body := k25BranchBody)
    (signals := []) (floats := none) (a := k25Args) hb (by simp [singleThread])
  dsimp only
  rw [hprog]
  dsimp only [Nested.entry]
  rfl'

/-- **Taken branch on `unrollThreadLaunchLibWithCast`**: start cursor holds the rewritten K25
branch, segment succeeds, and `.next` emits the exact sys-release `T.st` store event. -/
theorem k25_unrollThreadLaunchLibWithCast_taken (plan : Ops.FillPlan) (env : Launch Unit) :
    let lib : ScaleArgs → Ops.Library :=
      fun a => Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding plan
    let L := CastRewrite.unrollThreadLaunchLibWithCast env σTaken
      (singleThread k25Args) k25BranchBody [] none lib
    L.start k25Args.threadAgent = some k25TakenStart ∧
    ((L.program k25Args.threadAgent).segment k25TakenStart).run σTaken = some σTaken ∧
    nextStoreInfo ((L.program k25Args.threadAgent).next k25TakenStart σTaken) =
      some (k25Args.threadAgent, .access .store flagAddr (.atomic .sys .release),
        MemCell.of .int 1, some []) := by
  dsimp only
  have hstart : (CastRewrite.unrollThreadLaunchLibWithCast env σTaken
      (singleThread k25Args) k25BranchBody [] none
      (fun a => Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding
        plan)).start k25Args.threadAgent = some k25TakenStart := by
    rw [CastRewrite.unrollThreadLaunchLibWithCast, k25BranchRewritten_eq]
    have h := Unroll.threadLaunchLib_start_warp (env := env) (σ := σTaken)
      (threads := singleThread k25Args) (body := k25BranchExpected) (signals := [])
      (floats := none) (lib := fun a => Ops.threadLibraryAt a.worker.mode a.worker.support
        a.worker.rounding plan) (a := k25Args)
      (by simp [singleThread]) k25BranchExpected_uniform
    rw [h, WarpShuffle.generatedStart_none (by decide +kernel) (by decide +kernel)]
    rfl
  have hprog : (CastRewrite.unrollThreadLaunchLibWithCast env σTaken
      (singleThread k25Args) k25BranchBody [] none
      (fun a => Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding
        plan)).program k25Args.threadAgent =
      Unroll.program k25Args.worker k25Args.signalRegion
        (Ops.threadLibraryAt k25Args.worker.mode k25Args.worker.support
          k25Args.worker.rounding plan) :=
    Unroll.threadLaunchLib_program (by simp [singleThread])
  refine ⟨hstart, ?_, ?_⟩
  · rw [hprog]; rfl'
  · rw [hprog]; rfl'

/-- **Untaken branch on `unrollThreadLaunchLibWithCast`**: segment succeeds and finishes. -/
theorem k25_unrollThreadLaunchLibWithCast_untaken (plan : Ops.FillPlan) (env : Launch Unit) :
    let lib : ScaleArgs → Ops.Library :=
      fun a => Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding plan
    let L := CastRewrite.unrollThreadLaunchLibWithCast env σUntaken
      (singleThread k25Args) k25BranchBody [] none lib
    L.start k25Args.threadAgent = some k25UntakenStart ∧
    ((L.program k25Args.threadAgent).segment k25UntakenStart).run σUntaken = some σUntaken ∧
    isFinish ((L.program k25Args.threadAgent).next k25UntakenStart σUntaken) = Bool.true := by
  dsimp only
  have hstart : (CastRewrite.unrollThreadLaunchLibWithCast env σUntaken
      (singleThread k25Args) k25BranchBody [] none
      (fun a => Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding
        plan)).start k25Args.threadAgent = some k25UntakenStart := by
    rw [CastRewrite.unrollThreadLaunchLibWithCast, k25BranchRewritten_eq]
    have h := Unroll.threadLaunchLib_start_warp (env := env) (σ := σUntaken)
      (threads := singleThread k25Args) (body := k25BranchExpected) (signals := [])
      (floats := none) (lib := fun a => Ops.threadLibraryAt a.worker.mode a.worker.support
        a.worker.rounding plan) (a := k25Args)
      (by simp [singleThread]) k25BranchExpected_uniform
    rw [h, WarpShuffle.generatedStart_none (by decide +kernel) (by decide +kernel)]
    rfl
  have hprog : (CastRewrite.unrollThreadLaunchLibWithCast env σUntaken
      (singleThread k25Args) k25BranchBody [] none
      (fun a => Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding
        plan)).program k25Args.threadAgent =
      Unroll.program k25Args.worker k25Args.signalRegion
        (Ops.threadLibraryAt k25Args.worker.mode k25Args.worker.support
          k25Args.worker.rounding plan) :=
    Unroll.threadLaunchLib_program (by simp [singleThread])
  refine ⟨hstart, ?_, ?_⟩
  · rw [hprog]; rfl'
  · rw [hprog]; rfl'

/-! ## 5. Cast-free identity, `FootprintSound`, and `program_frame` witnesses -/

private def castFreeBody : List Statement := [stFlag]

/-- Cast-free bodies are definitionally unchanged on `rewrittenLaunchAtWithCast`. -/
theorem castFree_rewrittenLaunchAt_eq (plan : Ops.FillPlan)
    (env : Launch Unit) (σ : DistState) (threads : Agent → Option ScaleArgs)
    (outer signals : List Name) :
    CastRewrite.rewrittenLaunchAtWithCast plan env σ threads outer castFreeBody signals =
      Nested.rewrittenLaunchAt plan env σ threads outer castFreeBody signals :=
  CastRewrite.rewrittenLaunchAtWithCast_of_not_hasCast (by decide +kernel)

/-- Cast-free bodies are definitionally unchanged on `unrollThreadLaunchLibWithCast`. -/
theorem castFree_unrollThreadLaunchLib_eq
    (env : Launch Unit) (σ : DistState) (threads : Agent → Option ScaleArgs)
    (signals : List Name) (lib : ScaleArgs → Ops.Library) :
    CastRewrite.unrollThreadLaunchLibWithCast env σ threads castFreeBody signals none lib =
      Unroll.threadLaunchLib env σ threads castFreeBody signals none lib :=
  CastRewrite.unrollThreadLaunchLibWithCast_of_not_hasCast (by decide +kernel)

/-- Cast-free bodies are definitionally unchanged on `unrollThreadLaunchWithCast`. -/
theorem castFree_unrollThreadLaunch_eq
    (env : Launch Unit) (σ : DistState) (threads : Agent → Option ScaleArgs)
    (signals : List Name) :
    CastRewrite.unrollThreadLaunchWithCast env σ threads castFreeBody signals =
      Unroll.threadLaunch env σ threads castFreeBody signals :=
  CastRewrite.unrollThreadLaunchWithCast_of_not_hasCast (by decide +kernel)

/-- Concrete `FootprintSound` witness for `rewrittenLaunchAtWithCast` on `k25BranchBody`. -/
theorem k25_rewrittenLaunchAtWithCast_footprintSound (plan : Ops.FillPlan) (env : Launch Unit)
    (actor : Agent) (pc : Except String Cursor)
    (hs : ∀ a p, singleThread k25Args actor = some a → pc = .ok p →
      Expr.Scoped a.threadAgent p.names) :
    (((CastRewrite.rewrittenLaunchAtWithCast plan env σTaken
      (singleThread k25Args) [] k25BranchBody []).program actor).segment pc).FootprintSound :=
  CastRewrite.rewrittenLaunchAtWithCast_footprints k25BranchRewritten_launchBody actor pc hs

/-- Concrete `FootprintSound` witness for `unrollThreadLaunchLibWithCast` on `k25BranchBody`. -/
theorem k25_unrollThreadLaunchLibWithCast_footprintSound (plan : Ops.FillPlan) (env : Launch Unit)
    (pc : Except String Cursor)
    (hs : ∀ p, pc = .ok p → Expr.Scoped k25Args.threadAgent p.names) :
    (((CastRewrite.unrollThreadLaunchLibWithCast env σTaken (singleThread k25Args)
      k25BranchBody [] none
      (fun a => Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding
        plan)).program k25Args.threadAgent).segment pc).FootprintSound :=
  CastRewrite.unrollThreadLaunchLibWithCast_sound_lib (by simp [singleThread])
    (contractsSoundAt_threadLibraryAt k25Args.worker plan) hs

/-- Concrete `program_frame` witness on `rewrittenLaunchAtWithCast` for `k25BranchBody`. -/
theorem k25_rewrittenLaunchAtWithCast_frame (plan : Ops.FillPlan) (env : Launch Unit)
    {p : Cursor} (hs : Expr.Scoped k25Args.threadAgent p.names) {σ₁ τ σ' : DistState}
    (hrun : (((CastRewrite.rewrittenLaunchAtWithCast plan env σTaken
        (singleThread k25Args) [] k25BranchBody []).program
        k25Args.threadAgent).segment (.ok p)).run σ₁ = some σ')
    (hag : DistState.AgreesOn
      ((((CastRewrite.rewrittenLaunchAtWithCast plan env σTaken
          (singleThread k25Args) [] k25BranchBody []).program
          k25Args.threadAgent).segment (.ok p)).reads σ₁) σ₁ τ)
    (hl : DistState.SameLocal k25Args.threadAgent σ₁ τ) :
    (∀ q, q ∉ (((CastRewrite.rewrittenLaunchAtWithCast plan env σTaken
        (singleThread k25Args) [] k25BranchBody []).program
        k25Args.threadAgent).segment (.ok p)).writes σ₁ → σ'.cell q = σ₁.cell q) ∧
    ((CastRewrite.rewrittenLaunchAtWithCast plan env σTaken
        (singleThread k25Args) [] k25BranchBody []).program
        k25Args.threadAgent).next (.ok p) τ =
      ((CastRewrite.rewrittenLaunchAtWithCast plan env σTaken
          (singleThread k25Args) [] k25BranchBody []).program
          k25Args.threadAgent).next (.ok p) σ₁ := by
  have hf := CastRewrite.rewrittenLaunchAtWithCast_program_frame k25BranchRewritten_launchBody
    (by simp [singleThread]) hs hrun hag hl
  exact ⟨hf.1, hf.2.2.2.2⟩

/-! ## 6. Axiom & trust-assumption audits -/

#axiomsClean CastRewrite.rewriteCastV_of_not_hasCast
#axiomsClean CastRewrite.rewriteCastL_of_not_hasCast
#axiomsClean CastRewrite.rewriteCastV_unsupported_unchanged
#axiomsClean CastRewrite.rewriteCastV_int32_outside_cmp_unchanged
#axiomsClean CastRewrite.rewriteDirectInt32_unsupported_unchanged
#axiomsClean CastRewrite.eval_castInt32_int
#axiomsClean CastRewrite.eval_castInt32_int64_inRange
#axiomsClean CastRewrite.eval_castInt32_int64_overflow
#axiomsClean CastRewrite.eval_castInt32_float_error
#axiomsClean CastRewrite.eval_castInt32_bool_error
#axiomsClean CastRewrite.eval_castInt64_int
#axiomsClean CastRewrite.eval_castInt64_int64
#axiomsClean CastRewrite.eval_castInt64_float_error
#axiomsClean CastRewrite.eval_castInt64_bool_error
#axiomsClean CastRewrite.rewrittenLaunchAtWithCast_of_not_hasCast
#axiomsClean CastRewrite.rewrittenLaunchAtWithCast_program
#axiomsClean CastRewrite.rewrittenLaunchAtWithCast_start_pre
#axiomsClean CastRewrite.rewrittenLaunchAtWithCast_footprints
#axiomsClean CastRewrite.rewrittenLaunchAtWithCast_program_frame
#axiomsClean CastRewrite.unrollThreadLaunchLibWithCast_of_not_hasCast
#axiomsClean CastRewrite.unrollThreadLaunchLibWithCast_footprints
#axiomsClean CastRewrite.unrollThreadLaunchLibWithCast_sound_lib
#axiomsClean CastRewrite.unrollThreadLaunchLibWithCast_program_frame
#axiomsClean CastRewrite.unrollThreadLaunchWithCast_of_not_hasCast
#axiomsClean CastRewrite.unrollThreadLaunchWithCast_sound_lib
#axiomsClean CastRewrite.unrollThreadLaunchWithCast_program_frame
#axiomsClean neg_int32_add_probe
#axiomsClean neg_int32_mul_probe
#axiomsClean neg_castFloat32_str_refused
#axiomsClean neg_capCastFloat32_ident_refused
#axiomsClean neg_castInt32_bf16_in_cmp
#axiomsClean k25_rewrittenLaunchAtWithCast_taken
#axiomsClean k25_rewrittenLaunchAtWithCast_untaken
#axiomsClean k25_without_cast_fails
#axiomsClean k25_unrollThreadLaunchLibWithCast_taken
#axiomsClean k25_unrollThreadLaunchLibWithCast_untaken
#axiomsClean k25_rewrittenLaunchAtWithCast_footprintSound
#axiomsClean k25_rewrittenLaunchAtWithCast_frame

/--
info: Trust assumptions used by CastRewrite.eval_castInt32_int64_overflow:
  none
-/
#guard_msgs in #print_trust_assumptions CastRewrite.eval_castInt32_int64_overflow

/--
info: Trust assumptions used by neg_int32_add_probe:
  none
-/
#guard_msgs in #print_trust_assumptions neg_int32_add_probe

/--
info: Trust assumptions used by neg_castFloat32_str_refused:
  none
-/
#guard_msgs in #print_trust_assumptions neg_castFloat32_str_refused

/--
info: Trust assumptions used by CastRewrite.rewrittenLaunchAtWithCast_program_frame:
  none
-/
#guard_msgs in #print_trust_assumptions CastRewrite.rewrittenLaunchAtWithCast_program_frame

/--
info: Trust assumptions used by k25_rewrittenLaunchAtWithCast_taken:
  none
-/
#guard_msgs in #print_trust_assumptions k25_rewrittenLaunchAtWithCast_taken

end TileScaleCastRewriteTests
