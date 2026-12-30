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
2. **D4/D5 `T.cast(peer_stage[0, 0], accum_dtype)`** with `dtypeAliases := [(`accum_dtype, "float32")]`
   on both `.fp16` and `.bf16` cells under `RoundingModel.triv`, plus mixed
   `fp16 + T.cast(bf16, "float32")` succeeding where raw `fp16 + bf16` fails.
3. **`T.Cast(T.int32, x)` and `T.Cast(T.float32, x)`** (swapped arg order), plus `int64` casts.
4. **End-to-end launch witnesses:** `rewrittenLaunchAtWithCast` and `unrollThreadLaunchLibWithCast`
   on a K25-style branch guard with `T.cast(idx_value, "int32")` + `T.st` (both taken and untaken
   branches, exact emitted store event, plus refusal without cast rewrite), cast-free definitional
   equality, and concrete `FootprintSound` / `program_frame` witnesses.
5. **Negative controls (exact error strings):**
   - `idx_value = 2^31` and `idx_value = -2^31 - 1` -> `.error "signed int32 overflow"`.
   - `T.cast(bf16_val, "int32")` -> `.error "unsupported operator on floating operands"`.
   - `T.cast(true, "int32")` -> `.error "incompatible scalar operands"`.
   - Narrowing / unsupported casts (`"float16"`, `"bfloat16"`, `"uint32"`, unresolved `unknown_dtype`)
     stay untouched and fail closed with `.error "unsupported scalar expression"`.
   - `T.cast(val[0], "int32")` on a `TileDType.nat` (`uint32`) buffer fails closed with
     `.error "unsupported buffer element dtype"`.
6. **Audits:** `#axiomsClean` on every `CastRewrite` theorem and key test witnesses, plus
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
  CastRewrite.rewriteCastV [] dd385Guard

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

-- Signed int32 boundary values `-2^31` and `2^31 - 1` succeed.
#guard decide (evalInt64 (dd385Frame 0 10 (-2147483648)) (CastRewrite.rewriteCastV [] dd385Cast) =
  .ok (-2147483648))
#guard decide (evalInt64 (dd385Frame 0 10 2147483647) (CastRewrite.rewriteCastV [] dd385Cast) =
  .ok 2147483647)
#guard decide (evalBool (dd385Frame (-2147483648) 2147483647 (-2147483648)) dd385GuardRewritten =
  .ok Bool.true)
#guard decide (evalBool (dd385Frame (-2147483648) 2147483647 2147483647) dd385GuardRewritten =
  .ok Bool.false)

/-! ## 2. Positive witness: D4/D5 `T.cast(peer_stage[0, 0], accum_dtype)` and mixed `fp16 + bf16` -/

private def d45Aliases : List (Name × String) := [(`accum_dtype, "float32")]

private def peerCellExpr : Value :=
  .index `peer_stage [.atIndex (.integer 0), .atIndex (.integer 0)]

private def d45CastExpr : Value :=
  .call `T.cast [.pos peerCellExpr, .pos (.ident `accum_dtype)]

private def d45CastRewritten : Value :=
  CastRewrite.rewriteCastV d45Aliases d45CastExpr

private theorem d45CastRewritten_eq :
    d45CastRewritten = CastRewrite.castFloat32Expr peerCellExpr := by
  simp [d45CastRewritten, d45CastExpr, peerCellExpr, d45Aliases,
    CastRewrite.rewriteCastV, CastRewrite.rewriteCastArgs, CastRewrite.rewriteCastIdx,
    CastRewrite.extractCast?, CastRewrite.targetDType?, CastRewrite.targetDTypeOfString,
    CastRewrite.emitCast]

private def peerAddr : Addr := ⟨.global 0, ⟨"peer_stage"⟩, 0⟩

private noncomputable def peerFrame (dt : FloatDType) (r : ℝ) : Expr.Frame :=
  let mem := (DistState.single default).putCell peerAddr
    (MemCell.of dt.toTileDType (dt.ofReal r))
  let reg : Expr.Region :=
    { base := peerAddr, axes := Expr.denseAxes [2, 2], dtype := dt.toTileDType, int64 := Bool.false }
  { names := [(`peer_stage, .region reg)]
    fixed := [`peer_stage]
    memory := mem
    floats := some (Expr.Floats.real .triv) }

private theorem peer_read_fp16 (r : ℝ) :
    Expr.eval (peerFrame .fp16 r) peerCellExpr = .ok (.float .fp16 (some r)) := by
  unfold peerFrame peerCellExpr
  with_unfolding_all rfl

private theorem peer_read_bf16 (r : ℝ) :
    Expr.eval (peerFrame .bf16 r) peerCellExpr = .ok (.float .bf16 (some r)) := by
  unfold peerFrame peerCellExpr
  with_unfolding_all rfl

/-- D4/D5 witness on `.fp16` `peer_stage[0, 0]` under `RoundingModel.triv`. -/
theorem d45_cast_fp16_triv (r : ℝ) :
    Expr.eval (peerFrame .fp16 r) d45CastRewritten = .ok (.float .fp32 (some r)) := by
  rw [d45CastRewritten_eq, CastRewrite.eval_castFloat32_fp16 (R := .triv) rfl (peer_read_fp16 r)]
  rfl

/-- D4/D5 witness on `.bf16` `peer_stage[0, 0]` under `RoundingModel.triv`. -/
theorem d45_cast_bf16_triv (r : ℝ) :
    Expr.eval (peerFrame .bf16 r) d45CastRewritten = .ok (.float .fp32 (some r)) := by
  rw [d45CastRewritten_eq, CastRewrite.eval_castFloat32_bf16 (R := .triv) rfl (peer_read_bf16 r)]
  rfl

private noncomputable def mixedFloatFrame (a b : ℝ) : Expr.Frame :=
  { names := [(`x16, .float .fp16 (some a)), (`y16, .float .bf16 (some b))]
    fixed := []
    memory := DistState.single default
    floats := some (Expr.Floats.real .triv) }

/-- Raw `fp16 + bf16` fails closed in `Expr.eval`. -/
theorem mixed_fp16_bf16_raw_fails (a b : ℝ) :
    Expr.eval (mixedFloatFrame a b) (.binary .add (.ident `x16) (.ident `y16)) =
      .error "float16 against bfloat16 needs an explicit cast" := by
  unfold mixedFloatFrame
  with_unfolding_all rfl

/-- Mixed `fp16 + T.cast(bf16, "float32")` succeeds after `CastRewrite` and computes `a + b`
in `.fp32` under `RoundingModel.triv`. -/
theorem mixed_fp16_cast_bf16_succeeds (a b : ℝ) :
    Expr.eval (mixedFloatFrame a b)
      (CastRewrite.rewriteCastV []
        (.binary .add (.ident `x16) (.call `T.cast [.pos (.ident `y16), .pos (.string "float32")]))) =
      .ok (.float .fp32 (some (a + b))) := by
  have hrew : CastRewrite.rewriteCastV []
      (.binary .add (.ident `x16) (.call `T.cast [.pos (.ident `y16), .pos (.string "float32")])) =
      .binary .add (.ident `x16) (CastRewrite.castFloat32Expr (.ident `y16)) := by
    simp [CastRewrite.rewriteCastV, CastRewrite.rewriteCastArgs, CastRewrite.extractCast?,
      CastRewrite.targetDType?, CastRewrite.targetDTypeOfString, CastRewrite.emitCast]
  rw [hrew]
  have hx : Expr.eval (mixedFloatFrame a b) (.ident `x16) = .ok (.float .fp16 (some a)) := by
    unfold mixedFloatFrame; with_unfolding_all rfl
  have hy0 : Expr.eval (mixedFloatFrame a b) (.ident `y16) = .ok (.float .bf16 (some b)) := by
    unfold mixedFloatFrame; with_unfolding_all rfl
  have hy : Expr.eval (mixedFloatFrame a b) (CastRewrite.castFloat32Expr (.ident `y16)) =
      .ok (.float .fp32 (some b)) := by
    rw [CastRewrite.eval_castFloat32_bf16 (R := .triv) rfl hy0]
    rfl
  rw [Expr.eval]
  · rw [hx, hy]
    unfold mixedFloatFrame
    with_unfolding_all rfl
  all_goals intro h; cases h

/-! ## 3. Positive witness: `T.Cast(T.int32, x)`, `T.Cast(T.float32, x)`, and `int64` casts -/

private def capCastInt32 : Value :=
  .call `T.Cast [.pos (.ident `T.int32), .pos (.ident `idx_value)]

private def capCastFloat32 : Value :=
  .call `T.Cast [.pos (.ident `T.float32), .pos (.ident `y16)]

private def castInt64ExprTest : Value :=
  .call `T.cast [.pos (.ident `recv_expert_begin), .pos (.string "int64")]

private def capCastInt64ExprTest : Value :=
  .call `T.Cast [.pos (.ident `T.int64), .pos (.ident `idx_value)]

#guard CastRewrite.rewriteCastV [] capCastInt32 == CastRewrite.castInt32Expr (.ident `idx_value)
#guard CastRewrite.rewriteCastV [] capCastFloat32 == CastRewrite.castFloat32Expr (.ident `y16)
#guard decide (evalInt64 (dd385Frame 8 16 12) (CastRewrite.rewriteCastV [] capCastInt32) = .ok 12)
#guard decide (evalInt32 (dd385Frame 8 16 12) (CastRewrite.rewriteCastV [] castInt64ExprTest) = .ok 8)
#guard decide (evalInt64 (dd385Frame 8 16 12) (CastRewrite.rewriteCastV [] capCastInt64ExprTest) = .ok 12)

/-- Swapped-order `T.Cast(T.float32, y16)` widens `.bf16` to `.fp32` under `RoundingModel.triv`. -/
theorem capCastFloat32_bf16_triv (a b : ℝ) :
    Expr.eval (mixedFloatFrame a b) (CastRewrite.rewriteCastV [] capCastFloat32) =
      .ok (.float .fp32 (some b)) := by
  have hrew : CastRewrite.rewriteCastV [] capCastFloat32 =
      CastRewrite.castFloat32Expr (.ident `y16) := by
    simp [capCastFloat32, CastRewrite.rewriteCastV, CastRewrite.rewriteCastArgs,
      CastRewrite.extractCast?, CastRewrite.targetDType?, CastRewrite.emitCast]
  rw [hrew]
  have hy : Expr.eval (mixedFloatFrame a b) (.ident `y16) = .ok (.float .bf16 (some b)) := by
    unfold mixedFloatFrame; with_unfolding_all rfl
  rw [CastRewrite.eval_castFloat32_bf16 (R := .triv) rfl hy]
  rfl

/-! ## 4. Negative controls (exact error strings) -/

-- Out-of-range `.int64` (`2^31` and `-2^31 - 1`) fails closed with `"signed int32 overflow"`.
#guard decide (evalInt64 (dd385Frame 0 10 2147483648) (CastRewrite.rewriteCastV [] dd385Cast) =
  .error "signed int32 overflow")
#guard decide (evalInt64 (dd385Frame 0 10 (-2147483649)) (CastRewrite.rewriteCastV [] dd385Cast) =
  .error "signed int32 overflow")
#guard decide (evalBool (dd385Frame 0 10 2147483648) dd385GuardRewritten =
  .error "signed int32 overflow")
#guard decide (evalInt64 (dd385Frame 0 10 2147483648) (CastRewrite.rewriteCastV [] capCastInt32) =
  .error "signed int32 overflow")

/-- `T.cast(bf16_val, "int32")` fails closed with `"unsupported operator on floating operands"`. -/
theorem neg_castInt32_bf16 (a b : ℝ) :
    Expr.eval (mixedFloatFrame a b)
      (CastRewrite.rewriteCastV [] (.call `T.cast [.pos (.ident `y16), .pos (.string "int32")])) =
      .error "unsupported operator on floating operands" := by
  have hrew : CastRewrite.rewriteCastV []
      (.call `T.cast [.pos (.ident `y16), .pos (.string "int32")]) =
      CastRewrite.castInt32Expr (.ident `y16) := by
    simp [CastRewrite.rewriteCastV, CastRewrite.rewriteCastArgs, CastRewrite.extractCast?,
      CastRewrite.targetDType?, CastRewrite.targetDTypeOfString, CastRewrite.emitCast]
  rw [hrew]
  have hy : Expr.eval (mixedFloatFrame a b) (.ident `y16) = .ok (.float .bf16 (some b)) := by
    unfold mixedFloatFrame; with_unfolding_all rfl
  exact CastRewrite.eval_castInt32_float_error rfl hy

-- `T.cast(true, "int32")` fails closed with `"incompatible scalar operands"`.
#guard decide (evalInt32 (dd385Frame 0 10 0)
    (CastRewrite.rewriteCastV [] (.call `T.cast [.pos (.boolean Bool.true), .pos (.string "int32")])) =
  .error "incompatible scalar operands")

-- Narrowing / unsupported casts stay untouched and fail closed with `"unsupported scalar expression"`.
private def narrowFp16 : Value :=
  .call `T.cast [.pos (.ident `idx_value), .pos (.string "float16")]
private def narrowBf16 : Value :=
  .call `T.cast [.pos (.ident `idx_value), .pos (.string "bfloat16")]
private def castUint32 : Value :=
  .call `T.cast [.pos (.ident `idx_value), .pos (.string "uint32")]
private def castUnknownDType : Value :=
  .call `T.cast [.pos (.ident `idx_value), .pos (.ident `unknown_dtype)]

#guard CastRewrite.rewriteCastV [] narrowFp16 == narrowFp16
#guard CastRewrite.rewriteCastV [] narrowBf16 == narrowBf16
#guard CastRewrite.rewriteCastV [] castUint32 == castUint32
#guard CastRewrite.rewriteCastV [] castUnknownDType == castUnknownDType

#guard decide (evalInt32 (dd385Frame 0 10 1) (CastRewrite.rewriteCastV [] narrowFp16) =
  .error "unsupported scalar expression")
#guard decide (evalInt32 (dd385Frame 0 10 1) (CastRewrite.rewriteCastV [] narrowBf16) =
  .error "unsupported scalar expression")
#guard decide (evalInt32 (dd385Frame 0 10 1) (CastRewrite.rewriteCastV [] castUint32) =
  .error "unsupported scalar expression")
#guard decide (evalInt32 (dd385Frame 0 10 1) (CastRewrite.rewriteCastV [] castUnknownDType) =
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

private def castNatCell : Value :=
  .call `T.cast [.pos (.index `val [.atIndex (.integer 0)]), .pos (.string "int32")]

#guard decide (evalInt32 natBufFrame (CastRewrite.rewriteCastV [] castNatCell) =
  .error "unsupported buffer element dtype")

/-! ## 5. End-to-end launch witnesses (`rewrittenLaunchAtWithCast` and `unrollThreadLaunchLibWithCast`) -/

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
    CastRewrite.rewriteCastL [] k25BranchBody = k25BranchExpected := by
  simp [k25BranchBody, k25Prefix, dd385Guard, dd385Cast, k25BranchExpected, stFlag,
    CastRewrite.rewriteCastL, CastRewrite.rewriteCastS, CastRewrite.rewriteCastPlace,
    CastRewrite.rewriteCastV, CastRewrite.rewriteCastArgs, CastRewrite.rewriteCastIdx,
    CastRewrite.extractCast?, CastRewrite.targetDType?, CastRewrite.targetDTypeOfString,
    CastRewrite.emitCast]

private def σTaken : DistState := (DistState.single default).putCell idxAddr (MemCell.of .int 10)
private def σUntaken : DistState := (DistState.single default).putCell idxAddr (MemCell.of .int 20)

private theorem k25BranchExpected_launchBody :
    Nested.launchBody [] k25BranchExpected = .ok (none, k25BranchExpected) := by
  rfl

private theorem k25BranchRewritten_launchBody :
    Nested.launchBody [] (CastRewrite.rewriteCastL [] k25BranchBody) =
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
    (CastRewrite.rewrittenLaunchAtWithCast [] plan env σTaken
      (singleThread k25Args) [] k25BranchBody []).start k25Args.threadAgent =
      some k25TakenStart := by
  have h := CastRewrite.rewrittenLaunchAtWithCast_start_pre (dtypeAliases := [])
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
    (CastRewrite.rewrittenLaunchAtWithCast [] plan env σUntaken
      (singleThread k25Args) [] k25BranchBody []).start k25Args.threadAgent =
      some k25UntakenStart := by
  have h := CastRewrite.rewrittenLaunchAtWithCast_start_pre (dtypeAliases := [])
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
    let L := CastRewrite.rewrittenLaunchAtWithCast [] plan env σTaken
      (singleThread k25Args) [] k25BranchBody []
    let prog := L.program k25Args.threadAgent
    L.start k25Args.threadAgent = some k25TakenStart ∧
    (prog.segment k25TakenStart).run σTaken = some σTaken ∧
    nextStoreInfo (prog.next k25TakenStart σTaken) =
      some (k25Args.threadAgent, .access .store flagAddr (.atomic .sys .release),
        MemCell.of .int 1, some []) := by
  have hprog := CastRewrite.rewrittenLaunchAtWithCast_program (dtypeAliases := [])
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
    let L := CastRewrite.rewrittenLaunchAtWithCast [] plan env σUntaken
      (singleThread k25Args) [] k25BranchBody []
    let prog := L.program k25Args.threadAgent
    L.start k25Args.threadAgent = some k25UntakenStart ∧
    (prog.segment k25UntakenStart).run σUntaken = some σUntaken ∧
    isFinish (prog.next k25UntakenStart σUntaken) = Bool.true := by
  have hprog := CastRewrite.rewrittenLaunchAtWithCast_program (dtypeAliases := [])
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
    let L := CastRewrite.unrollThreadLaunchLibWithCast [] env σTaken
      (singleThread k25Args) k25BranchBody [] none lib
    L.start k25Args.threadAgent = some k25TakenStart ∧
    ((L.program k25Args.threadAgent).segment k25TakenStart).run σTaken = some σTaken ∧
    nextStoreInfo ((L.program k25Args.threadAgent).next k25TakenStart σTaken) =
      some (k25Args.threadAgent, .access .store flagAddr (.atomic .sys .release),
        MemCell.of .int 1, some []) := by
  dsimp only
  have hstart : (CastRewrite.unrollThreadLaunchLibWithCast [] env σTaken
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
  have hprog : (CastRewrite.unrollThreadLaunchLibWithCast [] env σTaken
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
    let L := CastRewrite.unrollThreadLaunchLibWithCast [] env σUntaken
      (singleThread k25Args) k25BranchBody [] none lib
    L.start k25Args.threadAgent = some k25UntakenStart ∧
    ((L.program k25Args.threadAgent).segment k25UntakenStart).run σUntaken = some σUntaken ∧
    isFinish ((L.program k25Args.threadAgent).next k25UntakenStart σUntaken) = Bool.true := by
  dsimp only
  have hstart : (CastRewrite.unrollThreadLaunchLibWithCast [] env σUntaken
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
  have hprog : (CastRewrite.unrollThreadLaunchLibWithCast [] env σUntaken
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

/-! ## 6. Cast-free identity, `FootprintSound`, and `program_frame` witnesses -/

private def castFreeBody : List Statement := [stFlag]

/-- Cast-free bodies are definitionally unchanged on `rewrittenLaunchAtWithCast`. -/
theorem castFree_rewrittenLaunchAt_eq (aliases : List (Name × String)) (plan : Ops.FillPlan)
    (env : Launch Unit) (σ : DistState) (threads : Agent → Option ScaleArgs)
    (outer signals : List Name) :
    CastRewrite.rewrittenLaunchAtWithCast aliases plan env σ threads outer castFreeBody signals =
      Nested.rewrittenLaunchAt plan env σ threads outer castFreeBody signals :=
  CastRewrite.rewrittenLaunchAtWithCast_of_not_hasCast (by decide +kernel)

/-- Cast-free bodies are definitionally unchanged on `unrollThreadLaunchLibWithCast`. -/
theorem castFree_unrollThreadLaunchLib_eq (aliases : List (Name × String))
    (env : Launch Unit) (σ : DistState) (threads : Agent → Option ScaleArgs)
    (signals : List Name) (lib : ScaleArgs → Ops.Library) :
    CastRewrite.unrollThreadLaunchLibWithCast aliases env σ threads castFreeBody signals none lib =
      Unroll.threadLaunchLib env σ threads castFreeBody signals none lib :=
  CastRewrite.unrollThreadLaunchLibWithCast_of_not_hasCast (by decide +kernel)

/-- Cast-free bodies are definitionally unchanged on `unrollThreadLaunchWithCast`. -/
theorem castFree_unrollThreadLaunch_eq (aliases : List (Name × String))
    (env : Launch Unit) (σ : DistState) (threads : Agent → Option ScaleArgs)
    (signals : List Name) :
    CastRewrite.unrollThreadLaunchWithCast aliases env σ threads castFreeBody signals =
      Unroll.threadLaunch env σ threads castFreeBody signals :=
  CastRewrite.unrollThreadLaunchWithCast_of_not_hasCast (by decide +kernel)

/-- Concrete `FootprintSound` witness for `rewrittenLaunchAtWithCast` on `k25BranchBody`. -/
theorem k25_rewrittenLaunchAtWithCast_footprintSound (plan : Ops.FillPlan) (env : Launch Unit)
    (actor : Agent) (pc : Except String Cursor)
    (hs : ∀ a p, singleThread k25Args actor = some a → pc = .ok p →
      Expr.Scoped a.threadAgent p.names) :
    (((CastRewrite.rewrittenLaunchAtWithCast [] plan env σTaken
      (singleThread k25Args) [] k25BranchBody []).program actor).segment pc).FootprintSound :=
  CastRewrite.rewrittenLaunchAtWithCast_footprints k25BranchRewritten_launchBody actor pc hs

/-- Concrete `FootprintSound` witness for `unrollThreadLaunchLibWithCast` on `k25BranchBody`. -/
theorem k25_unrollThreadLaunchLibWithCast_footprintSound (plan : Ops.FillPlan) (env : Launch Unit)
    (pc : Except String Cursor)
    (hs : ∀ p, pc = .ok p → Expr.Scoped k25Args.threadAgent p.names) :
    (((CastRewrite.unrollThreadLaunchLibWithCast [] env σTaken (singleThread k25Args)
      k25BranchBody [] none
      (fun a => Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding
        plan)).program k25Args.threadAgent).segment pc).FootprintSound :=
  CastRewrite.unrollThreadLaunchLibWithCast_sound_lib (by simp [singleThread])
    (contractsSoundAt_threadLibraryAt k25Args.worker plan) hs

/-- Concrete `program_frame` witness on `rewrittenLaunchAtWithCast` for `k25BranchBody`. -/
theorem k25_rewrittenLaunchAtWithCast_frame (plan : Ops.FillPlan) (env : Launch Unit)
    {p : Cursor} (hs : Expr.Scoped k25Args.threadAgent p.names) {σ₁ τ σ' : DistState}
    (hrun : (((CastRewrite.rewrittenLaunchAtWithCast [] plan env σTaken
        (singleThread k25Args) [] k25BranchBody []).program
        k25Args.threadAgent).segment (.ok p)).run σ₁ = some σ')
    (hag : DistState.AgreesOn
      ((((CastRewrite.rewrittenLaunchAtWithCast [] plan env σTaken
          (singleThread k25Args) [] k25BranchBody []).program
          k25Args.threadAgent).segment (.ok p)).reads σ₁) σ₁ τ)
    (hl : DistState.SameLocal k25Args.threadAgent σ₁ τ) :
    (∀ q, q ∉ (((CastRewrite.rewrittenLaunchAtWithCast [] plan env σTaken
        (singleThread k25Args) [] k25BranchBody []).program
        k25Args.threadAgent).segment (.ok p)).writes σ₁ → σ'.cell q = σ₁.cell q) ∧
    ((CastRewrite.rewrittenLaunchAtWithCast [] plan env σTaken
        (singleThread k25Args) [] k25BranchBody []).program
        k25Args.threadAgent).next (.ok p) τ =
      ((CastRewrite.rewrittenLaunchAtWithCast [] plan env σTaken
          (singleThread k25Args) [] k25BranchBody []).program
          k25Args.threadAgent).next (.ok p) σ₁ := by
  have hf := CastRewrite.rewrittenLaunchAtWithCast_program_frame k25BranchRewritten_launchBody
    (by simp [singleThread]) hs hrun hag hl
  exact ⟨hf.1, hf.2.2.2.2⟩

/-! ## 7. Axiom & trust-assumption audits -/

#axiomsClean CastRewrite.rewriteCastV_of_not_hasCast
#axiomsClean CastRewrite.rewriteCastL_of_not_hasCast
#axiomsClean CastRewrite.rewriteCastV_unsupported_unchanged
#axiomsClean CastRewrite.eval_castFloat32_fp16
#axiomsClean CastRewrite.eval_castFloat32_bf16
#axiomsClean CastRewrite.eval_castFloat32_fp32
#axiomsClean CastRewrite.eval_castFloat32_int
#axiomsClean CastRewrite.eval_castFloat32_int64
#axiomsClean CastRewrite.eval_castFloat32_bool_error
#axiomsClean CastRewrite.eval_castFloat32_noFloats_error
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
#axiomsClean d45_cast_fp16_triv
#axiomsClean d45_cast_bf16_triv
#axiomsClean mixed_fp16_cast_bf16_succeeds
#axiomsClean capCastFloat32_bf16_triv
#axiomsClean neg_castInt32_bf16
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
info: Trust assumptions used by CastRewrite.eval_castFloat32_bf16:
  none
-/
#guard_msgs in #print_trust_assumptions CastRewrite.eval_castFloat32_bf16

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

/--
info: Trust assumptions used by d45_cast_bf16_triv:
  none
-/
#guard_msgs in #print_trust_assumptions d45_cast_bf16_triv

end TileScaleCastRewriteTests
