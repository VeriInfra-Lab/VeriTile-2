import VeriTile.TileLang.Scale.CastRewrite
import VeriTile.TileLang.Scale.WalkFacts
import VeriTile.TileLang.Ops.GemmSupportConservative
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions
import bench.tilelang.moe.moe_reduce_rs.References.D4Gather
import bench.tilelang.moe.moe_reduce_ar.References.D5Gather

/-! UNSIGNED (#2596). C3b: Verbatim D4 (`moe_reduce_rs`) and D5 (`moe_reduce_ar`) scalar-cast
coverage on top of landed `#3118` `CastRewrite`.

Imports both pinned `#2582` verbatim quotations `D4Gather.program` and `D5Gather.program` directly
(with zero hand-copied guards), extracts their exact `if tx == 0:` synchronization sub-bodies:
```python
old_cnt = atom_add(gemm_counter[group_id], 1, scope="gpu", sem="acq_rel");
if T.cast(old_cnt, "int32") == tiles_per_group - 1: {
  T.st(gemm_done_flag[group_id], 1, scope="gpu", sem="release");
  T.st(gemm_counter[group_id], 0, scope="gpu", sem="relaxed")
}
```
Execution scope: the extracted `if tx == 0:` synchronization sub-body (taken verbatim from the
pinned `D4Gather.program` and `D5Gather.program` by `rfl`, with `qualifyAtomAddL` normalizing only
the documented `#2582` unqualified `atom_add` alias) is executed on **one thread, one rank,
`grid = [1]`**, behind the **hand-written prefix `gatherPrefix` (`group_id = 0; tiles_per_group = 4`)**,
with D4 through frozen `Nested.program` from `initialCursor` (no launch constructor) and D5 through
`CastRewrite.rewrittenLaunchAtWithCast` (without executing the GEMM pipeline, `T.sync_threads()`,
or kernel `tx` binding).

Proves:
1. **Direct verbatim AST extraction (`d4_verbatim_sync_body_eq`, `d5_verbatim_sync_body_eq`,
   `d4_d5_verbatim_sync_body_eq`):** syntactic equality (`rfl`) between the `if tx == 0:`
   sub-statements of `D4Gather.program` / `D5Gather.program` and the extracted synchronization
   sequence.
2. **Parametric / symbolic guard theorem (`eval_d4d5_castGuard_parametric`,
   `eval_d4d5_castGuard_after_atomCut_step`):** for arbitrary `1 ≤ tiles_per_group < 2^31` and
   `old < 2^31`, the `CastRewrite`-lowered `D4Gather`/`D5Gather` guard
   `T.cast(old_cnt, "int32") == tiles_per_group - 1` evaluates to
   `.ok (.boolean (decide (old = tiles_per_group - 1)))` via `CastRewrite.eval_castInt32_int`.
3. **Extracted `D4Gather` sync sub-body through `CastRewrite.rewriteCastL` + frozen
   `Nested.program` from `initialCursor` (no launch constructor; one thread, one rank,
   `grid = [1]`, behind `gatherPrefix` with `group_id = 0; tiles_per_group = 4`, both arms):**
   - Last arriver (`old_cnt = tiles_per_group - 1`): step 1 runs `gatherPrefix` and emits
     `T.atom_add` (exact `"gpu"` / `"acq_rel"` on `gemm_counter[group_id]` with verbatim `"uint32"`
     / `.nat` dtype), frozen `Cursor.atomCut` binds `old_cnt := .integer (tiles_per_group - 1)`;
     step 2 evaluates the `CastRewrite`-lowered guard to `true` and emits the exact `"gpu"` /
     `"release"` store of `1` to `gemm_done_flag[group_id]`.
   - Non-last arriver (`old_cnt < tiles_per_group - 1`): takes the empty `no` arm and reaches
     `.finish` with no store emitted.
4. **Extracted `D5Gather` sync sub-body through `CastRewrite.rewrittenLaunchAtWithCast`
   (one thread, one rank, `grid = [1]`, behind `gatherPrefix` with `group_id = 0;
   tiles_per_group = 4`; both arms, full 3-step counting-view `int32` counter completion, plus
   concrete `FootprintSound` and `program_frame` witnesses; does not execute the GEMM pipeline,
   `T.sync_threads()`, or kernel `tx` binding).**
5. **Exact `2^31 - 1` vs `2^31` signed `int32` boundary and fail-closed negative controls (exact
   error strings):**
   - Without `CastRewrite`: verbatim `D4Gather`/`D5Gather` guard fails closed in frozen `Expr.eval`
     with `"unsupported scalar expression"`, and raw `Nested.rewrittenLaunchAt` fails closed at
     step 2 (`run σ = none`).
   - Upper-half `uint32` `old = 2^31` (`2147483648`) and `2^32 - 1` (`4294967295`): frozen
     `Cursor.atomCut` fails closed with `"atom_add result outside signed int32"` before `old_cnt`
     is bound (`neg_d5_atomCut_upper_half_uint32`, `neg_cursor_atomCut_upper_half_direct`), and
     direct `CastRewrite`-lowered guard evaluation also fails closed with `"signed int32 overflow"`
     (`neg_d4d5_castGuard_upper_half_overflow`).
   - Maximum signed `int32` `old = 2^31 - 1` (`2147483647`): accepted by frozen `Cursor.atomCut`
     in the `CastRewrite.rewrittenLaunchAtWithCast` D5 fragment (binding
     `old_cnt := .integer 2147483647`, guard `false`, reaching `.finish` with no store emitted:
     `d5_atomCut_max_signed_int32_admitted`), and accepted by direct `CastRewrite`-lowered guard
     evaluation (`false` at `tiles_per_group = 4`, `true` at `tiles_per_group = 2^31`:
     `eval_d4d5_castGuard_max_signed_int32_admitted`).
   - Arithmetic outside comparison (`T.cast(old_cnt, "int32") + 1`): stays untouched by
     `CastRewrite.rewriteCastV` and fails closed with `"unsupported scalar expression"`.
6. **Honest frozen-executor boundaries documented and proved:**
   - The `#2582` projected alias `atom_add` (unqualified, vs `T.atom_add`) is accepted by
     `Cursor.site` and `Cursor.resolveCut`, while frozen `Cursor.atomCut` matches only
     `.assign (.variable n) (.call `T.atom_add _)` (`neg_raw_unqualified_atom_add_boundary`).
     `qualifyAtomAddL` normalizes only that `#2582` callee alias (documented in `References.lean`),
     leaving the entire `if T.cast(old_cnt, "int32") == tiles_per_group - 1: ...` statement
     syntactically identical to `D4Gather.program` and `D5Gather.program`.
   - On verbatim `.nat` (`"uint32"`) `gemm_counter`, step 3 (`T.st(gemm_counter[group_id], 0, ...)`)
     reaches frozen `Cursor.memCell`, which refuses `.nat` cells with `"expected one int32 cell"`
     (`d4_counter_reset_nat_boundary`). Under the counting-view `int32` counter representation,
     all three steps execute through `.finish` (`d5_full_three_step_int32_counter_launch`).

Status: UNSIGNED (#2596). Complete proofs audited with `#axiomsClean` and
`#print_trust_assumptions` = `none`. -/

namespace VeriTile.Bench.TileScale.MoeReduceAR.GeneratedGatherCast

open Lean VeriTile.Dist VeriTile.Triton VeriTile.TileLang VeriTile.TileLang.Exec
open VeriTile.TileLang.Scale
open VeriTile.Bench.References

/-! ## 1. Verbatim AST extraction from `D4Gather.program` and `D5Gather.program` -/

/-- UNSIGNED (#2596). Extract the inner body of the `if tx == 0:` branch inside a kernel body. -/
def findTx0BranchBody? : List Statement → Option (List Statement)
  | [] => none
  | .branch (.binary .eq (.ident `tx) (.integer 0)) yes [] :: _ => some yes
  | _ :: ss => findTx0BranchBody? ss

/-- UNSIGNED (#2596). Extract the `if tx == 0:` synchronization statement list directly from a
TileScale factory `Program` containing a `with T.Kernel(...)` body. -/
def extractTx0SyncBody? (p : Program) : Option (List Statement) :=
  match p.definition with
  | .factory _ _ primFunc _ =>
    match primFunc.body with
    | [.kernel _ _ kbody] => findTx0BranchBody? kbody
    | _ => none
  | .direct _ => none

/-- UNSIGNED (#2596). Verbatim `if tx == 0:` sync body extracted from `D4Gather.program`. -/
def d4SyncBody : List Statement :=
  (extractTx0SyncBody? D4Gather.program).getD []

/-- UNSIGNED (#2596). Verbatim `if tx == 0:` sync body extracted from `D5Gather.program`. -/
def d5SyncBody : List Statement :=
  (extractTx0SyncBody? D5Gather.program).getD []

/-- UNSIGNED (#2596). Exact verbatim `old_cnt = atom_add(...)` statement from `D4Gather`/`D5Gather`. -/
def verbatimAtomAddStmt : Statement :=
  .assign (.variable `old_cnt)
    (.call `atom_add
      [.pos (.index `gemm_counter [.atIndex (.ident `group_id)]),
       .pos (.integer 1),
       .keyword `scope (.string "gpu"),
       .keyword `sem (.string "acq_rel")])

/-- UNSIGNED (#2596). Exact verbatim scalar cast `T.cast(old_cnt, "int32")` from `D4Gather`/`D5Gather`. -/
def verbatimCastExpr : Value :=
  .call `T.cast [.pos (.ident `old_cnt), .pos (.string "int32")]

/-- UNSIGNED (#2596). Exact verbatim guard `T.cast(old_cnt, "int32") == tiles_per_group - 1`
from `D4Gather`/`D5Gather`. -/
def verbatimCastGuard : Value :=
  .binary .eq verbatimCastExpr (.binary .sub (.ident `tiles_per_group) (.integer 1))

/-- UNSIGNED (#2596). Exact verbatim release store `T.st(gemm_done_flag[group_id], 1, scope="gpu", sem="release")`. -/
def verbatimDoneFlagSt : Statement :=
  .invoke `T.st
    [.pos (.index `gemm_done_flag [.atIndex (.ident `group_id)]),
     .pos (.integer 1),
     .keyword `scope (.string "gpu"),
     .keyword `sem (.string "release")]

/-- UNSIGNED (#2596). Exact verbatim relaxed reset store `T.st(gemm_counter[group_id], 0, scope="gpu", sem="relaxed")`. -/
def verbatimCounterResetSt : Statement :=
  .invoke `T.st
    [.pos (.index `gemm_counter [.atIndex (.ident `group_id)]),
     .pos (.integer 0),
     .keyword `scope (.string "gpu"),
     .keyword `sem (.string "relaxed")]

/-- UNSIGNED (#2596). Exact verbatim guarded branch from `D4Gather`/`D5Gather`. -/
def verbatimCastBranchStmt : Statement :=
  .branch verbatimCastGuard [verbatimDoneFlagSt, verbatimCounterResetSt] []

/-- UNSIGNED (#2596). Syntactic equality between `D4Gather.program`'s `if tx == 0:` body and
`[verbatimAtomAddStmt, verbatimCastBranchStmt]`. -/
theorem d4_verbatim_sync_body_eq :
    extractTx0SyncBody? D4Gather.program = some [verbatimAtomAddStmt, verbatimCastBranchStmt] :=
  rfl

/-- UNSIGNED (#2596). Syntactic equality between `D5Gather.program`'s `if tx == 0:` body and
`[verbatimAtomAddStmt, verbatimCastBranchStmt]`. -/
theorem d5_verbatim_sync_body_eq :
    extractTx0SyncBody? D5Gather.program = some [verbatimAtomAddStmt, verbatimCastBranchStmt] :=
  rfl

/-- UNSIGNED (#2596). `D4Gather.program` and `D5Gather.program` share the exact same verbatim
`if tx == 0:` sync body. -/
theorem d4_d5_verbatim_sync_body_eq : d4SyncBody = d5SyncBody :=
  rfl

/-- UNSIGNED (#2596). The second statement of `D4Gather.program`'s `if tx == 0:` body is
syntactically `verbatimCastBranchStmt`. -/
theorem d4_verbatim_cast_branch_eq : d4SyncBody[1]? = some verbatimCastBranchStmt :=
  rfl

/-- UNSIGNED (#2596). The second statement of `D5Gather.program`'s `if tx == 0:` body is
syntactically `verbatimCastBranchStmt`. -/
theorem d5_verbatim_cast_branch_eq : d5SyncBody[1]? = some verbatimCastBranchStmt :=
  rfl

/-- UNSIGNED (#2596). Qualify only the `#2582` projected `atom_add` alias to `T.atom_add`
(as documented in `References.lean`), leaving every other statement — including the entire
`if T.cast(old_cnt, "int32") == tiles_per_group - 1:` branch — untouched. -/
def qualifyAtomAddS : Statement → Statement
  | .assign dst (.call `atom_add args) => .assign dst (.call `T.atom_add args)
  | s => s

/-- UNSIGNED (#2596). Statement-list lifting of `qualifyAtomAddS`. -/
def qualifyAtomAddL (ss : List Statement) : List Statement :=
  ss.map qualifyAtomAddS

/-- UNSIGNED (#2596). `qualifyAtomAddS` is the syntactic identity on `verbatimCastBranchStmt`. -/
theorem qualifyAtomAddS_castBranch_id :
    qualifyAtomAddS verbatimCastBranchStmt = verbatimCastBranchStmt :=
  rfl

/-- UNSIGNED (#2596). Qualified `old_cnt = T.atom_add(...)` obtained directly from `verbatimAtomAddStmt`. -/
def qualifiedAtomAddStmt : Statement :=
  qualifyAtomAddS verbatimAtomAddStmt

/-- UNSIGNED (#2596). Executable D4 sync body derived directly from `D4Gather.program`. -/
def d4ExecBody : List Statement :=
  qualifyAtomAddL d4SyncBody

/-- UNSIGNED (#2596). Executable D5 sync body derived directly from `D5Gather.program`. -/
def d5ExecBody : List Statement :=
  qualifyAtomAddL d5SyncBody

/-- UNSIGNED (#2596). `CastRewrite.rewriteCastV` lowers `verbatimCastGuard` to
`castInt32Expr old_cnt == tiles_per_group - 1`. -/
theorem rewriteCastV_verbatimCastGuard :
    CastRewrite.rewriteCastV verbatimCastGuard =
      .binary .eq (CastRewrite.castInt32Expr (.ident `old_cnt))
        (.binary .sub (.ident `tiles_per_group) (.integer 1)) := by
  simp [verbatimCastGuard, verbatimCastExpr, CastRewrite.rewriteCastV, CastRewrite.rewriteCastArgs,
    CastRewrite.isComparisonOp, CastRewrite.rewriteDirectInt32, CastRewrite.extractCast?,
    CastRewrite.targetDType?, CastRewrite.targetDTypeOfString]

/-- UNSIGNED (#2596). `CastRewrite.rewriteCastL` on `d4ExecBody` lowers only the verbatim
`T.cast(old_cnt, "int32")` comparison operand and leaves `T.atom_add` and both `T.st` stores intact. -/
theorem d4_castRewrite_eq :
    CastRewrite.rewriteCastL d4ExecBody =
      [qualifiedAtomAddStmt,
       .branch (.binary .eq (CastRewrite.castInt32Expr (.ident `old_cnt))
                  (.binary .sub (.ident `tiles_per_group) (.integer 1)))
         [verbatimDoneFlagSt, verbatimCounterResetSt] []] := by
  simp [d4ExecBody, d4SyncBody, d4_verbatim_sync_body_eq, qualifyAtomAddL, qualifiedAtomAddStmt,
    qualifyAtomAddS, verbatimAtomAddStmt, verbatimCastBranchStmt, verbatimCastGuard,
    verbatimCastExpr, verbatimDoneFlagSt, verbatimCounterResetSt,
    CastRewrite.rewriteCastL, CastRewrite.rewriteCastS, CastRewrite.rewriteCastPlace,
    CastRewrite.rewriteCastV, CastRewrite.rewriteCastArgs, CastRewrite.rewriteCastIdx,
    CastRewrite.isComparisonOp, CastRewrite.rewriteDirectInt32, CastRewrite.extractCast?,
    CastRewrite.targetDType?, CastRewrite.targetDTypeOfString]

/-- UNSIGNED (#2596). `CastRewrite.rewriteCastL` on `d5ExecBody` yields the identical lowered stream. -/
theorem d5_castRewrite_eq :
    CastRewrite.rewriteCastL d5ExecBody =
      [qualifiedAtomAddStmt,
       .branch (.binary .eq (CastRewrite.castInt32Expr (.ident `old_cnt))
                  (.binary .sub (.ident `tiles_per_group) (.integer 1)))
         [verbatimDoneFlagSt, verbatimCounterResetSt] []] := by
  simpa [d5ExecBody, d4_d5_verbatim_sync_body_eq] using d4_castRewrite_eq

/-! ## 2. Parametric / symbolic guard semantics (arbitrary `tiles_per_group` and `old`) -/

private theorem eval_sub_one_nat {f : Expr.Frame} {x : Value} {n : Nat}
    (hx : Expr.eval f x = .ok (.integer n)) (hlo : 1 ≤ n) (hhi : n < 2 ^ 31) :
    Expr.eval f (.binary .sub x (.integer 1)) = .ok (.integer ((n - 1 : Nat) : Int)) := by
  have hstep : Expr.eval f (.binary .sub x (.integer 1)) =
      if -(2 ^ 31 : Int) ≤ (n : Int) - 1 && (n : Int) - 1 < 2 ^ 31 then
        .ok (.integer ((n : Int) - 1))
      else .error "signed int32 overflow" := by
    rw [Expr.eval]
    · rw [hx]
      with_unfolding_all rfl
    all_goals intro h; cases h
  rw [hstep]
  have h1 : -(2 ^ 31 : Int) ≤ (n : Int) - 1 := by omega
  have h2 : (n : Int) - 1 < 2 ^ 31 := by omega
  have hcast : ((n : Int) - 1) = ((n - 1 : Nat) : Int) := by omega
  rw [decide_eq_true h1, decide_eq_true h2]
  simp only [Bool.and_self, ↓reduceIte, hcast]

private theorem eval_eq_int_int {f : Expr.Frame} {a b : Value} {ia ib : Int}
    (ha : Expr.eval f a = .ok (.integer ia)) (hb : Expr.eval f b = .ok (.integer ib)) :
    Expr.eval f (.binary .eq a b) = .ok (.boolean (decide (ia = ib))) := by
  rw [Expr.eval]
  · rw [ha, hb]
    with_unfolding_all rfl
  all_goals intro h; cases h

/-- UNSIGNED (#2596). **Parametric guard theorem** for verbatim `D4Gather` / `D5Gather`:
for arbitrary `tiles_per_group : Nat` (`1 ≤ tiles_per_group < 2^31`) and `old : Nat` (`old < 2^31`),
the `CastRewrite`-lowered `T.cast(old_cnt, "int32") == tiles_per_group - 1` guard evaluates to
`.ok (.boolean (decide (old = tiles_per_group - 1)))`. -/
theorem eval_d4d5_castGuard_parametric {f : Expr.Frame} {tiles_per_group old : Nat}
    (htlo : 1 ≤ tiles_per_group) (hthi : tiles_per_group < 2 ^ 31) (hold : old < 2 ^ 31)
    (hOld : Expr.eval f (.ident `old_cnt) = .ok (.integer old))
    (hTiles : Expr.eval f (.ident `tiles_per_group) = .ok (.integer tiles_per_group)) :
    Expr.eval f (CastRewrite.rewriteCastV verbatimCastGuard) =
      .ok (.boolean (decide (old = tiles_per_group - 1))) := by
  rw [rewriteCastV_verbatimCastGuard]
  have hcast : Expr.eval f (CastRewrite.castInt32Expr (.ident `old_cnt)) = .ok (.integer old) :=
    CastRewrite.eval_castInt32_int hOld (by omega) (by omega)
  have hsub : Expr.eval f (.binary .sub (.ident `tiles_per_group) (.integer 1)) =
      .ok (.integer ((tiles_per_group - 1 : Nat) : Int)) :=
    eval_sub_one_nat hTiles htlo hthi
  rw [eval_eq_int_int hcast hsub]
  have hdec : decide ((old : Int) = ((tiles_per_group - 1 : Nat) : Int)) =
      decide (old = tiles_per_group - 1) := by
    by_cases h : old = tiles_per_group - 1
    · subst h; simp
    · have h' : (old : Int) ≠ ((tiles_per_group - 1 : Nat) : Int) := by omega
      simp [h, h']
  rw [hdec]

/-- UNSIGNED (#2596). Parametric last-arriver corollary (`old = tiles_per_group - 1` -> `true`). -/
theorem eval_d4d5_castGuard_last_arriver {f : Expr.Frame} {tiles_per_group : Nat}
    (htlo : 1 ≤ tiles_per_group) (hthi : tiles_per_group < 2 ^ 31)
    (hOld : Expr.eval f (.ident `old_cnt) = .ok (.integer (tiles_per_group - 1 : Nat)))
    (hTiles : Expr.eval f (.ident `tiles_per_group) = .ok (.integer tiles_per_group)) :
    Expr.eval f (CastRewrite.rewriteCastV verbatimCastGuard) = .ok (.boolean Bool.true) := by
  have h := eval_d4d5_castGuard_parametric htlo hthi (by omega) hOld hTiles
  simpa using h

/-- UNSIGNED (#2596). Parametric non-last-arriver corollary (`old < tiles_per_group - 1` -> `false`). -/
theorem eval_d4d5_castGuard_non_last_arriver {f : Expr.Frame} {tiles_per_group old : Nat}
    (htlo : 1 ≤ tiles_per_group) (hthi : tiles_per_group < 2 ^ 31) (hNotLast : old < tiles_per_group - 1)
    (hOld : Expr.eval f (.ident `old_cnt) = .ok (.integer old))
    (hTiles : Expr.eval f (.ident `tiles_per_group) = .ok (.integer tiles_per_group)) :
    Expr.eval f (CastRewrite.rewriteCastV verbatimCastGuard) = .ok (.boolean Bool.false) := by
  have h := eval_d4d5_castGuard_parametric htlo hthi (by omega) hOld hTiles
  have hne : old ≠ tiles_per_group - 1 := by omega
  simpa [hne] using h

/-- UNSIGNED (#2596). Parametric scalar-assignment -> `CastRewrite` composition: given an
`Expr.step` premise binding `old_cnt := .integer old.toNat` (matching the scalar assignment form,
without invoking `Cursor.atomCut` directly) in a frame where `tiles_per_group` is bound to
`tiles_per_group`, the rewritten verbatim `D4Gather`/`D5Gather` guard evaluates to
`.ok (.boolean (decide (old.toNat = tiles_per_group - 1)))`. -/
theorem eval_d4d5_castGuard_after_atomCut_step {f f' : Expr.Frame} {tiles_per_group : Nat}
    {old : BitVec 32}
    (htlo : 1 ≤ tiles_per_group) (hthi : tiles_per_group < 2 ^ 31) (hold : old.toNat < 2 ^ 31)
    (hTiles : f.names.lookup `tiles_per_group = some (.integer tiles_per_group))
    (hStep : Expr.step f (.assign (.variable `old_cnt) (.integer old.toNat)) = .ok f') :
    Expr.eval f' (CastRewrite.rewriteCastV verbatimCastGuard) =
      .ok (.boolean (decide (old.toNat = tiles_per_group - 1))) := by
  have hctx : Worker :=
    { mode := .tileScale, rounding := .triv, support := Ops.supportConservative,
      allocs := [], cta := ⟨0, [0]⟩, consts := [], storage := fun _ => "", thread := none }
  have hOldLk : f'.names.lookup `old_cnt = some (.integer old.toNat) :=
    stmtFx_assign_integer (ctx := hctx) (lib := Ops.libraryAt hctx.mode hctx.support hctx.rounding)
      hStep
  have hTilesLk : f'.names.lookup `tiles_per_group = some (.integer tiles_per_group) := by
    have hnf := step_names hStep
    rw [hnf.lookup (by simp [Macro.rebinds, Params.placeCoords, Params.valueCoords]), hTiles]
  have hOldEval : Expr.eval f' (.ident `old_cnt) = .ok (.integer old.toNat) := by
    rw [Expr.eval, hOldLk]
    rfl
  have hTilesEval : Expr.eval f' (.ident `tiles_per_group) = .ok (.integer tiles_per_group) := by
    rw [Expr.eval, hTilesLk]
    rfl
  exact eval_d4d5_castGuard_parametric htlo hthi hold hOldEval hTilesEval

/-! ## 3. Single-thread fragment execution of extracted D4/D5 sync sub-body behind `gatherPrefix` -/

private def cta0 : Cta := ⟨0, [0]⟩
private def counterAddr : Addr := ⟨.global 0, ⟨"gemm_counter"⟩, 0⟩
private def flagAddr : Addr := ⟨.global 0, ⟨"gemm_done_flag"⟩, 0⟩

/-- Verbatim `"uint32"` (`TileDType.nat`) counter tensor, matching `D4Gather`/`D5Gather`. -/
private def counterRegionNat : Expr.Scalar :=
  .region { base := counterAddr, axes := Expr.denseAxes [1], dtype := .nat, int64 := Bool.false }

/-- Counting-view `"int32"` (`TileDType.int`) counter tensor, allowing step 3 `T.st` reset. -/
private def counterRegionInt : Expr.Scalar :=
  .region { base := counterAddr, axes := Expr.denseAxes [1], dtype := .int, int64 := Bool.false }

/-- Verbatim `"int32"` (`TileDType.int`) done-flag tensor, matching `D4Gather`/`D5Gather`. -/
private def flagRegionInt : Expr.Scalar :=
  .region { base := flagAddr, axes := Expr.denseAxes [1], dtype := .int, int64 := Bool.false }

/-- Primary `ScaleArgs` matching verbatim `D4Gather` / `D5Gather` dtypes (`gemm_counter : uint32`,
`gemm_done_flag : int32`, `threads = 128`, `tx = 0`, `pid` binder). -/
private def gatherArgs : ScaleArgs :=
  { rank := 0
    numRanks := 1
    cta := cta0
    grid := [1]
    binders := [`pid]
    threads := [128, 1, 1]
    threadCoord := [0, 0, 0]
    signalRegion := fun p => if p = flagAddr then some .int32 else none
    tensors := [(`gemm_counter, counterRegionNat), (`gemm_done_flag, flagRegionInt)]
    support := Ops.supportConservative }

/-- Counting-view `int32` counter `ScaleArgs` for the full 3-step trace through counter reset. -/
private def gatherArgsIntCounter : ScaleArgs :=
  { gatherArgs with
    signalRegion := fun p => if p = flagAddr || p = counterAddr then some .int32 else none
    tensors := [(`gemm_counter, counterRegionInt), (`gemm_done_flag, flagRegionInt)] }

#guard gatherArgs.valid
#guard gatherArgsIntCounter.valid

private def singleThread (a : ScaleArgs) : Agent → Option ScaleArgs :=
  fun actor => if actor = a.threadAgent then some a else none

private def gatherSignals : List Name := [`gemm_counter, `gemm_done_flag]

private def gatherPrefix : List Statement :=
  [.assign (.variable `group_id) (.integer 0),
   .assign (.variable `tiles_per_group) (.integer 4)]

/-- Single-thread fragment body for `D4Gather`: hand-written prefix `gatherPrefix`
(`group_id = 0; tiles_per_group = 4`) followed by the verbatim extracted `if tx == 0:` sync
sub-body of `D4Gather.program` (with only the `#2582` unqualified `atom_add` alias normalized to
`T.atom_add`). -/
def d4LaunchBody : List Statement :=
  gatherPrefix ++ d4ExecBody

/-- Single-thread fragment body for `D5Gather`: hand-written prefix `gatherPrefix`
(`group_id = 0; tiles_per_group = 4`) followed by the verbatim extracted `if tx == 0:` sync
sub-body of `D5Gather.program` (with only the `#2582` unqualified `atom_add` alias normalized to
`T.atom_add`). -/
def d5LaunchBody : List Statement :=
  gatherPrefix ++ d5ExecBody

private def gatherRewrittenExpected : List Statement :=
  gatherPrefix ++
    [qualifiedAtomAddStmt,
     .branch (.binary .eq (CastRewrite.castInt32Expr (.ident `old_cnt))
                (.binary .sub (.ident `tiles_per_group) (.integer 1)))
       [verbatimDoneFlagSt, verbatimCounterResetSt] []]

private theorem d4LaunchBody_rewriteCastL :
    CastRewrite.rewriteCastL d4LaunchBody = gatherRewrittenExpected := by
  simp [d4LaunchBody, gatherPrefix, gatherRewrittenExpected, d4_castRewrite_eq,
    CastRewrite.rewriteCastL, CastRewrite.rewriteCastS, CastRewrite.rewriteCastPlace,
    CastRewrite.rewriteCastV]

private theorem d5LaunchBody_rewriteCastL :
    CastRewrite.rewriteCastL d5LaunchBody = gatherRewrittenExpected := by
  simpa [d5LaunchBody, d5ExecBody, d4_d5_verbatim_sync_body_eq] using d4LaunchBody_rewriteCastL

private def σ0 : DistState := DistState.single default

private def d4Start : Except String Cursor :=
  gatherArgs.initialCursor σ0 gatherRewrittenExpected gatherSignals

private def d5Start : Except String Cursor :=
  gatherArgs.initialCursor σ0 gatherRewrittenExpected gatherSignals

private def d5StartIntCounter : Except String Cursor :=
  gatherArgsIntCounter.initialCursor σ0 gatherRewrittenExpected gatherSignals

private def d5RawStart : Except String Cursor :=
  gatherArgs.initialCursor σ0 d5LaunchBody gatherSignals

-- Non-vacuity guards: all initial cursors are `.ok`.
#guard d4Start.isOk
#guard d5Start.isOk
#guard d5StartIntCounter.isOk
#guard d5RawStart.isOk

/-- Extract the emitted agent, event, and updated cell on `old` from a single-event `T.atom_add`
`.emitGroup`. -/
private def atomAddEventInfo (old : MemCell) (n : Next (Except String Cursor)) :
    Option (Agent × Event × MemCell) :=
  match n with
  | .emitGroup ⟨a, e, .update f⟩ [] _ => some (a, e, f old)
  | _ => none

/-- Extract the emitted agent, event, stored cell, and continuation `todo` list from a `T.st`
`.emitGroup`. -/
private def storeStepInfo (n : Next (Except String Cursor)) :
    Option (Agent × Event × MemCell × Option (List Statement)) :=
  match n with
  | .emitGroup ⟨a, e, .store c⟩ [] k => some (a, e, c, (k []).toOption.map (·.todo))
  | _ => none

/-- Extract the continuation cursor from an `.emitGroup` after supplying `res`. -/
private def stepCont (res : List (Option MemCell)) (n : Next (Except String Cursor)) :
    Except String Cursor :=
  match n with
  | .emitGroup _ [] k => k res
  | _ => .error "expected single-event emitGroup"

private def isFinish : Next (Except String Cursor) → Bool
  | .finish => Bool.true
  | _ => Bool.false

/-- Lookup a scalar binding from an `Except String Cursor`. -/
private def cursorLookup (n : Name) : Except String Cursor → Option Expr.Scalar
  | .ok c => c.names.lookup n
  | .error _ => none

/-- Inspect `todo` from an `Except String Cursor`. -/
private def cursorTodo : Except String Cursor → Option (List Statement)
  | .ok c => some c.todo
  | .error _ => none

/-! ### 3a. Extracted `D4Gather` sync sub-body on frozen `Nested.program` from `initialCursor` (no launch constructor; one thread, `gatherPrefix`) -/

/-- UNSIGNED (#2596). **Extracted `D4Gather` sync sub-body, last-arriver arm** through
`CastRewrite.rewriteCastL` + frozen `Nested.program` from `initialCursor` (no launch constructor;
one thread, one rank, `grid = [1]`, behind the hand-written prefix `gatherPrefix`
(`group_id = 0; tiles_per_group = 4`), with verbatim `"uint32"` `gemm_counter` and `"int32"`
`gemm_done_flag`; does not execute the GEMM pipeline, `T.sync_threads()`, or kernel `tx` binding):
- Step 1 runs `gatherPrefix` and emits `T.atom_add` (`.atomic .gpu .acqRel`, `addWord 1`) on
  `gemm_counter[0]`; frozen `Cursor.atomCut` on `old = 3 = tiles_per_group - 1` binds
  `old_cnt := .integer 3`.
- Step 2 evaluates the `CastRewrite`-lowered `T.cast(old_cnt, "int32") == tiles_per_group - 1`
  guard to `true` and emits the exact `.atomic .gpu .release` store of `1` (counting-view
  `MemCell.of .nat 1`) to `gemm_done_flag[0]`, continuing with `[verbatimCounterResetSt]`. -/
theorem d4_last_arriver_nested_end_to_end :
    let body := CastRewrite.rewriteCastL d4LaunchBody
    let pc0 := gatherArgs.initialCursor σ0 body gatherSignals
    let prog := Nested.program gatherArgs.worker gatherArgs.signalRegion
    let next1 := prog.next pc0 σ0
    let pc1 := stepCont [some (MemCell.of .nat 3)] next1
    (prog.segment pc0).run σ0 = some σ0 ∧
    atomAddEventInfo (MemCell.of .nat 3) next1 =
      some (gatherArgs.threadAgent, .access .update counterAddr (.atomic .gpu .acqRel),
        MemCell.of .nat 4) ∧
    cursorLookup `old_cnt pc1 = some (.integer 3) ∧
    cursorTodo pc1 = some [CastRewrite.rewriteCastS verbatimCastBranchStmt] ∧
    (prog.segment pc1).run σ0 = some σ0 ∧
    storeStepInfo (prog.next pc1 σ0) =
      some (gatherArgs.threadAgent, .access .store flagAddr (.atomic .gpu .release),
        MemCell.of .nat 1, some [verbatimCounterResetSt]) := by
  dsimp only
  rw [d4LaunchBody_rewriteCastL]
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩
  · rfl'
  · rfl'
  · rfl'
  · rfl'
  · rfl'
  · rfl'

/-- UNSIGNED (#2596). **Extracted `D4Gather` sync sub-body, non-last-arriver arm** through
`CastRewrite.rewriteCastL` + frozen `Nested.program` from `initialCursor` (no launch constructor;
one thread, one rank, `grid = [1]`, behind `gatherPrefix` (`group_id = 0; tiles_per_group = 4`)):
- Step 1 emits `T.atom_add` on `gemm_counter[0]`; frozen `Cursor.atomCut` on `old = 2 < 3` binds
  `old_cnt := .integer 2`.
- Step 2 evaluates the `CastRewrite`-lowered guard to `false`, takes the empty `no` arm, and
  reaches `.finish` with NO store emitted. -/
theorem d4_non_last_arriver_nested_end_to_end :
    let body := CastRewrite.rewriteCastL d4LaunchBody
    let pc0 := gatherArgs.initialCursor σ0 body gatherSignals
    let prog := Nested.program gatherArgs.worker gatherArgs.signalRegion
    let next1 := prog.next pc0 σ0
    let pc1 := stepCont [some (MemCell.of .nat 2)] next1
    (prog.segment pc0).run σ0 = some σ0 ∧
    cursorLookup `old_cnt pc1 = some (.integer 2) ∧
    (prog.segment pc1).run σ0 = some σ0 ∧
    isFinish (prog.next pc1 σ0) = Bool.true := by
  dsimp only
  rw [d4LaunchBody_rewriteCastL]
  refine ⟨?_, ?_, ?_, ?_⟩
  · rfl'
  · rfl'
  · rfl'
  · rfl'

/-- UNSIGNED (#2596). **Honest frozen-`Cursor.memCell` boundary on step 3 (`T.st` to `"uint32"`
`gemm_counter`):** after step 2 emits `T.st(gemm_done_flag[0], 1, ...)`, frozen `Cursor.resolveCut`
on step 3 `T.st(gemm_counter[0], 0, scope="gpu", sem="relaxed")` fails closed with
`"expected one int32 cell"` when `gemm_counter` retains its verbatim `"uint32"` (`TileDType.nat`)
dtype. -/
theorem d4_counter_reset_nat_boundary :
    let body := CastRewrite.rewriteCastL d4LaunchBody
    let pc0 := gatherArgs.initialCursor σ0 body gatherSignals
    let prog := Nested.program gatherArgs.worker gatherArgs.signalRegion
    let pc1 := stepCont [some (MemCell.of .nat 3)] (prog.next pc0 σ0)
    let pc2 := stepCont [] (prog.next pc1 σ0)
    (match pc2 with
     | .ok q2 => q2.cutAfter gatherArgs.worker gatherArgs.signalRegion (q2.frame σ0)
     | .error e => .error e) =
      .error "expected one int32 cell" := by
  dsimp only
  rw [d4LaunchBody_rewriteCastL]
  rfl'

/-! ### 3b. Extracted `D5Gather` sync sub-body through `CastRewrite.rewrittenLaunchAtWithCast` (one thread, `gatherPrefix`) -/

private theorem gatherRewritten_launchBody :
    Nested.launchBody [] gatherRewrittenExpected = .ok (none, gatherRewrittenExpected) :=
  rfl

private theorem d5LaunchBody_rewritten_launchBody :
    Nested.launchBody [] (CastRewrite.rewriteCastL d5LaunchBody) =
      .ok (none, gatherRewrittenExpected) := by
  rw [d5LaunchBody_rewriteCastL]
  exact gatherRewritten_launchBody

private theorem gatherRewritten_uniform :
    ThreadReturn.uniformCheck gatherRewrittenExpected = .ok () := by
  decide +kernel

private theorem gatherRewritten_preLower_id (a : ScaleArgs) :
    Nested.preLowerBody a gatherRewrittenExpected = .ok gatherRewrittenExpected := by
  apply Nested.preLowerBodyWith_id_of_shadowed [] a (by decide +kernel)
  · have hempty : Nested.arithIdxNamesStmts gatherRewrittenExpected = [] := by decide +kernel
    rw [hempty]
    rfl
  · decide +kernel

private theorem d5Launch_start (plan : Ops.FillPlan) (env : Launch Unit) :
    (CastRewrite.rewrittenLaunchAtWithCast plan env σ0
      (singleThread gatherArgs) [] d5LaunchBody gatherSignals).start gatherArgs.threadAgent =
      some d5Start := by
  have h := CastRewrite.rewrittenLaunchAtWithCast_start_pre
    (plan := plan) (env := env) (σ := σ0)
    (threads := singleThread gatherArgs) (outer := []) (body := d5LaunchBody)
    (signals := gatherSignals) (floats := none) (a := gatherArgs)
    d5LaunchBody_rewritten_launchBody (by simp [singleThread]) gatherRewritten_uniform
  rw [h]
  dsimp only [Nested.entry]
  rw [Nested.generatedStart_none (gatherRewritten_preLower_id gatherArgs)
    (by decide +kernel) (by decide +kernel) (by decide +kernel)]
  rfl

private theorem d5LaunchIntCounter_start (plan : Ops.FillPlan) (env : Launch Unit) :
    (CastRewrite.rewrittenLaunchAtWithCast plan env σ0
      (singleThread gatherArgsIntCounter) [] d5LaunchBody gatherSignals).start
      gatherArgsIntCounter.threadAgent = some d5StartIntCounter := by
  have h := CastRewrite.rewrittenLaunchAtWithCast_start_pre
    (plan := plan) (env := env) (σ := σ0)
    (threads := singleThread gatherArgsIntCounter) (outer := []) (body := d5LaunchBody)
    (signals := gatherSignals) (floats := none) (a := gatherArgsIntCounter)
    d5LaunchBody_rewritten_launchBody (by simp [singleThread]) gatherRewritten_uniform
  rw [h]
  dsimp only [Nested.entry]
  rw [Nested.generatedStart_none (gatherRewritten_preLower_id gatherArgsIntCounter)
    (by decide +kernel) (by decide +kernel) (by decide +kernel)]
  rfl

/-- UNSIGNED (#2596). **Extracted `D5Gather` sync sub-body, last-arriver arm on
`CastRewrite.rewrittenLaunchAtWithCast`** (one thread, one rank, `grid = [1]`, behind the
hand-written prefix `gatherPrefix` (`group_id = 0; tiles_per_group = 4`), with verbatim `"uint32"`
`gemm_counter` + `"int32"` `gemm_done_flag`; does not execute the GEMM pipeline,
`T.sync_threads()`, or kernel `tx` binding):
- Launch starts at `d5Start`.
- Step 1 emits exact `.atomic .gpu .acqRel` `T.atom_add` (`addWord 1`) on `gemm_counter[0]`;
  continuation on `old = 3 = tiles_per_group - 1` binds `old_cnt := .integer 3`.
- Step 2 evaluates the `CastRewrite`-lowered guard to `true` and emits exact `.atomic .gpu .release`
  `T.st` storing `MemCell.of .nat 1` to `gemm_done_flag[0]`, continuing with
  `[verbatimCounterResetSt]`. -/
theorem d5_last_arriver_rewrittenLaunchAtWithCast (plan : Ops.FillPlan) (env : Launch Unit) :
    let L := CastRewrite.rewrittenLaunchAtWithCast plan env σ0
      (singleThread gatherArgs) [] d5LaunchBody gatherSignals
    let prog := L.program gatherArgs.threadAgent
    let next1 := prog.next d5Start σ0
    let pc1 := stepCont [some (MemCell.of .nat 3)] next1
    L.start gatherArgs.threadAgent = some d5Start ∧
    (prog.segment d5Start).run σ0 = some σ0 ∧
    atomAddEventInfo (MemCell.of .nat 3) next1 =
      some (gatherArgs.threadAgent, .access .update counterAddr (.atomic .gpu .acqRel),
        MemCell.of .nat 4) ∧
    cursorLookup `old_cnt pc1 = some (.integer 3) ∧
    (prog.segment pc1).run σ0 = some σ0 ∧
    storeStepInfo (prog.next pc1 σ0) =
      some (gatherArgs.threadAgent, .access .store flagAddr (.atomic .gpu .release),
        MemCell.of .nat 1, some [verbatimCounterResetSt]) := by
  have hprog := CastRewrite.rewrittenLaunchAtWithCast_program
    (plan := plan) (env := env) (σ := σ0)
    (threads := singleThread gatherArgs) (outer := []) (body := d5LaunchBody)
    (signals := gatherSignals) (floats := none) (a := gatherArgs)
    d5LaunchBody_rewritten_launchBody (by simp [singleThread])
  refine ⟨d5Launch_start plan env, ?_, ?_, ?_, ?_, ?_⟩
  · dsimp only; rw [hprog]; dsimp only [Nested.entry]; rfl'
  · dsimp only; rw [hprog]; dsimp only [Nested.entry]; rfl'
  · dsimp only; rw [hprog]; dsimp only [Nested.entry]; rfl'
  · dsimp only; rw [hprog]; dsimp only [Nested.entry]; rfl'
  · dsimp only; rw [hprog]; dsimp only [Nested.entry]; rfl'

/-- UNSIGNED (#2596). **Extracted `D5Gather` sync sub-body, non-last-arriver arm on
`CastRewrite.rewrittenLaunchAtWithCast`** (one thread, one rank, `grid = [1]`, behind
`gatherPrefix` (`group_id = 0; tiles_per_group = 4`)):
- Step 1 emits `T.atom_add` on `gemm_counter[0]`; continuation on `old = 2 < 3` binds
  `old_cnt := .integer 2`.
- Step 2 evaluates the `CastRewrite`-lowered guard to `false`, takes the empty `no` arm, and
  reaches `.finish` with NO store emitted. -/
theorem d5_non_last_arriver_rewrittenLaunchAtWithCast (plan : Ops.FillPlan) (env : Launch Unit) :
    let L := CastRewrite.rewrittenLaunchAtWithCast plan env σ0
      (singleThread gatherArgs) [] d5LaunchBody gatherSignals
    let prog := L.program gatherArgs.threadAgent
    let next1 := prog.next d5Start σ0
    let pc1 := stepCont [some (MemCell.of .nat 2)] next1
    L.start gatherArgs.threadAgent = some d5Start ∧
    (prog.segment d5Start).run σ0 = some σ0 ∧
    cursorLookup `old_cnt pc1 = some (.integer 2) ∧
    (prog.segment pc1).run σ0 = some σ0 ∧
    isFinish (prog.next pc1 σ0) = Bool.true := by
  have hprog := CastRewrite.rewrittenLaunchAtWithCast_program
    (plan := plan) (env := env) (σ := σ0)
    (threads := singleThread gatherArgs) (outer := []) (body := d5LaunchBody)
    (signals := gatherSignals) (floats := none) (a := gatherArgs)
    d5LaunchBody_rewritten_launchBody (by simp [singleThread])
  refine ⟨d5Launch_start plan env, ?_, ?_, ?_, ?_⟩
  · dsimp only; rw [hprog]; dsimp only [Nested.entry]; rfl'
  · dsimp only; rw [hprog]; dsimp only [Nested.entry]; rfl'
  · dsimp only; rw [hprog]; dsimp only [Nested.entry]; rfl'
  · dsimp only; rw [hprog]; dsimp only [Nested.entry]; rfl'

/-- UNSIGNED (#2596). **Full 3-step trace through `.finish` of the extracted `D5Gather` sync
sub-body** on `CastRewrite.rewrittenLaunchAtWithCast` (one thread, one rank, `grid = [1]`, behind
`gatherPrefix` (`group_id = 0; tiles_per_group = 4`)) under the counting-view `int32` counter
representation:
1. Step 1: `T.atom_add(gemm_counter[0], 1, scope="gpu", sem="acq_rel")` (`old = 3`),
2. Step 2: `T.st(gemm_done_flag[0], 1, scope="gpu", sem="release")` (`MemCell.of .nat 1`),
3. Step 3: `T.st(gemm_counter[0], 0, scope="gpu", sem="relaxed")` (`MemCell.of .nat 0`),
4. Step 4: `.finish`. -/
theorem d5_full_three_step_int32_counter_launch (plan : Ops.FillPlan) (env : Launch Unit) :
    let L := CastRewrite.rewrittenLaunchAtWithCast plan env σ0
      (singleThread gatherArgsIntCounter) [] d5LaunchBody gatherSignals
    let prog := L.program gatherArgsIntCounter.threadAgent
    let pc1 := stepCont [some (MemCell.of .nat 3)] (prog.next d5StartIntCounter σ0)
    let pc2 := stepCont [] (prog.next pc1 σ0)
    let pc3 := stepCont [] (prog.next pc2 σ0)
    L.start gatherArgsIntCounter.threadAgent = some d5StartIntCounter ∧
    (prog.segment d5StartIntCounter).run σ0 = some σ0 ∧
    (prog.segment pc1).run σ0 = some σ0 ∧
    storeStepInfo (prog.next pc1 σ0) =
      some (gatherArgsIntCounter.threadAgent, .access .store flagAddr (.atomic .gpu .release),
        MemCell.of .nat 1, some [verbatimCounterResetSt]) ∧
    (prog.segment pc2).run σ0 = some σ0 ∧
    storeStepInfo (prog.next pc2 σ0) =
      some (gatherArgsIntCounter.threadAgent, .access .store counterAddr (.atomic .gpu .relaxed),
        MemCell.of .nat 0, some []) ∧
    (prog.segment pc3).run σ0 = some σ0 ∧
    isFinish (prog.next pc3 σ0) = Bool.true := by
  have hprog := CastRewrite.rewrittenLaunchAtWithCast_program
    (plan := plan) (env := env) (σ := σ0)
    (threads := singleThread gatherArgsIntCounter) (outer := []) (body := d5LaunchBody)
    (signals := gatherSignals) (floats := none) (a := gatherArgsIntCounter)
    d5LaunchBody_rewritten_launchBody (by simp [singleThread])
  refine ⟨d5LaunchIntCounter_start plan env, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · dsimp only; rw [hprog]; dsimp only [Nested.entry]; rfl'
  · dsimp only; rw [hprog]; dsimp only [Nested.entry]; rfl'
  · dsimp only; rw [hprog]; dsimp only [Nested.entry]; rfl'
  · dsimp only; rw [hprog]; dsimp only [Nested.entry]; rfl'
  · dsimp only; rw [hprog]; dsimp only [Nested.entry]; rfl'
  · dsimp only; rw [hprog]; dsimp only [Nested.entry]; rfl'
  · dsimp only; rw [hprog]; dsimp only [Nested.entry]; rfl'

/-- UNSIGNED (#2596). Concrete `FootprintSound` witness for `CastRewrite.rewrittenLaunchAtWithCast`
on the single-thread `D5Gather` sync sub-body fragment (`gatherPrefix ++ d5ExecBody`). -/
theorem d5_rewrittenLaunchAtWithCast_footprintSound (plan : Ops.FillPlan) (env : Launch Unit)
    (actor : Agent) (pc : Except String Cursor)
    (hs : ∀ a p, singleThread gatherArgs actor = some a → pc = .ok p →
      Expr.Scoped a.threadAgent p.names) :
    (((CastRewrite.rewrittenLaunchAtWithCast plan env σ0
      (singleThread gatherArgs) [] d5LaunchBody gatherSignals).program actor).segment
      pc).FootprintSound :=
  CastRewrite.rewrittenLaunchAtWithCast_footprints d5LaunchBody_rewritten_launchBody actor pc hs

/-- UNSIGNED (#2596). Concrete `program_frame` witness for `CastRewrite.rewrittenLaunchAtWithCast`
on the single-thread `D5Gather` sync sub-body fragment (`gatherPrefix ++ d5ExecBody`). -/
theorem d5_rewrittenLaunchAtWithCast_frame (plan : Ops.FillPlan) (env : Launch Unit)
    {p : Cursor} (hs : Expr.Scoped gatherArgs.threadAgent p.names) {σ₁ τ σ' : DistState}
    (hrun : (((CastRewrite.rewrittenLaunchAtWithCast plan env σ0
        (singleThread gatherArgs) [] d5LaunchBody gatherSignals).program
        gatherArgs.threadAgent).segment (.ok p)).run σ₁ = some σ')
    (hag : DistState.AgreesOn
      ((((CastRewrite.rewrittenLaunchAtWithCast plan env σ0
          (singleThread gatherArgs) [] d5LaunchBody gatherSignals).program
          gatherArgs.threadAgent).segment (.ok p)).reads σ₁) σ₁ τ)
    (hl : DistState.SameLocal gatherArgs.threadAgent σ₁ τ) :
    (∀ q, q ∉ (((CastRewrite.rewrittenLaunchAtWithCast plan env σ0
        (singleThread gatherArgs) [] d5LaunchBody gatherSignals).program
        gatherArgs.threadAgent).segment (.ok p)).writes σ₁ → σ'.cell q = σ₁.cell q) ∧
    ((CastRewrite.rewrittenLaunchAtWithCast plan env σ0
        (singleThread gatherArgs) [] d5LaunchBody gatherSignals).program
        gatherArgs.threadAgent).next (.ok p) τ =
      ((CastRewrite.rewrittenLaunchAtWithCast plan env σ0
          (singleThread gatherArgs) [] d5LaunchBody gatherSignals).program
          gatherArgs.threadAgent).next (.ok p) σ₁ := by
  have hf := CastRewrite.rewrittenLaunchAtWithCast_program_frame d5LaunchBody_rewritten_launchBody
    (by simp [singleThread]) hs hrun hag hl
  exact ⟨hf.1, hf.2.2.2.2⟩

/-! ## 4. Exact `2^31 - 1` vs `2^31` boundary and fail-closed negative controls (exact error strings) -/

private def guardFrame (oldVal tilesVal : Int) : Expr.Frame :=
  { names := [(`old_cnt, .integer oldVal), (`tiles_per_group, .integer tilesVal)]
    fixed := []
    memory := σ0
    floats := none }

/-- UNSIGNED (#2596). **Negative control 1a (without `CastRewrite`):** the verbatim `D4Gather` /
`D5Gather` guard `T.cast(old_cnt, "int32") == tiles_per_group - 1` fails closed in frozen
`Expr.eval` with `"unsupported scalar expression"`. -/
theorem neg_d4d5_guard_without_castRewrite (oldVal tilesVal : Int) :
    Expr.eval (guardFrame oldVal tilesVal) verbatimCastGuard =
      .error "unsupported scalar expression" := by
  have hcast : Expr.eval (guardFrame oldVal tilesVal) verbatimCastExpr =
      .error "unsupported scalar expression" := by
    unfold verbatimCastExpr guardFrame
    with_unfolding_all rfl
  unfold verbatimCastGuard
  rw [Expr.eval]
  · rw [hcast]; rfl
  all_goals intro h; cases h

/-- UNSIGNED (#2596). **Negative control 1b (fragment without `CastRewrite`):** on the
single-thread `D5Gather` sync sub-body fragment (`gatherPrefix ++ d5ExecBody`) under raw
`Nested.rewrittenLaunchAt` (skipping `CastRewrite.rewriteCastL`), step 1 still binds
`old_cnt := .integer 3`, and step 2 fails closed at the segment (`run σ0 = none`) because frozen
`Expr.eval` refuses unrewritten `T.cast(old_cnt, "int32")`. -/
theorem neg_d5_launch_without_castRewrite (plan : Ops.FillPlan) (env : Launch Unit) :
    let L := Nested.rewrittenLaunchAt plan env σ0
      (singleThread gatherArgs) [] d5LaunchBody gatherSignals
    let prog := L.program gatherArgs.threadAgent
    let pc1 := stepCont [some (MemCell.of .nat 3)] (prog.next d5RawStart σ0)
    (prog.segment d5RawStart).run σ0 = some σ0 ∧
    cursorLookup `old_cnt pc1 = some (.integer 3) ∧
    (prog.segment pc1).run σ0 = none := by
  have hb : Nested.launchBody [] d5LaunchBody = .ok (none, d5LaunchBody) := rfl
  have hprog := Nested.rewrittenLaunchAt_program (plan := plan) (env := env) (σ := σ0)
    (threads := singleThread gatherArgs) (outer := []) (body := d5LaunchBody)
    (signals := gatherSignals) (floats := none) (a := gatherArgs) hb (by simp [singleThread])
  refine ⟨?_, ?_, ?_⟩
  · dsimp only; rw [hprog]; dsimp only [Nested.entry]; rfl'
  · dsimp only; rw [hprog]; dsimp only [Nested.entry]; rfl'
  · dsimp only; rw [hprog]; dsimp only [Nested.entry]; rfl'

/-- UNSIGNED (#2596). **Negative control 2a (upper-half `uint32` `old = 2^31` on the
`CastRewrite.rewrittenLaunchAtWithCast` D5 fragment):** on the single-thread `D5Gather` sync
sub-body fragment (`gatherPrefix` with `group_id = 0, tiles_per_group = 4`), supplying
`old = 2147483648` (`2^31`) to step 1's `T.atom_add` continuation fails closed in frozen
`Cursor.atomCut` with exact error string `"atom_add result outside signed int32"` before `old_cnt`
is ever bound. -/
theorem neg_d5_atomCut_upper_half_uint32 (plan : Ops.FillPlan) (env : Launch Unit) :
    let L := CastRewrite.rewrittenLaunchAtWithCast plan env σ0
      (singleThread gatherArgs) [] d5LaunchBody gatherSignals
    let prog := L.program gatherArgs.threadAgent
    stepCont [some (MemCell.of .nat 2147483648)] (prog.next d5Start σ0) =
      .error "atom_add result outside signed int32" := by
  have hprog := CastRewrite.rewrittenLaunchAtWithCast_program
    (plan := plan) (env := env) (σ := σ0)
    (threads := singleThread gatherArgs) (outer := []) (body := d5LaunchBody)
    (signals := gatherSignals) (floats := none) (a := gatherArgs)
    d5LaunchBody_rewritten_launchBody (by simp [singleThread])
  dsimp only
  rw [hprog]
  dsimp only [Nested.entry]
  rfl'

/-- UNSIGNED (#2596). **Negative control 2b (direct `Cursor.atomCut` on `old = 2^31` and
`old = 2^32 - 1`):** frozen `Cursor.atomCut` refuses upper-half `uint32` results with
`"atom_add result outside signed int32"`, and `old = 2^32` fails closed in `CursorEvent.atomAdd`
with `"atom_add result outside uint32"`. -/
theorem neg_cursor_atomCut_upper_half_direct :
    let q : Cursor := Cursor.start (guardFrame 0 4) [CastRewrite.rewriteCastS verbatimCastBranchStmt]
      gatherSignals
    (match q.atomCut qualifiedAtomAddStmt gatherArgs.threadAgent counterAddr "gpu" "acq_rel" 1 with
     | some n => stepCont [some (MemCell.of .nat 2147483648)] n
     | none => .error "none") = .error "atom_add result outside signed int32" ∧
    (match q.atomCut qualifiedAtomAddStmt gatherArgs.threadAgent counterAddr "gpu" "acq_rel" 1 with
     | some n => stepCont [some (MemCell.of .nat 4294967295)] n
     | none => .error "none") = .error "atom_add result outside signed int32" ∧
    (match q.atomCut qualifiedAtomAddStmt gatherArgs.threadAgent counterAddr "gpu" "acq_rel" 1 with
     | some n => stepCont [some (MemCell.of .nat 4294967296)] n
     | none => .error "none") = .error "atom_add result outside uint32" := by
  refine ⟨?_, ?_, ?_⟩
  · rfl'
  · rfl'
  · rfl'

/-- UNSIGNED (#2596). **Exact signed `int32` upper boundary (`old = 2^31 - 1` accepted on the
`CastRewrite.rewrittenLaunchAtWithCast` D5 fragment):** on the single-thread `D5Gather` sync
sub-body fragment (`gatherPrefix` with `group_id = 0, tiles_per_group = 4`), supplying
`old = 2147483647` (`2^31 - 1`) to step 1's `T.atom_add` continuation is accepted by frozen
`Cursor.atomCut`, binds `old_cnt := .integer 2147483647`, evaluates step 2's `CastRewrite`-lowered
guard to `false` (`2147483647 ≠ 3`), and reaches `.finish` with no store emitted. -/
theorem d5_atomCut_max_signed_int32_admitted (plan : Ops.FillPlan) (env : Launch Unit) :
    let L := CastRewrite.rewrittenLaunchAtWithCast plan env σ0
      (singleThread gatherArgs) [] d5LaunchBody gatherSignals
    let prog := L.program gatherArgs.threadAgent
    let next1 := prog.next d5Start σ0
    let pc1 := stepCont [some (MemCell.of .nat 2147483647)] next1
    L.start gatherArgs.threadAgent = some d5Start ∧
    (prog.segment d5Start).run σ0 = some σ0 ∧
    cursorLookup `old_cnt pc1 = some (.integer 2147483647) ∧
    (prog.segment pc1).run σ0 = some σ0 ∧
    isFinish (prog.next pc1 σ0) = Bool.true := by
  have hprog := CastRewrite.rewrittenLaunchAtWithCast_program
    (plan := plan) (env := env) (σ := σ0)
    (threads := singleThread gatherArgs) (outer := []) (body := d5LaunchBody)
    (signals := gatherSignals) (floats := none) (a := gatherArgs)
    d5LaunchBody_rewritten_launchBody (by simp [singleThread])
  refine ⟨d5Launch_start plan env, ?_, ?_, ?_, ?_⟩
  · dsimp only; rw [hprog]; dsimp only [Nested.entry]; rfl'
  · dsimp only; rw [hprog]; dsimp only [Nested.entry]; rfl'
  · dsimp only; rw [hprog]; dsimp only [Nested.entry]; rfl'
  · dsimp only; rw [hprog]; dsimp only [Nested.entry]; rfl'

private theorem eval_castGuard_int_overflow {f : Expr.Frame} {i : Int}
    (hOld : Expr.eval f (.ident `old_cnt) = .ok (.integer i))
    (hout : i < -(2 ^ 31 : Int) ∨ (2 ^ 31 : Int) ≤ i) :
    Expr.eval f (CastRewrite.rewriteCastV verbatimCastGuard) =
      .error "signed int32 overflow" := by
  have hdiv : Expr.eval f (.binary .floorDiv (.ident `old_cnt) (.integer 1)) =
      .error "signed int32 overflow" := by
    have hstep : Expr.eval f (.binary .floorDiv (.ident `old_cnt) (.integer 1)) =
        if -(2 ^ 31 : Int) ≤ i / 1 && i / 1 < 2 ^ 31 then .ok (.integer (i / 1))
        else .error "signed int32 overflow" := by
      rw [Expr.eval]
      · rw [hOld]
        with_unfolding_all rfl
      all_goals intro h; cases h
    rw [hstep, Int.ediv_one]
    have hfalse : (decide (-(2 ^ 31 : Int) ≤ i) && decide (i < 2 ^ 31)) = Bool.false := by
      rcases hout with hlt | hge
      · have h1 : ¬ (-(2 ^ 31 : Int) ≤ i) := by omega
        rw [decide_eq_false h1]; rfl
      · have h2 : ¬ (i < (2 ^ 31 : Int)) := by omega
        rw [decide_eq_false h2, Bool.and_false]
    rw [hfalse]
    rfl
  have hmin : Expr.eval f (.binary .sub (.neg (.integer 2147483647)) (.integer 1)) =
      .ok (.integer (-2147483648)) := by
    with_unfolding_all rfl
  have hle1 : Expr.eval f
      (.binary .le (.binary .sub (.neg (.integer 2147483647)) (.integer 1))
        (.binary .floorDiv (.ident `old_cnt) (.integer 1))) =
      .error "signed int32 overflow" := by
    rw [Expr.eval]
    · rw [hmin, hdiv]; rfl
    all_goals intro h; cases h
  have hand : Expr.eval f
      (.binary .and
        (.binary .le (.binary .sub (.neg (.integer 2147483647)) (.integer 1))
          (.binary .floorDiv (.ident `old_cnt) (.integer 1)))
        (.binary .le (.binary .floorDiv (.ident `old_cnt) (.integer 1)) (.integer 2147483647))) =
      .error "signed int32 overflow" := by
    rw [Expr.eval]
    simp only [hle1, bind, Except.bind]
  have hcast : Expr.eval f (CastRewrite.castInt32Expr (.ident `old_cnt)) =
      .error "signed int32 overflow" := by
    unfold CastRewrite.castInt32Expr
    rw [Expr.eval]
    simp only [hand, bind, Except.bind]
  rw [rewriteCastV_verbatimCastGuard]
  rw [Expr.eval]
  · rw [hcast]; rfl
  all_goals intro h; cases h

/-- UNSIGNED (#2596). **Cast-level range refusal (`old = 2^31` and `old = 2^32 - 1`):** directly
evaluating the `CastRewrite`-lowered `D4Gather`/`D5Gather` guard on `old_cnt = 2147483648` (`2^31`)
or `old_cnt = 4294967295` (`2^32 - 1`) fails closed with `"signed int32 overflow"`, showing that
`CastRewrite`'s own cast check enforces the signed `int32` upper bound on runtime values even
though frozen `Cursor.atomCut` refuses first on the D4/D5 `atom_add` path. -/
theorem neg_d4d5_castGuard_upper_half_overflow :
    Expr.eval (guardFrame 2147483648 4) (CastRewrite.rewriteCastV verbatimCastGuard) =
      .error "signed int32 overflow" ∧
    Expr.eval (guardFrame 4294967295 4) (CastRewrite.rewriteCastV verbatimCastGuard) =
      .error "signed int32 overflow" := by
  refine ⟨?_, ?_⟩
  · have hOld : Expr.eval (guardFrame 2147483648 4) (.ident `old_cnt) = .ok (.integer 2147483648) := by
      rw [Expr.eval]; rfl
    exact eval_castGuard_int_overflow hOld (Or.inr (by norm_num))
  · have hOld : Expr.eval (guardFrame 4294967295 4) (.ident `old_cnt) = .ok (.integer 4294967295) := by
      rw [Expr.eval]; rfl
    exact eval_castGuard_int_overflow hOld (Or.inr (by norm_num))

/-- UNSIGNED (#2596). **Cast-level exact upper boundary (`old = 2^31 - 1` accepted):** directly
evaluating the `CastRewrite`-lowered `D4Gather`/`D5Gather` guard on `old_cnt = 2147483647`
(`2^31 - 1`) succeeds with `.ok (.boolean Bool.false)` when `tiles_per_group = 4` and with
`.ok (.boolean Bool.true)` when `tiles_per_group = 2147483648` (`2^31`, so
`tiles_per_group - 1 = 2^31 - 1`). -/
theorem eval_d4d5_castGuard_max_signed_int32_admitted :
    Expr.eval (guardFrame 2147483647 4) (CastRewrite.rewriteCastV verbatimCastGuard) =
      .ok (.boolean Bool.false) ∧
    Expr.eval (guardFrame 2147483647 2147483648) (CastRewrite.rewriteCastV verbatimCastGuard) =
      .ok (.boolean Bool.true) := by
  refine ⟨?_, ?_⟩
  · have hOld : Expr.eval (guardFrame 2147483647 4) (.ident `old_cnt) =
        .ok (.integer (2147483647 : Nat)) := by
      rw [Expr.eval]; rfl
    have hTiles : Expr.eval (guardFrame 2147483647 4) (.ident `tiles_per_group) =
        .ok (.integer (4 : Nat)) := by
      rw [Expr.eval]; rfl
    simpa using eval_d4d5_castGuard_parametric (by omega) (by omega) (by omega) hOld hTiles
  · rw [rewriteCastV_verbatimCastGuard]
    have hOld : Expr.eval (guardFrame 2147483647 2147483648) (.ident `old_cnt) =
        .ok (.integer 2147483647) := by
      rw [Expr.eval]; rfl
    have hTiles : Expr.eval (guardFrame 2147483647 2147483648) (.ident `tiles_per_group) =
        .ok (.integer 2147483648) := by
      rw [Expr.eval]; rfl
    have hcast : Expr.eval (guardFrame 2147483647 2147483648)
        (CastRewrite.castInt32Expr (.ident `old_cnt)) = .ok (.integer 2147483647) :=
      CastRewrite.eval_castInt32_int hOld (by norm_num) (by norm_num)
    have hsub : Expr.eval (guardFrame 2147483647 2147483648)
        (.binary .sub (.ident `tiles_per_group) (.integer 1)) = .ok (.integer 2147483647) := by
      have hstep : Expr.eval (guardFrame 2147483647 2147483648)
          (.binary .sub (.ident `tiles_per_group) (.integer 1)) =
          if -(2 ^ 31 : Int) ≤ (2147483648 : Int) - 1 && (2147483648 : Int) - 1 < 2 ^ 31 then
            .ok (.integer ((2147483648 : Int) - 1))
          else .error "signed int32 overflow" := by
        rw [Expr.eval]
        · rw [hTiles]
          with_unfolding_all rfl
        all_goals intro h; cases h
      rw [hstep]
      have h1 : -(2 ^ 31 : Int) ≤ (2147483648 : Int) - 1 := by norm_num
      have h2 : (2147483648 : Int) - 1 < 2 ^ 31 := by norm_num
      rw [decide_eq_true h1, decide_eq_true h2]
      norm_num
    rw [eval_eq_int_int hcast hsub]
    rfl

/-- Arithmetic probe outside a direct comparison operand: `T.cast(old_cnt, "int32") + 1`. -/
def castArithProbe : Value :=
  .binary .add verbatimCastExpr (.integer 1)

/-- UNSIGNED (#2596). **Negative control 3 (arithmetic outside comparison):**
`T.cast(old_cnt, "int32") + 1` stays untouched by `CastRewrite.rewriteCastV` and fails closed in
frozen `Expr.eval` with `"unsupported scalar expression"`. -/
theorem neg_d4d5_cast_in_arith (oldVal tilesVal : Int) :
    CastRewrite.rewriteCastV castArithProbe = castArithProbe ∧
    Expr.eval (guardFrame oldVal tilesVal) (CastRewrite.rewriteCastV castArithProbe) =
      .error "unsupported scalar expression" := by
  have hrew : CastRewrite.rewriteCastV castArithProbe = castArithProbe := by
    simp [castArithProbe, verbatimCastExpr, CastRewrite.rewriteCastV, CastRewrite.rewriteCastArgs,
      CastRewrite.isComparisonOp, CastRewrite.extractCast?, CastRewrite.targetDType?,
      CastRewrite.targetDTypeOfString]
  refine ⟨hrew, ?_⟩
  rw [hrew]
  have hcast : Expr.eval (guardFrame oldVal tilesVal) verbatimCastExpr =
      .error "unsupported scalar expression" := by
    unfold verbatimCastExpr guardFrame
    with_unfolding_all rfl
  unfold castArithProbe
  rw [Expr.eval]
  · rw [hcast]; rfl
  all_goals intro h; cases h

/-- UNSIGNED (#2596). **Honest frozen-`Cursor.atomCut` boundary on unqualified `atom_add`:**
`verbatimAtomAddStmt` (projected by `#2582` as unqualified `atom_add` rather than `T.atom_add`)
returns `none` from frozen `Cursor.atomCut` and `.error "unsupported atom_add order, scope or destination"`
from frozen `Cursor.resolveCut`. -/
theorem neg_raw_unqualified_atom_add_boundary :
    let q : Cursor :=
      { names := [(`group_id, .integer 0), (`gemm_counter, counterRegionNat)]
        fixed := [`gemm_counter]
        floats := none
        todo := [verbatimCastBranchStmt]
        signals := gatherSignals }
    q.atomCut verbatimAtomAddStmt gatherArgs.threadAgent counterAddr "gpu" "acq_rel" 1 = none ∧
    (match q.resolveCut verbatimAtomAddStmt gatherArgs.threadAgent gatherArgs.signalRegion with
     | .error e => some e
     | .ok _ => none) = some "unsupported atom_add order, scope or destination" := by
  refine ⟨rfl, ?_⟩
  rfl'

/-! ## 5. Axiom & trust-assumption audits -/

#axiomsClean d4_verbatim_sync_body_eq
#axiomsClean d5_verbatim_sync_body_eq
#axiomsClean d4_d5_verbatim_sync_body_eq
#axiomsClean d4_verbatim_cast_branch_eq
#axiomsClean d5_verbatim_cast_branch_eq
#axiomsClean qualifyAtomAddS_castBranch_id
#axiomsClean rewriteCastV_verbatimCastGuard
#axiomsClean d4_castRewrite_eq
#axiomsClean d5_castRewrite_eq
#axiomsClean eval_d4d5_castGuard_parametric
#axiomsClean eval_d4d5_castGuard_last_arriver
#axiomsClean eval_d4d5_castGuard_non_last_arriver
#axiomsClean eval_d4d5_castGuard_after_atomCut_step
#axiomsClean d4_last_arriver_nested_end_to_end
#axiomsClean d4_non_last_arriver_nested_end_to_end
#axiomsClean d4_counter_reset_nat_boundary
#axiomsClean d5_last_arriver_rewrittenLaunchAtWithCast
#axiomsClean d5_non_last_arriver_rewrittenLaunchAtWithCast
#axiomsClean d5_full_three_step_int32_counter_launch
#axiomsClean d5_rewrittenLaunchAtWithCast_footprintSound
#axiomsClean d5_rewrittenLaunchAtWithCast_frame
#axiomsClean neg_d4d5_guard_without_castRewrite
#axiomsClean neg_d5_launch_without_castRewrite
#axiomsClean neg_d5_atomCut_upper_half_uint32
#axiomsClean neg_cursor_atomCut_upper_half_direct
#axiomsClean d5_atomCut_max_signed_int32_admitted
#axiomsClean neg_d4d5_castGuard_upper_half_overflow
#axiomsClean eval_d4d5_castGuard_max_signed_int32_admitted
#axiomsClean neg_d4d5_cast_in_arith
#axiomsClean neg_raw_unqualified_atom_add_boundary

/--
info: Trust assumptions used by eval_d4d5_castGuard_parametric:
  none
-/
#guard_msgs in #print_trust_assumptions eval_d4d5_castGuard_parametric

/--
info: Trust assumptions used by eval_d4d5_castGuard_after_atomCut_step:
  none
-/
#guard_msgs in #print_trust_assumptions eval_d4d5_castGuard_after_atomCut_step

/--
info: Trust assumptions used by d4_last_arriver_nested_end_to_end:
  none
-/
#guard_msgs in #print_trust_assumptions d4_last_arriver_nested_end_to_end

/--
info: Trust assumptions used by d5_last_arriver_rewrittenLaunchAtWithCast:
  none
-/
#guard_msgs in #print_trust_assumptions d5_last_arriver_rewrittenLaunchAtWithCast

/--
info: Trust assumptions used by d5_full_three_step_int32_counter_launch:
  none
-/
#guard_msgs in #print_trust_assumptions d5_full_three_step_int32_counter_launch

/--
info: Trust assumptions used by d5_rewrittenLaunchAtWithCast_footprintSound:
  none
-/
#guard_msgs in #print_trust_assumptions d5_rewrittenLaunchAtWithCast_footprintSound

/--
info: Trust assumptions used by neg_d5_atomCut_upper_half_uint32:
  none
-/
#guard_msgs in #print_trust_assumptions neg_d5_atomCut_upper_half_uint32

/--
info: Trust assumptions used by d5_atomCut_max_signed_int32_admitted:
  none
-/
#guard_msgs in #print_trust_assumptions d5_atomCut_max_signed_int32_admitted

/--
info: Trust assumptions used by neg_d4d5_castGuard_upper_half_overflow:
  none
-/
#guard_msgs in #print_trust_assumptions neg_d4d5_castGuard_upper_half_overflow

/--
info: Trust assumptions used by eval_d4d5_castGuard_max_signed_int32_admitted:
  none
-/
#guard_msgs in #print_trust_assumptions eval_d4d5_castGuard_max_signed_int32_admitted

end VeriTile.Bench.TileScale.MoeReduceAR.GeneratedGatherCast
