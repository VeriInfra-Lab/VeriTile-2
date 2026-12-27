import VeriTile.TileLang.Scale.CursorWhile
import VeriTile.TileLang.Ops.GemmSupportConservative
import VeriTile.Meta.StatementAudit

/-! #2804 launch wiring for P5 (#2994 1B, #2995 CursorWhile, #2996 1A) and gap passes
(#2998 P1/P2 gap 1, #2999 P5 gap 3), stacked on #3002 (`eb1215ba2`, #2992 P3 + #2993 P5 3A).

Per-row status on the generated launches (`CursorWhile.threadLaunchAt fuel`,
`CursorWhile.rewrittenLaunchAt fuel`; 0 frozen-table moves):
- **K25 (`DispatchPatched`):**
  - `DD:382` (`idx_value : int64`), `DD:394` (`weight_value : float32`) — allocation clears on
    `Nested.rewrittenLaunchAt` & `CursorWhile.rewrittenLaunchAt fuel` (`#2998` `ScalarAlloc`);
    note that on the combined K25 launch, thread class `(0, 32)` then stops downstream at `DD:388`
    (`#st_value = idx_value[0]`: `scalar assignment changes its dtype`, because `MemCut.hoistStores`
    reuses one `#st_value` across int32, int64, and float32; not reproduced here).
  - `K25.5` (`DD:332`), `K25.7` (`DD:343`), `K25.15` (`DD:451`), `K25.16` (`DD:452`) — cleared on
    `CursorWhile.rewrittenLaunchAt fuel` (`#2995`; `fuel ≥ 2` on `DD:451 ⊃ DD:452`, `skip + 1` on
    `DD:332 ⊃ DD:343`).
  - `K25.17/18` (`DD:467`, inside `DD:451` `while`) — reached only on `CursorWhile.threadLaunchAt` /
    `CursorWhile.rewrittenLaunchAt fuel` (`#2994` `constantStep`; on `Nested.*`, `Unroll.plain`
    refuses the enclosing `while` with `Nested.loopRefusal`; `k25UnrollWalk` tests the loop shape
    outside a `while`).
  - `K25.19/20` (`DD:481`, inside `DD:451` `while`) — reached only on `CursorWhile.threadLaunchAt` /
    `CursorWhile.rewrittenLaunchAt fuel` (`#2999` `Unroll.dynamicCells?` wired in
    `CursorWhile.walkSWith`; `Nested.*` stops at the enclosing `while`).
- **K26 (`CachedDispatchPatched`):**
  - `K26.4` (`DD:601`), `K26.6` (`DD:612`), `K26.14` (`DD:693`), `K26.15` (`DD:694`) — cleared on
    `CursorWhile.rewrittenLaunchAt fuel` (`#2995`).
  - `K26.16/17` (`DD:709`, inside `DD:693` `while`) — reached only on `CursorWhile.threadLaunchAt` /
    `CursorWhile.rewrittenLaunchAt fuel` (`#2994`; `Nested.*` stops at the enclosing `while`).
  - `K26.18/19` (`DD:722`, inside `DD:693` `while`) — reached only on `CursorWhile.threadLaunchAt` /
    `CursorWhile.rewrittenLaunchAt fuel` (`#2999` wired in `CursorWhile.walkSWith`; `Nested.*`
    stops at the enclosing `while`).
- **K28 (`CombinePatched` — NOT cleared on the quoted K28 generated launch):**
  - On quoted `CombinePatched.programP1`, `Nested.launchBody` is still refused earlier by
    `Scale.scopedBody` (`only scalar allocations inside serial loops`, non-scalar `T.alloc_local`
    at `DC:294` inside `DC:276`, covering `DC:294–339`, owner-blocked gap 2). None of the K28
    rows below are cleared on the quoted K28 generated launch; the passes handle the shapes on
    hand-written bodies (`k28CombinedBody`, `k28WalkLoop2`), and the rows clear on the quoted K28
    launch only once gap 2 is lifted.
  - `K28.3` (`DC:171`), `K28.13` (`DC:242`) — not tested in this file (covered on `CursorWhile`
    once gap 2 is lifted).
  - `K28.6/7` (`DC:183`, inside `DC:171` `while`) — handled by `CursorWhile.threadLaunchAt` /
    `CursorWhile.rewrittenLaunchAt fuel` (`#2994`; `Nested.*` stops at the enclosing `while`); not
    cleared on the quoted K28 launch until gap 2 is lifted.
  - `K28.16/17` (`DC:258/259`, `DC:263`), `K28.33/34` (`DC:311`, `DC:322/324`, inside `DC:276`),
    `K28.29–32` (`DC:308/310/321`, inside `DC:276`), `K28.37–38` (`DC:330`, inside `DC:276`) —
    shapes handled on hand-written `k28CombinedBody`/`k28WalkLoop2` via `#3002` + `#2996` + `#2999`
    wired into `CursorWhile`; not cleared on the quoted K28 launch until gap 2 is lifted.
  - `DC:206`/`DC:332` (`weight`), `DC:244` (`retired`), `DC:329` (`weight_sum`) — admitted by
    `ScalarAlloc.execAllocs` (`#2998`); not cleared on the quoted K28 launch until gap 2 is lifted.
  - `K28.21/22` (`DC:285` `while T.warp_any(...)`) — **not** claimed here. -/
namespace TileScaleLaunchP5GapsTests
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale

private def cta0 : Cta := ⟨0, [0]⟩
private def σ0 : DistState :=
  ⟨1, fun _ => VeriTile.Triton.MemCell.of .int (0 : Int), (DistState.single default).context⟩

private def mkArgs (allocs : List Allocation := []) : ScaleArgs :=
  { rank := 0
    numRanks := 1
    cta := cta0
    grid := [1]
    binders := [`bx]
    threads := [32, 1, 1]
    threadCoord := [0, 0, 0]
    tensors := []
    allocs := allocs
    support := Ops.supportConservative }

private def singleThread (a : ScaleArgs) : Agent → Option ScaleArgs :=
  fun actor => if actor = a.threadAgent then some a else none

private def idx (b : Name) (xs : List Value) : Value := .index b (xs.map .atIndex)
private def cell (n : Name) : Value := idx n [.integer 0]
private def stSite : Statement :=
  .invoke `T.st [.pos (idx `out [.ident `chunk_idx]), .pos (.integer 1)]
private def ldSite : Statement :=
  .invoke `T.ld [.pos (idx `ch [.ident `j, .ident `k]), .pos (idx `recv [.ident `j, .ident `k]),
    .keyword `nc (.boolean Bool.true)]
private def okChk : List Statement → Expr.Frame → Except String Unit := fun _ _ => .ok ()

private noncomputable def walkWhileWith (a : ScaleArgs) (fuel : Nat) (l : List Statement)
    (f : Expr.Frame) : Except String (List Statement) :=
  ((CursorWhile.walkL a.worker [] okChk
      (Ops.libraryAt a.worker.mode a.worker.support a.worker.rounding)
      fuel none none l [] (.leaf (okChk []) [])).run f).map Prod.snd

private noncomputable def walkUnrollWith (a : ScaleArgs) (l : List Statement)
    (f : Expr.Frame) : Except String (List Statement) :=
  ((Unroll.walkL a.worker [] okChk l [] (.leaf (okChk []) [])).run f).map Prod.snd

private def frameWithCells (a : ScaleArgs) (names : List (Name × Expr.Scalar)) :
    Except String Expr.Frame := do
  let f0 : Expr.Frame := ⟨σ0, names, [], none⟩
  a.worker.allocs.foldlM (fun f al => Exec.allocate a.worker.storage a.worker.cta f al a.worker.tid a.worker.consts) f0

private def isOkCursor (x : Except String Cursor) (p : Cursor → Bool) : Bool :=
  match x with
  | .ok c => p c
  | .error _ => Bool.false

private def isErrEq {α : Type} (x : Except String α) (msg : String) : Bool :=
  match x with
  | .error e => e == msg
  | .ok _ => Bool.false

/-! ## 1. Combined K25/K26 launch path: #2994 (1B) + #2995 (`while`) + #2998 (`int64` alloc) + #2999 (`dynamicCells?`) -/

-- Mirrors K25 `DD:382` + `DD:451 ⊃ DD:467/481` (and K26 `DD:693 ⊃ DD:709/722`):
-- `n = T.alloc_var("int32")`, `idx_value = T.alloc_var("int64")`, initialized before entering a
-- `while` loop containing a `T.serial(0, n, step_var)` loop with a communication site.
private def k25CombinedBody : List Statement :=
  [.assign (.variable `n) (.call `T.alloc_var [.pos (.string "int32")]),
   .assign (.variable `idx_value) (.call `T.alloc_var [.pos (.string "int64")]),
   .assign (.variable `n) (.integer 4),
   .assign (.variable `idx_value) (.integer 7),
   .whileLoop (.binary .lt (.ident `recv) (.ident `total))
     [.loop [`chunk_idx] `T.serial [.pos (.integer 0), .pos (.ident `n), .pos (.ident `step_var)]
       [stSite]]]

private def k25CombinedExpectedAllocs : List Allocation :=
  [⟨`n, .var (.string "int32") none⟩, ⟨`idx_value, .var (.string "int64") none⟩]

private def k25CombinedCode : List Statement :=
  [.assign (.variable `n) (.call `T.alloc_var [.pos (.string "int32")]),
   .assign (.variable `idx_value) (.call `T.alloc_var [.pos (.string "int64")]),
   .assign (.index `n [.atIndex (.integer 0)]) (.integer 4),
   .assign (.index `idx_value [.atIndex (.integer 0)]) (.integer 7),
   .whileLoop (.binary .lt (.ident `recv) (.ident `total))
     [.loop [`chunk_idx] `T.serial [.pos (.integer 0), .pos (cell `n), .pos (.ident `step_var)]
       [stSite]]]

-- `Nested.launchBody` lowers both `T.alloc_var`s into F14 cells while keeping raw `.var` records.
#guard match Nested.launchBody [] k25CombinedBody with
  | .ok (some allocs, code) => allocs == k25CombinedExpectedAllocs && code == k25CombinedCode
  | _ => Bool.false

private theorem k25Combined_uniform : ThreadReturn.uniformCheck k25CombinedCode = .ok () := by
  decide +kernel

-- On `CursorWhile.rewrittenLaunchAt 1`, every thread runs `CursorWhile.program` on `Nested.entry`
-- (which normalizes `idx_value : int64` via `ScalarAlloc.execAllocs`) and starts at
-- `CursorWhile.generatedStart`.
theorem k25Combined_rewrittenLaunchAt_program (plan : Ops.FillPlan) (env : Launch Unit) (σ : DistState)
    (hb : Nested.launchBody [] k25CombinedBody = .ok (some k25CombinedExpectedAllocs, k25CombinedCode)) :
    (CursorWhile.rewrittenLaunchAt 1 plan env σ (singleThread (mkArgs [])) [] k25CombinedBody []).program
      (mkArgs []).threadAgent =
    CursorWhile.program (Nested.entry (some k25CombinedExpectedAllocs) (mkArgs [])).worker
      (mkArgs []).signalRegion 1
      (Ops.threadLibraryAt (mkArgs []).worker.mode (mkArgs []).worker.support
        (mkArgs []).worker.rounding plan) :=
  CursorWhile.rewrittenLaunchAt_program hb (by simp [singleThread])

theorem k25Combined_rewrittenLaunchAt_start (plan : Ops.FillPlan) (env : Launch Unit) (σ : DistState)
    (hb : Nested.launchBody [] k25CombinedBody = .ok (some k25CombinedExpectedAllocs, k25CombinedCode)) :
    (CursorWhile.rewrittenLaunchAt 1 plan env σ (singleThread (mkArgs [])) [] k25CombinedBody []).start
      (mkArgs []).threadAgent =
    some (CursorWhile.generatedStart (Nested.entry (some k25CombinedExpectedAllocs) (mkArgs []))
      σ k25CombinedCode []) :=
  CursorWhile.rewrittenLaunchAt_start hb (by simp [singleThread]) k25Combined_uniform

private def k25EntryArgs : ScaleArgs :=
  Nested.entry (some k25CombinedExpectedAllocs) (mkArgs [])

-- `Nested.entry` normalizes `idx_value : int64` (`#2998`) AND preserves `n` + `idx_value` in
-- `Unroll.threadScalarCells` (`#2999`), so `Exec.allocate` succeeds on ALL launch allocations.
#guard (Unroll.threadScalarCells k25EntryArgs.allocs).contains `n &&
  (Unroll.threadScalarCells k25EntryArgs.allocs).contains `idx_value
#guard (frameWithCells k25EntryArgs []).isOk

-- Live launch walk through `CursorWhile.walkL` (fuel = 1):
-- 1. Allocates `n : int32` and `idx_value : int64` (`#2998`), writes `n[0] = 4`, `idx_value[0] = 7`.
-- 2. Enters the `while` loop (`#2995`), evaluates `T.serial(0, n[0], step_var)` with `step_var = 2`
--    using BOTH `#2999` (`Unroll.dynamicCells?` wired into `CursorWhile.walkSWith`) AND `#2994`
--    (`constantStep` non-literal positive step `step_var = 2`).
-- 3. Stops at `Unroll.unit `chunk_idx 0 [stSite]` followed by `chunk_idx = 2` and the enclosing `while`!
private def k25WalkAfterInit : List Statement :=
  [.assign (.index `n [.atIndex (.integer 0)]) (.integer 4),
   .assign (.index `idx_value [.atIndex (.integer 0)]) (.integer 7),
   .whileLoop (.binary .lt (.ident `recv) (.ident `total))
     [.loop [`chunk_idx] `T.serial [.pos (.integer 0), .pos (cell `n), .pos (.ident `step_var)]
       [stSite]]]

private def cellRegion (n : String) (dt : VeriTile.Triton.TileDType) (i64 : Bool) : Expr.Scalar :=
  .region ⟨⟨.local cta0 0, ⟨n⟩, 0⟩, Expr.denseAxes [1], dt, i64⟩

private def frameWithDirectCells (names : List (Name × Expr.Scalar)) : Expr.Frame :=
  ⟨σ0,
    (`n, cellRegion "n" .int Bool.false) ::
    (`idx_value, cellRegion "idx_value" .int Bool.true) :: names,
    [`n, `idx_value], none⟩

private noncomputable def k25LiveWalk : Except String (List Statement) :=
  walkWhileWith k25EntryArgs 1 k25WalkAfterInit
    (frameWithDirectCells [(`recv, .integer 0), (`total, .integer 1), (`step_var, .integer 2)])

example : k25LiveWalk =
    .ok [Unroll.unit `chunk_idx 0 [stSite],
         Unroll.unit `chunk_idx 2 [stSite],
         .whileLoop (.binary .lt (.ident `recv) (.ident `total))
           [.loop [`chunk_idx] `T.serial [.pos (.integer 0), .pos (cell `n), .pos (.ident `step_var)]
             [stSite]]] := by rfl'

-- Shape-only (outside a `while`): same `constantStep` + `dynamicCells?` loop on `Unroll.walkL`:
private def k25SerialOnly : List Statement :=
  [.assign (.index `n [.atIndex (.integer 0)]) (.integer 4),
   .loop [`chunk_idx] `T.serial [.pos (.integer 0), .pos (cell `n), .pos (.ident `step_var)]
     [stSite]]

private noncomputable def k25UnrollWalk : Except String (List Statement) :=
  walkUnrollWith k25EntryArgs k25SerialOnly (frameWithDirectCells [(`step_var, .integer 2)])

example : k25UnrollWalk =
    .ok [Unroll.unit `chunk_idx 0 [stSite], Unroll.unit `chunk_idx 2 [stSite]] := by rfl'

/-! ## 2. Combined K28 shape on `CursorWhile.threadLaunchAt` / `CursorWhile.generatedStart`:
#2992 (`2 ** 31 - 1`) + #2993 (`T.vectorized(8)`) + #2995 (`while` + `break`) + #2996 (nested unit stack) -/

private def k28CombinedBody : List Statement :=
  [.assign (.variable `min_head) (.binary .sub (.binary .pow (.integer 2) (.integer 31)) (.integer 1)),
   .whileLoop (.binary .eq (.ident `tid) (.integer 0))
     [.loop [`j] `T.serial [.pos (.ident `num_topk_ranks)]
       [.loop [`k] `T.vectorized [.pos (.integer 8)] [ldSite]],
      .branch (.binary .ne (.ident `head) (.ident `tail_val)) [.breakLoop] []]]

private theorem k28Combined_uniform : ThreadReturn.uniformCheck k28CombinedBody = .ok () := by
  decide +kernel

theorem k28Combined_threadLaunchAt_start (plan : Ops.FillPlan) (env : Launch Unit) (σ : DistState) :
    (CursorWhile.threadLaunchAt 1 plan env σ (singleThread (mkArgs [])) k28CombinedBody []).start
      (mkArgs []).threadAgent =
    some (CursorWhile.generatedStart (mkArgs []) σ k28CombinedBody []) :=
  CursorWhile.threadLaunchAt_start (by simp [singleThread]) k28Combined_uniform

-- `CursorWhile.generatedStart` now delegates to `Nested.generatedStart` (#3002) before `elimBreakL 0`:
-- 1. `2 ** 31 - 1` folds to `2147483647` (#2992),
-- 2. `T.vectorized(8)` desugars to `T.serial(8)` (#2993),
-- 3. `break` is eliminated with `#while_brk_0` (#2995),
-- 4. No `T.vectorized` remains in `c.todo`.
#guard isOkCursor (CursorWhile.generatedStart (mkArgs []) σ0 k28CombinedBody []) fun c =>
  !VectorizedDesugar.hasVectorized c.todo &&
  c.todo.any (fun
    | .assign (.variable `min_head) (.integer 2147483647) => Bool.true
    | _ => Bool.false) &&
  c.todo.any (fun
    | .assign (.variable n) (.boolean Bool.false) => n == CursorWhile.breakFlagName 0
    | _ => Bool.false)

-- Walking the generated start cursor's `todo` with `CursorWhile.walkL` (fuel = 1) enters the
-- `while` loop and peels the 2-deep nested `T.serial` stack (`#2996` 1A) down to `ldSite`!
private def brk0 : Name := CursorWhile.breakFlagName 0

private def k28ExpectedTodo : List Statement :=
  [.assign (.variable `min_head) (.integer 2147483647),
   .assign (.variable brk0) (.boolean Bool.false),
   .whileLoop (.binary .and (.binary .eq (.ident `tid) (.integer 0)) (.not (.ident brk0)))
     [.loop [`j] `T.serial [.pos (.ident `num_topk_ranks)]
       [.loop [`k] `T.serial [.pos (.integer 8)] [ldSite]],
      .branch (.binary .ne (.ident `head) (.ident `tail_val))
        [.assign (.variable brk0) (.boolean Bool.true)] []]]

#guard isOkCursor (CursorWhile.generatedStart (mkArgs []) σ0 k28CombinedBody []) fun c =>
  c.todo == k28ExpectedTodo

private def brk0Lit : Name := Name.mkSimple "#while_brk_0"
#guard brk0 == brk0Lit

private def k28WalkLoop2 : List Statement :=
  [.whileLoop (.binary .and (.binary .eq (.ident `tid) (.integer 0)) (.not (.ident brk0Lit)))
     [.loop [`j] `T.serial [.pos (.ident `num_topk_ranks)]
       [.loop [`k] `T.serial [.pos (.integer 2)] [ldSite]]]]

private def k28NestedStop2 : Statement :=
  Unroll.unit `j 0 ([0, 1].map fun k => Unroll.unit `k k [ldSite])

private noncomputable def k28LiveWalk : Except String (List Statement) :=
  walkWhileWith (mkArgs []) 1 k28WalkLoop2
    ⟨σ0, [(brk0Lit, .boolean Bool.false), (`tid, .integer 0), (`num_topk_ranks, .integer 1)], [], none⟩

example : k28LiveWalk = .ok (k28NestedStop2 :: k28WalkLoop2) := by rfl'

-- Both outer (`j = 0`) and inner (`k = 0`) peels succeed via `Unroll.unitHead?` down to `ldSite`.
#guard match Unroll.unitHead? [] k28NestedStop2 with
  | some (`j, 0, [], inner, restJ) =>
    restJ == [Unroll.unit `k 1 [ldSite]] &&
    match Unroll.unitHead? [] inner with
    | some (`k, 0, [], t, []) => t == ldSite
    | _ => Bool.false
  | _ => Bool.false

/-! ## 3. Refusal controls on the combined launch path -/

-- (a) #2994 B1: non-literal negative step (`step_var = -2`) refused with `Unroll.nonPositiveStepRefusal`.
private noncomputable def negStepWalk : Except String (List Statement) :=
  walkWhileWith k25EntryArgs 1 k25WalkAfterInit
    (frameWithDirectCells [(`recv, .integer 0), (`total, .integer 1), (`step_var, .integer (-2))])

example : negStepWalk = .error Unroll.nonPositiveStepRefusal := by rfl'

-- (b) #2993 B1: cross-iteration dependent `T.vectorized(8)` refused on `CursorWhile.generatedStart`.
private def badVecWhile : List Statement :=
  [.whileLoop (.binary .eq (.ident `tid) (.integer 0))
    [.loop [`k] `T.vectorized [.pos (.integer 8)]
      [.assign (.index `a [.atIndex (.binary .add (.ident `k) (.integer 1))]) (idx `a [.ident `k])]]]

#guard isErrEq (CursorWhile.generatedStart (mkArgs []) σ0 badVecWhile [])
  VectorizedDesugar.crossIterDepRefusal

-- (c) #2999 blocking fix: keyword-destination `T.copy(dst=n[0], src=src[0])` inside a `while`-nested
-- `T.serial(0, n[0], 1)` loop is refused with `Nested.loopRefusal` on `CursorWhile.walkL`.
private def kwWriteInWhile : List Statement :=
  [.whileLoop (.binary .lt (.ident `recv) (.ident `total))
    [.loop [`chunk_idx] `T.serial [.pos (cell `n)]
      [stSite, .invoke `T.copy [.keyword `dst (cell `n), .keyword `src (idx `src [.integer 0])]]]]

private noncomputable def kwWriteWalk : Except String (List Statement) := do
  let f ← frameWithCells k25EntryArgs [(`recv, .integer 0), (`total, .integer 1)]
  walkWhileWith k25EntryArgs 1 kwWriteInWhile f

example : kwWriteWalk = .error Nested.loopRefusal := by rfl'

/-! ## 4. Axiom audit -/

#axiomsClean CursorWhile.threadLaunchAt_program
#axiomsClean CursorWhile.threadLaunchAt_start
#axiomsClean CursorWhile.threadLaunchAt_footprints
#axiomsClean CursorWhile.rewrittenLaunchAt_program
#axiomsClean CursorWhile.rewrittenLaunchAt_start
#axiomsClean CursorWhile.rewrittenLaunchAt_footprints

end TileScaleLaunchP5GapsTests
