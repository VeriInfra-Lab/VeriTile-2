import VeriTile.TileLang.Scale.UnifiedLaunch
import VeriTile.TileLang.Ops.GemmSupportConservative
import VeriTile.Meta.StatementAudit
import bench.tilelang.deepep_v1.intranode.References.GetDispatchLayout
import bench.tilelang.deepep_v1.intranode.References.NotifyDispatchPatched
import bench.tilelang.deepep_v1.intranode.References.CachedNotifyDispatchPatched
import bench.tilelang.deepep_v1.intranode.References.DispatchPatched
import bench.tilelang.deepep_v1.intranode.References.CachedDispatchPatched
import bench.tilelang.deepep_v1.intranode.References.CachedNotifyCombinePatched
import bench.tilelang.deepep_v1.intranode.References.CombinePatched

/-! #2804: Unified launch entrypoint (`VeriTile.TileLang.Scale.UnifiedLaunch`) composing
`#2991` `LoopControl`, `#2988` `ShuffleElect`, `#2916` `WarpSyncCut`, `#3005` P18 storage-label
guard, and P1' `rank` tensor drop on top of `#3006` (`CursorWhile` + `#3002` + `#2994` + `#2995` +
`#2996` + `#2998` + `#2999`), with `#2887` `NamedSyncCut` left as the explicit `CutSlot.resolveNamed`
slot until `#2887` lands. Zero frozen-table moves. -/
namespace VeriTile.Tests.TileScaleUnifiedLaunch
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale

private def cta0 : Cta := ⟨0, [0]⟩
private def σ2 : DistState :=
  ⟨2, fun _ => VeriTile.Triton.MemCell.of .int (0 : Int), (DistState.single default).context⟩

private def mkArgs (bx tx : Nat) (T : Nat := 768) (allocs : List Allocation := [])
    (consts : List (Name × Expr.Scalar) := []) (tensors : List (Name × Expr.Scalar) := []) :
    ScaleArgs :=
  { rank := 0
    numRanks := 2
    cta := ⟨0, [bx]⟩
    grid := [2]
    binders := [`block_id]
    threads := [T, 1, 1]
    threadCoord := [tx, 0, 0]
    tensors := tensors
    allocs := allocs
    consts := consts
    support := Ops.supportConservative }

private def isOkCursor (x : Except String Cursor) (p : Cursor → Bool) : Bool :=
  match x with
  | .ok c => p c
  | .error _ => Bool.false

private def isErrEq {α : Type} (x : Except String α) (msg : String) : Bool :=
  match x with
  | .error e => e == msg
  | .ok _ => Bool.false

/-! ## 1. P1' `rank` tensor drop (`UnifiedLaunch.dropRankTensor`) -/

#guard UnifiedLaunch.hasRankTensor VeriTile.Bench.References.DispatchPatched.programP1P2
#guard UnifiedLaunch.hasRankTensor VeriTile.Bench.References.CachedDispatchPatched.programP1
#guard UnifiedLaunch.hasRankTensor VeriTile.Bench.References.CombinePatched.programP1
#guard UnifiedLaunch.hasRankTensor VeriTile.Bench.References.NotifyDispatchPatched.programP1
#guard !UnifiedLaunch.hasRankTensor (UnifiedLaunch.dropRankTensor VeriTile.Bench.References.DispatchPatched.programP1P2)
#guard !UnifiedLaunch.hasRankTensor (UnifiedLaunch.dropRankTensor VeriTile.Bench.References.CachedDispatchPatched.programP1)
#guard !UnifiedLaunch.hasRankTensor (UnifiedLaunch.dropRankTensor VeriTile.Bench.References.CombinePatched.programP1)
#guard !UnifiedLaunch.hasRankTensor VeriTile.Bench.References.GetDispatchLayout.program
#guard !UnifiedLaunch.hasRankTensor VeriTile.Bench.References.CachedNotifyDispatchPatched.program
#guard !UnifiedLaunch.hasRankTensor VeriTile.Bench.References.CachedNotifyCombinePatched.program
#guard UnifiedLaunch.dropRankTensor VeriTile.Bench.References.GetDispatchLayout.program ==
  VeriTile.Bench.References.GetDispatchLayout.program

/-! ## 2. `UnifiedLaunch.generatedStart` stepping on every thread class of K25, K26, and K28 -/

private def configVal (n : Name) : Nat :=
  match n.toString with
  | "num_ranks" => 2 | "num_experts" => 4 | "num_channels" => 2 | "num_tokens" => 4
  | "num_recv_tokens" => 4 | "hidden" => 8 | "num_topk" => 2 | "expert_alignment" => 1
  | "num_max_send_tokens" => 2 | "num_recv_buffer_tokens" => 4 | "num_worst_tokens" => 0
  | "num_warps_per_rank" => 3 | "num_threads_per_rank" => 96 | "warps_per_rank" => 3
  | "threads_per_rank" => 96 | "warps" => 24 | "num_warps" => 24 | "threads" => 768
  | _ => 2

private def paramFacts (p : Program) : List Statement :=
  let (fp, prim) := match p.definition with
    | .factory fn _ prim _ => (fn.params, prim)
    | .direct fn => ([], fn)
  let scal := (fp ++ prim.params).filterMap fun
    | .required n | .optional n _ => if n == `dtype then none else some n
    | .tensor .. => none
  let dyn := match Alloc.parts p with
    | .ok pts => pts.outside.filterMap fun
        | .assign (.variable n) (.call `T.dynamic _) => some n
        | _ => none
    | .error _ => []
  (scal ++ dyn).map fun n => .assign (.variable n) (.integer (if n == `rank then 0 else configVal n))

private def paramConsts (p : Program) : List (Name × Expr.Scalar) :=
  let (fp, prim) := match p.definition with
    | .factory fn _ prim _ => (fn.params, prim)
    | .direct fn => ([], fn)
  let scal := (fp ++ prim.params).filterMap fun
    | .required n | .optional n _ => if n == `dtype then none else some n
    | .tensor .. => none
  (scal ++ [`num_warps_per_rank, `num_threads_per_rank, `warps_per_rank, `threads_per_rank, `warps]).map
    fun n => (n, .integer (if n == `rank then 0 else configVal n))

-- Representative 17-thread-class sweep across both sender (bx=0) and receiver (bx=1) CTAs
-- (matching the 34 `(bx, tx)` thread-class sweep used in the refusal inventory).
private def k252628GridTxs : List (Nat × Nat) :=
  let txs := [0, 1, 2, 31, 32, 33, 63, 64, 65, 95, 96, 127, 128, 160, 255, 256, 767]
  ([0, 1]).flatMap fun b => txs.map fun tx => (b, tx)

-- Check that `c.todo` steps at least one `Expr.step` from `c.frame σ2` without error
-- (non-vacuous start cursor).
private def stepsFromStart (c : Cursor) : Bool :=
  match c.todo with
  | [] => Bool.false
  | s :: _ =>
    if Cursor.site c.signals s then Bool.true
    else (Expr.step (c.frame σ2) s).isOk

-- K25 (`DispatchPatched.programP1P2`) through `UnifiedLaunch.dropRankTensor` + `UnifiedLaunch.launchBody`
-- + `UnifiedLaunch.generatedStart` on ALL 34 `(bx, tx)` thread classes!
private def k25Norm : Program :=
  UnifiedLaunch.dropRankTensor VeriTile.Bench.References.DispatchPatched.programP1P2

private def k25Prepared : Except String (Option (List Allocation) × List Statement × List Name) := do
  let pts ← Alloc.parts k25Norm
  let (allocs?, code) ← UnifiedLaunch.launchBody (pts.host ++ pts.binders) pts.body
  return (allocs?, code, pts.binders)

#guard k25Prepared.isOk

#guard match k25Prepared with
  | .error _ => Bool.false
  | .ok (allocs?, code, binders) =>
    let facts := paramFacts k25Norm ++ [UnifiedLaunch.declareRank (mkArgs 0 0), SyncCut.declareThreads 768]
    let fullBody := facts ++ code
    k252628GridTxs.all fun (b, tx) =>
      let a0 := { mkArgs b tx 768 [] (paramConsts k25Norm) with binders }
      let a := Nested.entry allocs? a0
      isOkCursor (UnifiedLaunch.generatedStart a σ2 fullBody []) fun c =>
        !LoopControl.hasContinue c.todo &&
        !ShuffleElect.hasElectL c.todo &&
        !VectorizedDesugar.hasVectorized c.todo &&
        stepsFromStart c

-- K26 (`CachedDispatchPatched.programP1`) through `UnifiedLaunch.dropRankTensor` + `UnifiedLaunch.launchBody`
-- + `UnifiedLaunch.generatedStart` on ALL 34 `(bx, tx)` thread classes!
private def k26Norm : Program :=
  UnifiedLaunch.dropRankTensor VeriTile.Bench.References.CachedDispatchPatched.programP1

private def k26Prepared : Except String (Option (List Allocation) × List Statement × List Name) := do
  let pts ← Alloc.parts k26Norm
  let (allocs?, code) ← UnifiedLaunch.launchBody (pts.host ++ pts.binders) pts.body
  return (allocs?, code, pts.binders)

#guard k26Prepared.isOk

#guard match k26Prepared with
  | .error _ => Bool.false
  | .ok (allocs?, code, binders) =>
    let facts := paramFacts k26Norm ++ [UnifiedLaunch.declareRank (mkArgs 0 0), SyncCut.declareThreads 768]
    let fullBody := facts ++ code
    k252628GridTxs.all fun (b, tx) =>
      let a0 := { mkArgs b tx 768 [] (paramConsts k26Norm) with binders }
      let a := Nested.entry allocs? a0
      isOkCursor (UnifiedLaunch.generatedStart a σ2 fullBody []) fun c =>
        !LoopControl.hasContinue c.todo &&
        !ShuffleElect.hasElectL c.todo &&
        !VectorizedDesugar.hasVectorized c.todo &&
        stepsFromStart c

-- K28 (`CombinePatched.programP1`):
-- 1. `UnifiedLaunch.launchBody` still stops at owner-blocked gap 2 (`Scale.scopedBody`:
--    `only scalar allocations inside serial loops` at `DC:294` shaped `T.alloc_local`).
-- 2. On the P1'-normalized K28 body (`Alloc.parts`), `UnifiedLaunch.generatedStart` succeeds and
--    steps on ALL 34 `(bx, tx)` thread classes with zero `continue`, zero `T.shuffle_elect`, and
--    zero `T.vectorized` remaining!
private def k28Norm : Program :=
  UnifiedLaunch.dropRankTensor VeriTile.Bench.References.CombinePatched.programP1

#guard match Alloc.parts k28Norm with
  | .error _ => Bool.false
  | .ok pts =>
    isErrEq (UnifiedLaunch.launchBody (pts.host ++ pts.binders) pts.body)
      "only scalar allocations inside serial loops"

#guard match Alloc.parts k28Norm with
  | .error _ => Bool.false
  | .ok pts =>
    let facts := paramFacts k28Norm ++ [UnifiedLaunch.declareRank (mkArgs 0 0), SyncCut.declareThreads 768]
    let fullBody := facts ++ pts.body
    k252628GridTxs.all fun (b, tx) =>
      let a := { mkArgs b tx 768 [] (paramConsts k28Norm) with binders := pts.binders }
      isOkCursor (UnifiedLaunch.generatedStart a σ2 fullBody []) fun c =>
        !LoopControl.hasContinue c.todo &&
        !ShuffleElect.hasElectL c.todo &&
        !VectorizedDesugar.hasVectorized c.todo &&
        stepsFromStart c

/-! ## 3. `#2916` `WarpSyncCut` + `#2887` `NamedSyncCut` named slot (`CutSlot`) -/

private def syncCursor : Cursor :=
  Cursor.start ⟨σ2, [(SyncCut.threadsName, .integer 128)], [], none⟩ []

private def thread0 : Agent := .thread cta0 0 0
private def emptyLayout : Addr → Option Frontend.SignalRegion.Reading := fun _ => none

-- Default `CutSlot` resolves `T.sync_warp()` via `#2916` `WarpSyncCut.resolveWarpBarrier []`.
#guard (syncCursor.resolveWarpBarrier [] (.invoke `T.sync_warp []) thread0).isOk

-- Default `CutSlot` keeps DL-110 refusal on named `T.sync_threads(0, 32)` until `#2887` lands.
example : UnifiedLaunch.resolveCut {} syncCursor
    (.invoke `T.sync_threads [.pos (.integer 0), .pos (.integer 32)]) thread0 emptyLayout =
    .error "named sync_threads has no signed reading" := rfl

-- Masked `T.sync_warp(mask)` is refused by name.
example : UnifiedLaunch.resolveCut {} syncCursor
    (.invoke `T.sync_warp [.pos (.integer 1)]) thread0 emptyLayout =
    .error "sync_warp with a mask has no reading" := rfl

-- Plugging `CutSlot.resolveNamed` routes `T.sync_threads(id, n)` directly to the slot hook.
private def dummyNamedSlot : UnifiedLaunch.CutSlot :=
  { named := [0, 1]
    resolveNamed := some fun _ _ _ => .ok .finish }

example : UnifiedLaunch.resolveCut dummyNamedSlot syncCursor
    (.invoke `T.sync_threads [.pos (.integer 0), .pos (.integer 32)]) thread0 emptyLayout =
    .ok .finish := rfl

/-! ## 4. Refusal controls on `UnifiedLaunch.generatedStart` -/

-- (a) #3005 P18 guard: non-identifier storage name refused fail-closed.
private def badStorageArgs : ScaleArgs :=
  { mkArgs 0 0 with allocs := [⟨Name.mkStr .anonymous "a.b", .var (.string "int32") none⟩] }

#guard isErrEq (UnifiedLaunch.generatedStart badStorageArgs σ2 [] []) invalidStorageNameRefusal

-- (b) #2991 LoopControl: top-level `continue` outside a loop refused.
#guard isErrEq (UnifiedLaunch.generatedStart (mkArgs 0 0) σ2 [.continueLoop] [])
  LoopControl.outsideLoopRefusal

-- (c) #2988 ShuffleElect: partial-warp block (`48`) with `T.shuffle_elect(32)` refused.
private def electBody : List Statement :=
  [.branch (.call `T.shuffle_elect [.pos (.integer 32)]) [.assign (.variable `x) (.integer 1)] []]

#guard isErrEq (UnifiedLaunch.generatedStart (mkArgs 0 0 48) σ2 electBody [])
  ShuffleElect.wholeWarpRefusal

-- (d) #2993 VectorizedDesugar: cross-iteration dependent `T.vectorized(8)` refused.
private def badVecBody : List Statement :=
  [.loop [`k] `T.vectorized [.pos (.integer 8)]
    [.assign (.index `a [.atIndex (.binary .add (.ident `k) (.integer 1))])
      (.index `a [.atIndex (.ident `k)])]]

#guard isErrEq (UnifiedLaunch.generatedStart (mkArgs 0 0) σ2 badVecBody [])
  VectorizedDesugar.crossIterDepRefusal

/-! ## 5. Axiom audit -/

#axiomsClean UnifiedLaunch.dropRankTensorParams_of_not_hasRankTensor
#axiomsClean UnifiedLaunch.dropRankTensor_of_not_hasRankTensor
#axiomsClean UnifiedLaunch.elimContinueS_of_not_hasContinue
#axiomsClean UnifiedLaunch.elimContinueL_of_not_hasContinue
#axiomsClean UnifiedLaunch.resolveCut_default_eq_warp
#axiomsClean UnifiedLaunch.resolveCut_sync_warp
#axiomsClean UnifiedLaunch.resolveCut_named_default
#axiomsClean UnifiedLaunch.resolveCut_named_slot
#axiomsClean UnifiedLaunch.launchBody_of_not_hasContinue
#axiomsClean UnifiedLaunch.generatedStartAt_refused_storage
#axiomsClean UnifiedLaunch.generatedStartAt_of_clean
#axiomsClean UnifiedLaunch.threadLaunchAt_program
#axiomsClean UnifiedLaunch.threadLaunchAt_start
#axiomsClean UnifiedLaunch.threadLaunchAt_footprints
#axiomsClean UnifiedLaunch.rewrittenLaunchAt_program
#axiomsClean UnifiedLaunch.rewrittenLaunchAt_start
#axiomsClean UnifiedLaunch.rewrittenLaunchAt_refused
#axiomsClean UnifiedLaunch.rewrittenLaunchAt_footprints

end VeriTile.Tests.TileScaleUnifiedLaunch
