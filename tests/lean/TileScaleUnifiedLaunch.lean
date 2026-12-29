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
    | .tensor .. | .scalar .. => none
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
    | .tensor .. | .scalar .. => none
  (scal ++ [`num_warps_per_rank, `num_threads_per_rank, `warps_per_rank, `threads_per_rank, `warps]).map
    fun n => (n, .integer (if n == `rank then 0 else configVal n))

private def hostPrelude (p : Program) : List Statement :=
  match Alloc.parts p with
  | .ok pts => pts.outside.filter fun
      | .assign _ (.call `T.dynamic _) => Bool.false
      | .assertStatic .. => Bool.false
      | _ => Bool.true
  | .error _ => []

-- Representative 17-thread-class sweep across both sender (bx=0) and receiver (bx=1) CTAs
-- (matching the 34 `(bx, tx)` thread-class sweep used in the refusal inventory).
private def k252628GridTxs : List (Nat × Nat) :=
  let txs := [0, 1, 2, 31, 32, 33, 63, 64, 65, 95, 96, 127, 128, 160, 255, 256, 767]
  ([0, 1]).flatMap fun b => txs.map fun tx => (b, tx)

private def isSiteHolding (signals : List Name) (s : Statement) : Bool :=
  Cursor.site signals s || Macro.anyNested (Cursor.site signals) s

-- Non-vacuous prefix check: step EVERY straight-line statement with `Expr.step` up to the first
-- statement that is or contains a `Cursor.site`, requiring at least `minSteps` clean steps and a
-- non-empty site-holding remainder.
private def stepsPrefixToSite (minSteps : Nat) (c : Cursor) : Bool :=
  let pre := c.todo.takeWhile fun s => !isSiteHolding c.signals s
  let tail := c.todo.drop pre.length
  pre.length ≥ minSteps && !tail.isEmpty && (pre.foldlM Expr.step (c.frame σ2)).isOk

-- K25 (`DispatchPatched.programP1P2`) through caller-applied `UnifiedLaunch.dropRankTensor` +
-- `UnifiedLaunch.launchBody` + `UnifiedLaunch.generatedStart` on ALL 34 `(bx, tx)` classes,
-- stepping the full straight-line prefix (including host prelude, ≥ 25 statements) up to the first
-- site-holding branch.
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
    let facts := paramFacts k25Norm ++ hostPrelude k25Norm ++
      [UnifiedLaunch.declareRank (mkArgs 0 0), SyncCut.declareThreads 768]
    let fullBody := facts ++ code
    k252628GridTxs.all fun (b, tx) =>
      let a0 := { mkArgs b tx 768 [] (paramConsts k25Norm) with binders }
      let a := Nested.entry allocs? a0
      isOkCursor (UnifiedLaunch.generatedStart a σ2 fullBody []) fun c =>
        !LoopControl.hasContinue c.todo &&
        !ShuffleElect.hasElectL c.todo &&
        !VectorizedDesugar.hasVectorized c.todo &&
        stepsPrefixToSite 25 c

-- K26 (`CachedDispatchPatched.programP1`) through caller-applied `UnifiedLaunch.dropRankTensor` +
-- `UnifiedLaunch.launchBody` + `UnifiedLaunch.generatedStart` on ALL 34 `(bx, tx)` classes,
-- stepping the full straight-line prefix (including host prelude, ≥ 21 statements) up to the first
-- site-holding branch.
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
    let facts := paramFacts k26Norm ++ hostPrelude k26Norm ++
      [UnifiedLaunch.declareRank (mkArgs 0 0), SyncCut.declareThreads 768]
    let fullBody := facts ++ code
    k252628GridTxs.all fun (b, tx) =>
      let a0 := { mkArgs b tx 768 [] (paramConsts k26Norm) with binders }
      let a := Nested.entry allocs? a0
      isOkCursor (UnifiedLaunch.generatedStart a σ2 fullBody []) fun c =>
        !LoopControl.hasContinue c.todo &&
        !ShuffleElect.hasElectL c.todo &&
        !VectorizedDesugar.hasVectorized c.todo &&
        stepsPrefixToSite 21 c

-- K28 (`CombinePatched.programP1`):
-- 1. `UnifiedLaunch.launchBody` still stops at owner-blocked gap 2 (`Scale.scopedBody`:
--    `only scalar allocations inside serial loops` at `DC:294` shaped `T.alloc_local`).
-- 2. Pass-level check on the unrewritten `Alloc.parts` body (which `launchBody` never produces):
--    `UnifiedLaunch.generatedStart` succeeds and steps the full straight-line prefix (including
--    host prelude) up to the first site-holding branch on ALL 34 `(bx, tx)` classes with zero
--    `continue`, zero `T.shuffle_elect`, and zero `T.vectorized` remaining.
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
    let facts := paramFacts k28Norm ++ hostPrelude k28Norm ++
      [UnifiedLaunch.declareRank (mkArgs 0 0), SyncCut.declareThreads 768]
    let fullBody := facts ++ pts.body
    k252628GridTxs.all fun (b, tx) =>
      let a := { mkArgs b tx 768 [] (paramConsts k28Norm) with binders := pts.binders }
      isOkCursor (UnifiedLaunch.generatedStart a σ2 fullBody []) fun c =>
        !LoopControl.hasContinue c.todo &&
        !ShuffleElect.hasElectL c.todo &&
        !VectorizedDesugar.hasVectorized c.todo &&
        stepsPrefixToSite 20 c

/-! ## 3. `#2916` `WarpSyncCut` + `#2887` `NamedSyncCut` named slot (`CutSlot`, `programWith`) -/

private def syncCursor : Cursor :=
  Cursor.start ⟨σ2, [(SyncCut.threadsName, .integer 128)], [], none⟩ []

private def syncWarpTodoCursor : Cursor :=
  Cursor.start ⟨σ2, [(SyncCut.threadsName, .integer 128)], [], none⟩ [.invoke `T.sync_warp []]

private def namedSyncTodoCursor : Cursor :=
  Cursor.start ⟨σ2, [(SyncCut.threadsName, .integer 128)], [], none⟩
    [.invoke `T.sync_threads [.pos (.integer 0), .pos (.integer 32)]]

private def thread0 : Agent := .thread cta0 0 0
private def emptyLayout : Addr → Option Frontend.SignalRegion.Reading := fun _ => none

-- Default `CutSlot` resolves `T.sync_warp()` via `#2916` `WarpSyncCut.resolveWarpBarrier []`.
#guard (syncCursor.resolveWarpBarrier [] (.invoke `T.sync_warp []) thread0).isOk

-- Launch-program witness: `(UnifiedLaunch.programWith {} ...).next` ACTUALLY emits the warp-barrier
-- event at `T.sync_warp()` (not `.finish` / refusal), matching `programWith_next_sync_warp`.
private def worker0 : Worker := (mkArgs 0 0 128).worker

example : (UnifiedLaunch.programWith {} worker0 emptyLayout 4).next (.ok syncWarpTodoCursor) σ2 =
    .emitGroup ⟨.thread cta0 0 0, WarpSyncCut.half [] cta0 0 0, .noValue⟩ []
      (fun _ => .ok (syncCursor.warpBarrierNext (.invoke `T.sync_warp []) 0)) := by
  have hw : (Cursor.start (syncWarpTodoCursor.frame σ2) [] []).resolveWarpBarrier []
      (.invoke `T.sync_warp []) worker0.agent =
      .ok (.emitGroup ⟨.thread cta0 0 0, WarpSyncCut.half [] cta0 0 0, .noValue⟩ []
        fun _ => .ok (syncCursor.warpBarrierNext (.invoke `T.sync_warp []) 0)) := by
    simpa [syncWarpTodoCursor, syncCursor, worker0, mkArgs, ScaleArgs.worker, ScaleArgs.execContext,
      ScaleArgs.threadAgent, ScaleArgs.warpIdx, ScaleArgs.linearThreadIdx, cta0, Worker.agent] using
      Cursor.resolveWarpBarrier_spec [] syncCursor (.invoke `T.sync_warp [])
        (c := cta0) (w := 0) (t := 0) (threads := 128) (k := 0)
        (by decide) (by decide) (by decide) (by decide)
  exact UnifiedLaunch.programWith_next_sync_warp rfl rfl rfl hw

-- Default `CutSlot` keeps DL-110 refusal on named `T.sync_threads(0, 32)` until `#2887` lands.
example : UnifiedLaunch.resolveCut {} syncCursor
    (.invoke `T.sync_threads [.pos (.integer 0), .pos (.integer 32)]) thread0 emptyLayout =
    .error "named sync_threads has no signed reading" := rfl

-- Masked `T.sync_warp(mask)` is refused by name.
example : UnifiedLaunch.resolveCut {} syncCursor
    (.invoke `T.sync_warp [.pos (.integer 1)]) thread0 emptyLayout =
    .error "sync_warp with a mask has no reading" := rfl

-- A sound named-barrier slot satisfying the named premise `CutSlot.Sound`: emits a CTA-scoped
-- release bump on declared barrier id `0 ∈ [0, 1]` and keeps `q.names` unchanged (preserving
-- `Expr.Scoped a`).
private def validNamedSlot : UnifiedLaunch.CutSlot :=
  { named := [0, 1]
    resolveNamed := some fun q _ a => match a with
      | .thread c _ _ =>
        .ok (.emitGroup ⟨a, .bump ⟨.phase c 0, .add, 1, .atomic .cta .release⟩, .noValue⟩ []
          fun _ => .ok q)
      | _ => .error "named sync_threads needs a thread agent" }

theorem validNamedSlot_sound : validNamedSlot.Sound := by
  intro q s a n h
  cases a with
  | thread c w t =>
    cases h
    refine ⟨rfl, rfl, rfl, ⟨c, 0, by simp [validNamedSlot], Or.inl ⟨.add, 1, .atomic .cta .release, rfl⟩⟩, ?_⟩
    intro rs p' hsc hp'
    cases hp'
    exact hsc
  | cta _ | rank _ | group _ =>
    cases h

-- Plugging `validNamedSlot` routes `T.sync_threads(0, 32)` through `resolveCut` AND `cutInWith`.
example : UnifiedLaunch.resolveCut validNamedSlot syncCursor
    (.invoke `T.sync_threads [.pos (.integer 0), .pos (.integer 32)]) thread0 emptyLayout =
    .ok (.emitGroup ⟨thread0, .bump ⟨.phase cta0 0, .add, 1, .atomic .cta .release⟩, .noValue⟩ []
      fun _ => .ok syncCursor) := rfl

example : UnifiedLaunch.cutInWith validNamedSlot worker0 emptyLayout namedSyncTodoCursor
    (namedSyncTodoCursor.frame σ2) =
    .ok (.emitGroup ⟨thread0, .bump ⟨.phase cta0 0, .add, 1, .atomic .cta .release⟩, .noValue⟩ []
      fun _ => .ok syncCursor) := by
  unfold namedSyncTodoCursor Cursor.start
  rw [UnifiedLaunch.cutInWith]
  dsimp only
  split
  · rename_i _ _ _ _ _ hu
    have hunit : Unroll.unitHead? [] (.invoke `T.sync_threads [.pos (.integer 0), .pos (.integer 32)]) = none :=
      Unroll.unitHead_site (by decide)
    rw [hunit] at hu
    cases hu
  · rfl

-- Nested unrolled unit iteration containing `T.sync_warp()` exercises the `unitHead?` arm of
-- `cutInWith` (covers Mutation M4: replacing `resolveCut slot` with `Cursor.resolveCut` there fails).
private def nestedSyncWarpTodoCursor : Cursor :=
  Cursor.start ⟨σ2, [(SyncCut.threadsName, .integer 128)], [], none⟩
    [Unroll.unit `i 0 [.invoke `T.sync_warp []]]

example : ∃ k, UnifiedLaunch.cutInWith {} worker0 emptyLayout nestedSyncWarpTodoCursor
    (nestedSyncWarpTodoCursor.frame σ2) =
    .ok (.emitGroup ⟨thread0, WarpSyncCut.half [] cta0 0 0, .noValue⟩ [] k) := by
  have hu : Unroll.unitHead? [] (Unroll.unit `i 0 [.invoke `T.sync_warp []]) =
      some (`i, 0, [], .invoke `T.sync_warp [], []) := by
    simp [Unroll.unitHead?, Unroll.unit, List.dropWhile, Unroll.replayable, Cursor.site,
      Elab.isSyncCall, Macro.rebinds]
    rfl
  have hunit : Unroll.unitHead? [] (.invoke `T.sync_warp []) = none :=
    Unroll.unitHead_site (by decide)
  have hw : (Cursor.start (Unroll.enter (nestedSyncWarpTodoCursor.frame σ2) `i 0) [] []).resolveWarpBarrier []
      (.invoke `T.sync_warp []) worker0.agent =
      .ok (.emitGroup ⟨thread0, WarpSyncCut.half [] cta0 0 0, .noValue⟩ []
        fun _ => .ok ((Cursor.start (Unroll.enter (nestedSyncWarpTodoCursor.frame σ2) `i 0) [] []).warpBarrierNext
          (.invoke `T.sync_warp []) 0)) := by
    simpa [nestedSyncWarpTodoCursor, Unroll.enter, Cursor.start, Cursor.frame, worker0, mkArgs,
      ScaleArgs.worker, ScaleArgs.execContext, ScaleArgs.threadAgent, ScaleArgs.warpIdx,
      ScaleArgs.linearThreadIdx, cta0, thread0, Worker.agent] using
      Cursor.resolveWarpBarrier_spec []
        (Cursor.start (Unroll.enter (nestedSyncWarpTodoCursor.frame σ2) `i 0) [] [])
        (.invoke `T.sync_warp [])
        (c := cta0) (w := 0) (t := 0) (threads := 128) (k := 0)
        (by decide) (by decide) (by decide) (by decide)
  rw [UnifiedLaunch.cutInWith]
  dsimp only [nestedSyncWarpTodoCursor, Cursor.start]
  rw [hu]
  dsimp only [Cursor.frame]
  simp only [List.contains_nil, Bool.false_eq_true, ↓reduceIte]
  rw [show (Exec.stmtsFx worker0 []).run
      (Unroll.enter { memory := σ2, names := [(SyncCut.threadsName, .integer 128)] } `i 0) =
      .ok (Unroll.enter (nestedSyncWarpTodoCursor.frame σ2) `i 0) from rfl]
  simp only [hunit, Option.isSome_none, Bool.false_eq_true, ↓reduceIte, UnifiedLaunch.resolveCut]
  dsimp only [Cursor.start] at hw
  rw [hw]
  exact ⟨_, rfl⟩

/-! ## 4. Refusal controls and elected-lane parameterization on `UnifiedLaunch.generatedStartAt` -/

-- (a) #3005 P18 guard: non-identifier storage name refused fail-closed.
private def badStorageArgs : ScaleArgs :=
  { mkArgs 0 0 with allocs := [⟨Name.mkStr .anonymous "a.b", .var (.string "int32") none⟩] }

#guard isErrEq (UnifiedLaunch.generatedStart badStorageArgs σ2 [] []) invalidStorageNameRefusal

-- (b) #2991 LoopControl: top-level `continue` outside a loop refused.
#guard isErrEq (UnifiedLaunch.generatedStart (mkArgs 0 0) σ2 [.continueLoop] [])
  LoopControl.outsideLoopRefusal

-- (c) #2988 ShuffleElect: partial-warp block (`48`) with `T.shuffle_elect(32)` refused, and
-- `ℓ = 1` vs `ℓ = 0` genuinely elects lane 1 vs lane 0.
private def electBody : List Statement :=
  [.branch (.call `T.shuffle_elect [.pos (.integer 32)]) [.assign (.variable `x) (.integer 1)] []]

#guard isErrEq (UnifiedLaunch.generatedStart (mkArgs 0 0 48) σ2 electBody [])
  ShuffleElect.wholeWarpRefusal

#guard isOkCursor (UnifiedLaunch.generatedStartAt 0 (mkArgs 0 1 64) σ2 electBody []) fun c =>
  c.todo == [.branch (.boolean Bool.false) [.assign (.variable `x) (.integer 1)] []]
#guard isOkCursor (UnifiedLaunch.generatedStartAt 1 (mkArgs 0 1 64) σ2 electBody []) fun c =>
  c.todo == [.branch (.boolean Bool.true) [.assign (.variable `x) (.integer 1)] []]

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
#axiomsClean UnifiedLaunch.CutSlot.Sound.default
#axiomsClean UnifiedLaunch.resolveCut_default_eq_warp
#axiomsClean UnifiedLaunch.resolveCut_sync_warp
#axiomsClean UnifiedLaunch.resolveCut_named_default
#axiomsClean UnifiedLaunch.resolveCut_named_slot
#axiomsClean UnifiedLaunch.resolveCut_named_sound
#axiomsClean UnifiedLaunch.cutAfterWith_memory
#axiomsClean UnifiedLaunch.cutInWith_memory
#axiomsClean UnifiedLaunch.cutInWith_sync_warp
#axiomsClean UnifiedLaunch.checkWith_memory
#axiomsClean UnifiedLaunch.walkWith_sound
#axiomsClean UnifiedLaunch.programWith_sound
#axiomsClean UnifiedLaunch.programWith_next_determine
#axiomsClean UnifiedLaunch.programWith_next_sync_warp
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
#axiomsClean VeriTile.Tests.TileScaleUnifiedLaunch.validNamedSlot_sound

end VeriTile.Tests.TileScaleUnifiedLaunch
