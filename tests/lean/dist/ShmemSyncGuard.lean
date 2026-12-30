import VeriTile.Dist
import VeriTile.TileLang
import VeriTile.TileLang.Exec.Footprint
import VeriTile.TileLang.Exec.Gemm
import VeriTile.Dist.Frontend.RegionHandoff
import VeriTile.Dist.Frontend.SignalExecution
import VeriTile.Dist.Frontend.SignalRegion
import VeriTile.Dist.Frontend.TritonDist.CdivNumerator
import VeriTile.Dist.Frontend.TritonDist.CheckedLaneScope
import VeriTile.Dist.Frontend.TritonDist.DL
import VeriTile.Dist.Frontend.TritonDist.DistProcedures
import VeriTile.Dist.Frontend.TritonDist.GridStep
import VeriTile.Dist.Frontend.TritonDist.LaneSource
import VeriTile.Dist.Frontend.TritonDist.LanguageExtra
import VeriTile.Dist.Frontend.TritonDist.RawKeywordConstants
import VeriTile.Dist.Frontend.TritonDist.RawPython
import VeriTile.Dist.Frontend.TritonDist.Segments
import VeriTile.Dist.Frontend.TritonDist.Shmem
import VeriTile.Dist.Frontend.TritonDist.SignedIntegers
import VeriTile.Dist.Frontend.TritonDist.Syntax
import VeriTile.Dist.Frontend.TritonDist.TypedPointers
import VeriTile.Dist.Frontend.TritonDist.WarpStride
import VeriTile.Dist.Frontend.TritonExt.Constexpr
import VeriTile.Dist.Frontend.TritonExt.LaunchQuery
import VeriTile.Dist.Frontend.TritonExt.MoeCdiv
import VeriTile.Dist.Frontend.TritonExt.MoeControls
import VeriTile.Dist.Frontend.TritonExt.MoeDType
import VeriTile.Dist.Frontend.TritonExt.MoeReturn
import VeriTile.Dist.Frontend.TritonExt.P2PBytes
import VeriTile.Dist.Frontend.TritonExt.PayloadForms
import VeriTile.Dist.Frontend.TritonExt.PointerCasts
import VeriTile.Dist.Frontend.TritonExt.PointerElementAlias
import VeriTile.Dist.Frontend.TritonExt.PointerOperands
import VeriTile.Dist.Frontend.TritonExt.ProcedureHelpers
import VeriTile.Dist.Frontend.TritonExt.Profiler
import VeriTile.Dist.Frontend.TritonExt.Range
import VeriTile.Dist.Frontend.TritonExt.SignedSum
import VeriTile.Dist.Frontend.TritonExt.SourceHelperSyntax
import VeriTile.Dist.Frontend.TritonExt.SourceHelpers
import VeriTile.Dist.Frontend.TritonExt.Swizzle
import VeriTile.Dist.Frontend.TritonExt.TensorDescriptor
import VeriTile.Dist.Frontend.TritonExt.WarpPrefix
import VeriTile.Dist.Frontend.TritonExt.WarpPrefixPremise
import VeriTile.Dist.Frontend.TritonExt.WarpPremise
import VeriTile.Dist.Frontend.TritonExt.WordPayload
import VeriTile.TileLang.DSL.Accepted
import VeriTile.TileLang.DSL.Alloc
import VeriTile.TileLang.DSL.Ast
import VeriTile.TileLang.DSL.Exports
import VeriTile.TileLang.DSL.Expr
import VeriTile.TileLang.DSL.Lower
import VeriTile.TileLang.DSL.Params
import VeriTile.TileLang.DSL.Syntax
import VeriTile.TileLang.DSL.Transfer
import VeriTile.TileLang.Scale.Mem
import VeriTile.TileLang.Scale.Comm
import VeriTile.TileLang.Scale.Args
import VeriTile.TileLang.Scale.Cursor
import VeriTile.TileLang.Scale.CursorMeta
import VeriTile.TileLang.Scale.CursorMetaWorker
import VeriTile.TileLang.Scale.CursorMetaWorkerExt
import VeriTile.TileLang.Scale.Scoped
import VeriTile.TileLang.Scale.BlockSend
import VeriTile.TileLang.Scale.BlockSendScoped
import VeriTile.TileLang.Scale.ThreadLaunch
import VeriTile.TileLang.Scale.TileLangLaunch
import VeriTile.TileLang.Scale.ThreadLaunchAt
import VeriTile.TileLang.Scale.MemCutMeta
import VeriTile.TileLang.Scale.WaitCutMeta
import VeriTile.TileLang.Scale.PutCutMeta
import VeriTile.TileLang.Scale.PutVecCutMeta
import VeriTile.TileLang.Scale.NestedLaunchAt
import VeriTile.TileLang.Scale.LaunchRewrite
import VeriTile.TileLang.Scale.ScalarAlloc
import VeriTile.TileLang.Scale.SignalFill
import VeriTile.TileLang.Scale.UniformCells
import VeriTile.TileLang.Scale.SyncCutMeta
import VeriTile.TileLang.Scale.BlocksCutMeta
import VeriTile.TileLang.Scale.CursorLoop
import VeriTile.TileLang.Scale.CursorWhile
import VeriTile.TileLang.Scale.UnifiedLaunch
import VeriTile.TileLang.Scale.NamedSyncCut
import VeriTile.TileLang.Scale.WarpOps
import VeriTile.TileLang.Scale.ShuffleElect
import VeriTile.TileLang.Scale.WarpShuffle
import VeriTile.TileLang.Scale.BoundConsts
import VeriTile.TileLang.Scale.BoundDynamic
import VeriTile.TileLang.Scale.ThreadReturn
import VeriTile.TileLang.Scale.ThreadReturnLaunch
import VeriTile.TileLang.Scale.ScalarRewrite
import VeriTile.TileLang.Scale.CastRewrite
import VeriTile.TileLang.Scale.VectorizedDesugar
import VeriTile.TileLang.Scale.LoopControl
import VeriTile.TileLang.Scale.CursorNested
import VeriTile.TileLang.Scale.WalkFacts
import VeriTile.TileLang.Scale.WalkFootprint
import VeriTile.TileLang.Scale.BuilderHome
import VeriTile.TileLang.Scale.WriteFootprint
import VeriTile.TileLang.Scale.StepScoped
import VeriTile.TileLang.Scale.WalkFootprintExtra
import VeriTile.TileLang.Scale.WarpSyncCut
import VeriTile.TileLang.Scale.LoopBarrier
import VeriTile.TileLang.Scale.PutBlockCut
import VeriTile.TileLang.Scale.PutBlockCutMeta
import VeriTile.TileLang.Scale.GetBlockCut
import VeriTile.TileLang.Scale.GetBlockCutMeta
import VeriTile.TileLang.Scale.BlockTransferProgram
import VeriTile.TileLang.Scale.BlockTransferProgramMeta
import VeriTile.TileLang.Scale.FenceSysCut
import VeriTile.TileLang.Scale.GetWarpCut
import VeriTile.TileLang.Scale.GetWarpCutMeta
import VeriTile.TileLang.Scale.MultimemCut
import VeriTile.TileLang.Scale.MultimemCutMeta
import VeriTile.TileLang.Scale.ResolverProgram
import VeriTile.TileLang.Scale.BoundRanks
import VeriTile.TileLang.Scale.Uint32GuardCut
import VeriTile.TileLang.Scale.PeerCopyCut
import VeriTile.TileLang.Scale.Uint32StoreCut
import VeriTile.TileLang.Scale.LocalNormalCopy
import VeriTile.TileLang.Scale.TileOriginCopy
import VeriTile.TileLang.Scale.Swizzle2dCut

/-! M6 (#1091), owner's decision of 2026-12-06, item (c): the NVSHMEM `sync` family is not
lowered to the PE-barrier event that M6 recognizes.

M6 recognizes a PE-barrier arrival by its event alone (`PendingArrival`: a shmem-mode
`add 1` on a rendezvous counter; recognition (i) of decision list m6). The instance table
gives the `sync` rows (`Rendezvous.shmemSync`; E-NV14: `sync` does not complete remote
updates) exactly that event, so a front end that lowered `sync` through the table would
get the completion premise and the `BarrierCompletionEdge` that `sync` does not have. No
front end does today: `Row.instantiate` has two definitions calling it outside the table,
`TileLang/Scale/Mem.lean`, which selects only TileScale access rows, and `BlocksCut.roundEvent`
(`TileLang/Scale/BlocksCut.lean`), which selects only the TileScale `sync_blocks` and
`barrier_blocks` rows (the theorem
`IssuerQuiet.from_signed_row` of tutorial 04 also calls it, on the `quiet` row), and the TritonDist
syntax refuses every `sync` name (`tests/lean/dist/TritonDistSyntax.lean`, `excluded`).

This test fails if a definition outside `VeriTile.Dist.Event.Instances` names
`Rendezvous.shmemSync` or one of the `sync` rows, among all definitions of the front-end
modules (every file under `VeriTile/Dist/Frontend` and `VeriTile/TileLang`, checked to be
imported here) and of `VeriTile.Dist`. `probe` below shows that it fires.

It also reads the shmem rows table `Rows.Shmem.rows` itself (#1307): it instantiates every
row for each issuer kind and fails if a row outside `arrivalAllowed` issues that event. The
allowed rows are the PE barrier rows, whose arrival `PendingArrival` is for, and the six
`sync` rows, which the table gives the same event and the scan above keeps out of every
front end. A new row of `Rows.Shmem.rows` that issues that event under a name not on the
list (for example a new `sync` row) fails here; rows are matched by source name, which is
unique in the table today. -/

namespace VeriTile.Tests.ShmemSyncGuard
open Lean Elab Command
open VeriTile.Dist VeriTile.Dist.Primitive

/-- The constructor and the table rows of the NVSHMEM `sync` family. -/
def syncNames : List Name :=
  [``Rendezvous.shmemSync, ``Rows.Shmem.«sync_all», ``Rows.Shmem.«sync_all_block»,
   ``Rows.Shmem.«sync_all_warp», ``Rows.Shmem.«sync», ``Rows.Shmem.«team_sync_block»,
   ``Rows.Shmem.«team_sync_warp»]

/-- Definitions outside the instance table whose type or body names a `sync` name. -/
def offenders (env : Environment) : Array Name := Id.run do
  let home := env.getModuleIdx? `VeriTile.Dist.Event.Instances
  let mut out := #[]
  for (n, ci) in env.constants.map₁.toList ++ env.constants.map₂.toList do
    let .defnInfo _ := ci | continue
    let idx := env.getModuleIdxFor? n
    if idx.isSome && idx == home then continue
    let mine := match idx with
      | none => Bool.true
      | some i => (env.header.moduleNames[i.toNat]?).any fun m =>
          (`VeriTile).isPrefixOf m || (`tests).isPrefixOf m
    if mine && syncNames.any (ci.getUsedConstantsAsSet.contains ·) then out := out.push n
  return out

/-- A lowering that reaches `sync` through the table; the scan must report it. -/
def probe (x : Args) : Option Instance := Row.instantiate Rows.Shmem.«sync_all» x

run_cmd do
  let env ← getEnv
  -- Every front-end file is imported, so a new one cannot escape the scan.
  for dir in ["VeriTile/Dist/Frontend", "VeriTile/TileLang"] do
    unless ← System.FilePath.isDir dir do throwError "missing directory {dir}"
    for file in ← System.FilePath.walkDir dir do
      if file.extension == some "lean" then
        let m := (file.withExtension "").components.foldl (fun n s => Name.str n s) .anonymous
        unless env.header.moduleNames.contains m do throwError "front-end module {m} is not imported by this guard"
  let bad := offenders env
  unless bad == #[``probe] do
    throwError "the NVSHMEM sync family is named outside the instance table: {bad}"

/-- The event `PendingArrival` recognises: a shmem-mode `add 1` on a rendezvous counter. -/
def arrival : Event → Bool
  | .bump ⟨.rendezvous _, .add, 1, .shmem _⟩ => Bool.true
  | _ => Bool.false

/-- The events an instance issues at its call and, for a transfer, at its completion. -/
def emitted : Instance → List Event
  | .events es => es
  | .group e es => e :: es
  | .lanes ls => ls.flatten
  | .barrier a r _ => [a, r]
  | .quiet _ g => [g]
  | .transfer p => p.callStep ++ (p.transfer.completion.map Event.bump).toList
  | _ => []

/-- The source names of the rows of `Rows.Shmem.rows` that issue `arrival` for some issuer
kind (a thread, a CTA, a warp; collectives called uniformly). Each kind gets one fixed
argument record (`epoch = count = 1`, one cell); every row of the table instantiates under
it, and in today's table only `instantiateRound` builds a rendezvous counter, whose event
shape does not depend on the arguments. A row that issued the event only for other
arguments would escape this scan. -/
def arrivalRows : List String :=
  let w : Addr := ⟨.global 0, "w", 0⟩
  let c : Cta := ⟨0, [0]⟩
  let args (a : Agent) : Args :=
    { issuer := a, cells := [w], src := [w], dst := [w], word := w, uniformCollective := Bool.true }
  let issues (r : Row) := [Agent.thread c 0 0, .cta c, .group c 0].any fun a =>
    (((r.instantiate (args a)).map emitted).getD []).any arrival
  (Rows.Shmem.rows.filter issues).map (·.sourceName)

/-- The PE barrier rows and the `sync` rows of `syncNames`. -/
def arrivalAllowed : List String :=
  ["barrier_all", "barrier_all_block", "barrier_all_warp", "barrier", "barrier_block",
   "barrier_warp", "sync_all", "sync_all_block", "sync_all_warp", "sync", "team_sync_block",
   "team_sync_warp"]

/-- No other shmem row issues the arrival event. -/
theorem only_allowed_rows_arrive : arrivalRows.filter (· ∉ arrivalAllowed) = [] := by decide

/-- The scan is not vacuous: it sees the arrival of every allowed row. -/
theorem allowed_rows_arrive : arrivalAllowed.filter (· ∉ arrivalRows) = [] := by decide

end VeriTile.Tests.ShmemSyncGuard
