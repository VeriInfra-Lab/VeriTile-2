import VeriTile.TileLang.Scale.WarpShuffleShared
import VeriTile.TileLang.Scale.BoundConsts
import VeriTile.TileLang.Ops.GemmSupportConservative
import VeriTile.Meta.StatementAudit
import bench.tilelang.deepep_v1.intranode.References.NotifyDispatchPatched
import bench.tilelang.deepep_v1.intranode.References.DispatchPatched
import bench.tilelang.deepep_v1.intranode.References.CachedDispatchPatched
import bench.tilelang.deepep_v1.intranode.References.CachedNotifyCombinePatched
import bench.tilelang.deepep_v1.intranode.References.CombinePatched

/-! Tests for `#2804` candidate Option (a) (`VeriTile.TileLang.Scale.WarpShuffleShared`, branch
`agy/2804-shuffle-exchange-a`, waiting on owner route):

1. **K27 `M = 1` reaches the runtime operand `send_head[0, 0]`:**
   - On the quoted `CachedNotifyCombinePatched.program` (`num_ranks = 1`, `num_channels = 1`,
     `num_recv_tokens = 1`, `threads = [128, 1, 1]`, `bx = 1`), `sharedExchangeStart` lowers `DC:62`
     (`head = T.tvm_warp_shuffle(-1, current_head[0], j, 32, 32)`) to CTA-shared write
     `#warp_exchange[0, 0, #warp_occurrence[0], l] = current_head[0]`, `T.sync_warp()`, peer read
     `head = #warp_exchange[0, 0, #warp_occurrence[0], j % 32]`, and `#warp_occurrence[0] += 1`.
   - Computable end-to-end execution across lane `0` (loading `send_head[0, 0] = v` for both `v = 42`
     and `v = -1`, writing `#warp_exchange[0, 0, 0, 0] = v`, synchronizing via `WarpSyncCut` bump
     and wait halves across `exitAtWithPhase`) and peer lane `1` (reading `#warp_exchange[0, 0, 0, 0]
     = v` from CTA-shared memory with zero oracle start-state seeding) shows `head = v` reaches the
     runtime operand on both lanes, and lane `0` updates `send_head[0, 0]` to `-33554433` when
     `v = -1` and leaves it `42` when `v = 42`.
   - Kernel-checked theorem `k27_m1_exitAtWithPhase_vs_unroll` proves `exitAtWithPhase` propagates
     `WarpSyncCut.phaseName` (`0 → 1 → 2`) out of nested `for j` inside `for token_idx_tail` where
     `Unroll.exitAt` returns `.error Unroll.scopeRefusal`.
   - Kernel-checked theorem `k27_m1_launch_footprints` instantiates
     `sharedExchangeRewrittenLaunchAt_footprints` on K27.
2. **All 5 exchange kinds (`.idx` dynamic & literal, `.up`, `.down`, `.sum`, `.any`):**
   - Verified operationally through CTA-shared `[numWarps, sites, bound, 32]` writes and peer reads.
3. **K23 / K25 / K26 / K27 / K28 row-by-row impact audit under Option (a):**
   - **K23 (`NotifyDispatchPatched.programP1`):** `sharedExchangeStart` clears `DD:111`
     (`T.warp_reduce_sum`), inserts `T.sync_warp()` inside `for channel_id in T.serial(warp_id,
     num_channels, num_warps)`, and BOTH `for i` and `for channel_id` pass `Unroll.dynamicCells?`
     (since `Unroll.constantStep` admits the bound identifier step `num_warps`, `#2804 P5`).
   - **K25 (`DispatchPatched.programP1P2`):** `DD:440`/`DD:442` lower cleanly to write +
     `T.sync_warp()` + peer read (outside any loop); all site-hiding loops still pass
     `Unroll.dynamicCells?`.
   - **K26 (`CachedDispatchPatched.programP1`):** `DD:682`/`DD:684` lower cleanly (outside any loop);
     all site-hiding loops still pass `Unroll.dynamicCells?`.
   - **K27 (`CachedNotifyCombinePatched.program`):** `DC:62` lowers cleanly; BOTH `for token_idx_tail`
     and nested `for j` pass `Unroll.dynamicCells?`.
   - **K28 (`CombinePatched.programP1`, pass-level):** lowers BOTH `DC:285` (`while T.warp_any` →
     `while true` + `elimBreakL`, 0 `T.warp_any` / 0 own `break` / 0 `continue` left) AND `DC:297`
     (`for i in T.serial(num_ranks)` passes `Unroll.dynamicCells?`), while quoted K28 `launchBody`
     still stops at owner-blocked gap 2 (`DC:294`).
4. **Axiom audit (`#axiomsClean`)** on every theorem of `WarpShuffleShared`. -/

namespace VeriTile.Tests.TileScaleWarpShuffleShared
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale
open VeriTile.TileLang.Scale.WarpShuffleShared

private def cta0 : Cta := ⟨0, [0]⟩
private def cta1 : Cta := ⟨0, [1]⟩

private def σZero (sendHead0 : Int := 0) : DistState :=
  let sendAddr : Addr := ⟨.global 0, ⟨"send_head"⟩, 0⟩
  ⟨2, fun p =>
      if p == sendAddr then VeriTile.Triton.MemCell.of .int sendHead0
      else VeriTile.Triton.MemCell.of .int (0 : Int),
    (DistState.single default).context⟩

private def configVal (n : Name) : Nat :=
  match n.toString with
  | "num_ranks" => 2 | "num_experts" => 4 | "num_channels" => 2 | "num_tokens" => 4
  | "num_recv_tokens" => 4 | "hidden" => 8 | "num_topk" => 2 | "expert_alignment" => 1
  | "num_max_send_tokens" => 2 | "num_recv_buffer_tokens" => 4 | "num_worst_tokens" => 0
  | "num_warps_per_rank" => 3 | "num_threads_per_rank" => 96 | "warps_per_rank" => 3
  | "threads_per_rank" => 96 | "warps" => 24 | "num_warps" => 24 | "threads" => 768
  | "experts_per_sm" => 2 | "ranks_per_sm" => 1 | "num_local_experts" => 2
  | _ => 2

private def baseConsts : List (Name × Expr.Scalar) :=
  [`num_ranks, `num_experts, `num_channels, `num_tokens, `num_recv_tokens, `hidden, `num_topk,
   `expert_alignment, `num_max_send_tokens, `num_recv_buffer_tokens, `num_worst_tokens,
   `num_warps_per_rank, `num_threads_per_rank, `warps_per_rank, `threads_per_rank, `warps,
   `num_warps, `threads, `experts_per_sm, `ranks_per_sm, `num_local_experts].map
    fun n => (n, .integer (configVal n))

private def mkArgs (T bx tx : Nat) (binders : List Name) (allocs : List Allocation := [])
    (tensors : List (Name × Expr.Scalar) := []) (consts : List (Name × Expr.Scalar) := baseConsts) :
    ScaleArgs :=
  { rank := 0
    numRanks := 2
    cta := ⟨0, [bx]⟩
    grid := [2]
    binders := binders
    threads := [T, 1, 1]
    threadCoord := [tx, 0, 0]
    tensors := tensors
    allocs := allocs
    consts := consts
    support := Ops.supportConservative }

private def bodyOf (p : Program) : List Statement :=
  match Alloc.parts p with | .ok pts => pts.body | .error _ => []

private def bindersOf (p : Program) : List Name :=
  match Alloc.parts p with | .ok pts => pts.binders | .error _ => [`bx]

private def outerOf (p : Program) : List Name :=
  match Alloc.parts p with | .ok pts => pts.host ++ pts.binders | .error _ => []

private def prepared (p : Program) : Except String (Option (List Allocation) × List Statement) :=
  UnifiedLaunch.launchBody (outerOf p) (bodyOf p)

mutual
private def collectStmtS (p : Statement → Bool) : Statement → List Statement
  | s@(.branch _ y n) => (if p s then [s] else []) ++ collectStmtsS p y ++ collectStmtsS p n
  | s@(.loop _ _ _ b) => (if p s then [s] else []) ++ collectStmtsS p b
  | s@(.whileLoop _ b) => (if p s then [s] else []) ++ collectStmtsS p b
  | s@(.role _ b) => (if p s then [s] else []) ++ collectStmtsS p b
  | s@(.kernel _ _ b) => (if p s then [s] else []) ++ collectStmtsS p b
  | s => if p s then [s] else []

private def collectStmtsS (p : Statement → Bool) : List Statement → List Statement
  | [] => []
  | s :: ss => collectStmtS p s ++ collectStmtsS p ss
end

private def collectStmts (p : Statement → Bool) (ss : List Statement) : List Statement :=
  collectStmtsS p ss

private partial def hasCallV (fn : Name) : Value → Bool
  | .call f as => f == fn || as.any fun | .pos v | .keyword _ v => hasCallV fn v
  | .binary _ a b => hasCallV fn a || hasCallV fn b
  | .neg a | .not a => hasCallV fn a
  | .conditional a b c => hasCallV fn a || hasCallV fn b || hasCallV fn c
  | .tuple xs | .list xs => xs.any (hasCallV fn)
  | .index _ cs => cs.any fun
      | .atIndex v => hasCallV fn v
      | .slice a b => (a.map (hasCallV fn)).getD Bool.false || (b.map (hasCallV fn)).getD Bool.false
  | _ => Bool.false

private partial def hasCallS (fn : Name) : Statement → Bool
  | .assign _ v | .update _ _ v | .ret v | .assertStatic v _ => hasCallV fn v
  | .invoke f as => f == fn || as.any fun | .pos v | .keyword _ v => hasCallV fn v
  | .branch c y n => hasCallV fn c || y.any (hasCallS fn) || n.any (hasCallS fn)
  | .loop _ _ as b => as.any (fun | .pos v | .keyword _ v => hasCallV fn v) || b.any (hasCallS fn)
  | .whileLoop c b | .role c b => hasCallV fn c || b.any (hasCallS fn)
  | .kernel g _ b => g.any (fun | .pos v | .keyword _ v => hasCallV fn v) || b.any (hasCallS fn)
  | _ => Bool.false

private def hasCallL (fn : Name) (ss : List Statement) : Bool := ss.any (hasCallS fn)

private def startSharedOf (p : Program) (T bx tx : Nat)
    (tensors : List (Name × Expr.Scalar) := [])
    (consts : List (Name × Expr.Scalar) := baseConsts)
    (σ : DistState := σZero 0) : Except String Cursor := do
  let p' := UnifiedLaunch.dropRankTensor p
  let (allocs?, code) ← prepared p'
  let a0 := mkArgs T bx tx (bindersOf p') [] tensors consts
  let a := Nested.entry allocs? a0
  sharedExchangeStart a σ (SyncCut.declareThreads T :: code) []

private def startSharedRawOf (p : Program) (T bx tx : Nat) : Except String Cursor := do
  let p' := UnifiedLaunch.dropRankTensor p
  let a := mkArgs T bx tx (bindersOf p') [] [] baseConsts
  sharedExchangeStart a (σZero 0) (SyncCut.declareThreads T :: bodyOf p') []

private def cellsOf (p : Program) (T bx tx : Nat) : List Name :=
  match prepared (UnifiedLaunch.dropRankTensor p) with
  | .ok (allocs?, _) =>
    let a := Nested.entry allocs? (mkArgs T bx tx (bindersOf (UnifiedLaunch.dropRankTensor p)))
    Unroll.threadScalarCells a.allocs
  | .error _ => []

private def loopClearsAt (cells : List Name) (code : List Statement) (binder : Name) : Bool :=
  let ls := collectStmts (fun
    | .loop bs _ _ _ => bs.contains binder
    | _ => Bool.false) code
  !ls.isEmpty && ls.all fun l =>
    !Macro.anyNested (Cursor.site []) l || (Unroll.dynamicCells? cells [] l).isSome

private def isOkC (x : Except String Cursor) (pred : Cursor → Bool) : Bool :=
  match x with | .ok c => pred c | .error _ => Bool.false

/-! ## 1. K27 `M = 1` end-to-end operational execution reaching `send_head[0, 0]` -/

private def k27P := VeriTile.Bench.References.CachedNotifyCombinePatched.program

private def k27M1Consts : List (Name × Expr.Scalar) :=
  [(`num_ranks, .integer 1), (`num_channels, .integer 1), (`num_recv_tokens, .integer 1)]

private def k27M1Tensors : List (Name × Expr.Scalar) :=
  [(`send_head, .region ⟨⟨.global 0, ⟨"send_head"⟩, 0⟩, Expr.denseAxes [1, 1], .int, Bool.false⟩)]

/-- Concrete K27 `M = 1` start cursor for lane `tx` (`bx = 1`, `num_ranks = 1`, `num_channels = 1`,
`num_recv_tokens = 1`, `threads = [128, 1, 1]`). Notice `σZero v` leaves every `#warp_exchange`
cell at `0` (no oracle seeding). -/
private def k27M1Start (tx : Nat) (v : Int) : Except String Cursor :=
  startSharedOf k27P 128 1 tx k27M1Tensors k27M1Consts (σZero v)

-- K27 M=1 starts cleanly on both lane 0 and peer lane 1, binding `#warp_exchange` in `.shared cta1`
-- with shape `[4, 1, 2^31, 32]`, and emitting `T.sync_warp()` inside `for j`.
#guard isOkC (k27M1Start 0 42) fun c =>
  !hasCallL `T.tvm_warp_shuffle c.todo &&
  (collectStmts (fun s => s == syncWarpStmt) c.todo).length == 1 &&
  loopClearsAt (cellsOf k27P 128 1 0) c.todo `token_idx_tail &&
  loopClearsAt (cellsOf k27P 128 1 0) c.todo `j &&
  match c.names.lookup WarpShuffle.exchangeName with
  | some (.region r) => r.base.space == .shared cta1 && r.axes.map (·.extent) == [4, 1, WarpShuffle.occurrenceBound, 32]
  | _ => Bool.false

/-- Negative-safe helper for `T.ld` when `v < 0`: write signed `Int` directly into the target cell. -/
private def writeSignedCell (f : Expr.Frame) (dst : Name) (dcs : List Index) (z : Int) :
    Except String Expr.Frame := do
  let some (.region rDst) := f.names.lookup dst | throw "unbound T.ld target"
  let subD ← Expr.subscripts f dcs
  let cellD ← rDst.select subD
  let σ' : DistState :=
    { f.memory with cell := Function.update f.memory.cell cellD.base (VeriTile.Triton.MemCell.of .int z) }
  return { f with memory := σ' }

/-- Result of stepping a lane's lowered K27 `M = 1` statements until either the first
`T.sync_warp()` barrier or completion (`#3024` review fix: reader-first barrier interleaving). -/
private inductive K27StepOut where
  | paused (f : Expr.Frame) (syncStmt : Statement) (rest : List Statement)
  | done (f : Expr.Frame)

/-- Step the lowered K27 `M = 1` statements on `Expr.Frame`, pausing at `T.sync_warp()` so a
two-lane schedule can run the reader (lane 1) first and block it until the writer (lane 0)
reaches the warp barrier. When `T.sync_warp()` is missing, lane 1 runs past the peer read before
lane 0 writes, turning the pure value guards RED with no sync-flag check needed. -/
private partial def stepK27M1UntilSync (w : Worker) (f : Expr.Frame) (ss : List Statement) :
    Except String K27StepOut := do
  match ss with
  | [] => return .done f
  | s :: rest =>
    match s with
    | .assign (.variable nm) (.call `T.alloc_var as) =>
      let form ← Alloc.form .tileScale `T.alloc_var as
      let f' ← Exec.allocate w.storage w.cta f ⟨nm, form⟩ w.tid w.consts
      stepK27M1UntilSync w f' rest
    | .assign (.variable nm) (.call `T.get_thread_binding []) =>
      match w.agent with
      | .thread _ _ t =>
        let f' ← Expr.step f (.assign (.variable nm) (.integer t))
        stepK27M1UntilSync w f' rest
      | _ => throw "thread binding requires thread agent"
    | .invoke `T.sync_warp [] =>
      return .paused f s rest
    | .invoke `T.ld [.pos (.index src cs), .pos (.index dst dcs), .keyword `nc (.boolean Bool.true)] =>
      let some (.region rSrc) := f.names.lookup src | throw "unbound T.ld source"
      let subS ← Expr.subscripts f cs
      let cellS ← rSrc.select subS
      let some z := (f.memory.cell cellS.base).readAs .int | throw "non-int T.ld cell"
      let f' ← writeSignedCell f dst dcs z
      stepK27M1UntilSync w f' rest
    | .branch c yes no =>
      match ← Expr.eval f c with
      | .boolean Bool.true => stepK27M1UntilSync w f (yes ++ rest)
      | .boolean Bool.false => stepK27M1UntilSync w f (no ++ rest)
      | _ => throw "non-bool branch"
    | .loop [b] `T.serial args body =>
      let vs : List Expr.Scalar ← args.mapM fun
        | .pos v => Expr.eval f v
        | .keyword _ v => Expr.eval f v
      let iterVal? : Option Int :=
        match vs with
        | [.integer stop] => if 0 < stop then some 0 else none
        | [.integer start, .integer stop, .integer step] =>
          if (step > 0 && start < stop) || (step < 0 && start > stop) then some start else none
        | _ => none
      match iterVal? with
      | none => stepK27M1UntilSync w f rest
      | some iv =>
        -- Unroll the single M=1 iteration inline (all names inside body are fresh/loop-scoped)
        -- so a `T.sync_warp()` inside `for j` pauses cleanly with its continuation `rest` intact.
        let fIn : Expr.Frame := { f with names := (b, .integer iv) :: f.names, fixed := b :: f.fixed }
        stepK27M1UntilSync w fIn (body ++ rest)
    | _ =>
      let f' ← Expr.step f s
      stepK27M1UntilSync w f' rest

/-- Fire one `WarpSyncCut` barrier event (`bump` or `wait`) on a shared `Dist.Machine`, enforcing
the real `Counter.value` threshold (`count ≥ 32`) on the odd `wait` half. -/
private def fireWarpSyncOnMachine (m : Dist.Machine) (a : Agent) (ev : Event) :
    Except String Dist.Machine :=
  match ev with
  | .bump b =>
    .ok { m with history := m.history ++ [Occurrence.issued a ⟨a, .bump b, .noValue⟩] }
  | .wait c cmp n m' =>
    let curCount := Counter.value (fun _ => 0) m.trace c
    let ok := match cmp with
      | .eq => curCount == n
      | .ne => curCount != n
      | .ge => curCount ≥ n
      | .le => curCount ≤ n
      | .gt => curCount > n
      | .lt => curCount < n
    if ok then
      .ok { m with history := m.history ++ [Occurrence.issued a ⟨a, .wait c cmp n m', .noValue⟩] }
    else
      .error s!"warp sync wait blocked: count={curCount} < {n}"
  | _ => .error "expected WarpSyncCut bump or wait event"

/-- **Shared-`Dist.Machine` 32-lane `WarpSyncCut` model run (no test-harness cell copy):**
Runs all 32 lanes of `cta1` warp 0 from their generated `k27M1Start l v` cursors on **one shared
`Dist.Machine`** (`mem : DistState`, `history : History`), gating the `T.sync_warp()` wait on the
real `Counter.value` quorum (`count ≥ 32`) over `m.trace`:
1. **Lane 1 (reader) runs FIRST** on `m₀.mem = σZero v` (all `#warp_exchange` cells = `0`).
   With `T.sync_warp()` present, lane 1 writes its own cell `#warp_exchange[0,0,0,1] = -1` into
   the shared `m.mem`, pauses at `T.sync_warp()`, emits `WarpSyncCut.half [] cta1 0 0` (bump),
   and advances to `k = 1` (`wait .ge 32`). Its wait is **blocked** (`Counter.value = 1 < 32`).
   Without `T.sync_warp()`, lane 1 never pauses and reads stale `0` directly from `m₀.mem` (RED).
2. **Lanes `0` and `2..31` run SECOND** on **the same shared `m.mem`**, each writing its own
   pairwise-disjoint cell (lane 0 writes `v` into `sharedExchangeAddr cta1 1 occurrenceBound 0 0 0 0`
   directly in `m.mem`) and firing `WarpSyncCut.half [] cta1 0 0` (bringing `Counter.value` to `32`).
3. **Quorum reached (`Counter.value = 32 ≥ 32`):** lane 1's `WarpSyncCut.half [] cta1 0 1` wait
   fires on `m`, and lane 1 resumes on **that exact shared `m.mem`** (zero harness cell copy!) to
   read lane 0's `v` from `m.mem`.
Returns `(exVal, lh0, sendVal, lh1, blockedCount, releaseCount)`. -/
private def runK27M1WarpSyncModel (v : Int) :
    Except String (Int × Int × Int × Int × Nat × Nat) := do
  let (allocs?, _) ← prepared (UnifiedLaunch.dropRankTensor k27P)
  let mkWorker (tx : Nat) : Worker :=
    (Nested.entry allocs? (mkArgs 128 1 tx (bindersOf k27P) [] k27M1Tensors k27M1Consts)).worker
  let syncObj := WarpSyncCut.phaseObject [] cta1 0
  let mut m : Dist.Machine := ⟨σZero v, [], []⟩
  -- Step 1: Lane 1 (reader) runs FIRST on shared `m.mem`.
  let c1 ← k27M1Start 1 v
  let w1 := mkWorker 1
  let f1Start : Expr.Frame := { c1.frame m.mem with names := k27M1Consts ++ c1.names }
  let out1 ← stepK27M1UntilSync w1 f1Start c1.todo
  let paused1? ← match out1 with
    | .done f1Early =>
      m := { m with mem := f1Early.memory }
      pure (Sum.inl f1Early)
    | .paused f1Pre s1 rest1 =>
      m := { m with mem := f1Pre.memory }
      let q10 := Cursor.start f1Pre rest1 []
      match ← q10.resolveWarpBarrier [] s1 w1.agent with
      | .emitGroup h10 [] k10 =>
        m ← fireWarpSyncOnMachine m w1.agent h10.event
        let q11 ← k10 [none]
        pure (Sum.inr (q11, s1, rest1))
      | _ => throw "expected lane 1 bump emitGroup"
  -- Record counter before remaining 31 lanes arrive (must be 1 < 32 when paused).
  let blockedCount := Counter.value (fun _ => 0) m.trace syncObj
  -- Verify lane 1's wait is blocked before quorum if lane 1 paused.
  match paused1? with
  | .inr (q11, s1, _) =>
    match ← q11.resolveWarpBarrier [] s1 w1.agent with
    | .emitGroup h11 [] _ =>
      match fireWarpSyncOnMachine m w1.agent h11.event with
      | .ok _ => throw "expected lane 1 wait to block before 32 arrivals"
      | .error _ => pure ()
    | _ => throw "expected lane 1 wait emitGroup"
  | .inl _ => pure ()
  -- Step 2: Lane 0 (writer) and lanes 2..31 run on THE SAME SHARED `m.mem`.
  let c0 ← k27M1Start 0 v
  let w0 := mkWorker 0
  let f0Start : Expr.Frame := { c0.frame m.mem with names := k27M1Consts ++ c0.names }
  let out0 ← stepK27M1UntilSync w0 f0Start c0.todo
  let paused0? ← match out0 with
    | .done f0End =>
      m := { m with mem := f0End.memory }
      pure (Sum.inl f0End)
    | .paused f0Pre s0 rest0 =>
      m := { m with mem := f0Pre.memory }
      let q00 := Cursor.start f0Pre rest0 []
      match ← q00.resolveWarpBarrier [] s0 w0.agent with
      | .emitGroup h00 [] k00 =>
        m ← fireWarpSyncOnMachine m w0.agent h00.event
        let q01 ← k00 [none]
        pure (Sum.inr (q01, s0, rest0))
      | _ => throw "expected lane 0 bump emitGroup"
  -- Remaining 30 lanes (2..31) run on THE SAME SHARED `m.mem` and arrive at `T.sync_warp()`.
  for tx in (List.range 30).map (· + 2) do
    let cL ← k27M1Start tx v
    let wL := mkWorker tx
    let fLStart : Expr.Frame := { cL.frame m.mem with names := k27M1Consts ++ cL.names }
    match ← stepK27M1UntilSync wL fLStart cL.todo with
    | .done fLEnd => m := { m with mem := fLEnd.memory }
    | .paused fLPre sL restL =>
      m := { m with mem := fLPre.memory }
      let qL0 := Cursor.start fLPre restL []
      match ← qL0.resolveWarpBarrier [] sL wL.agent with
      | .emitGroup hL0 [] _ =>
        m ← fireWarpSyncOnMachine m wL.agent hL0.event
      | _ => throw "expected peer lane bump emitGroup"
  let releaseCount := Counter.value (fun _ => 0) m.trace syncObj
  -- Step 3: Quorum reached (`releaseCount == 32`): fire wait and resume lane 0 and lane 1 on `m.mem` (ZERO copy).
  let f0 ← match paused0? with
    | .inl f0End => pure f0End
    | .inr (q01, s0, rest0) =>
      match ← q01.resolveWarpBarrier [] s0 w0.agent with
      | .emitGroup h01 [] k01 =>
        m ← fireWarpSyncOnMachine m w0.agent h01.event
        let q02 ← k01 [none]
        match ← stepK27M1UntilSync w0 (q02.frame m.mem) rest0 with
        | .done f0End =>
          m := { m with mem := f0End.memory }
          pure f0End
        | .paused .. => throw "unexpected second sync_warp on lane 0"
      | _ => throw "expected lane 0 wait emitGroup"
  let f1 ← match paused1? with
    | .inl f1Early => pure f1Early
    | .inr (q11, s1, rest1) =>
      match ← q11.resolveWarpBarrier [] s1 w1.agent with
      | .emitGroup h11 [] k11 =>
        m ← fireWarpSyncOnMachine m w1.agent h11.event
        let q12 ← k11 [none]
        match ← stepK27M1UntilSync w1 (q12.frame m.mem) rest1 with
        | .done f1End =>
          m := { m with mem := f1End.memory }
          pure f1End
        | .paused .. => throw "unexpected second sync_warp on lane 1"
      | _ => throw "expected lane 1 wait emitGroup"
  let ex0 := sharedExchangeAddr cta1 1 WarpShuffle.occurrenceBound 0 0 0 0
  let readInt (σ : DistState) (p : Addr) : Except String Int :=
    match (σ.cell p).readAs .int with
    | some z => .ok z
    | none => .error "missing int cell"
  let exVal ← readInt m.mem ex0
  let sendVal ← readInt m.mem ⟨.global 0, ⟨"send_head"⟩, 0⟩
  let some (.region rLH0) := f0.names.lookup `last_head | throw "missing last_head 0"
  let some (.region rLH1) := f1.names.lookup `last_head | throw "missing last_head 1"
  let lh0 ← readInt m.mem rLH0.base
  let lh1 ← readInt m.mem rLH1.base
  return (exVal, lh0, sendVal, lh1, blockedCount, releaseCount)

-- **K27 M=1 SHARED-MACHINE 32-LANE MODEL RUN (`send_head[0, 0] = 42`, zero cell copy):**
-- Reader (lane 1) runs first and blocks at `T.sync_warp()` (`blockedCount = 1 < 32`); lanes 0 and
-- 2..31 arrive on the same shared `DistState` (`releaseCount = 32`); lane 1's wait fires and lane 1
-- reads `42` directly from `m.mem`. Dropping `T.sync_warp()` from `rewriteSite` turns this RED!
#guard match runK27M1WarpSyncModel 42 with
  | .ok (exVal, lh0, sendVal, lh1, blockedCount, releaseCount) =>
    exVal == 42 && lh0 == 42 && sendVal == 42 && lh1 == 42 &&
      blockedCount == 1 && releaseCount == 32
  | .error _ => Bool.false

-- **K27 M=1 SHARED-MACHINE 32-LANE MODEL RUN (`send_head[0, 0] = -1`, zero cell copy):**
-- Dropping `T.sync_warp()` from `rewriteSite` lets lane 1 read stale `0 >= 0` before lane 0 writes
-- `-1`, overwriting `last_head[0] = 0` -> RED!
#guard match runK27M1WarpSyncModel (-1) with
  | .ok (exVal, lh0, sendVal, lh1, blockedCount, releaseCount) =>
    exVal == -1 && lh0 == 33554432 && sendVal == -33554433 && lh1 == 33554432 &&
      blockedCount == 1 && releaseCount == 32
  | .error _ => Bool.false

/-- **Kernel-checked proof:** `exitAtWithPhase` propagates `WarpSyncCut.phaseName` (`k → k + 1`)
out of a `T.serial` iteration, whereas `Unroll.exitAt` refuses it with `Unroll.scopeRefusal`. -/
theorem exitAtWithPhase_propagates_warpPhase (f : Expr.Frame) (i : Name) (v k : Nat)
    (ss todo : List Statement) :
    let g := Unroll.enter f i v
    let c : Cursor := { Cursor.start g todo [] with
      names := (WarpSyncCut.phaseName, .integer (k + 1)) :: g.names }
    exitAtWithPhase f g i v [] ss c =
      .ok { Unroll.exitTo f i v ss c with
        names := (WarpSyncCut.phaseName, .integer (k + 1)) :: f.names
        todo := Unroll.unit i v todo :: ss } ∧
    Unroll.exitAt f g i v [] ss c = .error Unroll.scopeRefusal := by
  intro g c
  have hne : c.names ≠ g.names := by
    intro heq
    have hlen := congrArg List.length heq
    simp [c] at hlen
  constructor
  · dsimp only [exitAtWithPhase, c]
    rw [if_neg (fun h => hne h.1)]
    simp [Cursor.start]
  · simp [Unroll.exitAt, hne]

/-- **Kernel-checked K27 footprint soundness** under Option (a) `sharedExchangeRewrittenLaunchAt`. -/
theorem k27_sharedExchange_footprints (fuel : Nat) (plan : Ops.FillPlan) (env : Dist.Launch Unit)
    {allocs : Option (List Allocation)} {code : List Statement}
    (hb : UnifiedLaunch.launchBody (outerOf k27P) (bodyOf k27P) = .ok (allocs, code))
    (threads : Agent → Option ScaleArgs) (actor : Agent) (pc : Except String Cursor)
    (hs : ∀ a p, threads actor = some a → pc = .ok p → Expr.Scoped a.threadAgent p.names) :
    (((sharedExchangeRewrittenLaunchAt 0 fuel plan env (σZero 0) threads (outerOf k27P)
        (bodyOf k27P) [] none {}).program actor).segment pc).FootprintSound :=
  sharedExchangeRewrittenLaunchAt_footprints hb actor pc hs

/-! ## 2. All 5 exchange kinds (`.idx` literal/dynamic, `.up`, `.down`, `.sum`, `.any`) -/

private def sampleIdxLit : List Statement :=
  [.assign (.variable `x) (.integer 7),
   .assign (.variable `y) (.call `T.tvm_warp_shuffle
     [.pos (.neg (.integer 1)), .pos (.ident `x), .pos (.integer 3), .pos (.integer 32), .pos (.integer 32)])]

private def sampleUp : List Statement :=
  [.assign (.variable `x) (.integer 7),
   .assign (.variable `y) (.call `T.tvm_warp_shuffle_up
     [.pos (.neg (.integer 1)), .pos (.ident `x), .pos (.integer 2), .pos (.integer 32), .pos (.integer 32)])]

private def sampleDown : List Statement :=
  [.assign (.variable `x) (.integer 7),
   .assign (.variable `y) (.call `T.tvm_warp_shuffle_down
     [.pos (.neg (.integer 1)), .pos (.ident `x), .pos (.integer 4), .pos (.integer 32), .pos (.integer 32)])]

private def sampleSum : List Statement :=
  [.assign (.variable `x) (.integer 1),
   .assign (.variable `s) (.call `T.warp_reduce_sum [.pos (.ident `x)])]

private def sampleAny : List Statement :=
  [.assign (.variable `c) (.boolean Bool.false),
   .whileLoop (.call `T.warp_any [.pos (.ident `c)]) [.assign (.variable `c) (.boolean Bool.false)]]

-- `.idx` literal source 3: lane 5 writes lane 5, syncs, reads lane 3.
#guard match rewrite 1 5 sampleIdxLit with
  | ([.assign (.variable `x) (.integer 7),
      .assign (.index exW [.atIndex (.integer 1), .atIndex (.integer 0), _, .atIndex (.integer 5)]) (.ident `x),
      .invoke `T.sync_warp [],
      .assign (.variable `y) (.index exR [.atIndex (.integer 1), .atIndex (.integer 0), _, .atIndex (.integer 3)]),
      _], 1) => exW == WarpShuffle.exchangeName && exR == WarpShuffle.exchangeName
  | _ => Bool.false

-- `.up` delta 2 on lane 5 reads lane 3; on lane 1 clamps to lane 1.
#guard match rewrite 0 5 sampleUp, rewrite 0 1 sampleUp with
  | ([_, _, .invoke `T.sync_warp [], .assign (.variable `y) (.index _ [_, _, _, .atIndex (.integer 3)]), _], 1),
    ([_, _, .invoke `T.sync_warp [], .assign (.variable `y) (.index _ [_, _, _, .atIndex (.integer 1)]), _], 1) =>
    Bool.true
  | _, _ => Bool.false

-- `.down` delta 4 on lane 5 reads lane 9; on lane 30 clamps to lane 30.
#guard match rewrite 0 5 sampleDown, rewrite 0 30 sampleDown with
  | ([_, _, .invoke `T.sync_warp [], .assign (.variable `y) (.index _ [_, _, _, .atIndex (.integer 9)]), _], 1),
    ([_, _, .invoke `T.sync_warp [], .assign (.variable `y) (.index _ [_, _, _, .atIndex (.integer 30)]), _], 1) =>
    Bool.true
  | _, _ => Bool.false

-- `.sum` emits write + `T.sync_warp()` + 32-lane sum + advance; `.any` lowers via `while true` +
-- `CursorWhile.elimBreakL 0` with zero `T.warp_any` and zero own `break` left.
#guard (rewrite 0 0 sampleSum).2 == 1 &&
  (collectStmts (fun s => s == syncWarpStmt) (rewrite 0 0 sampleSum).1).length == 1
#guard isOkC (sharedExchangeStart (mkArgs 128 0 0 [`bx]) (σZero 0) sampleAny []) fun c =>
  !hasCallL `T.warp_any c.todo &&
  !CursorWhile.hasOwnBreakL c.todo &&
  (collectStmts (fun s => s == syncWarpStmt) c.todo).length == 1

/-! ## 3. Row-by-row impact audit across K23, K25, K26, K27, K28 -/

private def k23P := VeriTile.Bench.References.NotifyDispatchPatched.programP1
private def k23BoolTensor : Name × Expr.Scalar :=
  (`is_token_in_rank, .region ⟨⟨.global 0, ⟨"is_token_in_rank"⟩, 0⟩, Expr.denseAxes [4, 2], .bool, Bool.false⟩)
private def k23Shared := startSharedOf k23P 128 1 0 [k23BoolTensor]

-- **K23 (`DD:111` `T.warp_reduce_sum`):** `sharedExchangeStart` succeeds, removes
-- `T.warp_reduce_sum`, and inserts `T.sync_warp()` inside `for channel_id in T.serial(warp_id,
-- num_channels, num_warps)`. Because `#2804 P5` (`Unroll.constantStep`) accepts identifier steps
-- (`num_warps`), BOTH `for i` and `for channel_id` pass `Unroll.dynamicCells?`!
#guard isOkC k23Shared fun c =>
  !hasCallL `T.warp_reduce_sum c.todo &&
  !ShuffleElect.hasElectL c.todo &&
  (collectStmts (fun s => s == syncWarpStmt) c.todo).length == 1 &&
  loopClearsAt (cellsOf k23P 128 1 0) c.todo `i &&
  loopClearsAt (cellsOf k23P 128 1 0) c.todo `channel_id

private def k25P := VeriTile.Bench.References.DispatchPatched.programP1P2
private def k25Shared := startSharedOf k25P 768 1 0

-- **K25 (`DD:440`/`DD:442`):** clears cleanly; removes `T.tvm_warp_shuffle`; inserts 2 additional
-- `T.sync_warp()` sites (outside loops); all site-hiding loops still pass `Unroll.dynamicCells?`.
#guard isOkC k25Shared fun c =>
  !hasCallL `T.tvm_warp_shuffle c.todo &&
  !ShuffleElect.hasElectL c.todo &&
  (collectStmts (fun s => s == syncWarpStmt) c.todo).length ≥ 4 &&
  loopClearsAt (cellsOf k25P 768 1 0) c.todo `chunk_idx

private def k26P := VeriTile.Bench.References.CachedDispatchPatched.programP1
private def k26Shared := startSharedOf k26P 768 1 0

-- **K26 (`DD:682`/`DD:684`):** clears cleanly; removes `T.tvm_warp_shuffle`; inserts 2 additional
-- `T.sync_warp()` sites (outside loops); all site-hiding loops still pass `Unroll.dynamicCells?`.
#guard isOkC k26Shared fun c =>
  !hasCallL `T.tvm_warp_shuffle c.todo &&
  !ShuffleElect.hasElectL c.todo &&
  (collectStmts (fun s => s == syncWarpStmt) c.todo).length ≥ 4 &&
  loopClearsAt (cellsOf k26P 768 1 0) c.todo `chunk_idx

private def k28P := VeriTile.Bench.References.CombinePatched.programP1
private def k28SharedRaw := startSharedRawOf k28P 768 1 32

-- **K28 (`DC:285` `while T.warp_any` + `DC:297` `T.tvm_warp_shuffle`, pass-level):** lowers BOTH
-- sites with zero `T.warp_any`, zero `T.tvm_warp_shuffle`, zero own `break`, zero `continue`, and
-- `for i in T.serial(num_ranks)` passes `Unroll.dynamicCells?`; quoted `launchBody` still refuses
-- owner-blocked gap 2 (`DC:294`).
#guard isOkC k28SharedRaw fun c =>
  !hasCallL `T.warp_any c.todo &&
  !hasCallL `T.tvm_warp_shuffle c.todo &&
  !LoopControl.hasContinue c.todo &&
  !CursorWhile.hasOwnBreakL c.todo &&
  (collectStmts (fun s => s == syncWarpStmt) c.todo).length ≥ 4 &&
  loopClearsAt [] c.todo `i
#guard match prepared (UnifiedLaunch.dropRankTensor k28P) with
  | .error "only scalar allocations inside serial loops" => Bool.true
  | _ => Bool.false

/-! ## 3b. `programWithPhase` walks across all 5 B-site kernels (K27, K23, K25, K26, K28) -/

private def emptyLayout : Addr → Option Frontend.SignalRegion.Reading := fun _ => none

private def mkPhaseWorker (threads warp lane : Nat) : Worker :=
  (mkArgs threads 0 (warp * 32 + lane) [`bx]).worker

private def mkBWalkCursor (threads sites lane : Nat) (extra : List (Name × Expr.Scalar))
    (todo : List Statement) : Cursor :=
  let xs := sharedBindings cta0 threads lane sites WarpShuffle.occurrenceBound
  Cursor.start
    ⟨σZero 0, (SyncCut.threadsName, .integer threads) :: (xs ++ extra),
      SyncCut.threadsName :: xs.map (·.1), none⟩
    todo

private theorem phaseOf_fresh_bwalk (threads sites lane : Nat) (extra : List (Name × Expr.Scalar))
    (h1 : extra.lookup WarpSyncCut.phaseName = none)
    (i1 i2 : Name) (hi1 : i1 ≠ WarpSyncCut.phaseName) (hi2 : i2 ≠ WarpSyncCut.phaseName) :
    WarpSyncCut.phaseOf
      ((i2, .integer 0) :: (i1, .integer 0) :: (SyncCut.threadsName, .integer threads) ::
        (sharedBindings cta0 threads lane sites WarpShuffle.occurrenceBound ++ extra)) = .ok 0 := by
  have hne2 : (WarpSyncCut.phaseName == i2) = Bool.false := beq_false_of_ne hi2.symm
  have hne1 : (WarpSyncCut.phaseName == i1) = Bool.false := beq_false_of_ne hi1.symm
  have hnet : (WarpSyncCut.phaseName == SyncCut.threadsName) = Bool.false := by decide
  have hnex : (WarpSyncCut.phaseName == WarpShuffle.exchangeName) = Bool.false := by decide
  have hneo : (WarpSyncCut.phaseName == WarpShuffle.occurrenceName) = Bool.false := by decide
  simp [WarpSyncCut.phaseOf, sharedBindings, List.lookup, hne2, hne1, hnet, hnex, hneo, h1]

private theorem phaseOf_one_bwalk (threads sites lane : Nat) (extra : List (Name × Expr.Scalar))
    (i1 i2 : Name) (hi1 : i1 ≠ WarpSyncCut.phaseName) (hi2 : i2 ≠ WarpSyncCut.phaseName) :
    WarpSyncCut.phaseOf
      ((i2, .integer 0) :: (i1, .integer 0) :: (WarpSyncCut.phaseName, .integer 1) ::
        (SyncCut.threadsName, .integer threads) ::
        (sharedBindings cta0 threads lane sites WarpShuffle.occurrenceBound ++ extra)) = .ok 1 := by
  have hne2 : (WarpSyncCut.phaseName == i2) = Bool.false := beq_false_of_ne hi2.symm
  have hne1 : (WarpSyncCut.phaseName == i1) = Bool.false := beq_false_of_ne hi1.symm
  simp [WarpSyncCut.phaseOf, List.lookup, hne2, hne1]

private theorem mkPhaseWorker_agent (threads lane : Nat) (hl : lane < 32) :
    (mkPhaseWorker threads 0 lane).agent = .thread cta0 0 lane := by
  have hdiv : lane / 32 = 0 := Nat.div_eq_of_lt hl
  simp only [mkPhaseWorker, mkArgs, ScaleArgs.worker, ScaleArgs.execContext, Worker.agent,
    ScaleArgs.warpIdx, ScaleArgs.linearThreadIdx, cta0, Nat.zero_mul, Nat.mul_zero, Nat.add_zero,
    Nat.zero_add, warpSize, hdiv]

private theorem threadsOf_single_bwalk (threads sites lane : Nat) (extra : List (Name × Expr.Scalar))
    (i1 : Name) (hi1 : i1 ≠ SyncCut.threadsName) (ht : 0 < threads) :
    WarpSyncCut.threadsOf
      ((i1, .integer 0) :: (SyncCut.threadsName, .integer threads) ::
        (sharedBindings cta0 threads lane sites WarpShuffle.occurrenceBound ++ extra)) = .ok threads := by
  have hne1 : (SyncCut.threadsName == i1) = Bool.false := beq_false_of_ne hi1.symm
  simp [WarpSyncCut.threadsOf, List.lookup, hne1, ht]

private theorem threadsOf_single_phase_bwalk (threads sites lane : Nat) (extra : List (Name × Expr.Scalar))
    (i1 : Name) (hi1 : i1 ≠ SyncCut.threadsName) (ht : 0 < threads) :
    WarpSyncCut.threadsOf
      ((i1, .integer 0) :: (WarpSyncCut.phaseName, .integer 1) ::
        (SyncCut.threadsName, .integer threads) ::
        (sharedBindings cta0 threads lane sites WarpShuffle.occurrenceBound ++ extra)) = .ok threads := by
  have hne1 : (SyncCut.threadsName == i1) = Bool.false := beq_false_of_ne hi1.symm
  have hnep : (SyncCut.threadsName == WarpSyncCut.phaseName) = Bool.false := by decide
  simp [WarpSyncCut.threadsOf, List.lookup, hne1, hnep, ht]

private theorem phaseOf_single_fresh_bwalk (threads sites lane : Nat) (extra : List (Name × Expr.Scalar))
    (h1 : extra.lookup WarpSyncCut.phaseName = none)
    (i1 : Name) (hi1 : i1 ≠ WarpSyncCut.phaseName) :
    WarpSyncCut.phaseOf
      ((i1, .integer 0) :: (SyncCut.threadsName, .integer threads) ::
        (sharedBindings cta0 threads lane sites WarpShuffle.occurrenceBound ++ extra)) = .ok 0 := by
  have hne1 : (WarpSyncCut.phaseName == i1) = Bool.false := beq_false_of_ne hi1.symm
  have hnet : (WarpSyncCut.phaseName == SyncCut.threadsName) = Bool.false := by decide
  have hnex : (WarpSyncCut.phaseName == WarpShuffle.exchangeName) = Bool.false := by decide
  have hneo : (WarpSyncCut.phaseName == WarpShuffle.occurrenceName) = Bool.false := by decide
  simp [WarpSyncCut.phaseOf, sharedBindings, List.lookup, hne1, hnet, hnex, hneo, h1]

private theorem phaseOf_single_one_bwalk (threads sites lane : Nat) (extra : List (Name × Expr.Scalar))
    (i1 : Name) (hi1 : i1 ≠ WarpSyncCut.phaseName) :
    WarpSyncCut.phaseOf
      ((i1, .integer 0) :: (WarpSyncCut.phaseName, .integer 1) ::
        (SyncCut.threadsName, .integer threads) ::
        (sharedBindings cta0 threads lane sites WarpShuffle.occurrenceBound ++ extra)) = .ok 1 := by
  have hne1 : (WarpSyncCut.phaseName == i1) = Bool.false := beq_false_of_ne hi1.symm
  simp [WarpSyncCut.phaseOf, List.lookup, hne1]

private theorem eval_nat_lit_bwalk (f : Expr.Frame) (n : Nat) (hn : n < 2 ^ 31) :
    VeriTile.TileLang.Expr.eval f (.integer n) = .ok (.integer n) := by
  rw [VeriTile.TileLang.Expr.eval]
  have hlt : n < 2147483648 := by omega
  simp [hlt, Bind.bind, Except.bind, Pure.pure, Except.pure]

private theorem lookup_exchange_bwalk (threads sites lane : Nat) (extra : List (Name × Expr.Scalar)) :
    ((SyncCut.threadsName, .integer threads) ::
        (sharedBindings cta0 threads lane sites WarpShuffle.occurrenceBound ++ extra)).lookup
        WarpShuffle.exchangeName =
      some (.region (sharedExchangeRegion cta0 (threads / 32) sites WarpShuffle.occurrenceBound)) := by
  have hne : (WarpShuffle.exchangeName == SyncCut.threadsName) = Bool.false := by decide
  simp [sharedBindings, List.lookup, hne]

private theorem lookup_occurrence_bwalk (threads sites lane : Nat) (extra : List (Name × Expr.Scalar)) :
    ((SyncCut.threadsName, .integer threads) ::
        (sharedBindings cta0 threads lane sites WarpShuffle.occurrenceBound ++ extra)).lookup
        WarpShuffle.occurrenceName =
      some (.region ⟨⟨.local cta0 lane, ⟨"#warp_occurrence"⟩, 0⟩,
        Expr.denseAxes [sites], .int, Bool.false⟩) := by
  have hne1 : (WarpShuffle.occurrenceName == SyncCut.threadsName) = Bool.false := by decide
  have hne2 : (WarpShuffle.occurrenceName == WarpShuffle.exchangeName) = Bool.false := by decide
  simp [sharedBindings, List.lookup, hne1, hne2]

private theorem region1_select_zero (base : Addr) (n : Nat) (hn : 0 < n) :
    (Expr.Region.mk base (Expr.denseAxes [n]) .int Bool.false).select [.point 0] =
      .ok ⟨base, [], .int, Bool.false⟩ := by
  unfold Expr.Region.select
  simp [Expr.denseAxes, hn, Bind.bind, Except.bind, Pure.pure, Except.pure]

open private Expr.integer Expr.lookupView Expr.read Expr.narrow from VeriTile.TileLang.DSL.Expr in
private theorem eval_region1_zero (f : Expr.Frame) (nm : Name) (base : Addr) (n : Nat) (z : Int)
    (hn : 0 < n)
    (hreg : f.names.lookup nm = some (.region ⟨base, Expr.denseAxes [n], .int, Bool.false⟩))
    (hcell : (f.memory.cell base).readAs .int = some z) :
    VeriTile.TileLang.Expr.eval f (.index nm [.atIndex (.integer 0)]) =
      .ok (.integer (Int32.ofInt z).toInt) := by
  have h0 := eval_nat_lit_bwalk f 0 (by decide)
  have hsub : VeriTile.TileLang.Expr.subscripts f [.atIndex (.integer 0)] = .ok [.point 0] := by
    simp only [VeriTile.TileLang.Expr.subscripts, h0, Expr.integer,
      Bind.bind, Except.bind, Pure.pure, Except.pure]
    rfl
  have hsel := region1_select_zero base n hn
  rw [VeriTile.TileLang.Expr.eval]
  simp only [Expr.lookupView, hreg, hsub, hsel, Expr.read, List.isEmpty_nil, ↓reduceIte,
    hcell, Bool.false_eq_true, Expr.narrow, Bind.bind, Except.bind, Pure.pure, Except.pure]

open private Expr.integer Expr.lookupView Expr.assign Expr.narrow from VeriTile.TileLang.DSL.Expr in
private theorem step_region1_zero (f : Expr.Frame) (nm : Name) (base : Addr) (n : Nat)
    (rhs : Value) (z : Int) (hn : 0 < n)
    (hreg : f.names.lookup nm = some (.region ⟨base, Expr.denseAxes [n], .int, Bool.false⟩))
    (hrhs : VeriTile.TileLang.Expr.eval f rhs = .ok (.integer z)) :
    VeriTile.TileLang.Expr.step f (.assign (.index nm [.atIndex (.integer 0)]) rhs) =
      .ok { f with memory := (f.memory.putCell base (VeriTile.Triton.MemCell.of .int (Int32.ofInt z).toInt)) } := by
  have h0 := eval_nat_lit_bwalk f 0 (by decide)
  have hsub : VeriTile.TileLang.Expr.subscripts f [.atIndex (.integer 0)] = .ok [.point 0] := by
    simp only [VeriTile.TileLang.Expr.subscripts, h0, Expr.integer,
      Bind.bind, Except.bind, Pure.pure, Except.pure]
    rfl
  have hsel := region1_select_zero base n hn
  simp only [VeriTile.TileLang.Expr.step, hrhs, Bind.bind, Except.bind, Expr.assign,
    Expr.lookupView, hreg, hsub, hsel, List.isEmpty_nil, ↓reduceIte, Bool.false_eq_true,
    Expr.narrow, Pure.pure, Except.pure]

private theorem eval_occurrence_zero_bwalk (threads sites lane : Nat)
    (extra : List (Name × Expr.Scalar)) (todo : List Statement) (σ : DistState) (hs : 0 < sites)
    (hcell : (σ.cell ⟨.local cta0 lane, ⟨"#warp_occurrence"⟩, 0⟩).readAs .int = some 0) :
    VeriTile.TileLang.Expr.eval
      ((mkBWalkCursor threads sites lane extra todo).frame σ) (WarpShuffle.occurrence 0) =
      .ok (.integer 0) := by
  simpa [WarpShuffle.occurrence] using
    eval_region1_zero ((mkBWalkCursor threads sites lane extra todo).frame σ)
      WarpShuffle.occurrenceName ⟨.local cta0 lane, ⟨"#warp_occurrence"⟩, 0⟩ sites 0 hs
      (lookup_occurrence_bwalk threads sites lane extra) hcell

private theorem threadsOf_nested_bwalk (threads sites lane : Nat) (extra : List (Name × Expr.Scalar))
    (i1 i2 : Name) (hi1 : i1 ≠ SyncCut.threadsName) (hi2 : i2 ≠ SyncCut.threadsName)
    (ht : 0 < threads) :
    WarpSyncCut.threadsOf
      ((i2, .integer 0) :: (i1, .integer 0) :: (SyncCut.threadsName, .integer threads) ::
        (sharedBindings cta0 threads lane sites WarpShuffle.occurrenceBound ++ extra)) = .ok threads := by
  have hne2 : (SyncCut.threadsName == i2) = Bool.false := beq_false_of_ne hi2.symm
  have hne1 : (SyncCut.threadsName == i1) = Bool.false := beq_false_of_ne hi1.symm
  simp [WarpSyncCut.threadsOf, List.lookup, hne2, hne1, ht]

private theorem threadsOf_nested_phase_bwalk (threads sites lane : Nat) (extra : List (Name × Expr.Scalar))
    (i1 i2 : Name) (hi1 : i1 ≠ SyncCut.threadsName) (hi2 : i2 ≠ SyncCut.threadsName)
    (ht : 0 < threads) :
    WarpSyncCut.threadsOf
      ((i2, .integer 0) :: (i1, .integer 0) :: (WarpSyncCut.phaseName, .integer 1) ::
        (SyncCut.threadsName, .integer threads) ::
        (sharedBindings cta0 threads lane sites WarpShuffle.occurrenceBound ++ extra)) = .ok threads := by
  have hne2 : (SyncCut.threadsName == i2) = Bool.false := beq_false_of_ne hi2.symm
  have hne1 : (SyncCut.threadsName == i1) = Bool.false := beq_false_of_ne hi1.symm
  have hnep : (SyncCut.threadsName == WarpSyncCut.phaseName) = Bool.false := by decide
  simp [WarpSyncCut.threadsOf, List.lookup, hne2, hne1, hnep, ht]

-- **B-site 1: K27 (`DC:62`)** doubly nested `for token_idx_tail` / `for j` walked by
-- `programWithPhase` through BOTH halves of `T.sync_warp()` (bump `k = 0 → 1`, wait `k = 1 → 2`)
-- with phase propagated out of both nested `Unroll.unit` layers.
private def k27Dc62PostSync : List Statement :=
  [.assign (.index `last_head [.atIndex (.integer 0)]) (cell 0 0 (.integer 0)),
   WarpShuffle.advance 0]

theorem k27_dc62_programWithPhase_nested_bump_and_wait (fuel : Nat) (lane : Nat) (hl : lane < 32)
    (σ₀ σ₁ : DistState) :
    let w := mkPhaseWorker 128 0 lane
    let p0 := mkBWalkCursor 128 1 lane []
      [Unroll.unit `token_idx_tail 0 [Unroll.unit `j 0 (syncWarpStmt :: k27Dc62PostSync)]]
    let p1 := { p0 with names := (WarpSyncCut.phaseName, .integer 1) :: p0.names }
    let p2 := { p0 with
      names := (WarpSyncCut.phaseName, .integer 2) :: (WarpSyncCut.phaseName, .integer 1) :: p0.names
      todo := [Unroll.unit `token_idx_tail 0 [Unroll.unit `j 0 k27Dc62PostSync]] }
    (programWithPhase {} w emptyLayout fuel).next (.ok p0) σ₀ =
      .emitGroup ⟨.thread cta0 0 lane, WarpSyncCut.half [] cta0 0 0, .noValue⟩ [] (fun _ => .ok p1) ∧
    (programWithPhase {} w emptyLayout fuel).next (.ok p1) σ₁ =
      .emitGroup ⟨.thread cta0 0 lane, WarpSyncCut.half [] cta0 0 1, .noValue⟩ [] (fun _ => .ok p2) := by
  intro w p0 p1 p2
  have hag : w.agent = .thread cta0 0 lane := mkPhaseWorker_agent 128 lane hl
  constructor
  · have hres : (Cursor.start (Unroll.enter (Unroll.enter (p0.frame σ₀) `token_idx_tail 0) `j 0)
        k27Dc62PostSync p0.signals).resolveWarpBarrier [] syncWarpStmt w.agent =
        .ok (.emitGroup ⟨.thread cta0 0 lane, WarpSyncCut.half [] cta0 0 0, .noValue⟩ []
          (fun _ => .ok ((Cursor.start (Unroll.enter (Unroll.enter (p0.frame σ₀) `token_idx_tail 0) `j 0)
            k27Dc62PostSync p0.signals).warpBarrierNext syncWarpStmt 0))) := by
      rw [hag]
      exact Cursor.resolveWarpBarrier_spec [] _ syncWarpStmt (c := cta0) (w := 0) (t := lane)
        (threads := 128) (k := 0)
        (threadsOf_nested_bwalk 128 1 lane [] `token_idx_tail `j (by decide) (by decide) (by decide))
        (phaseOf_fresh_bwalk 128 1 lane [] rfl `token_idx_tail `j (by decide) (by decide))
        (by decide) (by decide)
    exact programWithPhase_next_nested_unit_sync_warp rfl rfl rfl (by decide) (by decide)
      (by simp [p0, mkBWalkCursor, Cursor.start, sharedBindings]; decide)
      (by simp [p0, mkBWalkCursor, Cursor.start, sharedBindings]; decide) hres
  · have hres : (Cursor.start (Unroll.enter (Unroll.enter (p1.frame σ₁) `token_idx_tail 0) `j 0)
        k27Dc62PostSync p1.signals).resolveWarpBarrier [] syncWarpStmt w.agent =
        .ok (.emitGroup ⟨.thread cta0 0 lane, WarpSyncCut.half [] cta0 0 1, .noValue⟩ []
          (fun _ => .ok ((Cursor.start (Unroll.enter (Unroll.enter (p1.frame σ₁) `token_idx_tail 0) `j 0)
            k27Dc62PostSync p1.signals).warpBarrierNext syncWarpStmt 1))) := by
      rw [hag]
      exact Cursor.resolveWarpBarrier_spec [] _ syncWarpStmt (c := cta0) (w := 0) (t := lane)
        (threads := 128) (k := 1)
        (threadsOf_nested_phase_bwalk 128 1 lane [] `token_idx_tail `j (by decide) (by decide) (by decide))
        (phaseOf_one_bwalk 128 1 lane [] `token_idx_tail `j (by decide) (by decide))
        (by decide) (by decide)
    exact programWithPhase_next_nested_unit_sync_warp rfl rfl rfl (by decide) (by decide)
      (by simp [p1, p0, mkBWalkCursor, Cursor.start, sharedBindings]; decide)
      (by simp [p1, p0, mkBWalkCursor, Cursor.start, sharedBindings]; decide) hres

-- **B-site 1b: K27 (`DC:62`)** end-to-end `programWithPhase` cross-lane dataflow (write → bump →
-- wait → peer read + advance + `.finish`):
-- Lane 0 writes `42` to `sharedExchangeAddr cta0 1 occurrenceBound 0 0 0 0` inside `walkWithPhase`
-- and emits the release bump; after the barrier wait, Lane 1's `walkWithPhase` reads `42` from
-- `sharedExchangeAddr cta0 1 occurrenceBound 0 0 0 0` into `last_head[0]`, advances
-- `#warp_occurrence[0]` to `1`, and `programWithPhase.next = .finish`.
private def k27LastHeadRegion (lane : Nat) : Expr.Region :=
  ⟨⟨.local cta0 lane, ⟨"last_head"⟩, 0⟩, Expr.denseAxes [1], .int, Bool.false⟩

private def σK27BWalk : DistState :=
  ((σZero 0).putCell ⟨.local cta0 0, ⟨"last_head"⟩, 0⟩ (VeriTile.Triton.MemCell.of .int 42)).putCell
    ⟨.local cta0 0, ⟨"#warp_occurrence"⟩, 0⟩ (VeriTile.Triton.MemCell.of .int 0)

private def σK27PostBarrier : DistState :=
  ((σZero 0).putCell (sharedExchangeAddr cta0 1 WarpShuffle.occurrenceBound 0 0 0 0)
    (VeriTile.Triton.MemCell.of .int 42)).putCell
    ⟨.local cta0 1, ⟨"#warp_occurrence"⟩, 0⟩ (VeriTile.Triton.MemCell.of .int 0)

theorem k27_dc62_programWithPhase_lane0_write_and_bump (fuel : Nat) :
    let w0 := mkPhaseWorker 128 0 0
    let writeStmt := Statement.assign (cellPlace 0 0 0) (.index `last_head [.atIndex (.integer 0)])
    let p0 := mkBWalkCursor 128 1 0 [(`last_head, .region (k27LastHeadRegion 0))]
      (writeStmt :: syncWarpStmt :: k27Dc62PostSync)
    let f1 : Expr.Frame := { p0.frame σK27BWalk with
      memory := σK27BWalk.putCell (sharedExchangeAddr cta0 1 WarpShuffle.occurrenceBound 0 0 0 0)
        (VeriTile.Triton.MemCell.of .int (Int32.ofInt 42).toInt) }
    (walkWithPhase {} w0 emptyLayout fuel p0).run (p0.frame σK27BWalk) =
      .ok (f1, syncWarpStmt :: k27Dc62PostSync) ∧
    (programWithPhase {} w0 emptyLayout fuel).next (.ok p0) σK27BWalk =
      .emitGroup ⟨.thread cta0 0 0, WarpSyncCut.half [] cta0 0 0, .noValue⟩ []
        (fun _ => .ok ((Cursor.start f1 k27Dc62PostSync []).warpBarrierNext syncWarpStmt 0)) := by
  intro w0 writeStmt p0 f1
  have hocc : VeriTile.TileLang.Expr.eval (p0.frame σK27BWalk) (WarpShuffle.occurrence 0) = .ok (.integer 0) :=
    eval_occurrence_zero_bwalk 128 1 0 [(`last_head, .region (k27LastHeadRegion 0))] _ σK27BWalk
      (by decide) (by simp [σK27BWalk, DistState.putCell, Function.update])
  have hrhs : VeriTile.TileLang.Expr.eval (p0.frame σK27BWalk)
      (.index `last_head [.atIndex (.integer 0)]) = .ok (.integer 42) := by
    have hlu : (p0.frame σK27BWalk).names.lookup `last_head = some (.region (k27LastHeadRegion 0)) := by
      have h1 : (`last_head == SyncCut.threadsName) = Bool.false := by decide
      have h2 : (`last_head == WarpShuffle.exchangeName) = Bool.false := by decide
      have h3 : (`last_head == WarpShuffle.occurrenceName) = Bool.false := by decide
      simp [p0, mkBWalkCursor, Cursor.start, Cursor.frame, sharedBindings, List.lookup, h1, h2, h3]
    have hcell : (σK27BWalk.cell ⟨.local cta0 0, ⟨"last_head"⟩, 0⟩).readAs .int = some 42 := by
      have hne : (⟨.local cta0 0, ⟨"last_head"⟩, 0⟩ : Addr) ≠ ⟨.local cta0 0, ⟨"#warp_occurrence"⟩, 0⟩ := by decide
      simp [σK27BWalk, DistState.putCell, Function.update, hne]
    simpa using eval_region1_zero (p0.frame σK27BWalk) `last_head ⟨.local cta0 0, ⟨"last_head"⟩, 0⟩ 1 42
      (by decide) hlu hcell
  have hstep : (stmtFx w0 writeStmt (Ops.libraryAt w0.mode w0.support w0.rounding)).run (p0.frame σK27BWalk) = .ok f1 := by
    have h1 : VeriTile.TileLang.Expr.step (p0.frame σK27BWalk) writeStmt = .ok f1 :=
      cellPlace_step_eq (f := p0.frame σK27BWalk) (c := cta0) (numWarps := 128 / 32)
        (sites := 1) (bound := WarpShuffle.occurrenceBound) (w := 0) (i := 0) (occ := 0) (l := 0)
        (rhs := .index `last_head [.atIndex (.integer 0)]) (z := 42)
        (lookup_exchange_bwalk 128 1 0 _) hocc hrhs
        (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)
    simpa [stmtFx, writeStmt] using h1
  have hres : (Cursor.start f1 k27Dc62PostSync p0.signals).resolveWarpBarrier [] syncWarpStmt w0.agent =
      .ok (.emitGroup ⟨.thread cta0 0 0, WarpSyncCut.half [] cta0 0 0, .noValue⟩ []
        (fun _ => .ok ((Cursor.start f1 k27Dc62PostSync []).warpBarrierNext syncWarpStmt 0))) := by
    rw [mkPhaseWorker_agent 128 0 (by decide)]
    exact Cursor.resolveWarpBarrier_spec [] _ syncWarpStmt (c := cta0) (w := 0) (t := 0)
      (threads := 128) (k := 0)
      (by simp [f1, p0, mkBWalkCursor, Cursor.start, Cursor.frame, WarpSyncCut.threadsOf])
      (by simp [f1, p0, mkBWalkCursor, Cursor.start, Cursor.frame, WarpSyncCut.phaseOf, sharedBindings, List.lookup]; decide)
      (by decide) (by decide)
  exact programWithPhase_walk_assign_sync_warp rfl rfl rfl
    (by simp [Unroll.stop, Cursor.site, Unroll.unitHead?])
    (by simp [CursorWhile.hasStopOrCtrl, Macro.anyNestedList, Macro.anyNested, Unroll.stop,
      Cursor.site, Unroll.unitHead?, CursorWhile.isLoopCtrl])
    hstep hres

theorem k27_dc62_programWithPhase_lane1_read_and_finish (fuel : Nat) :
    let w1 := mkPhaseWorker 128 0 1
    let p2 := mkBWalkCursor 128 1 1 [(`last_head, .region (k27LastHeadRegion 1))] k27Dc62PostSync
    let σAfterRead := σK27PostBarrier.putCell ⟨.local cta0 1, ⟨"last_head"⟩, 0⟩
      (VeriTile.Triton.MemCell.of .int (Int32.ofInt 42).toInt)
    let σFinal := σAfterRead.putCell ⟨.local cta0 1, ⟨"#warp_occurrence"⟩, 0⟩
      (VeriTile.Triton.MemCell.of .int (Int32.ofInt 1).toInt)
    let fFinal : Expr.Frame := { p2.frame σK27PostBarrier with memory := σFinal }
    (walkWithPhase {} w1 emptyLayout fuel p2).run (p2.frame σK27PostBarrier) = .ok (fFinal, []) ∧
    (programWithPhase {} w1 emptyLayout fuel).next (.ok p2) σK27PostBarrier = .finish := by
  intro w1 p2 σAfterRead σFinal fFinal
  have hocc1 : VeriTile.TileLang.Expr.eval (p2.frame σK27PostBarrier) (WarpShuffle.occurrence 0) = .ok (.integer 0) :=
    eval_occurrence_zero_bwalk 128 1 1 [(`last_head, .region (k27LastHeadRegion 1))] _ σK27PostBarrier
      (by decide) (by simp [σK27PostBarrier, DistState.putCell, Function.update])
  have hstep1 : (stmtFx w1 (.assign (.index `last_head [.atIndex (.integer 0)]) (cell 0 0 (.integer 0)))
      (Ops.libraryAt w1.mode w1.support w1.rounding)).run (p2.frame σK27PostBarrier) =
      .ok { p2.frame σK27PostBarrier with memory := σAfterRead } := by
    have hcell : VeriTile.TileLang.Expr.eval (p2.frame σK27PostBarrier) (cell 0 0 (.integer 0)) =
        .ok (.integer (Int32.ofInt 42).toInt) :=
      cell_eval_eq (f := p2.frame σK27PostBarrier) (c := cta0) (numWarps := 128 / 32)
        (sites := 1) (bound := WarpShuffle.occurrenceBound) (w := 0) (i := 0) (occ := 0) (l := 0)
        (laneExpr := .integer 0) (z := 42)
        (lookup_exchange_bwalk 128 1 1 _) hocc1
        (eval_nat_lit_bwalk _ 0 (by decide))
        (by
          have hne : sharedExchangeAddr cta0 1 WarpShuffle.occurrenceBound 0 0 0 0 ≠
              ⟨.local cta0 1, ⟨"#warp_occurrence"⟩, 0⟩ := by decide
          simp [p2, Cursor.frame, σK27PostBarrier, DistState.putCell, Function.update, hne])
        (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)
    have hlu : (p2.frame σK27PostBarrier).names.lookup `last_head = some (.region (k27LastHeadRegion 1)) := by
      have h1 : (`last_head == SyncCut.threadsName) = Bool.false := by decide
      have h2 : (`last_head == WarpShuffle.exchangeName) = Bool.false := by decide
      have h3 : (`last_head == WarpShuffle.occurrenceName) = Bool.false := by decide
      simp [p2, mkBWalkCursor, Cursor.start, Cursor.frame, sharedBindings, List.lookup, h1, h2, h3]
    have hst : VeriTile.TileLang.Expr.step (p2.frame σK27PostBarrier)
        (.assign (.index `last_head [.atIndex (.integer 0)]) (cell 0 0 (.integer 0))) =
        .ok { p2.frame σK27PostBarrier with memory := σAfterRead } := by
      simpa [σAfterRead] using step_region1_zero (p2.frame σK27PostBarrier) `last_head
        ⟨.local cta0 1, ⟨"last_head"⟩, 0⟩ 1 (cell 0 0 (.integer 0)) (Int32.ofInt 42).toInt
        (by decide) hlu hcell
    simpa [stmtFx] using hst
  have hstep2 : (stmtFx w1 (WarpShuffle.advance 0)
      (Ops.libraryAt w1.mode w1.support w1.rounding)).run { p2.frame σK27PostBarrier with memory := σAfterRead } =
      .ok fFinal := by
    have hocc2 : VeriTile.TileLang.Expr.eval { p2.frame σK27PostBarrier with memory := σAfterRead }
        (WarpShuffle.occurrence 0) = .ok (.integer 0) := by
      have hne : (⟨.local cta0 1, ⟨"#warp_occurrence"⟩, 0⟩ : Addr) ≠ ⟨.local cta0 1, ⟨"last_head"⟩, 0⟩ := by decide
      exact eval_occurrence_zero_bwalk 128 1 1 [(`last_head, .region (k27LastHeadRegion 1))]
        k27Dc62PostSync σAfterRead
        (by decide) (by simp [σAfterRead, σK27PostBarrier, DistState.putCell, Function.update, hne])
    have hlu := lookup_occurrence_bwalk 128 1 1 [(`last_head, .region (k27LastHeadRegion 1))]
    have hrhs2 : VeriTile.TileLang.Expr.eval { p2.frame σK27PostBarrier with memory := σAfterRead }
        (.binary .add (WarpShuffle.occurrence 0) (.integer 1)) = .ok (.integer 1) := by
      have h1 := eval_nat_lit_bwalk { p2.frame σK27PostBarrier with memory := σAfterRead } 1 (by decide)
      rw [VeriTile.TileLang.Expr.eval]
      simp only [hocc2, h1, Bind.bind, Except.bind]
      · decide
      · intro h; cases h
      · intro h; cases h
    have hst : VeriTile.TileLang.Expr.step { p2.frame σK27PostBarrier with memory := σAfterRead }
        (WarpShuffle.advance 0) = .ok fFinal := by
      simpa [WarpShuffle.advance, σFinal, fFinal] using
        step_region1_zero { p2.frame σK27PostBarrier with memory := σAfterRead }
          WarpShuffle.occurrenceName ⟨.local cta0 1, ⟨"#warp_occurrence"⟩, 0⟩ 1
          (.binary .add (WarpShuffle.occurrence 0) (.integer 1)) 1 (by decide) hlu hrhs2
    simpa [stmtFx] using hst
  have hcutEmpty : cutInWithPhase {} w1 emptyLayout (Nested.resume p2 []) fFinal = .ok .finish := by
    rw [cutInWithPhase]
    simp [Nested.resume, UnifiedLaunch.cutAfterWith, Cursor.rest, p2, mkBWalkCursor, Cursor.start]
  have hchkEmpty : checkWithPhase {} w1 emptyLayout p2 [] fFinal = .ok () := by
    simp [checkWithPhase, hcutEmpty]
  have hwalk : (walkWithPhase {} w1 emptyLayout fuel p2).run (p2.frame σK27PostBarrier) = .ok (fFinal, []) := by
    have hpend : p2.pending = none := rfl
    have htodo : p2.todo = [Statement.assign (.index `last_head [.atIndex (.integer 0)]) (cell 0 0 (.integer 0)),
        Statement.assign (.index WarpShuffle.occurrenceName [.atIndex (.integer 0)])
          (.binary .add (WarpShuffle.occurrence 0) (.integer 1))] := rfl
    have hs1 : Unroll.stop p2.signals (.assign (.index `last_head [.atIndex (.integer 0)]) (cell 0 0 (.integer 0))) = Bool.false := by
      simp [p2, mkBWalkCursor, Cursor.start, Unroll.stop, Cursor.site, Unroll.unitHead?, cell]
    have hc1 : CursorWhile.hasStopOrCtrl p2.signals [.assign (.index `last_head [.atIndex (.integer 0)]) (cell 0 0 (.integer 0))] = Bool.false := by
      simp [p2, mkBWalkCursor, Cursor.start, CursorWhile.hasStopOrCtrl, Macro.anyNestedList, Macro.anyNested,
        Unroll.stop, Cursor.site, Unroll.unitHead?, CursorWhile.isLoopCtrl, cell]
    have hs2 : Unroll.stop p2.signals
        (.assign (.index WarpShuffle.occurrenceName [.atIndex (.integer 0)])
          (.binary .add (WarpShuffle.occurrence 0) (.integer 1))) = Bool.false := by
      simp [p2, mkBWalkCursor, Cursor.start, Unroll.stop, Cursor.site, Unroll.unitHead?]
    have hc2 : CursorWhile.hasStopOrCtrl p2.signals
        [.assign (.index WarpShuffle.occurrenceName [.atIndex (.integer 0)])
          (.binary .add (WarpShuffle.occurrence 0) (.integer 1))] = Bool.false := by
      simp [p2, mkBWalkCursor, Cursor.start, CursorWhile.hasStopOrCtrl, Macro.anyNestedList, Macro.anyNested,
        Unroll.stop, Cursor.site, Unroll.unitHead?, CursorWhile.isLoopCtrl]
    simp only [walkWithPhase, hpend, htodo, LocalWord.writeback, Walk.seq, Fx.ok,
      CursorWhile.walkL, CursorWhile.walkLWith, CursorWhile.walkSWith,
      hs1, hc1, hs2, hc2, Bool.false_eq_true, ↓reduceIte, bind, Except.bind]
    rw [hstep1]
    dsimp only
    have hstep2' : (stmtFx w1 (.assign (.index WarpShuffle.occurrenceName [.atIndex (.integer 0)])
        (.binary .add (WarpShuffle.occurrence 0) (.integer 1)))
        (Ops.libraryAt w1.mode w1.support w1.rounding)).run
        { p2.frame σK27PostBarrier with memory := σAfterRead } = .ok fFinal := hstep2
    rw [hstep2']
    dsimp only [Walk.leaf]
    rw [hchkEmpty]
    rfl
  exact ⟨hwalk, programWithPhase_next_finish_of_walk rfl hwalk⟩

-- **B-site 2: K23 (`DD:106`)** singly nested `for channel_id` walked by `programWithPhase`
-- through bump (`k = 0 → 1`) and wait (`k = 1 → 2`) with phase propagated out of `for channel_id`.
theorem k23_dd106_programWithPhase_unit_bump_and_wait (fuel : Nat) (σ₀ σ₁ : DistState) :
    let w := mkPhaseWorker 128 0 0
    let S : List Statement := [WarpShuffle.advance 0]
    let p0 := mkBWalkCursor 128 1 0 [] [Unroll.unit `channel_id 0 (syncWarpStmt :: S)]
    let p1 := { p0 with names := (WarpSyncCut.phaseName, .integer 1) :: p0.names }
    let p2 := { p0 with
      names := (WarpSyncCut.phaseName, .integer 2) :: (WarpSyncCut.phaseName, .integer 1) :: p0.names
      todo := [Unroll.unit `channel_id 0 S] }
    (programWithPhase {} w emptyLayout fuel).next (.ok p0) σ₀ =
      .emitGroup ⟨.thread cta0 0 0, WarpSyncCut.half [] cta0 0 0, .noValue⟩ [] (fun _ => .ok p1) ∧
    (programWithPhase {} w emptyLayout fuel).next (.ok p1) σ₁ =
      .emitGroup ⟨.thread cta0 0 0, WarpSyncCut.half [] cta0 0 1, .noValue⟩ [] (fun _ => .ok p2) := by
  intro w S p0 p1 p2
  have hag : w.agent = .thread cta0 0 0 := mkPhaseWorker_agent 128 0 (by decide)
  constructor
  · have hres : (Cursor.start (Unroll.enter (p0.frame σ₀) `channel_id 0) S p0.signals).resolveWarpBarrier
        [] syncWarpStmt w.agent =
        .ok (.emitGroup ⟨.thread cta0 0 0, WarpSyncCut.half [] cta0 0 0, .noValue⟩ []
          (fun _ => .ok ((Cursor.start (Unroll.enter (p0.frame σ₀) `channel_id 0) S p0.signals).warpBarrierNext syncWarpStmt 0))) := by
      rw [hag]
      exact Cursor.resolveWarpBarrier_spec [] _ syncWarpStmt (c := cta0) (w := 0) (t := 0)
        (threads := 128) (k := 0)
        (threadsOf_single_bwalk 128 1 0 [] `channel_id (by decide) (by decide))
        (phaseOf_single_fresh_bwalk 128 1 0 [] rfl `channel_id (by decide))
        (by decide) (by decide)
    exact programWithPhase_next_unit_sync_warp rfl rfl rfl (by decide)
      (by simp [p0, mkBWalkCursor, Cursor.start, sharedBindings]; decide) hres
  · have hres : (Cursor.start (Unroll.enter (p1.frame σ₁) `channel_id 0) S p1.signals).resolveWarpBarrier
        [] syncWarpStmt w.agent =
        .ok (.emitGroup ⟨.thread cta0 0 0, WarpSyncCut.half [] cta0 0 1, .noValue⟩ []
          (fun _ => .ok ((Cursor.start (Unroll.enter (p1.frame σ₁) `channel_id 0) S p1.signals).warpBarrierNext syncWarpStmt 1))) := by
      rw [hag]
      exact Cursor.resolveWarpBarrier_spec [] _ syncWarpStmt (c := cta0) (w := 0) (t := 0)
        (threads := 128) (k := 1)
        (threadsOf_single_phase_bwalk 128 1 0 [] `channel_id (by decide) (by decide))
        (phaseOf_single_one_bwalk 128 1 0 [] `channel_id (by decide))
        (by decide) (by decide)
    exact programWithPhase_next_unit_sync_warp rfl rfl rfl (by decide)
      (by simp [p1, p0, mkBWalkCursor, Cursor.start, sharedBindings]; decide) hres

-- **B-sites 3 & 4: K25 (`DD:440`/`442`) & K26 (`DD:682`/`684`)** straight-line inside `/ifN`
-- (`768` threads, `2` shuffle sites): `programWithPhase` executes the shared-exchange cell write
-- and emits `T.sync_warp()` bump (`k = 0`) followed by wait (`k = 1`).
theorem k25_k26_programWithPhase_write_bump_wait (fuel : Nat) (σ₁ : DistState) :
    let w := mkPhaseWorker 768 0 0
    let writeStmt := Statement.assign (cellPlace 0 0 0) (.integer 7)
    let rest : List Statement := [WarpShuffle.advance 0]
    let p0 := mkBWalkCursor 768 2 0 [] (writeStmt :: syncWarpStmt :: rest)
    let σ0 := (σZero 0).putCell ⟨.local cta0 0, ⟨"#warp_occurrence"⟩, 0⟩ (VeriTile.Triton.MemCell.of .int 0)
    let f1 : Expr.Frame := { p0.frame σ0 with
      memory := σ0.putCell (sharedExchangeAddr cta0 2 WarpShuffle.occurrenceBound 0 0 0 0)
        (VeriTile.Triton.MemCell.of .int (Int32.ofInt 7).toInt) }
    let p1 := (Cursor.start f1 rest []).warpBarrierNext syncWarpStmt 0
    (walkWithPhase {} w emptyLayout fuel p0).run (p0.frame σ0) = .ok (f1, syncWarpStmt :: rest) ∧
    (programWithPhase {} w emptyLayout fuel).next (.ok p0) σ0 =
      .emitGroup ⟨.thread cta0 0 0, WarpSyncCut.half [] cta0 0 0, .noValue⟩ [] (fun _ => .ok p1) ∧
    (programWithPhase {} w emptyLayout fuel).next (.ok p1) σ₁ =
      .emitGroup ⟨.thread cta0 0 0, WarpSyncCut.half [] cta0 0 1, .noValue⟩ []
        (fun _ => .ok ((Cursor.start (p1.frame σ₁) rest []).warpBarrierNext syncWarpStmt 1)) := by
  intro w writeStmt rest p0 σ0 f1 p1
  have hag : w.agent = .thread cta0 0 0 := mkPhaseWorker_agent 768 0 (by decide)
  have hocc : VeriTile.TileLang.Expr.eval (p0.frame σ0) (WarpShuffle.occurrence 0) = .ok (.integer 0) :=
    eval_occurrence_zero_bwalk 768 2 0 [] _ σ0 (by decide)
      (by simp [σ0, DistState.putCell, Function.update])
  have hstep : (stmtFx w writeStmt (Ops.libraryAt w.mode w.support w.rounding)).run (p0.frame σ0) = .ok f1 := by
    have h1 := cellPlace_step_eq (f := p0.frame σ0) (c := cta0) (numWarps := 768 / 32)
      (sites := 2) (bound := WarpShuffle.occurrenceBound) (w := 0) (i := 0) (occ := 0) (l := 0)
      (rhs := .integer 7) (z := 7)
      (lookup_exchange_bwalk 768 2 0 []) hocc
      (eval_nat_lit_bwalk _ 7 (by decide))
      (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)
    simpa [stmtFx, writeStmt] using h1
  have hres0 : (Cursor.start f1 rest p0.signals).resolveWarpBarrier [] syncWarpStmt w.agent =
      .ok (.emitGroup ⟨.thread cta0 0 0, WarpSyncCut.half [] cta0 0 0, .noValue⟩ [] (fun _ => .ok p1)) := by
    rw [hag]
    exact Cursor.resolveWarpBarrier_spec [] _ syncWarpStmt (c := cta0) (w := 0) (t := 0)
      (threads := 768) (k := 0)
      (by simp [f1, p0, mkBWalkCursor, Cursor.start, Cursor.frame, WarpSyncCut.threadsOf])
      (by simp [f1, p0, mkBWalkCursor, Cursor.start, Cursor.frame, WarpSyncCut.phaseOf, sharedBindings, List.lookup]; decide)
      (by decide) (by decide)
  have ⟨hw0, hn0⟩ := programWithPhase_walk_assign_sync_warp (slot := {}) (ctx := w)
    (layout := emptyLayout) (fuel := fuel) (lib := Ops.libraryAt w.mode w.support w.rounding)
    (p := p0) (dst := cellPlace 0 0 0) (val := .integer 7) (ss := rest) (σ := σ0) (f₁ := f1)
    rfl rfl rfl
    (by simp [p0, mkBWalkCursor, Cursor.start, Unroll.stop, Cursor.site, Unroll.unitHead?])
    (by simp [p0, mkBWalkCursor, Cursor.start, CursorWhile.hasStopOrCtrl, Macro.anyNestedList,
      Macro.anyNested, Unroll.stop, Cursor.site, Unroll.unitHead?, CursorWhile.isLoopCtrl])
    hstep hres0
  have hres1 : (Cursor.start (p1.frame σ₁) rest p1.signals).resolveWarpBarrier [] syncWarpStmt w.agent =
      .ok (.emitGroup ⟨.thread cta0 0 0, WarpSyncCut.half [] cta0 0 1, .noValue⟩ []
        (fun _ => .ok ((Cursor.start (p1.frame σ₁) rest []).warpBarrierNext syncWarpStmt 1))) := by
    rw [hag]
    exact Cursor.resolveWarpBarrier_spec [] _ syncWarpStmt (c := cta0) (w := 0) (t := 0)
      (threads := 768) (k := 1)
      (by
        have hnep : (SyncCut.threadsName == WarpSyncCut.phaseName) = Bool.false := by decide
        simp [p1, f1, p0, mkBWalkCursor, Cursor.warpBarrierNext, Cursor.start, Cursor.frame,
          WarpSyncCut.threadsOf, List.lookup, hnep])
      (by simp [p1, f1, p0, mkBWalkCursor, Cursor.warpBarrierNext, Cursor.start, Cursor.frame,
        WarpSyncCut.phaseOf])
      (by decide) (by decide)
  have hn1 := programWithPhase_next_sync_warp (slot := {}) (ctx := w) (layout := emptyLayout)
    (fuel := fuel) (lib := Ops.libraryAt w.mode w.support w.rounding) (p := p1) (ss := rest) (σ := σ₁)
    rfl rfl (by simp [p1, Cursor.warpBarrierNext, Cursor.start]) hres1
  exact ⟨hw0, hn0, hn1⟩

-- **B-site 5a: K28 (`DC:285`, `while (True)` `T.warp_any`)** walked by `programWithPhase` (`fuel = 1`):
-- peels one round of `while (True)`, writes `1` to `sharedExchangeAddr cta0 2 occurrenceBound 0 0 0 0`,
-- and emits the release bump `WarpSyncCut.half [] cta0 0 0` with the round remainder + loop queued.
theorem k28_dc285_programWithPhase_while_write_bump :
    let w := mkPhaseWorker 768 0 0
    let writeStmt := Statement.assign (cellPlace 0 0 0) (.integer 1)
    let tailRound : List Statement := [WarpShuffle.advance 0]
    let loopStmt := Statement.whileLoop (.boolean Bool.true) (writeStmt :: syncWarpStmt :: tailRound)
    let p0 := mkBWalkCursor 768 2 0 [] [loopStmt]
    let σ0 := (σZero 0).putCell ⟨.local cta0 0, ⟨"#warp_occurrence"⟩, 0⟩ (VeriTile.Triton.MemCell.of .int 0)
    let f1 : Expr.Frame := { p0.frame σ0 with
      memory := σ0.putCell (sharedExchangeAddr cta0 2 WarpShuffle.occurrenceBound 0 0 0 0)
        (VeriTile.Triton.MemCell.of .int (Int32.ofInt 1).toInt) }
    (walkWithPhase {} w emptyLayout 1 p0).run (p0.frame σ0) =
      .ok (f1, syncWarpStmt :: (tailRound ++ [loopStmt])) ∧
    (programWithPhase {} w emptyLayout 1).next (.ok p0) σ0 =
      .emitGroup ⟨.thread cta0 0 0, WarpSyncCut.half [] cta0 0 0, .noValue⟩ []
        (fun _ => .ok ((Cursor.start f1 (tailRound ++ [loopStmt]) []).warpBarrierNext syncWarpStmt 0)) := by
  intro w writeStmt tailRound loopStmt p0 σ0 f1
  have hag : w.agent = .thread cta0 0 0 := mkPhaseWorker_agent 768 0 (by decide)
  have hocc : VeriTile.TileLang.Expr.eval (p0.frame σ0) (WarpShuffle.occurrence 0) = .ok (.integer 0) :=
    eval_occurrence_zero_bwalk 768 2 0 [] _ σ0 (by decide)
      (by simp [σ0, DistState.putCell, Function.update])
  have hstep : (stmtFx w writeStmt (Ops.libraryAt w.mode w.support w.rounding)).run (p0.frame σ0) = .ok f1 := by
    have h1 := cellPlace_step_eq (f := p0.frame σ0) (c := cta0) (numWarps := 768 / 32)
      (sites := 2) (bound := WarpShuffle.occurrenceBound) (w := 0) (i := 0) (occ := 0) (l := 0)
      (rhs := .integer 1) (z := 1)
      (lookup_exchange_bwalk 768 2 0 []) hocc
      (eval_nat_lit_bwalk _ 1 (by decide))
      (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)
    simpa [stmtFx, writeStmt] using h1
  have hres : (Cursor.start f1 (tailRound ++ [loopStmt] ++ []) p0.signals).resolveWarpBarrier
      [] syncWarpStmt w.agent =
      .ok (.emitGroup ⟨.thread cta0 0 0, WarpSyncCut.half [] cta0 0 0, .noValue⟩ []
        (fun _ => .ok ((Cursor.start f1 (tailRound ++ [loopStmt] ++ []) []).warpBarrierNext syncWarpStmt 0))) := by
    rw [hag]
    exact Cursor.resolveWarpBarrier_spec []
      (Cursor.start f1 (tailRound ++ [loopStmt] ++ []) []) syncWarpStmt (c := cta0) (w := 0) (t := 0)
      (threads := 768) (k := 0)
      (by simp [f1, p0, mkBWalkCursor, Cursor.start, Cursor.frame, WarpSyncCut.threadsOf])
      (by simp [f1, p0, mkBWalkCursor, Cursor.start, Cursor.frame, WarpSyncCut.phaseOf, sharedBindings, List.lookup]; decide)
      (by decide) (by decide)
  have hmain := programWithPhase_walk_while_true_assign_sync_warp (slot := {}) (ctx := w)
    (layout := emptyLayout) (fuel := 0) (lib := Ops.libraryAt w.mode w.support w.rounding)
    (p := p0) (dst := cellPlace 0 0 0) (val := .integer 1) (S := tailRound) (ss := [])
    (σ := σ0) (f₁ := f1) rfl rfl rfl
    (by simp [p0, mkBWalkCursor, Cursor.start, Unroll.stop, Cursor.site, Unroll.unitHead?])
    (by simp [p0, mkBWalkCursor, Cursor.start, CursorWhile.hasStopOrCtrl, Macro.anyNestedList,
      Macro.anyNested, Unroll.stop, Cursor.site, Unroll.unitHead?, CursorWhile.isLoopCtrl])
    hstep hres
  simpa [List.append_nil] using hmain

-- **B-site 5b: K28 (`DC:297`, doubly nested `for token_idx` / `for i`)** walked by
-- `programWithPhase` through bump (`k = 0 → 1`) and wait (`k = 1 → 2`) on `768` threads.
theorem k28_dc297_programWithPhase_nested_bump_and_wait (fuel : Nat) (σ₀ σ₁ : DistState) :
    let w := mkPhaseWorker 768 0 0
    let S : List Statement := [WarpShuffle.advance 1]
    let p0 := mkBWalkCursor 768 2 0 [] [Unroll.unit `token_idx 0 [Unroll.unit `i 0 (syncWarpStmt :: S)]]
    let p1 := { p0 with names := (WarpSyncCut.phaseName, .integer 1) :: p0.names }
    let p2 := { p0 with
      names := (WarpSyncCut.phaseName, .integer 2) :: (WarpSyncCut.phaseName, .integer 1) :: p0.names
      todo := [Unroll.unit `token_idx 0 [Unroll.unit `i 0 S]] }
    (programWithPhase {} w emptyLayout fuel).next (.ok p0) σ₀ =
      .emitGroup ⟨.thread cta0 0 0, WarpSyncCut.half [] cta0 0 0, .noValue⟩ [] (fun _ => .ok p1) ∧
    (programWithPhase {} w emptyLayout fuel).next (.ok p1) σ₁ =
      .emitGroup ⟨.thread cta0 0 0, WarpSyncCut.half [] cta0 0 1, .noValue⟩ [] (fun _ => .ok p2) := by
  intro w S p0 p1 p2
  have hag : w.agent = .thread cta0 0 0 := by
    simp [w, mkPhaseWorker, mkArgs, ScaleArgs.worker, ScaleArgs.execContext, Worker.agent,
      ScaleArgs.warpIdx, ScaleArgs.linearThreadIdx, cta0]
  constructor
  · have hres : (Cursor.start (Unroll.enter (Unroll.enter (p0.frame σ₀) `token_idx 0) `i 0)
        S p0.signals).resolveWarpBarrier [] syncWarpStmt w.agent =
        .ok (.emitGroup ⟨.thread cta0 0 0, WarpSyncCut.half [] cta0 0 0, .noValue⟩ []
          (fun _ => .ok ((Cursor.start (Unroll.enter (Unroll.enter (p0.frame σ₀) `token_idx 0) `i 0)
            S p0.signals).warpBarrierNext syncWarpStmt 0))) := by
      rw [hag]
      exact Cursor.resolveWarpBarrier_spec [] _ syncWarpStmt (c := cta0) (w := 0) (t := 0)
        (threads := 768) (k := 0)
        (threadsOf_nested_bwalk 768 2 0 [] `token_idx `i (by decide) (by decide) (by decide))
        (phaseOf_fresh_bwalk 768 2 0 [] rfl `token_idx `i (by decide) (by decide))
        (by decide) (by decide)
    exact programWithPhase_next_nested_unit_sync_warp rfl rfl rfl (by decide) (by decide)
      (by simp [p0, mkBWalkCursor, Cursor.start, sharedBindings]; decide)
      (by simp [p0, mkBWalkCursor, Cursor.start, sharedBindings]; decide) hres
  · have hres : (Cursor.start (Unroll.enter (Unroll.enter (p1.frame σ₁) `token_idx 0) `i 0)
        S p1.signals).resolveWarpBarrier [] syncWarpStmt w.agent =
        .ok (.emitGroup ⟨.thread cta0 0 0, WarpSyncCut.half [] cta0 0 1, .noValue⟩ []
          (fun _ => .ok ((Cursor.start (Unroll.enter (Unroll.enter (p1.frame σ₁) `token_idx 0) `i 0)
            S p1.signals).warpBarrierNext syncWarpStmt 1))) := by
      rw [hag]
      exact Cursor.resolveWarpBarrier_spec [] _ syncWarpStmt (c := cta0) (w := 0) (t := 0)
        (threads := 768) (k := 1)
        (threadsOf_nested_phase_bwalk 768 2 0 [] `token_idx `i (by decide) (by decide) (by decide))
        (phaseOf_one_bwalk 768 2 0 [] `token_idx `i (by decide) (by decide))
        (by decide) (by decide)
    exact programWithPhase_next_nested_unit_sync_warp rfl rfl rfl (by decide) (by decide)
      (by simp [p1, p0, mkBWalkCursor, Cursor.start, sharedBindings]; decide)
      (by simp [p1, p0, mkBWalkCursor, Cursor.start, sharedBindings]; decide) hres

/-! ## 3c. K27 launch race-freedom, barrier blocking, shared-`DistState` `Dist.Run` + `Dist.HB`,
and `rewriteSite`/`rewriteS`-tied `programWithPhase` walks (re-review `8135880812`) -/

/-- **K27 launch write–write race freedom:** any two distinct threads `t₁ ≠ t₂` in CTA `cta1`
write pairwise-disjoint `#warp_exchange` cells at K27 `DC:62` (`sites = 1`, `bound = 2^31`). -/
theorem k27_sharedExchange_write_write_race_free (t₁ t₂ occ : Nat) (hne : t₁ ≠ t₂)
    (hocc : occ < WarpShuffle.occurrenceBound) :
    sharedExchangeAddr cta1 1 WarpShuffle.occurrenceBound (t₁ / 32) 0 occ (t₁ % 32) ≠
      sharedExchangeAddr cta1 1 WarpShuffle.occurrenceBound (t₂ / 32) 0 occ (t₂ % 32) :=
  sharedExchange_write_write_race_free cta1 1 WarpShuffle.occurrenceBound t₁ t₂ 0 0 occ occ hne
    (by decide) (by decide) hocc hocc

private def k27Warp0Members : List Agent :=
  (List.range 32).map (fun l => Agent.thread cta1 0 l)

private def k27Warp0Bump (l : Nat) : Occurrence :=
  .issued (.thread cta1 0 l) ⟨.thread cta1 0 l, WarpSyncCut.half [] cta1 0 0, .noValue⟩

private def k27Warp0Wait (l : Nat) : Occurrence :=
  .issued (.thread cta1 0 l) ⟨.thread cta1 0 l, WarpSyncCut.half [] cta1 0 1, .noValue⟩

/-- **K27 `M = 1` model-level barrier blocking (`Dist.step`):** lane 1 waiting on
`WarpSyncCut.half [] cta1 0 1` (`wait .ge 32`) cannot step while fewer than 32 warp-0 lanes have
arrived. -/
theorem k27_m1_warpSync_blocks_before_quorum {P : Type} {l : Dist.Launch P} {s : Dist.Config P}
    {k : List (Option VeriTile.Triton.MemCell) → P}
    (hpc : s.pc (.thread cta1 0 1) =
      some (.waiting ⟨.thread cta1 0 1, WarpSyncCut.half [] cta1 0 1, .noValue⟩ [] k))
    (hlt : Counter.value l.initialCount s.trace (WarpSyncCut.phaseObject [] cta1 0) < 32) :
    ¬ ∃ u, Dist.step l s (.agent (.thread cta1 0 1)) u :=
  sharedExchange_barrier_blocks_before_quorum (r := 0) hpc (by simpa [WarpSyncCut.width] using hlt)

/-- **K27 `M = 1` write–read ordering (`Dist.HB` via `RoundEdge`):** on any K27 launch with the
32-lane warp-0 roster on `WarpSyncCut.phaseObject [] cta1 0` and initial count 0, if lane 0's
pre-barrier write segment (`idx 0`) is followed by all 32 warp-0 release bumps (`idx 1..32`),
lane 1's acquire wait (`idx 33`), and lane 1's post-barrier read segment (`idx 34`), then
`Dist.HB` orders lane 0's write strictly before lane 1's read on
`sharedExchangeAddr cta1 1 occurrenceBound 0 0 0 0`. -/
theorem k27_m1_write_read_hb_on_warp_history {P : Type} {l : Dist.Launch P}
    (hrost : l.roster (WarpSyncCut.phaseObject [] cta1 0) = some k27Warp0Members)
    (hinit : l.initialCount (WarpSyncCut.phaseObject [] cta1 0) = 0)
    (xw xr : Occurrence)
    (hpw : xw.program? = some (.thread cta1 0 0)) (hew : xw.event? = none)
    (hpr : xr.program? = some (.thread cta1 0 1)) :
    let h : Dist.History :=
      xw :: ((List.range 32).map k27Warp0Bump ++ [k27Warp0Wait 1, xr])
    Dist.HB l h (sharedExchangeAddr cta1 1 WarpShuffle.occurrenceBound 0 0 0 0) 0 34 := by
  intro h
  have hnodup : k27Warp0Members.Nodup := by decide
  have hlen : k27Warp0Members.length = WarpSyncCut.width := by decide
  have h0 : .thread cta1 0 0 ∈ k27Warp0Members := by decide
  have h1 : .thread cta1 0 1 ∈ k27Warp0Members := by decide
  have hbump : h[1]? = some (k27Warp0Bump 0) := rfl
  have hwait : h[33]? = some (k27Warp0Wait 1) := rfl
  have hxr : h[34]? = some xr := rfl
  have htake33 : h.take 33 = xw :: (List.range 32).map k27Warp0Bump := by
    simp [h, List.take_succ_cons]
  have htake2 : h.take 2 = [xw, k27Warp0Bump 0] := rfl
  have honly : ∀ x ∈ h.take 33, ∀ ae ∈ x.event?, ∀ bump ∈ ae.2.bump?,
      bump.counter = WarpSyncCut.phaseObject [] cta1 0 →
      ae.1 ∈ k27Warp0Members ∧
        ae.2 = .bump ⟨WarpSyncCut.phaseObject [] cta1 0, .add, 1, .atomic .cta .release⟩ := by
    rw [htake33]
    intro x hx ae hae bump hbp hc
    rcases List.mem_cons.mp hx with rfl | hx'
    · rw [hew] at hae; cases hae
    · obtain ⟨j, hj, rfl⟩ := List.mem_map.mp hx'
      simp only [k27Warp0Bump, Occurrence.event?, Option.mem_def, Option.some.injEq] at hae
      subst hae
      exact ⟨List.mem_map.mpr ⟨j, hj, rfl⟩, rfl⟩
  have harr_a : ((h.take 2).filterMap Occurrence.event?).countP
      (fun ae => decide (ae.1 = .thread cta1 0 0 ∧
        ae.2.bump? = some ⟨WarpSyncCut.phaseObject [] cta1 0, .add, 1, .atomic .cta .release⟩)) = 1 := by
    rw [htake2]
    simp only [List.filterMap, hew]
    simp [k27Warp0Bump, Occurrence.event?, WarpSyncCut.half, Event.bump?,
      WarpSyncCut.phaseObject]
  have harr_all : ∀ who ∈ k27Warp0Members, 1 ≤ ((h.take 33).filterMap Occurrence.event?).countP
      (fun ae => decide (ae.1 = who ∧
        ae.2.bump? = some ⟨WarpSyncCut.phaseObject [] cta1 0, .add, 1, .atomic .cta .release⟩)) := by
    rw [htake33]
    intro who hwho
    obtain ⟨j, hj, rfl⟩ := List.mem_map.mp hwho
    have hmem : (.thread cta1 0 j, WarpSyncCut.half [] cta1 0 0) ∈
        ((xw :: (List.range 32).map k27Warp0Bump).filterMap Occurrence.event?) := by
      simp only [List.filterMap, hew]
      exact List.mem_filterMap.mpr ⟨k27Warp0Bump j, List.mem_map.mpr ⟨j, hj, rfl⟩, rfl⟩
    exact List.countP_pos_iff.mpr ⟨_, hmem, by simp [WarpSyncCut.half, Event.bump?]⟩
  exact sharedExchange_write_read_hb (r := 0) hrost hnodup hlen h0 h1 hinit
    (by decide) (by decide) (by decide) rfl hpw hbump hwait hxr hpr honly harr_a harr_all

/-- Generic warp-bump helper: firing a list `ls` of `WarpSyncCut` release bumps via `Dist.step.fire`
preserves shared memory `s.mem` unchanged and appends `ls.map k27Warp0Bump` to `s.history`. -/
theorem k27_m1_warp0_bumps_dist_run {P : Type} (l : Dist.Launch P)
    (k : Nat → List (Option VeriTile.Triton.MemCell) → P) :
    ∀ (ls : List Nat) (s : Dist.Config P),
      ls.Nodup →
      s.pending = [] →
      (∀ j ∈ ls, s.pc (.thread cta1 0 j) =
        some (.waiting ⟨.thread cta1 0 j, WarpSyncCut.half [] cta1 0 0, .noValue⟩ [] (k j))) →
      ∃ pc', Dist.Run l s (ls.map (fun j => Choice.agent (.thread cta1 0 j)))
        { s with history := s.history ++ ls.map k27Warp0Bump, pc := pc' } ∧
        (∀ a, (∀ j ∈ ls, a ≠ .thread cta1 0 j) → pc' a = s.pc a) ∧
        (∀ j ∈ ls, pc' (.thread cta1 0 j) = some (.ready (k j [none]))) := by
  intro ls
  induction ls with
  | nil =>
    intro s _ _ _
    exact ⟨s.pc, by simpa using Dist.Run.nil s, fun _ _ => rfl, fun _ hj => nomatch hj⟩
  | cons j rest ih =>
    intro s hnd hpend hpc
    obtain ⟨hjNotIn, hndRest⟩ := List.nodup_cons.mp hnd
    have hpcj := hpc j (List.mem_cons_self ..)
    have hev : Dist.FireGroup l (.thread cta1 0 j) s.toMachine
        [⟨.thread cta1 0 j, WarpSyncCut.half [] cta1 0 0, .noValue⟩]
        ⟨s.mem, s.history ++ [k27Warp0Bump j], []⟩ [none] := by
      have hmEq : s.toMachine = ⟨s.mem, s.history, []⟩ := by
        cases s with
        | mk m pc =>
          cases m with
          | mk mem history pending =>
            simp only at hpend
            subst hpend
            rfl
      rw [hmEq]
      refine Dist.FireGroup.cons ?_ ?_ ?_ ?_ (Dist.FireGroup.nil _)
      · intro _ _ _ hm; simp [WarpSyncCut.half, Event.accesses, Bump.accesses, WarpSyncCut.phaseObject] at hm
      · intro _ _ _ hm; simp [WarpSyncCut.half, Event.accesses, Bump.accesses, WarpSyncCut.phaseObject] at hm
      · intro hpf
        rcases hpf with ⟨old, hold, _⟩ | ⟨⟨_, _, hEq⟩, _⟩
        · cases hold
        · simp [WarpSyncCut.half, WarpSyncCut.phaseObject] at hEq
      · have hread : SignalOp.add = .add →
            Machine.count? ⟨s.mem, s.history, []⟩ l.initialCount (WarpSyncCut.phaseObject [] cta1 0) =
              some (Counter.value l.initialCount (Machine.trace ⟨s.mem, s.history, []⟩)
                (WarpSyncCut.phaseObject [] cta1 0)) :=
          fun _ => rfl
        have hfire := Dist.Fire.bump (l := l) (s := ⟨s.mem, s.history, []⟩) (.thread cta1 0 j)
          ⟨WarpSyncCut.phaseObject [] cta1 0, .add, 1, .atomic .cta .release⟩
          (Counter.value l.initialCount (Machine.trace ⟨s.mem, s.history, []⟩)
            (WarpSyncCut.phaseObject [] cta1 0)) hread
        simpa [WarpSyncCut.half, WarpSyncCut.phaseObject] using hfire
    have hstep : Dist.step l s (.agent (.thread cta1 0 j))
        { s with
          history := s.history ++ [k27Warp0Bump j]
          pc := Function.update s.pc (.thread cta1 0 j) (some (.ready (k j [none]))) } := by
      have hst := Dist.step.fire (l := l) (s := s) (a := .thread cta1 0 j) hpcj
        (fun x hx => by
          simp only [List.mem_singleton] at hx
          subst hx
          rfl)
        hev
      simpa [hpend] using hst
    let s1 : Dist.Config P :=
      { s with
        history := s.history ++ [k27Warp0Bump j]
        pc := Function.update s.pc (.thread cta1 0 j) (some (.ready (k j [none]))) }
    have hpcRest : ∀ i ∈ rest, s1.pc (.thread cta1 0 i) =
        some (.waiting ⟨.thread cta1 0 i, WarpSyncCut.half [] cta1 0 0, .noValue⟩ [] (k i)) := by
      intro i hi
      have hne : Agent.thread cta1 0 i ≠ Agent.thread cta1 0 j := by
        intro hEq; injection hEq with _ _ hij; exact hjNotIn (hij ▸ hi)
      simpa [s1, Function.update, hne] using hpc i (List.mem_cons_of_mem j hi)
    obtain ⟨pc', hrun, hother, hdone⟩ := ih s1 hndRest hpend hpcRest
    refine ⟨pc', ?_, ?_, ?_⟩
    · have happ : s.history ++ [k27Warp0Bump j] ++ rest.map k27Warp0Bump =
          s.history ++ (j :: rest).map k27Warp0Bump := by simp [List.append_assoc]
      rw [← happ]
      exact Dist.Run.cons hstep hrun
    · intro a ha
      have hneJ : a ≠ .thread cta1 0 j := ha j (List.mem_cons_self ..)
      have hneRest : ∀ i ∈ rest, a ≠ .thread cta1 0 i := fun i hi => ha i (List.mem_cons_of_mem j hi)
      rw [hother a hneRest]
      simp [s1, Function.update, hneJ]
    · intro i hi
      rcases List.mem_cons.mp hi with rfl | hi'
      · have hneRest : ∀ r ∈ rest, Agent.thread cta1 0 i ≠ .thread cta1 0 r := by
          intro r hr hEq; injection hEq with _ _ hir; exact hjNotIn (hir ▸ hr)
        rw [hother _ hneRest]
        simp [s1, Function.update]
      · exact hdone i hi'

/-- **Generated-start `rewriteSite` `programWithPhase` walk (K27 `DC:62`, on `cta1`):**
Uses the actual statement list produced by `WarpShuffleShared.rewriteSite` on **`cta1`** (the exact
CTA of `k27M1Start`, pinned by the `#guard`s below on both the `for j` body and every name read by
the exchange walk). Removing `syncWarpStmt` from `rewriteSite` (Mutation A) turns this theorem **RED**. -/
private def k27Dc62RawShuffle : Statement :=
  .assign (.variable `head)
    (.call `T.tvm_warp_shuffle
      [.pos (.neg (.integer 1)), .pos (.index `current_head [.atIndex (.integer 0)]),
       .pos (.ident `j), .pos (.integer 32), .pos (.integer 32)])

private def k27Dc62GeneratedStmts (lane : Nat) : List Statement :=
  ((rewriteSite 0 lane (.variable `head) `T.tvm_warp_shuffle
    [.pos (.neg (.integer 1)), .pos (.index `current_head [.atIndex (.integer 0)]),
     .pos (.ident `j), .pos (.integer 32), .pos (.integer 32)]
    k27Dc62RawShuffle).run 0).1

private def k27Dc62PostIf : Statement :=
  .branch (.binary .lt (.ident `head) (.integer 0))
    [.branch (.binary .eq (.ident `lane_id) (.ident `j))
      [.assign (.index `expected_head [.atIndex (.integer 0)])
        (.binary .sub (.neg (.index `last_head [.atIndex (.integer 0)])) (.integer 1))]
      []]
    [.assign (.index `last_head [.atIndex (.integer 0)]) (.ident `head)]

private def k27Dc62ForJBody (lane : Nat) : List Statement :=
  k27Dc62GeneratedStmts lane ++ [k27Dc62PostIf]

private def mkBWalkCursorAt (c : Cta) (threads sites lane : Nat)
    (extra : List (Name × Expr.Scalar)) (todo : List Statement) : Cursor :=
  let xs := sharedBindings c threads lane sites WarpShuffle.occurrenceBound
  Cursor.start
    ⟨σZero 0, (SyncCut.threadsName, .integer threads) :: (xs ++ extra),
      SyncCut.threadsName :: xs.map (·.1), none⟩
    todo

private def mkPhaseWorkerAt (bx threads warp lane : Nat) : Worker :=
  (mkArgs threads bx (warp * 32 + lane) [`bx]).worker

private theorem mkPhaseWorkerAt_agent (bx threads lane : Nat) (hl : lane < 32) :
    (mkPhaseWorkerAt bx threads 0 lane).agent = .thread ⟨0, [bx]⟩ 0 lane := by
  have hdiv : lane / 32 = 0 := Nat.div_eq_of_lt hl
  simp only [mkPhaseWorkerAt, mkArgs, ScaleArgs.worker, ScaleArgs.execContext, Worker.agent,
    ScaleArgs.warpIdx, ScaleArgs.linearThreadIdx, Nat.zero_mul, Nat.mul_zero, Nat.add_zero,
    Nat.zero_add, warpSize, hdiv]

private theorem lookup_exchange_bwalkAt (c : Cta) (threads sites lane : Nat)
    (extra : List (Name × Expr.Scalar)) :
    ((SyncCut.threadsName, .integer threads) ::
        (sharedBindings c threads lane sites WarpShuffle.occurrenceBound ++ extra)).lookup
        WarpShuffle.exchangeName =
      some (.region (sharedExchangeRegion c (threads / 32) sites WarpShuffle.occurrenceBound)) := by
  have hne : (WarpShuffle.exchangeName == SyncCut.threadsName) = Bool.false := by decide
  simp [sharedBindings, List.lookup, hne]

private theorem lookup_occurrence_bwalkAt (c : Cta) (threads sites lane : Nat)
    (extra : List (Name × Expr.Scalar)) :
    ((SyncCut.threadsName, .integer threads) ::
        (sharedBindings c threads lane sites WarpShuffle.occurrenceBound ++ extra)).lookup
        WarpShuffle.occurrenceName =
      some (.region ⟨⟨.local c lane, ⟨"#warp_occurrence"⟩, 0⟩,
        Expr.denseAxes [sites], .int, Bool.false⟩) := by
  have hne1 : (WarpShuffle.occurrenceName == SyncCut.threadsName) = Bool.false := by decide
  have hne2 : (WarpShuffle.occurrenceName == WarpShuffle.exchangeName) = Bool.false := by decide
  simp [sharedBindings, List.lookup, hne1, hne2]

private theorem eval_occurrence_zero_bwalkAt (c : Cta) (threads sites lane : Nat)
    (extra : List (Name × Expr.Scalar)) (todo : List Statement) (σ : DistState) (hs : 0 < sites)
    (hcell : (σ.cell ⟨.local c lane, ⟨"#warp_occurrence"⟩, 0⟩).readAs .int = some 0) :
    VeriTile.TileLang.Expr.eval
      ((mkBWalkCursorAt c threads sites lane extra todo).frame σ) (WarpShuffle.occurrence 0) =
      .ok (.integer 0) := by
  simpa [WarpShuffle.occurrence] using
    eval_region1_zero ((mkBWalkCursorAt c threads sites lane extra todo).frame σ)
      WarpShuffle.occurrenceName ⟨.local c lane, ⟨"#warp_occurrence"⟩, 0⟩ sites 0 hs
      (lookup_occurrence_bwalkAt c threads sites lane extra) hcell

private def scalarEq : Option Expr.Scalar → Option Expr.Scalar → Bool
  | none, none => Bool.true
  | some (.integer a), some (.integer b) => a == b
  | some (.region r1), some (.region r2) =>
    r1.base == r2.base && r1.axes.map (·.extent) == r2.axes.map (·.extent) && r1.dtype == r2.dtype
  | _, _ => Bool.false

-- Pin that `k27M1Start tx 42` (on `cta1`) matches `k27Dc62ForJBody tx` verbatim at its `for j` loop,
-- declares `SyncCut.threadsName = 128`, and agrees with `mkBWalkCursorAt cta1 128 1 tx ...` on
-- `#warp_exchange`, `#warp_occurrence`, and `#warp_sync_phase`.
#guard [0, 1].all fun tx =>
  match k27M1Start tx 42 with
  | .ok c =>
    let ref := mkBWalkCursorAt cta1 128 1 tx [] (k27Dc62ForJBody tx)
    let jLoops := collectStmts (fun | .loop [`j] `T.serial _ _ => Bool.true | _ => Bool.false) c.todo
    (scalarEq (c.names.lookup SyncCut.threadsName) (ref.names.lookup SyncCut.threadsName) ||
      c.todo.contains (SyncCut.declareThreads 128)) &&
    (match jLoops with
     | [.loop [`j] `T.serial _ body] => body == k27Dc62ForJBody tx
     | _ => Bool.false) &&
    scalarEq (c.names.lookup WarpShuffle.exchangeName) (ref.names.lookup WarpShuffle.exchangeName) &&
    scalarEq (c.names.lookup WarpShuffle.occurrenceName) (ref.names.lookup WarpShuffle.occurrenceName) &&
    scalarEq (c.names.lookup WarpSyncCut.phaseName) (ref.names.lookup WarpSyncCut.phaseName)
  | .error _ => Bool.false

theorem k27_dc62_rewriteSite_programWithPhase (fuel : Nat) :
    let w0 := mkPhaseWorkerAt 1 128 0 0
    let chReg : Expr.Region := ⟨⟨.local cta1 0, ⟨"current_head"⟩, 0⟩, Expr.denseAxes [1], .int, Bool.false⟩
    let p0 := mkBWalkCursorAt cta1 128 1 0 [(`current_head, .region chReg)] (k27Dc62ForJBody 0)
    let σ0 := ((σZero 0).putCell ⟨.local cta1 0, ⟨"current_head"⟩, 0⟩ (VeriTile.Triton.MemCell.of .int 42)).putCell
      ⟨.local cta1 0, ⟨"#warp_occurrence"⟩, 0⟩ (VeriTile.Triton.MemCell.of .int 0)
    let f1 : Expr.Frame := { p0.frame σ0 with
      memory := σ0.putCell (sharedExchangeAddr cta1 1 WarpShuffle.occurrenceBound 0 0 0 0)
        (VeriTile.Triton.MemCell.of .int (Int32.ofInt 42).toInt) }
    let rest := (k27Dc62ForJBody 0).drop 2
    (walkWithPhase {} w0 emptyLayout fuel p0).run (p0.frame σ0) = .ok (f1, syncWarpStmt :: rest) ∧
    (programWithPhase {} w0 emptyLayout fuel).next (.ok p0) σ0 =
      .emitGroup ⟨.thread cta1 0 0, WarpSyncCut.half [] cta1 0 0, .noValue⟩ []
        (fun _ => .ok ((Cursor.start f1 rest []).warpBarrierNext syncWarpStmt 0)) := by
  intro w0 chReg p0 σ0 f1 rest
  have hgen : k27Dc62ForJBody 0 =
      Statement.assign (cellPlace 0 0 0) (.index `current_head [.atIndex (.integer 0)]) ::
        syncWarpStmt :: rest := rfl
  have hocc : VeriTile.TileLang.Expr.eval (p0.frame σ0) (WarpShuffle.occurrence 0) = .ok (.integer 0) :=
    eval_occurrence_zero_bwalkAt cta1 128 1 0 [(`current_head, .region chReg)] _ σ0
      (by decide) (by simp [σ0, DistState.putCell, Function.update])
  have hrhs : VeriTile.TileLang.Expr.eval (p0.frame σ0)
      (.index `current_head [.atIndex (.integer 0)]) = .ok (.integer 42) := by
    have hlu : (p0.frame σ0).names.lookup `current_head = some (.region chReg) := by
      have h1 : (`current_head == SyncCut.threadsName) = Bool.false := by decide
      have h2 : (`current_head == WarpShuffle.exchangeName) = Bool.false := by decide
      have h3 : (`current_head == WarpShuffle.occurrenceName) = Bool.false := by decide
      simp [p0, mkBWalkCursorAt, Cursor.start, Cursor.frame, sharedBindings, List.lookup, h1, h2, h3]
    have hcell : (σ0.cell ⟨.local cta1 0, ⟨"current_head"⟩, 0⟩).readAs .int = some 42 := by
      have hne : (⟨.local cta1 0, ⟨"current_head"⟩, 0⟩ : Addr) ≠ ⟨.local cta1 0, ⟨"#warp_occurrence"⟩, 0⟩ := by decide
      simp [σ0, DistState.putCell, Function.update, hne]
    simpa using eval_region1_zero (p0.frame σ0) `current_head ⟨.local cta1 0, ⟨"current_head"⟩, 0⟩ 1 42
      (by decide) hlu hcell
  have hstep : (stmtFx w0 (.assign (cellPlace 0 0 0) (.index `current_head [.atIndex (.integer 0)]))
      (Ops.libraryAt w0.mode w0.support w0.rounding)).run (p0.frame σ0) = .ok f1 := by
    have h1 := cellPlace_step_eq (f := p0.frame σ0) (c := cta1) (numWarps := 128 / 32)
      (sites := 1) (bound := WarpShuffle.occurrenceBound) (w := 0) (i := 0) (occ := 0) (l := 0)
      (rhs := .index `current_head [.atIndex (.integer 0)]) (z := 42)
      (lookup_exchange_bwalkAt cta1 128 1 0 _) hocc hrhs
      (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)
    simpa [stmtFx] using h1
  have hres : (Cursor.start f1 rest p0.signals).resolveWarpBarrier [] syncWarpStmt w0.agent =
      .ok (.emitGroup ⟨.thread cta1 0 0, WarpSyncCut.half [] cta1 0 0, .noValue⟩ []
        (fun _ => .ok ((Cursor.start f1 rest []).warpBarrierNext syncWarpStmt 0))) := by
    rw [mkPhaseWorkerAt_agent 1 128 0 (by decide)]
    exact Cursor.resolveWarpBarrier_spec [] _ syncWarpStmt (c := cta1) (w := 0) (t := 0)
      (threads := 128) (k := 0)
      (by simp [f1, p0, mkBWalkCursorAt, Cursor.start, Cursor.frame, WarpSyncCut.threadsOf])
      (by simp [f1, p0, mkBWalkCursorAt, Cursor.start, Cursor.frame, WarpSyncCut.phaseOf, sharedBindings, List.lookup]; decide)
      (by decide) (by decide)
  exact programWithPhase_walk_assign_sync_warp (slot := {}) (ctx := w0) (layout := emptyLayout)
    (fuel := fuel) (lib := Ops.libraryAt w0.mode w0.support w0.rounding) (p := p0)
    (dst := cellPlace 0 0 0) (val := .index `current_head [.atIndex (.integer 0)])
    (ss := rest) (σ := σ0) (f₁ := f1)
    rfl rfl (by simpa [p0, mkBWalkCursorAt, Cursor.start] using hgen)
    (by simp [p0, mkBWalkCursorAt, Cursor.start, Unroll.stop, Cursor.site, Unroll.unitHead?])
    (by simp [p0, mkBWalkCursorAt, Cursor.start, CursorWhile.hasStopOrCtrl, Macro.anyNestedList,
      Macro.anyNested, Unroll.stop, Cursor.site, Unroll.unitHead?, CursorWhile.isLoopCtrl])
    hstep hres

/-! ## 3d. Generated K27 launch `Dist.Run` across write → 32 bumps → `Fire.wait` → read, with
`Dist.HB` and literal `¬ Dist.DataRace` (`#3024` re-review `8146400411` FIX 1, 2, 4) -/

private def k27P' : Program := UnifiedLaunch.dropRankTensor k27P

private def k27GenArgs (tx : Nat) : ScaleArgs :=
  mkArgs 128 1 tx (bindersOf k27P') [] k27M1Tensors k27M1Consts

private def k27GenThreads : Agent → Option ScaleArgs
  | .thread c 0 l => if c = cta1 ∧ l < 32 then some (k27GenArgs l) else none
  | _ => none

private theorem k27GenArgs_threadAgent (l : Nat) (hl : l < 32) :
    (k27GenArgs l).threadAgent = .thread cta1 0 l := by
  have hdiv : l / 32 = 0 := Nat.div_eq_of_lt hl
  simp only [k27GenArgs, mkArgs, ScaleArgs.threadAgent, ScaleArgs.warpIdx, ScaleArgs.laneIdx,
    ScaleArgs.linearThreadIdx, cta1, warpSize, Nat.zero_mul, Nat.mul_zero, Nat.add_zero,
    hdiv]

private theorem k27GenThreads_eq (l : Nat) (hl : l < 32) :
    k27GenThreads (k27GenArgs l).threadAgent = some (k27GenArgs l) := by
  rw [k27GenArgs_threadAgent l hl]
  simp [k27GenThreads, hl]

private theorem k27GenEntry_worker_agent (allocs : Option (List Allocation)) (l : Nat) (hl : l < 32) :
    (Nested.entry allocs (k27GenArgs l)).worker.agent = .thread cta1 0 l := by
  have hdiv : l / 32 = 0 := Nat.div_eq_of_lt hl
  cases allocs <;> simp only [Nested.entry, ScaleArgs.worker, ScaleArgs.execContext, Worker.agent,
    k27GenArgs, mkArgs, ScaleArgs.warpIdx, ScaleArgs.linearThreadIdx, cta1, warpSize,
    Nat.mul_zero, Nat.add_zero, hdiv]

open private Expr.lookupView from VeriTile.TileLang.DSL.Expr in
private theorem indexCell_subset_singleton {f : Expr.Frame} {nm : Name} {coords : List Index}
    {r : Expr.Region} {sub : List Expr.Subscript} {d : Expr.Region}
    (hlu : f.names.lookup nm = some (.region r))
    (hsub : Expr.subscripts f coords = .ok sub)
    (hsel : r.select sub = .ok d) :
    Expr.indexCell f nm coords = {d.base} := by
  unfold Expr.indexCell
  simp [Expr.lookupView, hlu, hsub, hsel, Bind.bind, Except.bind]

private theorem accessibleAt_local_or_shared (symm : VeriTile.Triton.RegionName → Bool) (c : Cta) (l : Nat)
    (p : Addr) (hp : p.space = .local c l ∨ p.space = .shared c) :
    AccessibleAt symm (.thread c 0 l) p := by
  rcases hp with hloc | hsh
  · simp [AccessibleAt, Accessible, hloc]
  · simp [AccessibleAt, Accessible, hsh, Agent.within, Agent.cta?]

private theorem pending_eq_zero_of_no_initiate (t : Transfer) (tr : Dist.Trace)
    (h : ∀ ae ∈ tr, ∀ t', ae.2 ≠ .initiate t') : t.pending tr = 0 := by
  unfold Transfer.pending
  have hzero : tr.countP (fun x => decide (x.2 = .initiate t)) = 0 := by
    rw [List.countP_eq_zero]
    intro ae hae
    simp only [decide_eq_true_eq]
    exact h ae hae t
  rw [hzero, Nat.zero_sub]

private theorem runAppend {P : Type} {l : Dist.Launch P} {s₁ s₂ s₃ : Dist.Config P}
    {sc₁ sc₂ : Dist.Schedule} (r₁ : Dist.Run l s₁ sc₁ s₂) (r₂ : Dist.Run l s₂ sc₂ s₃) :
    Dist.Run l s₁ (sc₁ ++ sc₂) s₃ := by
  induction r₁ with
  | nil _ => exact r₂
  | cons hstep _ ih => exact Dist.Run.cons hstep (ih r₂)


namespace K27FullStart

open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale
open VeriTile.TileLang.Scale.WarpShuffleShared

private def k27P := VeriTile.Bench.References.CachedNotifyCombinePatched.program
private def k27P' : Program := UnifiedLaunch.dropRankTensor k27P
private def bindersOf (p : Program) : List Name := match Alloc.parts p with | .ok pts => pts.binders | .error _ => [`bx]
private def k27M1Consts : List (Name × Expr.Scalar) :=
  [(`num_ranks, .integer 1), (`num_channels, .integer 1), (`num_recv_tokens, .integer 1)]
private def k27M1Tensors : List (Name × Expr.Scalar) :=
  [(`send_head, .region ⟨⟨.global 0, ⟨"send_head"⟩, 0⟩, Expr.denseAxes [1, 1], .int, Bool.false⟩)]
private def mkArgs (T bx tx : Nat) (binders : List Name) (allocs : List Allocation := [])
    (tensors : List (Name × Expr.Scalar) := []) (consts : List (Name × Expr.Scalar) := []) : ScaleArgs :=
  { rank := 0, numRanks := 2, cta := ⟨0, [bx]⟩, grid := [2], binders := binders,
    threads := [T, 1, 1], threadCoord := [tx, 0, 0], tensors := tensors, allocs := allocs,
    consts := consts, support := Ops.supportConservative }
private def k27GenArgs (tx : Nat) : ScaleArgs := mkArgs 128 1 tx (bindersOf k27P') [] k27M1Tensors k27M1Consts
private theorem k27_binders_eq : bindersOf k27P' = [`bx] := rfl

private def k27Allocs : Option (List Allocation) :=
  some [⟨`barrier_acq, .var (.string "int32") none⟩,
        ⟨`last_head, .var (.string "int32") none⟩,
        ⟨`current_head, .var (.string "int32") none⟩,
        ⟨`expected_head, .var (.string "int32") none⟩]

private def k27Bx0Branch : List Statement :=
  [.invoke `T.sync_blocks [.pos (.ident `barrier_signal)],
   .invoke `T.clear [.pos (.ident `channel_head_idx)],
   .invoke `T.clear [.pos (.ident `channel_tail_idx)],
   .invoke `T.barrier_blocks [.pos (.ident `barrier_signal)],
   .assign (.variable `barrier_acq) (.call `T.alloc_var [.pos (.string "int32")]),
   .branch (.binary .lt (.ident `tx) (.ident `num_ranks))
     [.invoke `T.ld [.pos (.index `barrier_signal [.atIndex (.ident `tx)]),
                     .pos (.index `barrier_acq [.atIndex (.integer 0)]),
                     .keyword `sem (.string "acquire"),
                     .keyword `scope (.string "sys")]] [],
   .invoke `T.sync_threads []]

private def k27ForJBodyRaw : List Statement :=
  [.assign (.variable `head) (.call `T.tvm_warp_shuffle
     [.pos (.neg (.integer 1)),
      .pos (.index `current_head [.atIndex (.integer 0)]),
      .pos (.ident `j), .pos (.integer 32), .pos (.integer 32)]),
   .branch (.binary .lt (.ident `head) (.integer 0))
     [.branch (.binary .eq (.ident `lane_id) (.ident `j))
       [.assign (.index `expected_head [.atIndex (.integer 0)])
         (.binary .sub (.neg (.index `last_head [.atIndex (.integer 0)])) (.integer 1))] []]
     [.assign (.index `last_head [.atIndex (.integer 0)]) (.ident `head)]]

private def k27ForJBodyRew (l : Nat) : List Statement :=
  [.assign (cellPlace 0 0 l) (.index `current_head [.atIndex (.integer 0)]),
   syncWarpStmt,
   .assign (.variable `head)
     (.index WarpShuffle.exchangeName
       [.atIndex (.integer 0), .atIndex (.integer 0), .atIndex (WarpShuffle.occurrence 0),
        .atIndex (.binary .mod (.ident `j) (.integer 32))]),
   WarpShuffle.advance 0,
   .branch (.binary .lt (.ident `head) (.integer 0))
     [.branch (.binary .eq (.ident `lane_id) (.ident `j))
       [.assign (.index `expected_head [.atIndex (.integer 0)])
         (.binary .sub (.neg (.index `last_head [.atIndex (.integer 0)])) (.integer 1))] []]
     [.assign (.index `last_head [.atIndex (.integer 0)]) (.ident `head)]]

private def k27ForJStmt (body : List Statement) : Statement :=
  .loop [`j] `T.serial
    [.pos (.call `T.min [.pos (.integer 32),
      .pos (.binary .add (.binary .sub (.ident `token_idx_tail) (.ident `token_start_idx)) (.integer 1))])]
    body

private def k27PostLoopBranch : Statement :=
  .branch (.binary .and
      (.binary .lt (.index `current_head [.atIndex (.integer 0)]) (.integer 0))
      (.binary .ge (.ident `token_idx) (.ident `token_start_idx)))
    [.assign (.index `send_head [.atIndex (.ident `token_idx), .atIndex (.ident `rank_id)])
      (.index `expected_head [.atIndex (.integer 0)])] []

private def k27OuterBodyWith (forJBody : List Statement) : List Statement :=
  [.assign (.variable `token_idx) (.binary .sub (.ident `token_idx_tail) (.ident `lane_id)),
   .assign (.variable `current_head) (.call `T.alloc_var [.pos (.string "int32")]),
   .branch (.binary .ge (.ident `token_idx) (.ident `token_start_idx))
     [.invoke `T.ld [.pos (.index `send_head [.atIndex (.ident `token_idx), .atIndex (.ident `rank_id)]),
                     .pos (.index `current_head [.atIndex (.integer 0)]),
                     .keyword `nc (.boolean Bool.true)]]
     [.assign (.index `current_head [.atIndex (.integer 0)]) (.neg (.integer 1))],
   .assign (.variable `expected_head) (.call `T.alloc_var [.pos (.string "int32")]),
   .assign (.index `expected_head [.atIndex (.integer 0)]) (.integer 0),
   k27ForJStmt forJBody,
   k27PostLoopBranch]

private def k27OuterLoopWith (forJBody : List Statement) : Statement :=
  .loop [`token_idx_tail] `T.serial
    [.pos (.binary .sub (.ident `token_end_idx) (.integer 1)),
     .pos (.binary .sub (.ident `token_start_idx) (.integer 1)),
     .pos (.neg (.integer 32))]
    (k27OuterBodyWith forJBody)

private def k27No2With (forJBody : List Statement) : List Statement :=
  [.assign (.variable `tokens_per_channel) (.call `T.ceildiv [.pos (.ident `num_recv_tokens), .pos (.ident `num_channels)]),
   .assign (.variable `token_start_idx) (.call `T.min [.pos (.binary .mul (.ident `tokens_per_channel) (.ident `channel_id)), .pos (.ident `num_recv_tokens)]),
   .assign (.variable `token_end_idx) (.call `T.min [.pos (.binary .add (.ident `token_start_idx) (.ident `tokens_per_channel)), .pos (.ident `num_recv_tokens)]),
   .assign (.variable `last_head) (.call `T.alloc_var [.pos (.string "int32")]),
   .assign (.index `last_head [.atIndex (.integer 0)]) (.integer 33554432),
   k27OuterLoopWith forJBody]

private def k27Code : List Statement :=
  [.assign (.variable `tx) (.call `T.get_thread_binding []),
   .branch (.binary .eq (.ident `bx) (.integer 0)) k27Bx0Branch
     ([.assign (.variable `channel_id) (.binary .sub (.ident `bx) (.integer 1)),
       .assign (.variable `rank_id) (.binary .floorDiv (.ident `tx) (.integer 32)),
       .assign (.variable `lane_id) (.binary .mod (.ident `tx) (.integer 32)),
       .branch (.binary .ge (.ident `rank_id) (.ident `num_ranks)) [.invoke `T.thread_return []] []]
      ++ k27No2With k27ForJBodyRaw)]

private def k27CodeRetElim : List Statement :=
  [.assign (.variable `tx) (.call `T.get_thread_binding []),
   .branch (.binary .eq (.ident `bx) (.integer 0)) k27Bx0Branch
     [.assign (.variable `channel_id) (.binary .sub (.ident `bx) (.integer 1)),
      .assign (.variable `rank_id) (.binary .floorDiv (.ident `tx) (.integer 32)),
      .assign (.variable `lane_id) (.binary .mod (.ident `tx) (.integer 32)),
      .branch (.binary .ge (.ident `rank_id) (.ident `num_ranks)) [] (k27No2With k27ForJBodyRaw)]]

private def k27InitTodo (l : Nat) : List Statement :=
  [.assign (.index WarpShuffle.occurrenceName [.atIndex (.integer 0)]) (.integer 0),
   .assign (.variable `tx) (.integer l),
   .branch (.binary .eq (.ident `bx) (.integer 0)) k27Bx0Branch
     [.assign (.variable `channel_id) (.binary .sub (.ident `bx) (.integer 1)),
      .assign (.variable `rank_id) (.binary .floorDiv (.ident `tx) (.integer 32)),
      .assign (.variable `lane_id) (.binary .mod (.ident `tx) (.integer 32)),
      .branch (.binary .ge (.ident `rank_id) (.ident `num_ranks)) [] (k27No2With (k27ForJBodyRew l))]]

private def k27InitCursor (l : Nat) : Cursor :=
  let xs := sharedBindings cta1 128 l 1 WarpShuffle.occurrenceBound
  { names := xs ++ [(SyncCut.threadsName, .integer 128), (`bx, .integer 1)] ++ k27M1Tensors ++ k27M1Consts
    fixed := xs.map Prod.fst ++ [SyncCut.threadsName, `send_head, `bx] ++ k27M1Consts.map Prod.fst
    floats := none
    pending := none
    todo := k27InitTodo l
    terminal := none
    signals := [] }

private theorem k27Code_elimContinue : UnifiedLaunch.elimContinueL k27Code = .ok k27Code := rfl

private theorem k27Code_threadReturn_elim : ThreadReturn.elim k27Code [] = .ok k27CodeRetElim := by
  have hretInner :
      ThreadReturn.elim
        (.branch (.binary .ge (.ident `rank_id) (.ident `num_ranks)) [.invoke `T.thread_return []] [] ::
          k27No2With k27ForJBodyRaw) [] =
      .ok [.branch (.binary .ge (.ident `rank_id) (.ident `num_ranks)) [] (k27No2With k27ForJBodyRaw)] := by
    rw [ThreadReturn.elim_branch (by decide)]
    rw [ThreadReturn.elim_of_not_hasReturn (k27No2With k27ForJBodyRaw) [] (by decide)]
    simp only [Bind.bind, Except.bind, Pure.pure, Except.pure, List.append_nil]
    rw [ThreadReturn.elim_return, ThreadReturn.elim_nil]
  have hretElse :
      ThreadReturn.elim
        ([.assign (.variable `channel_id) (.binary .sub (.ident `bx) (.integer 1)),
          .assign (.variable `rank_id) (.binary .floorDiv (.ident `tx) (.integer 32)),
          .assign (.variable `lane_id) (.binary .mod (.ident `tx) (.integer 32)),
          .branch (.binary .ge (.ident `rank_id) (.ident `num_ranks)) [.invoke `T.thread_return []] []]
         ++ k27No2With k27ForJBodyRaw) [] =
      .ok [.assign (.variable `channel_id) (.binary .sub (.ident `bx) (.integer 1)),
           .assign (.variable `rank_id) (.binary .floorDiv (.ident `tx) (.integer 32)),
           .assign (.variable `lane_id) (.binary .mod (.ident `tx) (.integer 32)),
           .branch (.binary .ge (.ident `rank_id) (.ident `num_ranks)) [] (k27No2With k27ForJBodyRaw)] := by
    simp only [List.cons_append, List.nil_append]
    conv_lhs => unfold ThreadReturn.elim
    simp only [ThreadReturn.isReturn, ThreadReturn.hasReturn, Macro.anyNestedList, Macro.anyNested, Bool.false_or, Bool.false_eq_true, ↓reduceIte]
    conv_lhs => arg 2; ext _; skip
    have h1 : ThreadReturn.elim
        (.assign (.variable `rank_id) (.binary .floorDiv (.ident `tx) (.integer 32)) ::
         .assign (.variable `lane_id) (.binary .mod (.ident `tx) (.integer 32)) ::
         .branch (.binary .ge (.ident `rank_id) (.ident `num_ranks)) [.invoke `T.thread_return []] [] ::
         k27No2With k27ForJBodyRaw) [] =
        .ok [.assign (.variable `rank_id) (.binary .floorDiv (.ident `tx) (.integer 32)),
             .assign (.variable `lane_id) (.binary .mod (.ident `tx) (.integer 32)),
             .branch (.binary .ge (.ident `rank_id) (.ident `num_ranks)) [] (k27No2With k27ForJBodyRaw)] := by
      conv_lhs => unfold ThreadReturn.elim
      simp only [ThreadReturn.isReturn, ThreadReturn.hasReturn, Macro.anyNestedList, Macro.anyNested, Bool.false_or, Bool.false_eq_true, ↓reduceIte]
      have h2 : ThreadReturn.elim
          (.assign (.variable `lane_id) (.binary .mod (.ident `tx) (.integer 32)) ::
           .branch (.binary .ge (.ident `rank_id) (.ident `num_ranks)) [.invoke `T.thread_return []] [] ::
           k27No2With k27ForJBodyRaw) [] =
          .ok [.assign (.variable `lane_id) (.binary .mod (.ident `tx) (.integer 32)),
               .branch (.binary .ge (.ident `rank_id) (.ident `num_ranks)) [] (k27No2With k27ForJBodyRaw)] := by
        conv_lhs => unfold ThreadReturn.elim
        simp only [ThreadReturn.isReturn, ThreadReturn.hasReturn, Macro.anyNestedList, Macro.anyNested, Bool.false_or, Bool.false_eq_true, ↓reduceIte, hretInner]
        rfl
      simp only [h2]; rfl
    simp only [h1]; rfl
  unfold k27Code k27CodeRetElim
  conv_lhs => unfold ThreadReturn.elim
  simp only [ThreadReturn.isReturn, ThreadReturn.hasReturn, Macro.anyNestedList, Macro.anyNested, Bool.false_or, Bool.false_eq_true, ↓reduceIte]
  have hbr : ThreadReturn.elim
      [.branch (.binary .eq (.ident `bx) (.integer 0)) k27Bx0Branch
        ([.assign (.variable `channel_id) (.binary .sub (.ident `bx) (.integer 1)),
          .assign (.variable `rank_id) (.binary .floorDiv (.ident `tx) (.integer 32)),
          .assign (.variable `lane_id) (.binary .mod (.ident `tx) (.integer 32)),
          .branch (.binary .ge (.ident `rank_id) (.ident `num_ranks)) [.invoke `T.thread_return []] []]
         ++ k27No2With k27ForJBodyRaw)] [] =
      .ok [.branch (.binary .eq (.ident `bx) (.integer 0)) k27Bx0Branch
        [.assign (.variable `channel_id) (.binary .sub (.ident `bx) (.integer 1)),
         .assign (.variable `rank_id) (.binary .floorDiv (.ident `tx) (.integer 32)),
         .assign (.variable `lane_id) (.binary .mod (.ident `tx) (.integer 32)),
         .branch (.binary .ge (.ident `rank_id) (.ident `num_ranks)) [] (k27No2With k27ForJBodyRaw)]] := by
    rw [ThreadReturn.elim_branch (by decide)]
    rw [ThreadReturn.elim_nil]
    simp only [Bind.bind, Except.bind, Pure.pure, Except.pure]
    rw [ThreadReturn.elim_of_not_hasReturn k27Bx0Branch [] (by decide), hretElse]
    rfl
  simp only [hbr]; rfl

private theorem k27Code_threadReturn_uniform : ThreadReturn.uniformCheck k27Code = .ok () := by
  unfold ThreadReturn.uniformCheck
  rw [k27Code_threadReturn_elim]
  simp only [Bind.bind, Except.bind]
  decide +kernel

private theorem k27Code_preLower (l : Nat) :
    Nested.preLowerBody (Nested.entry k27Allocs (k27GenArgs l)) k27Code = .ok k27Code := by
  unfold Nested.preLowerBody Nested.preLowerBodyWith
  have h1 : Nested.noPowStmts k27Code = Bool.true := rfl
  have h2 : VectorizedDesugar.hasVectorized k27Code = Bool.false := rfl
  have h3 : Nested.noArithIndexInStmts
      ((Nested.entry k27Allocs (k27GenArgs l)).boolTensorNames [] ++ ScalarRewrite.boolTensorNamesOfStmts k27Code)
      k27Code = Bool.true := by
    have hb : (Nested.entry k27Allocs (k27GenArgs l)).boolTensorNames [] = [] := rfl
    rw [hb]; rfl
  simp [h1, h2, h3]


private theorem k27CodeRetElim_rew_snd : (WarpShuffle.rewrite k27CodeRetElim).2 = 1 := rfl

private theorem k27CodeRetElim_check0_bool :
    (match WarpShuffle.check 0 [128, 1, 1] 0 k27CodeRetElim with
     | .ok (1, []) => Bool.true
     | _ => Bool.false) = Bool.true := by
  decide +kernel

private theorem k27CodeRetElim_check0 :
    WarpShuffle.check 0 [128, 1, 1] 0 k27CodeRetElim = .ok (1, []) := by
  have h := k27CodeRetElim_check0_bool
  cases hc : WarpShuffle.check 0 [128, 1, 1] 0 k27CodeRetElim with
  | error _ => simp [hc] at h
  | ok p =>
    rcases p with ⟨n, ps⟩
    cases n with
    | zero => simp [hc] at h
    | succ n =>
      cases n with
      | succ _ => simp [hc] at h
      | zero =>
        cases ps with
        | nil => rfl
        | cons _ _ => simp [hc] at h

private theorem k27CodeRetElim_check (l : Nat) :
    WarpShuffle.check 0 [128, 1, 1] l k27CodeRetElim = .ok (1, []) :=
  WarpShuffle.check_indep_of_ok (by decide +kernel) k27CodeRetElim_check0

private theorem k27CodeRetElim_srew (l : Nat) (hl : l < 32) : WarpShuffleShared.rewrite 0 l k27CodeRetElim =
    ([.assign (.variable `tx) (.call `T.get_thread_binding []),
      .branch (.binary .eq (.ident `bx) (.integer 0)) k27Bx0Branch
        [.assign (.variable `channel_id) (.binary .sub (.ident `bx) (.integer 1)),
         .assign (.variable `rank_id) (.binary .floorDiv (.ident `tx) (.integer 32)),
         .assign (.variable `lane_id) (.binary .mod (.ident `tx) (.integer 32)),
         .branch (.binary .ge (.ident `rank_id) (.ident `num_ranks)) [] (k27No2With (k27ForJBodyRew l))]], 1) := by
  have hmod : l % 32 = l := Nat.mod_eq_of_lt hl
  have h0 : WarpShuffleShared.rewrite 0 l k27CodeRetElim =
      ([.assign (.variable `tx) (.call `T.get_thread_binding []),
        .branch (.binary .eq (.ident `bx) (.integer 0)) k27Bx0Branch
          [.assign (.variable `channel_id) (.binary .sub (.ident `bx) (.integer 1)),
           .assign (.variable `rank_id) (.binary .floorDiv (.ident `tx) (.integer 32)),
           .assign (.variable `lane_id) (.binary .mod (.ident `tx) (.integer 32)),
           .branch (.binary .ge (.ident `rank_id) (.ident `num_ranks)) [] (k27No2With (k27ForJBodyRew (l % 32)))]], 1) := rfl
  rw [h0, hmod]

private theorem k27InitTodo_shuffleElect (l : Nat) :
    ShuffleElect.lowerL 0 [128, 1, 1] l (k27InitTodo l) = .ok (k27InitTodo l) := by
  have hbx : ShuffleElect.lowerL 0 [128, 1, 1] l k27Bx0Branch = .ok k27Bx0Branch := by
    simp [k27Bx0Branch, ShuffleElect.lowerL, ShuffleElect.lowerS, ShuffleElect.lowerP,
      ShuffleElect.lowerV, ShuffleElect.lowerAs, ShuffleElect.lowerIs,
      Bind.bind, Except.bind, Pure.pure, Except.pure]
  have hfb : ShuffleElect.lowerL 0 [128, 1, 1] l (k27ForJBodyRew l) = .ok (k27ForJBodyRew l) := by
    simp [k27ForJBodyRew, cellPlace, syncWarpStmt, WarpShuffle.advance, WarpShuffle.occurrence,
      ShuffleElect.lowerL, ShuffleElect.lowerS, ShuffleElect.lowerP,
      ShuffleElect.lowerV, ShuffleElect.lowerAs, ShuffleElect.lowerIs,
      Bind.bind, Except.bind, Pure.pure, Except.pure]
  simp [k27InitTodo, k27No2With, k27OuterLoopWith, k27OuterBodyWith, k27ForJStmt, k27PostLoopBranch,
    ShuffleElect.lowerL, ShuffleElect.lowerS, ShuffleElect.lowerP,
    ShuffleElect.lowerV, ShuffleElect.lowerAs, ShuffleElect.lowerIs,
    hbx, hfb, Bind.bind, Except.bind, Pure.pure, Except.pure]

open private checkedNat from VeriTile.TileLang.Scale.Args in
open private lowerBody lowerStmt lowerPlace queryFrame from VeriTile.TileLang.Scale.ThreadLaunch in
private theorem k27_lowerBody (l : Nat) (hl : l < 32) :
    lowerBody (Nested.entry k27Allocs (k27GenArgs l))
      ([Statement.assign (.index WarpShuffle.occurrenceName [.atIndex (.integer 0)]) (.integer 0)] ++
       [.assign (.variable `tx) (.call `T.get_thread_binding []),
        .branch (.binary .eq (.ident `bx) (.integer 0)) k27Bx0Branch
          [.assign (.variable `channel_id) (.binary .sub (.ident `bx) (.integer 1)),
           .assign (.variable `rank_id) (.binary .floorDiv (.ident `tx) (.integer 32)),
           .assign (.variable `lane_id) (.binary .mod (.ident `tx) (.integer 32)),
           .branch (.binary .ge (.ident `rank_id) (.ident `num_ranks)) [] (k27No2With (k27ForJBodyRew l))]]) =
    .ok (k27InitTodo l) := by
  have hlt128 : l < 128 := by omega
  have hlt31 : l < int32Limit := by simp [int32Limit]; omega
  have htb : lowerScaleQueries (Nested.entry k27Allocs (k27GenArgs l)) queryFrame (.call `T.get_thread_binding []) =
      .ok (.integer l) := by
    simp [lowerScaleQueries, isScaleScalarQuery, evalQueryNat, Nested.entry, k27Allocs, k27GenArgs, mkArgs,
      hlt128, checkedNat, hlt31, Bind.bind, Except.bind, Pure.pure, Except.pure]
  have hbx : lowerBody (Nested.entry k27Allocs (k27GenArgs l)) k27Bx0Branch = .ok k27Bx0Branch := by
    simp [k27Bx0Branch, lowerBody, lowerStmt, lowerPlace, lowerScaleQueries, isScaleScalarQuery,
      lowerScaleQueriesArgs, lowerScaleQueriesIndices,
      Bind.bind, Except.bind, Pure.pure, Except.pure]
  have hfb : lowerBody (Nested.entry k27Allocs (k27GenArgs l)) (k27ForJBodyRew l) = .ok (k27ForJBodyRew l) := by
    simp [k27ForJBodyRew, cellPlace, syncWarpStmt, WarpShuffle.advance, WarpShuffle.occurrence,
      lowerBody, lowerStmt, lowerPlace, lowerScaleQueries,
      lowerScaleQueriesArgs, lowerScaleQueriesIndices,
      Bind.bind, Except.bind, Pure.pure, Except.pure]
  simp [k27InitTodo, k27No2With, k27OuterLoopWith, k27OuterBodyWith, k27ForJStmt, k27PostLoopBranch,
    lowerBody, lowerStmt, lowerPlace, lowerScaleQueries, isScaleScalarQuery,
    lowerScaleQueriesArgs, lowerScaleQueriesIndices,
    htb, hbx, hfb, Bind.bind, Except.bind, Pure.pure, Except.pure]

private theorem k27InitTodo_elimBreak (l : Nat) :
    CursorWhile.elimBreakL 0 (k27InitTodo l) = .ok (k27InitTodo l) := rfl

open private lowerBody from VeriTile.TileLang.Scale.ThreadLaunch in
private theorem k27_sharedExchangeStartAt_eq (l : Nat) (hl : l < 32) (σ : DistState) (hnr : σ.numRanks = 2) :
    (sharedExchangeStartAt 0 (Nested.entry k27Allocs (k27GenArgs l)) σ k27Code [] none).map
      (Cursor.bindConsts (k27GenArgs l).boundConsts) = .ok (k27InitCursor l) := by
  have hdiv : l / 32 = 0 := Nat.div_eq_of_lt hl
  have hmod : l % 32 = l := Nat.mod_eq_of_lt hl
  have hlt128 : l < 128 := by omega
  have hlin : (Nested.entry k27Allocs (k27GenArgs l)).linearThreadIdx = l := by
    simp [Nested.entry, k27Allocs, k27GenArgs, mkArgs, ScaleArgs.linearThreadIdx]
  have hvalid : (Nested.entry k27Allocs (k27GenArgs l)).valid = Bool.true := by
    simp [Nested.entry, k27Allocs, ScalarAlloc.execAllocs, ScalarAlloc.execAlloc,
      k27GenArgs, mkArgs, k27_binders_eq, ScaleArgs.valid, Expr.inBounds,
      ScaleArgs.isRegionEntry, isStorageIdentName, int32Limit, k27M1Tensors, hlt128]
    decide
  have hframe : (Nested.entry k27Allocs (k27GenArgs l)).toExecFrame σ none =
      .ok (Expr.Frame.mk σ ((`bx, .integer 1) :: k27M1Tensors) [`send_head, `bx] none) := by
    rw [ScaleArgs.toExecFrame, hvalid]
    simp [Nested.entry, k27Allocs, k27GenArgs, mkArgs, k27_binders_eq, k27M1Tensors, hnr]
  have hctx : (Nested.entry k27Allocs (k27GenArgs l)).execContextChecked =
      .ok (Nested.entry k27Allocs (k27GenArgs l)).execContext := by
    simp [ScaleArgs.execContextChecked, Nested.entry, k27Allocs, ScalarAlloc.execAllocs,
      ScalarAlloc.execAlloc, k27GenArgs, mkArgs, isStorageIdentName]
    decide
  have hrew := k27CodeRetElim_rew_snd
  have hcheck := k27CodeRetElim_check l
  have hsrew := k27CodeRetElim_srew l hl
  have hlb := k27_lowerBody l hl
  have hse := k27InitTodo_shuffleElect l
  have heb := k27InitTodo_elimBreak l
  have hthr : (Nested.entry k27Allocs (k27GenArgs l)).threads = [128, 1, 1] := rfl
  have hcta : (Nested.entry k27Allocs (k27GenArgs l)).cta = cta1 := rfl
  have hbc : (k27GenArgs l).boundConsts = k27M1Consts := rfl
  unfold sharedExchangeStartAt generatedStart
  simp only [hctx, k27Code_elimContinue, k27Code_preLower, k27Code_threadReturn_elim, hrew,
    Nat.one_ne_zero, ↓reduceIte, hframe, hlin, hthr, hcta, hdiv, hmod, hbc,
    Expr.electLaneName, List.lookup, k27M1Tensors,
    show (Name.mkSimple "#elect_lane" == `bx) = Bool.false by decide,
    show (Name.mkSimple "#elect_lane" == `send_head) = Bool.false by decide,
    Bind.bind, Except.bind, Pure.pure, Except.pure, Except.map,
    hcheck, List.isEmpty_nil, hsrew,
    List.range_succ, List.range_zero, List.nil_append, List.map_cons, List.map_nil,
    ScaleArgs.initialCursor, hlb, Cursor.start, bindThreadsIfMissing,
    SyncCut.threadsName,
    show (Name.mkSimple "#block_threads" == `bx) = Bool.false by decide,
    show (Name.mkSimple "#block_threads" == `send_head) = Bool.false by decide,
    Cursor.bindConsts, k27InitCursor]
  have hnt : (Params.statementsNames (k27InitTodo l)).contains (Name.mkSimple "#block_threads") = Bool.false := rfl
  simp only [hnt, Bool.false_eq_true, ↓reduceIte, hse, heb,
    List.cons_append, List.append_assoc, List.nil_append, k27M1Consts, List.map_cons, List.map_nil]
  rfl

end K27FullStart

namespace K27FullA

open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale
open VeriTile.TileLang.Scale.WarpShuffleShared

private def k27P := VeriTile.Bench.References.CachedNotifyCombinePatched.program
private def k27P' : Program := UnifiedLaunch.dropRankTensor k27P
private def bindersOf (p : Program) : List Name := match Alloc.parts p with | .ok pts => pts.binders | .error _ => [`bx]
private def k27M1Consts : List (Name × Expr.Scalar) :=
  [(`num_ranks, .integer 1), (`num_channels, .integer 1), (`num_recv_tokens, .integer 1)]
private def sendHeadReg : Expr.Region :=
  ⟨⟨.global 0, ⟨"send_head"⟩, 0⟩, Expr.denseAxes [1, 1], .int, Bool.false⟩
private def k27M1Tensors : List (Name × Expr.Scalar) :=
  [(`send_head, .region sendHeadReg)]
private def mkArgs (T bx tx : Nat) (binders : List Name) (allocs : List Allocation := [])
    (tensors : List (Name × Expr.Scalar) := []) (consts : List (Name × Expr.Scalar) := []) : ScaleArgs :=
  { rank := 0, numRanks := 2, cta := ⟨0, [bx]⟩, grid := [2], binders := binders,
    threads := [T, 1, 1], threadCoord := [tx, 0, 0], tensors := tensors, allocs := allocs,
    consts := consts, support := Ops.supportConservative }
private def k27GenArgs (tx : Nat) : ScaleArgs := mkArgs 128 1 tx (bindersOf k27P') [] k27M1Tensors k27M1Consts

private def k27Allocs : Option (List Allocation) :=
  some [⟨`barrier_acq, .var (.string "int32") none⟩,
        ⟨`last_head, .var (.string "int32") none⟩,
        ⟨`current_head, .var (.string "int32") none⟩,
        ⟨`expected_head, .var (.string "int32") none⟩]

private def k27Worker (l : Nat) : Worker := (Nested.entry k27Allocs (k27GenArgs l)).worker

private def k27Bx0Branch : List Statement :=
  [.invoke `T.sync_blocks [.pos (.ident `barrier_signal)],
   .invoke `T.clear [.pos (.ident `channel_head_idx)],
   .invoke `T.clear [.pos (.ident `channel_tail_idx)],
   .invoke `T.barrier_blocks [.pos (.ident `barrier_signal)],
   .assign (.variable `barrier_acq) (.call `T.alloc_var [.pos (.string "int32")]),
   .branch (.binary .lt (.ident `tx) (.ident `num_ranks))
     [.invoke `T.ld [.pos (.index `barrier_signal [.atIndex (.ident `tx)]),
                     .pos (.index `barrier_acq [.atIndex (.integer 0)]),
                     .keyword `sem (.string "acquire"),
                     .keyword `scope (.string "sys")]] [],
   .invoke `T.sync_threads []]

private def k27ForJBodyRew (l : Nat) : List Statement :=
  [.assign (cellPlace 0 0 l) (.index `current_head [.atIndex (.integer 0)]),
   syncWarpStmt,
   .assign (.variable `head)
     (.index WarpShuffle.exchangeName
       [.atIndex (.integer 0), .atIndex (.integer 0), .atIndex (WarpShuffle.occurrence 0),
        .atIndex (.binary .mod (.ident `j) (.integer 32))]),
   WarpShuffle.advance 0,
   .branch (.binary .lt (.ident `head) (.integer 0))
     [.branch (.binary .eq (.ident `lane_id) (.ident `j))
       [.assign (.index `expected_head [.atIndex (.integer 0)])
         (.binary .sub (.neg (.index `last_head [.atIndex (.integer 0)])) (.integer 1))] []]
     [.assign (.index `last_head [.atIndex (.integer 0)]) (.ident `head)]]

private def k27ForJStmt (body : List Statement) : Statement :=
  .loop [`j] `T.serial
    [.pos (.call `T.min [.pos (.integer 32),
      .pos (.binary .add (.binary .sub (.ident `token_idx_tail) (.ident `token_start_idx)) (.integer 1))])]
    body

private def k27PostLoopBranch : Statement :=
  .branch (.binary .and
      (.binary .lt (.index `current_head [.atIndex (.integer 0)]) (.integer 0))
      (.binary .ge (.ident `token_idx) (.ident `token_start_idx)))
    [.assign (.index `send_head [.atIndex (.ident `token_idx), .atIndex (.ident `rank_id)])
      (.index `expected_head [.atIndex (.integer 0)])] []

private def k27OuterBodyWith (forJBody : List Statement) : List Statement :=
  [.assign (.variable `token_idx) (.binary .sub (.ident `token_idx_tail) (.ident `lane_id)),
   .assign (.variable `current_head) (.call `T.alloc_var [.pos (.string "int32")]),
   .branch (.binary .ge (.ident `token_idx) (.ident `token_start_idx))
     [.invoke `T.ld [.pos (.index `send_head [.atIndex (.ident `token_idx), .atIndex (.ident `rank_id)]),
                     .pos (.index `current_head [.atIndex (.integer 0)]),
                     .keyword `nc (.boolean Bool.true)]]
     [.assign (.index `current_head [.atIndex (.integer 0)]) (.neg (.integer 1))],
   .assign (.variable `expected_head) (.call `T.alloc_var [.pos (.string "int32")]),
   .assign (.index `expected_head [.atIndex (.integer 0)]) (.integer 0),
   k27ForJStmt forJBody,
   k27PostLoopBranch]

private def k27OuterLoopWith (forJBody : List Statement) : Statement :=
  .loop [`token_idx_tail] `T.serial
    [.pos (.binary .sub (.ident `token_end_idx) (.integer 1)),
     .pos (.binary .sub (.ident `token_start_idx) (.integer 1)),
     .pos (.neg (.integer 32))]
    (k27OuterBodyWith forJBody)

private def k27No2With (forJBody : List Statement) : List Statement :=
  [.assign (.variable `tokens_per_channel) (.call `T.ceildiv [.pos (.ident `num_recv_tokens), .pos (.ident `num_channels)]),
   .assign (.variable `token_start_idx) (.call `T.min [.pos (.binary .mul (.ident `tokens_per_channel) (.ident `channel_id)), .pos (.ident `num_recv_tokens)]),
   .assign (.variable `token_end_idx) (.call `T.min [.pos (.binary .add (.ident `token_start_idx) (.ident `tokens_per_channel)), .pos (.ident `num_recv_tokens)]),
   .assign (.variable `last_head) (.call `T.alloc_var [.pos (.string "int32")]),
   .assign (.index `last_head [.atIndex (.integer 0)]) (.integer 33554432),
   k27OuterLoopWith forJBody]

private def k27InitTodo (l : Nat) : List Statement :=
  [.assign (.index WarpShuffle.occurrenceName [.atIndex (.integer 0)]) (.integer 0),
   .assign (.variable `tx) (.integer l),
   .branch (.binary .eq (.ident `bx) (.integer 0)) k27Bx0Branch
     [.assign (.variable `channel_id) (.binary .sub (.ident `bx) (.integer 1)),
      .assign (.variable `rank_id) (.binary .floorDiv (.ident `tx) (.integer 32)),
      .assign (.variable `lane_id) (.binary .mod (.ident `tx) (.integer 32)),
      .branch (.binary .ge (.ident `rank_id) (.ident `num_ranks)) [] (k27No2With (k27ForJBodyRew l))]]

private def k27InitCursor (l : Nat) : Cursor :=
  let xs := sharedBindings cta1 128 l 1 WarpShuffle.occurrenceBound
  { names := xs ++ [(SyncCut.threadsName, .integer 128), (`bx, .integer 1)] ++ k27M1Tensors ++ k27M1Consts
    fixed := xs.map Prod.fst ++ [SyncCut.threadsName, `send_head, `bx] ++ k27M1Consts.map Prod.fst
    floats := none
    pending := none
    todo := k27InitTodo l
    terminal := none
    signals := [] }

private theorem walkL_assign_step (ctx : Worker) (chk : List Statement → Expr.Frame → Except String Unit)
    (lib : Ops.Library) (fuel : Nat) {p : Place} {v : Value} {ss after : List Statement} {K : Walk}
    {f f' : Expr.Frame}
    (hns : Cursor.site [] (.assign p v) = Bool.false)
    (hrun : (stmtFx ctx (.assign p v) lib).run f = .ok f') :
    (CursorWhile.walkL ctx [] chk lib fuel none none (.assign p v :: ss) after K).run f =
      (CursorWhile.walkL ctx [] chk lib fuel none none ss after K).run f' ∧
    (CursorWhile.walkL ctx [] chk lib fuel none none (.assign p v :: ss) after K).reads f =
      (stmtFx ctx (.assign p v) lib).reads f ∪ (CursorWhile.walkL ctx [] chk lib fuel none none ss after K).reads f' ∧
    (CursorWhile.walkL ctx [] chk lib fuel none none (.assign p v :: ss) after K).writes f =
      (stmtFx ctx (.assign p v) lib).writes f ∪ (CursorWhile.walkL ctx [] chk lib fuel none none ss after K).writes f' := by
  have hstop : Unroll.stop [] (.assign p v) = Bool.false := by
    simp [Unroll.stop, hns, Unroll.unitHead?]
  have hctrl : CursorWhile.hasStopOrCtrl [] [.assign p v] = Bool.false := by
    simp [CursorWhile.hasStopOrCtrl, Macro.anyNestedList, Macro.anyNested, Unroll.stop,
      hns, Unroll.unitHead?, CursorWhile.isLoopCtrl]
  simp [CursorWhile.walkL, CursorWhile.walkLWith, CursorWhile.walkSWith,
    hstop, hctrl, Walk.seq, Walk.fx, Fx.seq, Bind.bind, Except.bind, hrun]

private theorem walkL_branch_step (ctx : Worker) (chk : List Statement → Expr.Frame → Except String Unit)
    (lib : Ops.Library) (fuel : Nat) (c : Value) (yes no : List Statement) (K : Walk)
    (f : Expr.Frame) (b : Bool)
    (hctrl : (CursorWhile.hasStopOrCtrl [] yes || CursorWhile.hasStopOrCtrl [] no) = Bool.true)
    (heval : Expr.eval f c = .ok (.boolean b)) :
    let arm := if b then yes else no
    (CursorWhile.walkL ctx [] chk lib fuel none none [.branch c yes no] [] K).run f =
      (CursorWhile.walkL ctx [] chk lib fuel none none arm [] K).run f ∧
    (CursorWhile.walkL ctx [] chk lib fuel none none [.branch c yes no] [] K).reads f =
      Expr.evalReads f c ∪ (CursorWhile.walkL ctx [] chk lib fuel none none arm [] K).reads f ∧
    (CursorWhile.walkL ctx [] chk lib fuel none none [.branch c yes no] [] K).writes f =
      (CursorWhile.walkL ctx [] chk lib fuel none none arm [] K).writes f := by
  have hstop : Unroll.stop [] (.branch c yes no) = Bool.false := by
    simp [Unroll.stop, Cursor.site, Unroll.unitHead?]
  cases b <;>
    simp [CursorWhile.walkL, CursorWhile.walkLWith, CursorWhile.walkSWith,
      hstop, hctrl, Walk.cond, Walk.fx, Fx.cond, Bind.bind, Except.bind, heval]

private def localScalarReg (l : Nat) (nm : String) : Expr.Region :=
  ⟨⟨.local cta1 l, ⟨nm⟩, 0⟩, Expr.denseAxes [1], .int, Bool.false⟩

private theorem alloc_local_int32_step (l : Nat) (f : Expr.Frame) (lib : Ops.Library)
    (nm : Name) (s : String) (hsto : (k27Worker l).storage nm = s)
    (hfind : (k27Worker l).allocs.find? (·.name == nm) = some ⟨nm, .var (.string "int32") none⟩) :
    (stmtFx (k27Worker l) (.assign (.variable nm) (.call `T.alloc_var [.pos (.string "int32")])) lib).run f =
      .ok { f with names := (nm, .region (localScalarReg l s)) :: f.names, fixed := nm :: f.fixed } ∧
    (stmtFx (k27Worker l) (.assign (.variable nm) (.call `T.alloc_var [.pos (.string "int32")])) lib).reads f = ∅ ∧
    (stmtFx (k27Worker l) (.assign (.variable nm) (.call `T.alloc_var [.pos (.string "int32")])) lib).writes f = ∅ := by
  have htid : (k27Worker l).tid = some l := by
    simp [k27Worker, Nested.entry, k27Allocs, k27GenArgs, mkArgs, ScaleArgs.worker, ScaleArgs.execContext,
      Worker.tid, ScaleArgs.linearThreadIdx]
  have hcta : (k27Worker l).cta = cta1 := rfl
  refine ⟨?_, ?_, ?_⟩
  · simp only [stmtFx, hfind, allocFx, Exec.allocate, htid, hcta, hsto,
      localScalarReg, Exec.region, Expr.denseAxes,
      List.mapM, List.mapM.loop, Bind.bind, Except.bind, Pure.pure, Except.pure,
      Option.isSome, Option.getD]
    rfl
  · simp [stmtFx, hfind, allocFx]
  · simp [stmtFx, hfind, allocFx]

open private Expr.assign from VeriTile.TileLang.DSL.Expr in
private theorem assign_var_int_step (ctx : Worker) (lib : Ops.Library) (f : Expr.Frame)
    (nm : Name) (val : Value) (z : Int)
    (hnotalloc : ∀ c args, val = .call c args → ctx.allocs.find? (·.name == nm) = none)
    (hfix : nm ∉ f.fixed)
    (hfresh : f.names.lookup nm = none)
    (heval : Expr.eval f val = .ok (.integer z))
    (hreads : Expr.evalReads f val = ∅) :
    (stmtFx ctx (.assign (.variable nm) val) lib).run f =
      .ok { f with names := (nm, .integer z) :: f.names } ∧
    (stmtFx ctx (.assign (.variable nm) val) lib).reads f = ∅ ∧
    (stmtFx ctx (.assign (.variable nm) val) lib).writes f = ∅ := by
  have hfx : stmtFx ctx (.assign (.variable nm) val) lib = stepFx (.assign (.variable nm) val) := by
    cases val with
    | call c args => simp [stmtFx, hnotalloc c args rfl]
    | _ => rfl
  rw [hfx]
  simp [stepFx, Expr.step, Expr.assign, Expr.stepReads, Expr.stepWrites, hfix, hfresh, heval, hreads,
    Bind.bind, Except.bind, Pure.pure, Except.pure]

open private Expr.lookupView Expr.assign Expr.integer from VeriTile.TileLang.DSL.Expr in
private theorem assign_local0_int_step (ctx : Worker) (lib : Ops.Library) (f : Expr.Frame)
    (nm : Name) (addr : Addr) (val : Value) (z : Int)
    (hlu : f.names.lookup nm = some (.region ⟨addr, Expr.denseAxes [1], .int, Bool.false⟩))
    (heval : Expr.eval f val = .ok (.integer z))
    (hreads : Expr.evalReads f val = ∅) :
    (stmtFx ctx (.assign (.index nm [.atIndex (.integer 0)]) val) lib).run f =
      .ok { f with memory := f.memory.putCell addr (VeriTile.Triton.MemCell.of .int (Int32.ofInt z).toInt) } ∧
    (stmtFx ctx (.assign (.index nm [.atIndex (.integer 0)]) val) lib).reads f = ∅ ∧
    (stmtFx ctx (.assign (.index nm [.atIndex (.integer 0)]) val) lib).writes f = {addr} := by
  have h0 : Expr.eval f (.integer 0) = .ok (.integer 0) := by
    simp [Expr.eval, Bind.bind, Except.bind, Pure.pure, Except.pure]
  have hsub : Expr.subscripts f [.atIndex (.integer 0)] = .ok [.point 0] := by
    simp [Expr.subscripts, h0, Expr.integer, Bind.bind, Except.bind, Pure.pure, Except.pure]
  have hsel : (⟨addr, Expr.denseAxes [1], .int, Bool.false⟩ : Expr.Region).select [.point 0] =
      .ok ⟨addr, [], .int, Bool.false⟩ := by
    simp [Expr.Region.select, Expr.denseAxes, Bind.bind, Except.bind, Pure.pure, Except.pure]
  have hcell : Expr.indexCell f nm [.atIndex (.integer 0)] = {addr} := by
    simp [Expr.indexCell, Expr.lookupView, hlu, hsub, hsel, Bind.bind, Except.bind]
  have hidxr : Expr.indexReads f [.atIndex (.integer 0)] = ∅ := by
    simp [Expr.indexReads, Expr.evalReads]
  refine ⟨?_, ?_, ?_⟩
  · simp only [stmtFx, stepFx, Expr.step, Expr.assign, Expr.lookupView, hlu, hsub, hsel, heval,
      Bind.bind, Except.bind, Pure.pure, Except.pure]
    rfl
  · simp [stmtFx, stepFx, Expr.stepReads, hreads, hidxr]
  · simp [stmtFx, stepFx, Expr.stepWrites, hcell]

private def k27PreNames (l : Nat) : List (Name × Expr.Scalar) :=
  [(`last_head, .region (localScalarReg l "last_head")),
   (`token_end_idx, .integer 1),
   (`token_start_idx, .integer 0),
   (`tokens_per_channel, .integer 1),
   (`lane_id, .integer l),
   (`rank_id, .integer 0),
   (`channel_id, .integer 0),
   (`tx, .integer l)] ++ (k27InitCursor l).names

private def k27PreMem (l : Nat) (σ : DistState) : DistState :=
  (σ.putCell ⟨.local cta1 l, ⟨"#warp_occurrence"⟩, 0⟩ (VeriTile.Triton.MemCell.of .int 0)).putCell
    ⟨.local cta1 l, ⟨"last_head"⟩, 0⟩ (VeriTile.Triton.MemCell.of .int 33554432)

private def k27PreFrame (l : Nat) (σ : DistState) : Expr.Frame :=
  { memory := k27PreMem l σ
    names := k27PreNames l
    fixed := `last_head :: (k27InitCursor l).fixed
    floats := none }

private theorem eval_nat_lt32 (f : Expr.Frame) (n : Nat) (hn : n < 2^31) :
    Expr.eval f (.integer n) = .ok (.integer n) := by
  have hlt : n < 2147483648 := by omega
  simp [Expr.eval, hlt, Bind.bind, Except.bind, Pure.pure, Except.pure]

private theorem k27Bx0Branch_ctrl : CursorWhile.hasStopOrCtrl [] k27Bx0Branch = Bool.true := by
  simp [CursorWhile.hasStopOrCtrl, k27Bx0Branch, Macro.anyNestedList, Macro.anyNested,
    Unroll.stop, Cursor.site, Elab.isSyncCall]

private def k27F5Names (l : Nat) : List (Name × Expr.Scalar) :=
  [(`lane_id, .integer l), (`rank_id, .integer 0), (`channel_id, .integer 0), (`tx, .integer l)] ++
    (k27InitCursor l).names

private def k27F5Mem (l : Nat) (σ : DistState) : DistState :=
  σ.putCell ⟨.local cta1 l, ⟨"#warp_occurrence"⟩, 0⟩ (VeriTile.Triton.MemCell.of .int 0)

private def k27F5 (l : Nat) (σ : DistState) : Expr.Frame :=
  ⟨k27F5Mem l σ, k27F5Names l, (k27InitCursor l).fixed, none⟩

private theorem k27_init_lu (l : Nat) (nm : Name)
    (hnm : nm ∉ [WarpShuffle.exchangeName, WarpShuffle.occurrenceName,
      SyncCut.threadsName, `bx, `send_head, `num_ranks, `num_channels, `num_recv_tokens]) :
    (k27InitCursor l).names.lookup nm = none := by
  have hne : ∀ k ∈ [WarpShuffle.exchangeName, WarpShuffle.occurrenceName,
      SyncCut.threadsName, `bx, `send_head, `num_ranks, `num_channels, `num_recv_tokens], (nm == k) = Bool.false :=
    fun k hk => beq_false_of_ne (fun h => hnm (h ▸ hk))
  simp [k27InitCursor, sharedBindings, k27M1Tensors, k27M1Consts, List.lookup,
    hne WarpShuffle.exchangeName (by simp), hne WarpShuffle.occurrenceName (by simp),
    hne SyncCut.threadsName (by simp), hne `bx (by simp), hne `send_head (by simp),
    hne `num_ranks (by simp), hne `num_channels (by simp), hne `num_recv_tokens (by simp)]

private theorem k27_init_fix (l : Nat) (nm : Name)
    (hnm : nm ∉ [WarpShuffle.exchangeName, WarpShuffle.occurrenceName,
      SyncCut.threadsName, `bx, `send_head, `num_ranks, `num_channels, `num_recv_tokens]) :
    nm ∉ (k27InitCursor l).fixed := by
  intro hmem
  simp [k27InitCursor, sharedBindings, k27M1Consts] at hmem
  rcases hmem with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> exact hnm (by simp)

private theorem k27_not_alloc (l : Nat) (nm : Name)
    (hnm : nm ∉ [`barrier_acq, `last_head, `current_head, `expected_head]) :
    (k27Worker l).allocs.find? (·.name == nm) = none := by
  have h1 : (`barrier_acq == nm) = Bool.false := beq_false_of_ne (fun h => hnm (by simp [h]))
  have h2 : (`last_head == nm) = Bool.false := beq_false_of_ne (fun h => hnm (by simp [h]))
  have h3 : (`current_head == nm) = Bool.false := beq_false_of_ne (fun h => hnm (by simp [h]))
  have h4 : (`expected_head == nm) = Bool.false := beq_false_of_ne (fun h => hnm (by simp [h]))
  simp [k27Worker, Nested.entry, k27Allocs, k27GenArgs, mkArgs, ScaleArgs.worker, ScaleArgs.execContext,
    ScalarAlloc.execAllocs, ScalarAlloc.execAlloc, List.find?, h1, h2, h3, h4]

private theorem k27_lu_const (l : Nat) (nm : Name) (v : Int) (hmem : (nm, .integer v) ∈ k27M1Consts) :
    (k27InitCursor l).names.lookup nm = some (.integer v) := by
  rcases (by simpa [k27M1Consts] using hmem : (nm = `num_ranks ∧ v = 1) ∨ (nm = `num_channels ∧ v = 1) ∨ (nm = `num_recv_tokens ∧ v = 1)) with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
  · have hne : ∀ k ∈ [WarpShuffle.exchangeName, WarpShuffle.occurrenceName, SyncCut.threadsName, `bx, `send_head], (`num_ranks == k) = Bool.false := by decide
    simp [k27InitCursor, sharedBindings, k27M1Tensors, k27M1Consts, List.lookup,
      hne WarpShuffle.exchangeName (by simp), hne WarpShuffle.occurrenceName (by simp),
      hne SyncCut.threadsName (by simp), hne `bx (by simp), hne `send_head (by simp)]
  · have hne : ∀ k ∈ [WarpShuffle.exchangeName, WarpShuffle.occurrenceName, SyncCut.threadsName, `bx, `send_head, `num_ranks], (`num_channels == k) = Bool.false := by decide
    simp [k27InitCursor, sharedBindings, k27M1Tensors, k27M1Consts, List.lookup,
      hne WarpShuffle.exchangeName (by simp), hne WarpShuffle.occurrenceName (by simp),
      hne SyncCut.threadsName (by simp), hne `bx (by simp), hne `send_head (by simp), hne `num_ranks (by simp)]
  · have hne : ∀ k ∈ [WarpShuffle.exchangeName, WarpShuffle.occurrenceName, SyncCut.threadsName, `bx, `send_head, `num_ranks, `num_channels], (`num_recv_tokens == k) = Bool.false := by decide
    simp [k27InitCursor, sharedBindings, k27M1Tensors, k27M1Consts, List.lookup,
      hne WarpShuffle.exchangeName (by simp), hne WarpShuffle.occurrenceName (by simp),
      hne SyncCut.threadsName (by simp), hne `bx (by simp), hne `send_head (by simp),
      hne `num_ranks (by simp), hne `num_channels (by simp)]

open private Expr.binary from VeriTile.TileLang.DSL.Expr in
private theorem eval_binary_eq (f : Expr.Frame) (op : Binary) (x y : Value) (vx vy : Expr.Scalar)
    (h1 : op ≠ .and) (h2 : op ≠ .or)
    (hx : Expr.eval f x = .ok vx) (hy : Expr.eval f y = .ok vy) :
    Expr.eval f (.binary op x y) = Expr.binary f.floats op vx vy := by
  rw [Expr.eval]
  simp only [hx, hy, Bind.bind, Except.bind]
  · exact h1
  · exact h2

open private Expr.binary from VeriTile.TileLang.DSL.Expr in
private theorem k27_bin_div32 (l : Nat) (hl : l < 32) :
    Expr.binary none .floorDiv (.integer l) (.integer 32) = .ok (.integer 0) := by
  have h : ∀ k : Fin 32, Expr.binary none .floorDiv (.integer k.1) (.integer 32) = .ok (.integer 0) := by
    intro k; fin_cases k <;> rfl
  exact h ⟨l, hl⟩

private theorem k27_eval_div32 (f : Expr.Frame) (l : Nat) (hl : l < 32)
    (hfl : f.floats = none)
    (hlu : f.names.lookup `tx = some (.integer l)) :
    Expr.eval f (.binary .floorDiv (.ident `tx) (.integer 32)) = .ok (.integer 0) := by
  have htx : Expr.eval f (.ident `tx) = .ok (.integer l) := by
    rw [Expr.eval]; simp [hlu, Pure.pure, Except.pure]
  have h32 : Expr.eval f (.integer 32) = .ok (.integer 32) := by
    rw [Expr.eval]; simp [Bind.bind, Except.bind, Pure.pure, Except.pure]
  rw [eval_binary_eq f .floorDiv _ _ _ _ (by intro h; cases h) (by intro h; cases h) htx h32, hfl]
  exact k27_bin_div32 l hl

open private Expr.binary Expr.intOf Expr.signed Expr.int32 from VeriTile.TileLang.DSL.Expr in
private theorem k27_eval_mod32 (f : Expr.Frame) (l : Nat) (hl : l < 32)
    (hlu : f.names.lookup `tx = some (.integer l)) :
    Expr.eval f (.binary .mod (.ident `tx) (.integer 32)) = .ok (.integer l) := by
  have hdv : (l : Int) / 32 = 0 := Int.ediv_eq_zero_of_lt (Int.natCast_nonneg l) (by omega)
  have hne : (Binary.mod == Binary.floorDiv) = Bool.false := by decide
  have hlt' : (l : Int) < 2147483648 := by omega
  have hge' : (-2147483648 : Int) ≤ (l : Int) := by omega
  simp [Expr.eval, Expr.binary, Expr.intOf, Expr.signed, Expr.int32,
    hlu, hdv, hne, hlt', hge', Bind.bind, Except.bind, Pure.pure, Except.pure]

open private Expr.binary Expr.intOf Expr.signed Expr.int32 from VeriTile.TileLang.DSL.Expr in
private theorem k27_prefix_part1 (l : Nat) (hl : l < 32) (σ : DistState)
    (chk : List Statement → Expr.Frame → Except String Unit) (lib : Ops.Library) (fuel : Nat)
    (tailS : Statement) (K : Walk) :
    let todo := [.assign (.index WarpShuffle.occurrenceName [.atIndex (.integer 0)]) (.integer 0),
      .assign (.variable `tx) (.integer l),
      .branch (.binary .eq (.ident `bx) (.integer 0)) k27Bx0Branch
        [.assign (.variable `channel_id) (.binary .sub (.ident `bx) (.integer 1)),
         .assign (.variable `rank_id) (.binary .floorDiv (.ident `tx) (.integer 32)),
         .assign (.variable `lane_id) (.binary .mod (.ident `tx) (.integer 32)),
         tailS]]
    let W := CursorWhile.walkL (k27Worker l) [] chk lib fuel none none todo [] K
    let Wtail := CursorWhile.walkL (k27Worker l) [] chk lib fuel none none [tailS] [] K
    W.run ((k27InitCursor l).frame σ) = Wtail.run (k27F5 l σ) ∧
    W.reads ((k27InitCursor l).frame σ) = Wtail.reads (k27F5 l σ) ∧
    W.writes ((k27InitCursor l).frame σ) =
      {⟨.local cta1 l, ⟨"#warp_occurrence"⟩, 0⟩} ∪ Wtail.writes (k27F5 l σ) := by
  intro todo W Wtail
  have hlt231 : l < 2^31 := by omega
  have hs1 := assign_local0_int_step (k27Worker l) lib ((k27InitCursor l).frame σ)
    WarpShuffle.occurrenceName ⟨.local cta1 l, ⟨"#warp_occurrence"⟩, 0⟩ (.integer 0) 0
    (by
      have hne : (WarpShuffle.occurrenceName == WarpShuffle.exchangeName) = Bool.false := by decide
      simp [Cursor.frame, k27InitCursor, sharedBindings, List.lookup, hne])
    (eval_nat_lt32 _ 0 (by omega)) (by simp [Expr.evalReads])
  let m1 := k27F5Mem l σ
  let n0 := (k27InitCursor l).names
  let fix0 := (k27InitCursor l).fixed
  let f1 : Expr.Frame := ⟨m1, n0, fix0, none⟩
  have hInt0 : (Int32.ofInt 0).toInt = 0 := by decide
  have hf1 : { (k27InitCursor l).frame σ with
      memory := ((k27InitCursor l).frame σ).memory.putCell ⟨.local cta1 l, ⟨"#warp_occurrence"⟩, 0⟩
        (VeriTile.Triton.MemCell.of .int (Int32.ofInt 0).toInt) } = f1 := by
    rw [hInt0]; rfl
  have hs2 := assign_var_int_step (k27Worker l) lib f1 `tx (.integer l) l
    (by intro _ _ h; cases h) (k27_init_fix l `tx (by decide)) (k27_init_lu l `tx (by decide))
    (eval_nat_lt32 f1 l hlt231) (by simp [Expr.evalReads])
  let n2 := (`tx, Expr.Scalar.integer l) :: n0
  let f2 : Expr.Frame := ⟨m1, n2, fix0, none⟩
  have hevBx : Expr.eval f2 (.binary .eq (.ident `bx) (.integer 0)) = .ok (.boolean Bool.false) := by
    have hlu : f2.names.lookup `bx = some (.integer 1) := by
      have h1 : (`bx == `tx) = Bool.false := by decide
      have h2 : (`bx == WarpShuffle.exchangeName) = Bool.false := by decide
      have h3 : (`bx == WarpShuffle.occurrenceName) = Bool.false := by decide
      have h4 : (`bx == SyncCut.threadsName) = Bool.false := by decide
      simp [f2, n2, n0, k27InitCursor, sharedBindings, List.lookup, h1, h2, h3, h4]
    simp [Expr.eval, Expr.binary, Expr.intOf, hlu, Bind.bind, Except.bind, Pure.pure, Except.pure]
  have hs4 := assign_var_int_step (k27Worker l) lib f2 `channel_id (.binary .sub (.ident `bx) (.integer 1)) 0
    (by intro _ _ h; cases h) (k27_init_fix l `channel_id (by decide))
    (by simp [f2, n2, n0, List.lookup, show (`channel_id == `tx) = Bool.false by decide, k27_init_lu l `channel_id (by decide)])
    (by
      have hlu : f2.names.lookup `bx = some (.integer 1) := by
        have h1 : (`bx == `tx) = Bool.false := by decide
        have h2 : (`bx == WarpShuffle.exchangeName) = Bool.false := by decide
        have h3 : (`bx == WarpShuffle.occurrenceName) = Bool.false := by decide
        have h4 : (`bx == SyncCut.threadsName) = Bool.false := by decide
        simp [f2, n2, n0, k27InitCursor, sharedBindings, List.lookup, h1, h2, h3, h4]
      simp [Expr.eval, Expr.binary, Expr.intOf, Expr.signed, Expr.int32, hlu,
        Bind.bind, Except.bind, Pure.pure, Except.pure])
    (by simp [Expr.evalReads])
  let n3 := (`channel_id, Expr.Scalar.integer 0) :: n2
  let f3 : Expr.Frame := ⟨m1, n3, fix0, none⟩
  have hs5 := assign_var_int_step (k27Worker l) lib f3 `rank_id (.binary .floorDiv (.ident `tx) (.integer 32)) 0
    (by intro _ _ h; cases h) (k27_init_fix l `rank_id (by decide))
    (by simp [f3, n3, n2, n0, List.lookup, show (`rank_id == `channel_id) = Bool.false by decide,
          show (`rank_id == `tx) = Bool.false by decide, k27_init_lu l `rank_id (by decide)])
    (k27_eval_div32 f3 l hl rfl (by simp [f3, n3, n2, List.lookup, show (`tx == `channel_id) = Bool.false by decide]))
    (by simp [Expr.evalReads])
  let n4 := (`rank_id, Expr.Scalar.integer 0) :: n3
  let f4 : Expr.Frame := ⟨m1, n4, fix0, none⟩
  have hs6 := assign_var_int_step (k27Worker l) lib f4 `lane_id (.binary .mod (.ident `tx) (.integer 32)) l
    (by intro _ _ h; cases h) (k27_init_fix l `lane_id (by decide))
    (by simp [f4, n4, n3, n2, n0, List.lookup, show (`lane_id == `rank_id) = Bool.false by decide,
          show (`lane_id == `channel_id) = Bool.false by decide, show (`lane_id == `tx) = Bool.false by decide,
          k27_init_lu l `lane_id (by decide)])
    (k27_eval_mod32 f4 l hl (by simp [f4, n4, n3, n2, List.lookup, show (`tx == `rank_id) = Bool.false by decide,
          show (`tx == `channel_id) = Bool.false by decide]))
    (by simp [Expr.evalReads])
  have hctrlBx0 : (CursorWhile.hasStopOrCtrl [] k27Bx0Branch ||
      CursorWhile.hasStopOrCtrl []
        [.assign (.variable `channel_id) (.binary .sub (.ident `bx) (.integer 1)),
         .assign (.variable `rank_id) (.binary .floorDiv (.ident `tx) (.integer 32)),
         .assign (.variable `lane_id) (.binary .mod (.ident `tx) (.integer 32)),
         tailS]) = Bool.true := by simp [k27Bx0Branch_ctrl]
  have hf2 : Expr.Frame.mk f1.memory ((`tx, .integer l) :: f1.names) f1.fixed f1.floats = f2 := rfl
  have hf3 : Expr.Frame.mk f2.memory ((`channel_id, .integer 0) :: f2.names) f2.fixed f2.floats = f3 := rfl
  have hf4 : Expr.Frame.mk f3.memory ((`rank_id, .integer 0) :: f3.names) f3.fixed f3.floats = f4 := rfl
  have hf5 : Expr.Frame.mk f4.memory ((`lane_id, .integer l) :: f4.names) f4.fixed f4.floats = k27F5 l σ := rfl
  refine ⟨?_, ?_, ?_⟩
  · show W.run _ = _
    dsimp only [W, todo]
    rw [(walkL_assign_step _ chk lib fuel rfl hs1.1).1, hf1]
    rw [(walkL_assign_step _ chk lib fuel rfl hs2.1).1, hf2]
    rw [(walkL_branch_step _ chk lib fuel _ _ _ K f2 Bool.false hctrlBx0 hevBx).1]
    simp only [Bool.false_eq_true, ↓reduceIte]
    rw [(walkL_assign_step _ chk lib fuel rfl hs4.1).1, hf3]
    rw [(walkL_assign_step _ chk lib fuel rfl hs5.1).1, hf4]
    rw [(walkL_assign_step _ chk lib fuel rfl hs6.1).1]
    exact congrArg Wtail.run hf5
  · show W.reads _ = _
    dsimp only [W, todo]
    rw [(walkL_assign_step _ chk lib fuel rfl hs1.1).2.1, hs1.2.1, hf1]
    rw [(walkL_assign_step _ chk lib fuel rfl hs2.1).2.1, hs2.2.1, hf2]
    rw [(walkL_branch_step _ chk lib fuel _ _ _ K f2 Bool.false hctrlBx0 hevBx).2.1]
    simp only [Expr.evalReads, Set.empty_union, Bool.false_eq_true, ↓reduceIte]
    rw [(walkL_assign_step _ chk lib fuel rfl hs4.1).2.1, hs4.2.1, hf3]
    rw [(walkL_assign_step _ chk lib fuel rfl hs5.1).2.1, hs5.2.1, hf4]
    rw [(walkL_assign_step _ chk lib fuel rfl hs6.1).2.1, hs6.2.1]
    simp only [Set.empty_union]; exact congrArg Wtail.reads hf5
  · show W.writes _ = _
    dsimp only [W, todo]
    rw [(walkL_assign_step _ chk lib fuel rfl hs1.1).2.2, hs1.2.2, hf1]
    rw [(walkL_assign_step _ chk lib fuel rfl hs2.1).2.2, hs2.2.2, hf2]
    rw [(walkL_branch_step _ chk lib fuel _ _ _ K f2 Bool.false hctrlBx0 hevBx).2.2]
    simp only [Bool.false_eq_true, ↓reduceIte]
    rw [(walkL_assign_step _ chk lib fuel rfl hs4.1).2.2, hs4.2.2, hf3]
    rw [(walkL_assign_step _ chk lib fuel rfl hs5.1).2.2, hs5.2.2, hf4]
    rw [(walkL_assign_step _ chk lib fuel rfl hs6.1).2.2, hs6.2.2]
    rw [hf5]
    simp only [Set.empty_union]
    rfl

open private Expr.binary Expr.intOf Expr.signed Expr.int32 Expr.integer Expr.tirCeilDiv Expr.divOperands Expr.extreme from VeriTile.TileLang.DSL.Expr in
private theorem k27_prefix_part2 (l : Nat) (σ : DistState)
    (chk : List Statement → Expr.Frame → Except String Unit) (lib : Ops.Library) (fuel : Nat)
    (loopS : Statement) (hloopCtrl : CursorWhile.hasStopOrCtrl [] [loopS] = Bool.true)
    (K : Walk) :
    let tailS := Statement.branch (.binary .ge (.ident `rank_id) (.ident `num_ranks)) []
      [.assign (.variable `tokens_per_channel) (.call `T.ceildiv [.pos (.ident `num_recv_tokens), .pos (.ident `num_channels)]),
       .assign (.variable `token_start_idx) (.call `T.min [.pos (.binary .mul (.ident `tokens_per_channel) (.ident `channel_id)), .pos (.ident `num_recv_tokens)]),
       .assign (.variable `token_end_idx) (.call `T.min [.pos (.binary .add (.ident `token_start_idx) (.ident `tokens_per_channel)), .pos (.ident `num_recv_tokens)]),
       .assign (.variable `last_head) (.call `T.alloc_var [.pos (.string "int32")]),
       .assign (.index `last_head [.atIndex (.integer 0)]) (.integer 33554432),
       loopS]
    let W := CursorWhile.walkL (k27Worker l) [] chk lib fuel none none [tailS] [] K
    let Wloop := CursorWhile.walkL (k27Worker l) [] chk lib fuel none none [loopS] [] K
    W.run (k27F5 l σ) = Wloop.run (k27PreFrame l σ) ∧
    W.reads (k27F5 l σ) = Wloop.reads (k27PreFrame l σ) ∧
    W.writes (k27F5 l σ) =
      {⟨.local cta1 l, ⟨"last_head"⟩, 0⟩} ∪ Wloop.writes (k27PreFrame l σ) := by
  intro tailS W Wloop
  let m1 := k27F5Mem l σ
  let n5 := k27F5Names l
  let fix0 := (k27InitCursor l).fixed
  let f5 : Expr.Frame := ⟨m1, n5, fix0, none⟩
  have hf5eq : k27F5 l σ = f5 := rfl
  have hevRk : Expr.eval f5 (.binary .ge (.ident `rank_id) (.ident `num_ranks)) = .ok (.boolean Bool.false) := by
    have hlu1 : f5.names.lookup `rank_id = some (.integer 0) := by
      simp [f5, n5, k27F5Names, List.lookup, show (`rank_id == `lane_id) = Bool.false by decide]
    have hlu2 : f5.names.lookup `num_ranks = some (.integer 1) := by
      simp [f5, n5, k27F5Names, List.lookup,
        show (`num_ranks == `lane_id) = Bool.false by decide,
        show (`num_ranks == `rank_id) = Bool.false by decide,
        show (`num_ranks == `channel_id) = Bool.false by decide,
        show (`num_ranks == `tx) = Bool.false by decide,
        k27_lu_const l `num_ranks 1 (by simp [k27M1Consts])]
    simp [Expr.eval, Expr.binary, Expr.intOf, hlu1, hlu2, Bind.bind, Except.bind, Pure.pure, Except.pure]
  have hctrlNo2 : (CursorWhile.hasStopOrCtrl [] [] ||
      CursorWhile.hasStopOrCtrl []
        [.assign (.variable `tokens_per_channel) (.call `T.ceildiv [.pos (.ident `num_recv_tokens), .pos (.ident `num_channels)]),
         .assign (.variable `token_start_idx) (.call `T.min [.pos (.binary .mul (.ident `tokens_per_channel) (.ident `channel_id)), .pos (.ident `num_recv_tokens)]),
         .assign (.variable `token_end_idx) (.call `T.min [.pos (.binary .add (.ident `token_start_idx) (.ident `tokens_per_channel)), .pos (.ident `num_recv_tokens)]),
         .assign (.variable `last_head) (.call `T.alloc_var [.pos (.string "int32")]),
         .assign (.index `last_head [.atIndex (.integer 0)]) (.integer 33554432),
         loopS]) = Bool.true := by
    simp only [CursorWhile.hasStopOrCtrl, Macro.anyNestedList, Bool.or_false] at hloopCtrl ⊢
    simp [hloopCtrl]
  have hs8 := assign_var_int_step (k27Worker l) lib f5 `tokens_per_channel
    (.call `T.ceildiv [.pos (.ident `num_recv_tokens), .pos (.ident `num_channels)]) 1
    (fun _ _ _ => k27_not_alloc l `tokens_per_channel (by decide)) (k27_init_fix l `tokens_per_channel (by decide))
    (by simp [f5, n5, k27F5Names, List.lookup,
          show (`tokens_per_channel == `lane_id) = Bool.false by decide,
          show (`tokens_per_channel == `rank_id) = Bool.false by decide,
          show (`tokens_per_channel == `channel_id) = Bool.false by decide,
          show (`tokens_per_channel == `tx) = Bool.false by decide,
          k27_init_lu l `tokens_per_channel (by decide)])
    (by
      have hlu1 : f5.names.lookup `num_recv_tokens = some (.integer 1) := by
        simp [f5, n5, k27F5Names, List.lookup,
          show (`num_recv_tokens == `lane_id) = Bool.false by decide,
          show (`num_recv_tokens == `rank_id) = Bool.false by decide,
          show (`num_recv_tokens == `channel_id) = Bool.false by decide,
          show (`num_recv_tokens == `tx) = Bool.false by decide,
          k27_lu_const l `num_recv_tokens 1 (by simp [k27M1Consts])]
      have hlu2 : f5.names.lookup `num_channels = some (.integer 1) := by
        simp [f5, n5, k27F5Names, List.lookup,
          show (`num_channels == `lane_id) = Bool.false by decide,
          show (`num_channels == `rank_id) = Bool.false by decide,
          show (`num_channels == `channel_id) = Bool.false by decide,
          show (`num_channels == `tx) = Bool.false by decide,
          k27_lu_const l `num_channels 1 (by simp [k27M1Consts])]
      simp [Expr.eval, Expr.tirCeilDiv, Expr.divOperands, Expr.intOf, Expr.signed, Expr.integer, Expr.int32,
        hlu1, hlu2, Bind.bind, Except.bind, Pure.pure, Except.pure])
    (by simp [Expr.evalReads, Expr.argReads])
  let n6 := (`tokens_per_channel, Expr.Scalar.integer 1) :: n5
  let f6 : Expr.Frame := ⟨m1, n6, fix0, none⟩
  have hs9 := assign_var_int_step (k27Worker l) lib f6 `token_start_idx
    (.call `T.min [.pos (.binary .mul (.ident `tokens_per_channel) (.ident `channel_id)), .pos (.ident `num_recv_tokens)]) 0
    (fun _ _ _ => k27_not_alloc l `token_start_idx (by decide)) (k27_init_fix l `token_start_idx (by decide))
    (by simp [f6, n6, n5, k27F5Names, List.lookup,
          show (`token_start_idx == `tokens_per_channel) = Bool.false by decide,
          show (`token_start_idx == `lane_id) = Bool.false by decide,
          show (`token_start_idx == `rank_id) = Bool.false by decide,
          show (`token_start_idx == `channel_id) = Bool.false by decide,
          show (`token_start_idx == `tx) = Bool.false by decide,
          k27_init_lu l `token_start_idx (by decide)])
    (by
      have hlu1 : f6.names.lookup `tokens_per_channel = some (.integer 1) := by simp [f6, n6, List.lookup]
      have hlu2 : f6.names.lookup `channel_id = some (.integer 0) := by
        simp [f6, n6, n5, k27F5Names, List.lookup, show (`channel_id == `tokens_per_channel) = Bool.false by decide,
          show (`channel_id == `lane_id) = Bool.false by decide, show (`channel_id == `rank_id) = Bool.false by decide]
      have hlu3 : f6.names.lookup `num_recv_tokens = some (.integer 1) := by
        simp [f6, n6, n5, k27F5Names, List.lookup,
          show (`num_recv_tokens == `tokens_per_channel) = Bool.false by decide,
          show (`num_recv_tokens == `lane_id) = Bool.false by decide,
          show (`num_recv_tokens == `rank_id) = Bool.false by decide,
          show (`num_recv_tokens == `channel_id) = Bool.false by decide,
          show (`num_recv_tokens == `tx) = Bool.false by decide,
          k27_lu_const l `num_recv_tokens 1 (by simp [k27M1Consts])]
      simp [Expr.eval, Expr.binary, Expr.extreme, Expr.intOf, Expr.signed, Expr.int32, hlu1, hlu2, hlu3,
        Bind.bind, Except.bind, Pure.pure, Except.pure])
    (by simp [Expr.evalReads, Expr.argReads])
  let n7 := (`token_start_idx, Expr.Scalar.integer 0) :: n6
  let f7 : Expr.Frame := ⟨m1, n7, fix0, none⟩
  have hs10 := assign_var_int_step (k27Worker l) lib f7 `token_end_idx
    (.call `T.min [.pos (.binary .add (.ident `token_start_idx) (.ident `tokens_per_channel)), .pos (.ident `num_recv_tokens)]) 1
    (fun _ _ _ => k27_not_alloc l `token_end_idx (by decide)) (k27_init_fix l `token_end_idx (by decide))
    (by simp [f7, n7, n6, n5, k27F5Names, List.lookup,
          show (`token_end_idx == `token_start_idx) = Bool.false by decide,
          show (`token_end_idx == `tokens_per_channel) = Bool.false by decide,
          show (`token_end_idx == `lane_id) = Bool.false by decide,
          show (`token_end_idx == `rank_id) = Bool.false by decide,
          show (`token_end_idx == `channel_id) = Bool.false by decide,
          show (`token_end_idx == `tx) = Bool.false by decide,
          k27_init_lu l `token_end_idx (by decide)])
    (by
      have hlu1 : f7.names.lookup `token_start_idx = some (.integer 0) := by simp [f7, n7, List.lookup]
      have hlu2 : f7.names.lookup `tokens_per_channel = some (.integer 1) := by
        simp [f7, n7, n6, List.lookup, show (`tokens_per_channel == `token_start_idx) = Bool.false by decide]
      have hlu3 : f7.names.lookup `num_recv_tokens = some (.integer 1) := by
        simp [f7, n7, n6, n5, k27F5Names, List.lookup,
          show (`num_recv_tokens == `token_start_idx) = Bool.false by decide,
          show (`num_recv_tokens == `tokens_per_channel) = Bool.false by decide,
          show (`num_recv_tokens == `lane_id) = Bool.false by decide,
          show (`num_recv_tokens == `rank_id) = Bool.false by decide,
          show (`num_recv_tokens == `channel_id) = Bool.false by decide,
          show (`num_recv_tokens == `tx) = Bool.false by decide,
          k27_lu_const l `num_recv_tokens 1 (by simp [k27M1Consts])]
      simp [Expr.eval, Expr.binary, Expr.extreme, Expr.intOf, Expr.signed, Expr.int32, hlu1, hlu2, hlu3,
        Bind.bind, Except.bind, Pure.pure, Except.pure])
    (by simp [Expr.evalReads, Expr.argReads])
  let n8 := (`token_end_idx, Expr.Scalar.integer 1) :: n7
  let f8 : Expr.Frame := ⟨m1, n8, fix0, none⟩
  have hs11 := alloc_local_int32_step l f8 lib `last_head "last_head" rfl (by
    simp [k27Worker, Nested.entry, k27Allocs, k27GenArgs, mkArgs, ScaleArgs.worker, ScaleArgs.execContext,
      ScalarAlloc.execAllocs, ScalarAlloc.execAlloc, List.find?])
  let n9 := (`last_head, Expr.Scalar.region (localScalarReg l "last_head")) :: n8
  let f9 : Expr.Frame := ⟨m1, n9, `last_head :: fix0, none⟩
  have hs12 := assign_local0_int_step (k27Worker l) lib f9 `last_head ⟨.local cta1 l, ⟨"last_head"⟩, 0⟩
    (.integer 33554432) 33554432 (by simp [f9, n9, localScalarReg, List.lookup])
    (eval_nat_lt32 f9 33554432 (by omega)) (by simp [Expr.evalReads])
  have hf6 : Expr.Frame.mk f5.memory ((`tokens_per_channel, .integer 1) :: f5.names) f5.fixed f5.floats = f6 := rfl
  have hf7 : Expr.Frame.mk f6.memory ((`token_start_idx, .integer 0) :: f6.names) f6.fixed f6.floats = f7 := rfl
  have hf8 : Expr.Frame.mk f7.memory ((`token_end_idx, .integer 1) :: f7.names) f7.fixed f7.floats = f8 := rfl
  have hf9 : Expr.Frame.mk f8.memory ((`last_head, .region (localScalarReg l "last_head")) :: f8.names) (`last_head :: f8.fixed) f8.floats = f9 := rfl
  have hIntBig : (Int32.ofInt 33554432).toInt = 33554432 := by decide
  have hf10 : Expr.Frame.mk
      (f9.memory.putCell ⟨.local cta1 l, ⟨"last_head"⟩, 0⟩
        (VeriTile.Triton.MemCell.of .int (Int32.ofInt 33554432).toInt))
      f9.names f9.fixed f9.floats = k27PreFrame l σ := by
    rw [hIntBig]; rfl
  refine ⟨?_, ?_, ?_⟩
  · show W.run _ = _
    dsimp only [W, tailS]; rw [hf5eq]
    rw [(walkL_branch_step _ chk lib fuel _ _ _ K f5 Bool.false hctrlNo2 hevRk).1]
    simp only [Bool.false_eq_true, ↓reduceIte]
    rw [(walkL_assign_step _ chk lib fuel rfl hs8.1).1, hf6]
    rw [(walkL_assign_step _ chk lib fuel rfl hs9.1).1, hf7]
    rw [(walkL_assign_step _ chk lib fuel rfl hs10.1).1, hf8]
    rw [(walkL_assign_step _ chk lib fuel rfl hs11.1).1, hf9]
    rw [(walkL_assign_step _ chk lib fuel rfl hs12.1).1]
    exact congrArg Wloop.run hf10
  · show W.reads _ = _
    dsimp only [W, tailS]; rw [hf5eq]
    rw [(walkL_branch_step _ chk lib fuel _ _ _ K f5 Bool.false hctrlNo2 hevRk).2.1]
    simp only [Expr.evalReads, Set.empty_union, Bool.false_eq_true, ↓reduceIte]
    rw [(walkL_assign_step _ chk lib fuel rfl hs8.1).2.1, hs8.2.1, hf6]
    rw [(walkL_assign_step _ chk lib fuel rfl hs9.1).2.1, hs9.2.1, hf7]
    rw [(walkL_assign_step _ chk lib fuel rfl hs10.1).2.1, hs10.2.1, hf8]
    rw [(walkL_assign_step _ chk lib fuel rfl hs11.1).2.1, hs11.2.1, hf9]
    rw [(walkL_assign_step _ chk lib fuel rfl hs12.1).2.1, hs12.2.1]
    simp only [Set.empty_union]; exact congrArg Wloop.reads hf10
  · show W.writes _ = _
    dsimp only [W, tailS]; rw [hf5eq]
    rw [(walkL_branch_step _ chk lib fuel _ _ _ K f5 Bool.false hctrlNo2 hevRk).2.2]
    simp only [Bool.false_eq_true, ↓reduceIte]
    rw [(walkL_assign_step _ chk lib fuel rfl hs8.1).2.2, hs8.2.2, hf6]
    rw [(walkL_assign_step _ chk lib fuel rfl hs9.1).2.2, hs9.2.2, hf7]
    rw [(walkL_assign_step _ chk lib fuel rfl hs10.1).2.2, hs10.2.2, hf8]
    rw [(walkL_assign_step _ chk lib fuel rfl hs11.1).2.2, hs11.2.2, hf9]
    rw [(walkL_assign_step _ chk lib fuel rfl hs12.1).2.2, hs12.2.2]
    rw [hf10]
    simp only [Set.empty_union]
    rfl

private theorem k27_prefix_walk (l : Nat) (hl : l < 32) (σ : DistState)
    (chk : List Statement → Expr.Frame → Except String Unit) (lib : Ops.Library) (fuel : Nat)
    (K : Walk) :
    let W := CursorWhile.walkL (k27Worker l) [] chk lib fuel none none (k27InitTodo l) [] K
    let Wloop := CursorWhile.walkL (k27Worker l) [] chk lib fuel none none
      [k27OuterLoopWith (k27ForJBodyRew l)] [] K
    W.run ((k27InitCursor l).frame σ) = Wloop.run (k27PreFrame l σ) ∧
    W.reads ((k27InitCursor l).frame σ) = Wloop.reads (k27PreFrame l σ) ∧
    W.writes ((k27InitCursor l).frame σ) =
      {⟨.local cta1 l, ⟨"#warp_occurrence"⟩, 0⟩, ⟨.local cta1 l, ⟨"last_head"⟩, 0⟩} ∪
        Wloop.writes (k27PreFrame l σ) := by
  have hctrl : CursorWhile.hasStopOrCtrl [] [k27OuterLoopWith (k27ForJBodyRew l)] = Bool.true := by
    simp [CursorWhile.hasStopOrCtrl, k27OuterLoopWith, k27OuterBodyWith, k27ForJStmt,
      k27ForJBodyRew, syncWarpStmt, WarpShuffle.advance, Macro.anyNestedList, Macro.anyNested, Unroll.stop,
      Cursor.site, Unroll.unitHead?, CursorWhile.isLoopCtrl]
  have h1 := k27_prefix_part1 l hl σ chk lib fuel
    (.branch (.binary .ge (.ident `rank_id) (.ident `num_ranks)) [] (k27No2With (k27ForJBodyRew l))) K
  have h2 := k27_prefix_part2 l σ chk lib fuel (k27OuterLoopWith (k27ForJBodyRew l)) hctrl K
  refine ⟨h1.1.trans h2.1, h1.2.1.trans h2.2.1, ?_⟩
  change _ = _
  dsimp only [k27InitTodo]
  rw [h1.2.2]
  dsimp only [k27No2With]
  rw [h2.2.2]
  ext p; simp [Set.mem_insert_iff, Set.mem_union]; tauto


end K27FullA

namespace K27FullB

open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale
open VeriTile.TileLang.Scale.WarpShuffleShared

private def k27P := VeriTile.Bench.References.CachedNotifyCombinePatched.program
private def k27P' : Program := UnifiedLaunch.dropRankTensor k27P
private def bindersOf (p : Program) : List Name := match Alloc.parts p with | .ok pts => pts.binders | .error _ => [`bx]
private def k27M1Consts : List (Name × Expr.Scalar) :=
  [(`num_ranks, .integer 1), (`num_channels, .integer 1), (`num_recv_tokens, .integer 1)]
private def k27SendHeadAddr : Addr := ⟨.global 0, ⟨"send_head"⟩, 0⟩
private def sendHeadReg : Expr.Region :=
  ⟨k27SendHeadAddr, Expr.denseAxes [1, 1], .int, Bool.false⟩
private def k27M1Tensors : List (Name × Expr.Scalar) :=
  [(`send_head, .region sendHeadReg)]
private def mkArgs (T bx tx : Nat) (binders : List Name) (allocs : List Allocation := [])
    (tensors : List (Name × Expr.Scalar) := []) (consts : List (Name × Expr.Scalar) := []) : ScaleArgs :=
  { rank := 0, numRanks := 2, cta := ⟨0, [bx]⟩, grid := [2], binders := binders,
    threads := [T, 1, 1], threadCoord := [tx, 0, 0], tensors := tensors, allocs := allocs,
    consts := consts, support := Ops.supportConservative }
private def k27GenArgs (tx : Nat) : ScaleArgs := mkArgs 128 1 tx (bindersOf k27P') [] k27M1Tensors k27M1Consts
private def k27Allocs : Option (List Allocation) :=
  some [⟨`barrier_acq, .var (.string "int32") none⟩,
        ⟨`last_head, .var (.string "int32") none⟩,
        ⟨`current_head, .var (.string "int32") none⟩,
        ⟨`expected_head, .var (.string "int32") none⟩]
private def k27Worker (l : Nat) : Worker := (Nested.entry k27Allocs (k27GenArgs l)).worker
private def k27ExAddr (l : Nat) : Addr := sharedExchangeAddr cta1 1 WarpShuffle.occurrenceBound 0 0 0 l
private def localScalarReg (l : Nat) (nm : String) : Expr.Region :=
  ⟨⟨.local cta1 l, ⟨nm⟩, 0⟩, Expr.denseAxes [1], .int, Bool.false⟩

private def k27PostJ : List Statement :=
  [.assign (.variable `head)
     (.index WarpShuffle.exchangeName
       [.atIndex (.integer 0), .atIndex (.integer 0), .atIndex (WarpShuffle.occurrence 0),
        .atIndex (.binary .mod (.ident `j) (.integer 32))]),
   WarpShuffle.advance 0,
   .branch (.binary .lt (.ident `head) (.integer 0))
     [.branch (.binary .eq (.ident `lane_id) (.ident `j))
       [.assign (.index `expected_head [.atIndex (.integer 0)])
         (.binary .sub (.neg (.index `last_head [.atIndex (.integer 0)])) (.integer 1))] []]
     [.assign (.index `last_head [.atIndex (.integer 0)]) (.ident `head)]]

private def k27PostLoopBranch : Statement :=
  .branch (.binary .and
      (.binary .lt (.index `current_head [.atIndex (.integer 0)]) (.integer 0))
      (.binary .ge (.ident `token_idx) (.ident `token_start_idx)))
    [.assign (.index `send_head [.atIndex (.ident `token_idx), .atIndex (.ident `rank_id)])
      (.index `expected_head [.atIndex (.integer 0)])] []

private def k27TokLit (l : Nat) : Value :=
  if l = 0 then .integer 0 else .neg (.integer l)

private def k27Rb1 (l : Nat) : List Statement :=
  [.assign (.variable `token_idx) (k27TokLit l),
   .assign (.variable `current_head) (.call `T.alloc_var []),
   .assign (.variable `expected_head) (.call `T.alloc_var [])]

private def k27InitNames (l : Nat) : List (Name × Expr.Scalar) :=
  sharedBindings cta1 128 l 1 WarpShuffle.occurrenceBound ++
    [(SyncCut.threadsName, .integer 128), (`bx, .integer 1)] ++ k27M1Tensors ++ k27M1Consts

private def k27InitFixed (l : Nat) : List Name :=
  (sharedBindings cta1 128 l 1 WarpShuffle.occurrenceBound).map Prod.fst ++
    [SyncCut.threadsName, `send_head, `bx] ++ k27M1Consts.map Prod.fst

private def k27PreNames (l : Nat) : List (Name × Expr.Scalar) :=
  [(`last_head, .region (localScalarReg l "last_head")),
   (`token_end_idx, .integer 1),
   (`token_start_idx, .integer 0),
   (`tokens_per_channel, .integer 1),
   (`lane_id, .integer l),
   (`rank_id, .integer 0),
   (`channel_id, .integer 0),
   (`tx, .integer l)] ++ k27InitNames l

private def k27PreFixed (l : Nat) : List Name :=
  `last_head :: k27InitFixed l

private def k27WaitTodo (l : Nat) : List Statement :=
  [Unroll.unit `token_idx_tail 0 (k27Rb1 l ++ [Unroll.unit `j 0 (syncWarpStmt :: k27PostJ), k27PostLoopBranch])]

private def k27PostWaitTodo (l : Nat) : List Statement :=
  [Unroll.unit `token_idx_tail 0 (k27Rb1 l ++ [Unroll.unit `j 0 k27PostJ, k27PostLoopBranch])]

private def k27WaitCursor (l : Nat) : Cursor :=
  { names := (WarpSyncCut.phaseName, .integer 1) :: k27PreNames l
    fixed := k27PreFixed l
    floats := none
    pending := none
    todo := k27WaitTodo l
    terminal := none
    signals := [] }

private def k27PostWaitCursor (l : Nat) : Cursor :=
  { names := (WarpSyncCut.phaseName, .integer 2) :: (WarpSyncCut.phaseName, .integer 1) :: k27PreNames l
    fixed := k27PreFixed l
    floats := none
    pending := none
    todo := k27PostWaitTodo l
    terminal := none
    signals := [] }

private theorem k27Rb1_replayable (l : Nat) (hl : l < 32) :
    (k27Rb1 l).all Unroll.replayable = Bool.true := by
  have h : ∀ k : Fin 32, (k27Rb1 k.1).all Unroll.replayable = Bool.true := by
    intro k; fin_cases k <;> rfl
  exact h ⟨l, hl⟩

private theorem k27Wait_unitHead (l : Nat) (hl : l < 32) :
    Unroll.unitHead? []
      (Unroll.unit `token_idx_tail 0 (k27Rb1 l ++ [Unroll.unit `j 0 (syncWarpStmt :: k27PostJ), k27PostLoopBranch])) =
    some (`token_idx_tail, 0, k27Rb1 l, Unroll.unit `j 0 (syncWarpStmt :: k27PostJ), [k27PostLoopBranch]) := by
  have hu2 : Unroll.unitHead? [] (Unroll.unit `j 0 (syncWarpStmt :: k27PostJ)) =
      some (`j, 0, [], syncWarpStmt, k27PostJ) :=
    unitHead_syncWarp [] `j 0 k27PostJ (by decide)
  have hrep : (k27Rb1 l).all Unroll.replayable = Bool.true := k27Rb1_replayable l hl
  have htok : Unroll.replayable (.assign (.variable `token_idx) (k27TokLit l)) = Bool.true := by
    cases l <;> rfl
  have hall1 : Unroll.replayable (.assign (.variable `current_head) (.call `T.alloc_var [])) = Bool.true := rfl
  have hall2 : Unroll.replayable (.assign (.variable `expected_head) (.call `T.alloc_var [])) = Bool.true := rfl
  have hnoU : Unroll.replayable (Unroll.unit `j 0 (syncWarpStmt :: k27PostJ)) = Bool.false := rfl
  rw [Unroll.unit, Unroll.unitHead?]
  simp only [k27Rb1, List.cons_append, List.nil_append, List.dropWhile, List.takeWhile]
  rw [htok, hall1, hall2, hnoU]
  simp only [hu2, Option.isSome_some, Bool.or_true, show ((0 : Nat) + 1 == 0 + 1) = Bool.true by decide,
    Bool.and_self, show (0 : Nat) + 1 < 2 ^ 31 by omega, decide_true, ↓reduceIte]

private theorem k27Worker_agent (l : Nat) (hl : l < 32) :
    (k27Worker l).agent = .thread cta1 0 l := by
  have hdiv : l / 32 = 0 := Nat.div_eq_of_lt hl
  simp only [k27Worker, Nested.entry, k27Allocs, k27GenArgs, mkArgs, ScaleArgs.worker,
    ScaleArgs.execContext, Worker.agent, ScaleArgs.warpIdx, ScaleArgs.linearThreadIdx,
    cta1, warpSize, Nat.mul_zero, Nat.add_zero, hdiv]

private theorem k27_alloc_empty_step (l : Nat) (f : Expr.Frame) (lib : Ops.Library)
    (nm : Name) (s : String) (hsto : (k27Worker l).storage nm = s)
    (hfind : (k27Worker l).allocs.find? (·.name == nm) = some ⟨nm, .var (.string "int32") none⟩) :
    (stmtFx (k27Worker l) (.assign (.variable nm) (.call `T.alloc_var [])) lib).run f =
      .ok { f with names := (nm, .region (localScalarReg l s)) :: f.names, fixed := nm :: f.fixed } ∧
    (stmtFx (k27Worker l) (.assign (.variable nm) (.call `T.alloc_var [])) lib).reads f = ∅ ∧
    (stmtFx (k27Worker l) (.assign (.variable nm) (.call `T.alloc_var [])) lib).writes f = ∅ := by
  have htid : (k27Worker l).tid = some l := by
    simp [k27Worker, Nested.entry, k27Allocs, k27GenArgs, mkArgs, ScaleArgs.worker, ScaleArgs.execContext,
      Worker.tid, ScaleArgs.linearThreadIdx]
  have hcta : (k27Worker l).cta = cta1 := rfl
  refine ⟨?_, ?_, ?_⟩
  · simp only [stmtFx, hfind, allocFx, Exec.allocate, htid, hcta, hsto,
      localScalarReg, Exec.region, Expr.denseAxes,
      List.mapM, List.mapM.loop, Bind.bind, Except.bind, Pure.pure, Except.pure,
      Option.isSome, Option.getD]
    rfl
  · simp [stmtFx, hfind, allocFx]
  · simp [stmtFx, hfind, allocFx]

open private Expr.negate Expr.int32 from VeriTile.TileLang.DSL.Expr in
private theorem k27_eval_tokLit (f : Expr.Frame) (l : Nat) (hl : l < 32) :
    Expr.eval f (k27TokLit l) = .ok (.integer (-(l : Int))) ∧
    Expr.evalReads f (k27TokLit l) = ∅ := by
  cases l with
  | zero =>
    refine ⟨?_, by simp [k27TokLit, Expr.evalReads]⟩
    simp [k27TokLit, Expr.eval, Bind.bind, Except.bind, Pure.pure, Except.pure]
  | succ m =>
    have hlt' : m + 1 < 2147483648 := by omega
    refine ⟨?_, by simp [k27TokLit, Expr.evalReads]⟩
    have hm : Expr.eval f (.integer (m + 1)) = .ok (.integer (m + 1)) := by
      rw [Expr.eval]; simp [hlt', Bind.bind, Except.bind, Pure.pure, Except.pure]
    have hneg : Expr.negate (.integer (m + 1)) = .ok (.integer (-((m + 1 : Nat) : Int))) := by
      simp [Expr.negate, Expr.int32, show m ≤ 2147483647 by omega,
        show (-1 : Int) < 2147483648 + (m : Int) by omega,
        Bind.bind, Except.bind, Pure.pure, Except.pure]
    rw [k27TokLit, if_neg (Nat.succ_ne_zero m), Expr.eval]
    simp only [hm, hneg, Bind.bind, Except.bind]
    intro _ h; cases h

open private Expr.assign from VeriTile.TileLang.DSL.Expr in
private theorem k27_stmtsFx_rb1 (l : Nat) (hl : l < 32) (f : Expr.Frame) (lib : Ops.Library)
    (hfix : `token_idx ∉ f.fixed) (hfresh : f.names.lookup `token_idx = none) :
    let g : Expr.Frame :=
      { memory := f.memory
        names := (`expected_head, .region (localScalarReg l "expected_head")) ::
                 (`current_head, .region (localScalarReg l "current_head")) ::
                 (`token_idx, .integer (-(l : Int))) :: f.names
        fixed := `expected_head :: `current_head :: f.fixed
        floats := f.floats }
    (stmtsFx (k27Worker l) (k27Rb1 l) lib).run f = .ok g ∧
    (stmtsFx (k27Worker l) (k27Rb1 l) lib).reads f = ∅ ∧
    (stmtsFx (k27Worker l) (k27Rb1 l) lib).writes f = ∅ := by
  intro g
  have hlit := k27_eval_tokLit f l hl
  have hs1 : (stmtFx (k27Worker l) (.assign (.variable `token_idx) (k27TokLit l)) lib).run f =
      .ok { f with names := (`token_idx, .integer (-(l : Int))) :: f.names } ∧
      (stmtFx (k27Worker l) (.assign (.variable `token_idx) (k27TokLit l)) lib).reads f = ∅ ∧
      (stmtFx (k27Worker l) (.assign (.variable `token_idx) (k27TokLit l)) lib).writes f = ∅ := by
    have hfx : stmtFx (k27Worker l) (.assign (.variable `token_idx) (k27TokLit l)) lib =
        stepFx (.assign (.variable `token_idx) (k27TokLit l)) := by
      cases l <;> rfl
    rw [hfx]
    simp [stepFx, Expr.step, Expr.assign, Expr.stepReads, Expr.stepWrites, hfix, hfresh, hlit.1, hlit.2,
      Bind.bind, Except.bind, Pure.pure, Except.pure]
  let f1 : Expr.Frame := ⟨f.memory, (`token_idx, .integer (-(l : Int))) :: f.names, f.fixed, f.floats⟩
  have hs2 := k27_alloc_empty_step l f1 lib `current_head "current_head" rfl (by
    simp [k27Worker, Nested.entry, k27Allocs, k27GenArgs, mkArgs, ScaleArgs.worker, ScaleArgs.execContext,
      ScalarAlloc.execAllocs, ScalarAlloc.execAlloc, List.find?,
      show (`last_head == `current_head) = Bool.false by decide])
  let f2 : Expr.Frame := ⟨f.memory, (`current_head, .region (localScalarReg l "current_head")) :: f1.names,
    `current_head :: f.fixed, f.floats⟩
  have hs3 := k27_alloc_empty_step l f2 lib `expected_head "expected_head" rfl (by
    simp [k27Worker, Nested.entry, k27Allocs, k27GenArgs, mkArgs, ScaleArgs.worker, ScaleArgs.execContext,
      ScalarAlloc.execAllocs, ScalarAlloc.execAlloc, List.find?,
      show (`last_head == `expected_head) = Bool.false by decide,
      show (`current_head == `expected_head) = Bool.false by decide])
  simp only [k27Rb1, stmtsFx, Fx.seq, Fx.ok, hs1.1, hs1.2.1, hs1.2.2,
    Bind.bind, Except.bind, Set.empty_union]
  have hf1 : Expr.Frame.mk f.memory ((`token_idx, .integer (-(l : Int))) :: f.names) f.fixed f.floats = f1 := rfl
  rw [hf1, hs2.1, hs2.2.1, hs2.2.2]
  simp only [Set.empty_union]
  have hf2 : Expr.Frame.mk f1.memory ((`current_head, .region (localScalarReg l "current_head")) :: f1.names)
      (`current_head :: f1.fixed) f1.floats = f2 := rfl
  rw [hf2, hs3.1, hs3.2.1, hs3.2.2]
  simp only [Set.union_empty]
  exact ⟨rfl, trivial, trivial⟩

open private mapNext from VeriTile.TileLang.Scale.WarpShuffleShared in
/-- **Parametric K27 Wait Step (`l < 32`):**
At `k27WaitCursor l`, `programWithPhase` executes an empty segment (`reads = ∅`, `writes = ∅`,
memory unchanged) and emits `WarpSyncCut.half [] cta1 0 1` (`wait .ge 32`), continuing to
`k27PostWaitCursor l`. -/
private theorem k27_lane_wait_step (l : Nat) (hl : l < 32) (σ : DistState)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (fuel : Nat) (lib : Ops.Library) :
    let pr := programWithPhase {} (k27Worker l) layout fuel lib
    (pr.segment (.ok (k27WaitCursor l))).run σ = some σ ∧
    (pr.segment (.ok (k27WaitCursor l))).reads σ = ∅ ∧
    (pr.segment (.ok (k27WaitCursor l))).writes σ = ∅ ∧
    pr.next (.ok (k27WaitCursor l)) σ =
      .emitGroup ⟨.thread cta1 0 l, WarpSyncCut.half [] cta1 0 1, .noValue⟩ []
        (fun _ => .ok (k27PostWaitCursor l)) := by
  intro pr
  let f0 := (k27WaitCursor l).frame σ
  let fEnt := Unroll.enter f0 `token_idx_tail 0
  have hfixTok : `token_idx ∉ fEnt.fixed := by
    simp [fEnt, Unroll.enter, f0, Cursor.frame, k27WaitCursor, k27PreFixed, k27InitFixed,
      sharedBindings, k27M1Consts]; decide
  have hfreshTok : fEnt.names.lookup `token_idx = none := by
    have hne : ∀ k ∈ [`token_idx_tail, WarpSyncCut.phaseName, `last_head, `token_end_idx,
        `token_start_idx, `tokens_per_channel, `lane_id, `rank_id, `channel_id, `tx,
        WarpShuffle.exchangeName, WarpShuffle.occurrenceName, SyncCut.threadsName, `bx,
        `send_head, `num_ranks, `num_channels, `num_recv_tokens], (`token_idx == k) = Bool.false := by decide
    simp [fEnt, Unroll.enter, f0, Cursor.frame, k27WaitCursor, k27PreNames, k27InitNames,
      sharedBindings, k27M1Tensors, k27M1Consts, List.lookup,
      hne `token_idx_tail (by simp), hne WarpSyncCut.phaseName (by simp),
      hne `last_head (by simp), hne `token_end_idx (by simp),
      hne `token_start_idx (by simp), hne `tokens_per_channel (by simp),
      hne `lane_id (by simp), hne `rank_id (by simp), hne `channel_id (by simp), hne `tx (by simp),
      hne WarpShuffle.exchangeName (by simp), hne WarpShuffle.occurrenceName (by simp),
      hne SyncCut.threadsName (by simp), hne `bx (by simp), hne `send_head (by simp),
      hne `num_ranks (by simp), hne `num_channels (by simp), hne `num_recv_tokens (by simp)]
  have hrb1 := k27_stmtsFx_rb1 l hl fEnt (Ops.libraryAt (k27Worker l).mode (k27Worker l).support (k27Worker l).rounding)
    hfixTok hfreshTok
  let g1 : Expr.Frame :=
    { memory := σ
      names := (`expected_head, .region (localScalarReg l "expected_head")) ::
               (`current_head, .region (localScalarReg l "current_head")) ::
               (`token_idx, .integer (-(l : Int))) :: fEnt.names
      fixed := `expected_head :: `current_head :: fEnt.fixed
      floats := none }
  have hu1 := k27Wait_unitHead l hl
  have hu2 : Unroll.unitHead? [] (Unroll.unit `j 0 (syncWarpStmt :: k27PostJ)) =
      some (`j, 0, [], syncWarpStmt, k27PostJ) :=
    unitHead_syncWarp [] `j 0 k27PostJ (by decide)
  have hfix1 : f0.fixed.contains `token_idx_tail = Bool.false := by
    simp [f0, Cursor.frame, k27WaitCursor, k27PreFixed, k27InitFixed, sharedBindings, k27M1Consts]; decide
  have hfix2 : g1.fixed.contains `j = Bool.false := by
    simp [g1, fEnt, Unroll.enter, f0, Cursor.frame, k27WaitCursor, k27PreFixed, k27InitFixed,
      sharedBindings, k27M1Consts]; decide
  have hag := k27Worker_agent l hl
  have hres : (Cursor.start (Unroll.enter g1 `j 0) k27PostJ []).resolveWarpBarrier
      [] syncWarpStmt (k27Worker l).agent =
      .ok (.emitGroup ⟨.thread cta1 0 l, WarpSyncCut.half [] cta1 0 1, .noValue⟩ []
        (fun _ => .ok ((Cursor.start (Unroll.enter g1 `j 0) k27PostJ []).warpBarrierNext syncWarpStmt 1))) := by
    rw [hag]
    exact Cursor.resolveWarpBarrier_spec [] _ syncWarpStmt (c := cta1) (w := 0) (t := l)
      (threads := 128) (k := 1)
      (by
        have hne : ∀ k ∈ [`j, `expected_head, `current_head, `token_idx, `token_idx_tail,
            WarpSyncCut.phaseName, `last_head, `token_end_idx, `token_start_idx, `tokens_per_channel,
            `lane_id, `rank_id, `channel_id, `tx, WarpShuffle.exchangeName, WarpShuffle.occurrenceName],
            (SyncCut.threadsName == k) = Bool.false := by decide
        simp [WarpSyncCut.threadsOf, Cursor.start, Unroll.enter, g1, fEnt, f0, Cursor.frame,
          k27WaitCursor, k27PreNames, k27InitNames, sharedBindings, List.lookup,
          hne `j (by simp), hne `expected_head (by simp), hne `current_head (by simp),
          hne `token_idx (by simp), hne `token_idx_tail (by simp),
          hne WarpSyncCut.phaseName (by simp), hne `last_head (by simp),
          hne `token_end_idx (by simp), hne `token_start_idx (by simp),
          hne `tokens_per_channel (by simp), hne `lane_id (by simp), hne `rank_id (by simp),
          hne `channel_id (by simp), hne `tx (by simp),
          hne WarpShuffle.exchangeName (by simp), hne WarpShuffle.occurrenceName (by simp)])
      (by
        have hne : ∀ k ∈ [`j, `expected_head, `current_head, `token_idx, `token_idx_tail],
            (WarpSyncCut.phaseName == k) = Bool.false := by decide
        simp [WarpSyncCut.phaseOf, Cursor.start, Unroll.enter, g1, fEnt, f0, Cursor.frame,
          k27WaitCursor, List.lookup, hne `j (by simp), hne `expected_head (by simp),
          hne `current_head (by simp), hne `token_idx (by simp), hne `token_idx_tail (by simp)])
      (by decide) (by decide)
  have hcutInner : cutInWithPhase {} (k27Worker l) layout
      (Cursor.start g1 (Unroll.unit `j 0 (syncWarpStmt :: k27PostJ) :: [k27PostLoopBranch]) []) g1 =
      .ok (.emitGroup ⟨.thread cta1 0 l, WarpSyncCut.half [] cta1 0 1, .noValue⟩ []
        (fun _ => .ok {
          names := (WarpSyncCut.phaseName, .integer 2) :: g1.names
          fixed := g1.fixed
          floats := none
          todo := [Unroll.unit `j 0 k27PostJ, k27PostLoopBranch]
          signals := []
          pending := none
          terminal := none })) := by
    rw [cutInWithPhase]
    dsimp only [Cursor.start]
    rw [hu2]
    simp only [hfix2, Bool.false_eq_true, ↓reduceIte, stmtsFx, Fx.ok]
    have hnotU : (Unroll.unitHead? [] syncWarpStmt).isSome = Bool.false := by
      simp [Unroll.unitHead?, syncWarpStmt]
    simp only [hnotU, Bool.false_eq_true, ↓reduceIte]
    have hresU : UnifiedLaunch.resolveCut {} (Cursor.start (Unroll.enter g1 `j 0) k27PostJ [])
        syncWarpStmt (k27Worker l).agent layout =
        .ok (.emitGroup ⟨.thread cta1 0 l, WarpSyncCut.half [] cta1 0 1, .noValue⟩ []
          (fun _ => .ok ((Cursor.start (Unroll.enter g1 `j 0) k27PostJ []).warpBarrierNext syncWarpStmt 1))) := by
      simp [UnifiedLaunch.resolveCut, syncWarpStmt]
      exact hres
    dsimp only [Cursor.start] at hresU
    rw [hresU]
    simp only [Functor.map, Except.map, mapNext]
    congr 2; funext _
    simp only [Function.comp_apply, bind, Except.bind]
    rw [exitAtWithPhase_phase_cons g1 (Unroll.enter g1 `j 0) `j 0 [k27PostLoopBranch] 2 _ rfl rfl rfl]
    simp [Unroll.exitTo, Cursor.warpBarrierNext, g1]
  have hcutOuter : cutInWithPhase {} (k27Worker l) layout (Nested.resume (k27WaitCursor l) (k27WaitTodo l)) f0 =
      .ok (.emitGroup ⟨.thread cta1 0 l, WarpSyncCut.half [] cta1 0 1, .noValue⟩ []
        (fun _ => .ok (k27PostWaitCursor l))) := by
    rw [cutInWithPhase]
    dsimp only [Nested.resume, k27WaitCursor, k27WaitTodo]
    rw [hu1]
    simp only [hfix1, Bool.false_eq_true, ↓reduceIte]
    change (match (stmtsFx (k27Worker l) (k27Rb1 l)).run fEnt with | .ok g => _ | .error e => _) = _
    rw [hrb1.1]
    change (mapNext _ <$> if (Unroll.unitHead? [] (Unroll.unit `j 0 (syncWarpStmt :: k27PostJ))).isSome then
      cutInWithPhase {} (k27Worker l) layout (Cursor.start g1 (Unroll.unit `j 0 (syncWarpStmt :: k27PostJ) :: [k27PostLoopBranch]) []) g1
      else _) = _
    simp only [hu2, Option.isSome_some, ↓reduceIte, hcutInner, Functor.map, Except.map, mapNext]
    congr 2; funext _
    simp only [Function.comp_apply, bind, Except.bind]
    simp [exitAtWithPhase, Unroll.exitTo, Unroll.enter, g1, fEnt, f0, Cursor.frame,
      k27WaitCursor, k27PostWaitCursor, k27PostWaitTodo]
  have hstop : Unroll.stop [] (Unroll.unit `token_idx_tail 0
      (k27Rb1 l ++ [Unroll.unit `j 0 (syncWarpStmt :: k27PostJ), k27PostLoopBranch])) = Bool.true := by
    simp [Unroll.stop, hu1]
  have hchk : checkWithPhase {} (k27Worker l) layout (k27WaitCursor l) (k27WaitTodo l) f0 = .ok () := by
    simp [checkWithPhase, hcutOuter]
  have hwalk : (walkWithPhase {} (k27Worker l) layout fuel (k27WaitCursor l) lib).run f0 = .ok (f0, k27WaitTodo l) := by
    simp only [walkWithPhase, k27WaitCursor, k27WaitTodo, Unroll.unit, LocalWord.writeback, Walk.seq, Fx.ok,
      CursorWhile.walkL, CursorWhile.walkLWith, CursorWhile.walkSWith,
      bind, Except.bind, List.append_nil]
    have hstop' : Unroll.stop [] (Statement.loop [`token_idx_tail] `T.serial
        [Argument.pos (Value.integer 0), Argument.pos (Value.integer 1)]
        (k27Rb1 l ++ [Statement.loop [`j] `T.serial [Argument.pos (Value.integer 0), Argument.pos (Value.integer 1)]
          (syncWarpStmt :: k27PostJ), k27PostLoopBranch])) = Bool.true := hstop
    rw [if_pos hstop']
    change (Walk.leaf (checkWithPhase {} (k27Worker l) layout (k27WaitCursor l) (k27WaitTodo l)) (k27WaitTodo l)).run f0 = _
    simp [Walk.leaf, hchk]; rfl
  have hreads : (walkWithPhase {} (k27Worker l) layout fuel (k27WaitCursor l) lib).reads f0 = ∅ := by
    simp only [walkWithPhase, k27WaitCursor, k27WaitTodo, Unroll.unit, LocalWord.writeback, Walk.seq, Walk.fx,
      Fx.seq, Fx.ok, CursorWhile.walkL, CursorWhile.walkLWith, CursorWhile.walkSWith, List.append_nil]
    have hstop' : Unroll.stop [] (Statement.loop [`token_idx_tail] `T.serial
        [Argument.pos (Value.integer 0), Argument.pos (Value.integer 1)]
        (k27Rb1 l ++ [Statement.loop [`j] `T.serial [Argument.pos (Value.integer 0), Argument.pos (Value.integer 1)]
          (syncWarpStmt :: k27PostJ), k27PostLoopBranch])) = Bool.true := hstop
    rw [if_pos hstop']
    simp only [Walk.leaf, Fx.cond, Fx.ok, Set.empty_union]; split <;> rfl
  have hwrites : (walkWithPhase {} (k27Worker l) layout fuel (k27WaitCursor l) lib).writes f0 = ∅ := by
    simp only [walkWithPhase, k27WaitCursor, k27WaitTodo, Unroll.unit, LocalWord.writeback, Walk.seq, Walk.fx,
      Fx.seq, Fx.ok, CursorWhile.walkL, CursorWhile.walkLWith, CursorWhile.walkSWith, List.append_nil]
    have hstop' : Unroll.stop [] (Statement.loop [`token_idx_tail] `T.serial
        [Argument.pos (Value.integer 0), Argument.pos (Value.integer 1)]
        (k27Rb1 l ++ [Statement.loop [`j] `T.serial [Argument.pos (Value.integer 0), Argument.pos (Value.integer 1)]
          (syncWarpStmt :: k27PostJ), k27PostLoopBranch])) = Bool.true := hstop
    rw [if_pos hstop']
    simp only [Walk.leaf, Fx.cond, Fx.ok, Set.empty_union]; split <;> rfl
  refine ⟨programWithPhase_segment_run_of_walk hwalk, hreads, hwrites, ?_⟩
  show ((walkWithPhase {} (k27Worker l) layout fuel (k27WaitCursor l) lib).run f0 >>= fun fr =>
      cutInWithPhase {} (k27Worker l) layout (Nested.resume (k27WaitCursor l) fr.2) fr.1).toOption.getD .finish = _
  rw [hwalk]
  simp [hcutOuter, bind, Except.bind, Except.toOption]


open private intBound from VeriTile.TileLang.Exec.Stmt in
open private Expr.integer from VeriTile.TileLang.DSL.Expr in
private theorem stmtFx_unit0_step (ctx : Worker) (lib : Ops.Library) (i : Name)
    (body : List Statement) (f g : Expr.Frame)
    (hfix : f.fixed.contains i = Bool.false)
    (hrun : (stmtsFx ctx body lib).run (Unroll.enter f i 0) = .ok g) :
    (stmtFx ctx (Unroll.unit i 0 body) lib).run f = .ok { f with memory := g.memory } ∧
    (stmtFx ctx (Unroll.unit i 0 body) lib).reads f = (stmtsFx ctx body lib).reads (Unroll.enter f i 0) ∧
    (stmtFx ctx (Unroll.unit i 0 body) lib).writes f = (stmtsFx ctx body lib).writes (Unroll.enter f i 0) := by
  have h0 : intBound f (.integer 0) = .ok 0 := by
    simp [intBound, Expr.eval, Bind.bind, Except.bind, Pure.pure, Except.pure]
  have h1 : intBound f (.integer 1) = .ok 1 := by
    simp [intBound, Expr.eval, Bind.bind, Except.bind, Pure.pure, Except.pure]
  let lf : LoopForm := ⟨.serial, [⟨i, .integer 0, .integer 1, .integer 1⟩], body⟩
  have hplan : loopPlan f lf = .ok [[(i, .integer 0)]] := by
    have hnot : i ∉ f.fixed := by
      simpa [List.contains_iff_mem] using hfix
    simp [loopPlan, loopPlanWith, lf, hnot, h0, h1, Bind.bind, Except.bind, Pure.pure, Except.pure]
  have hpr : planReads f lf = ∅ := by
    ext p; simp [planReads, loopValues, lf, Expr.evalReads]
  have hform : (Statement.loop [i] `T.serial [Argument.pos (Value.integer 0), Argument.pos (Value.integer (0 + 1))] body).loopForm = .ok lf := rfl
  refine ⟨?_, ?_, ?_⟩
  · unfold Unroll.unit stmtFx
    rw [hform]
    simp only [Fx.cond, hplan, Bind.bind, Except.bind, Fx.iter, Fx.seq, Fx.ok, Fx.scope,
      iteration, List.cons_append, List.nil_append, List.map_cons, List.map_nil]
    have hrun' : (stmtsFx ctx body lib).run
        { memory := f.memory, names := (i, Expr.Scalar.integer 0) :: f.names, fixed := i :: f.fixed, floats := f.floats } =
        .ok g := hrun
    rw [hrun']; rfl
  · unfold Unroll.unit stmtFx
    rw [hform]
    simp only [Fx.cond, hplan, hpr, Set.empty_union, Fx.iter, Fx.seq, Fx.ok, Fx.scope,
      iteration, List.cons_append, List.nil_append, List.map_cons, List.map_nil]
    have hrun' : (stmtsFx ctx body lib).run
        { memory := f.memory, names := (i, Expr.Scalar.integer 0) :: f.names, fixed := i :: f.fixed, floats := f.floats } =
        .ok g := hrun
    rw [hrun']
    simp [Unroll.enter]
  · unfold Unroll.unit stmtFx
    rw [hform]
    simp only [Fx.cond, hplan, Fx.iter, Fx.seq, Fx.ok, Fx.scope,
      iteration, List.cons_append, List.nil_append, List.map_cons, List.map_nil]
    have hrun' : (stmtsFx ctx body lib).run
        { memory := f.memory, names := (i, Expr.Scalar.integer 0) :: f.names, fixed := i :: f.fixed, floats := f.floats } =
        .ok g := hrun
    rw [hrun']
    simp [Unroll.enter]

private theorem stmtsFx_append (ctx : Worker) (lib : Ops.Library) (a b : List Statement) (f g : Expr.Frame)
    (ha : (stmtsFx ctx a lib).run f = .ok g) :
    (stmtsFx ctx (a ++ b) lib).run f = (stmtsFx ctx b lib).run g ∧
    (stmtsFx ctx (a ++ b) lib).reads f = (stmtsFx ctx a lib).reads f ∪ (stmtsFx ctx b lib).reads g ∧
    (stmtsFx ctx (a ++ b) lib).writes f = (stmtsFx ctx a lib).writes f ∪ (stmtsFx ctx b lib).writes g := by
  induction a generalizing f with
  | nil =>
    simp only [stmtsFx, Fx.ok] at ha
    cases ha
    simp [stmtsFx, Fx.ok]
  | cons s ss ih =>
    simp only [stmtsFx, Fx.seq, Bind.bind, Except.bind] at ha
    cases hs : (stmtFx ctx s lib).run f with
    | error e => rw [hs] at ha; cases ha
    | ok f1 =>
      rw [hs] at ha
      obtain ⟨h1, h2, h3⟩ := ih f1 ha
      refine ⟨?_, ?_, ?_⟩
      · simp [stmtsFx, Fx.seq, Bind.bind, Except.bind, hs, h1]
      · simp [stmtsFx, Fx.seq, hs, h2, Set.union_assoc]
      · simp [stmtsFx, Fx.seq, hs, h3, Set.union_assoc]

open private Expr.lookupView Expr.assign Expr.read Expr.integer Expr.binary Expr.intOf Expr.signed Expr.int32 Expr.narrow Expr.boolean from VeriTile.TileLang.DSL.Expr in
private theorem k27_lane_postWait_step (l : Nat) (hl : l < 32) (σ : DistState)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (fuel : Nat) (lib : Ops.Library)
    (hEx : (σ.cell (k27ExAddr 0)).readAs .int = some 42)
    (hOcc : (σ.cell ⟨.local cta1 l, ⟨"#warp_occurrence"⟩, 0⟩).readAs .int = some 0)
    (hCh : (σ.cell ⟨.local cta1 l, ⟨"current_head"⟩, 0⟩).readAs .int = some (if l = 0 then 42 else -1)) :
    let pr := programWithPhase {} (k27Worker l) layout fuel lib
    let σFinal : DistState :=
      (σ.putCell ⟨.local cta1 l, ⟨"#warp_occurrence"⟩, 0⟩ (VeriTile.Triton.MemCell.of .int 1)).putCell
        ⟨.local cta1 l, ⟨"last_head"⟩, 0⟩ (VeriTile.Triton.MemCell.of .int 42)
    (pr.segment (.ok (k27PostWaitCursor l))).run σ = some σFinal ∧
    (∀ p ∈ (pr.segment (.ok (k27PostWaitCursor l))).reads σ,
      p.space = .local cta1 l ∨ p = k27ExAddr 0) ∧
    k27ExAddr 0 ∈ (pr.segment (.ok (k27PostWaitCursor l))).reads σ ∧
    (∀ p ∈ (pr.segment (.ok (k27PostWaitCursor l))).writes σ,
      p.space = .local cta1 l) ∧
    pr.next (.ok (k27PostWaitCursor l)) σ = .finish := by
  intro pr σFinal
  let f0 := (k27PostWaitCursor l).frame σ
  let fEnt := Unroll.enter f0 `token_idx_tail 0
  have hfixTok : `token_idx ∉ fEnt.fixed := by
    simp [fEnt, Unroll.enter, f0, Cursor.frame, k27PostWaitCursor, k27PreFixed, k27InitFixed,
      sharedBindings, k27M1Consts]; decide
  have hfreshTok : fEnt.names.lookup `token_idx = none := by
    have hne : ∀ k ∈ [`token_idx_tail, WarpSyncCut.phaseName, `last_head, `token_end_idx,
        `token_start_idx, `tokens_per_channel, `lane_id, `rank_id, `channel_id, `tx,
        WarpShuffle.exchangeName, WarpShuffle.occurrenceName, SyncCut.threadsName, `bx,
        `send_head, `num_ranks, `num_channels, `num_recv_tokens], (`token_idx == k) = Bool.false := by decide
    simp [fEnt, Unroll.enter, f0, Cursor.frame, k27PostWaitCursor, k27PreNames, k27InitNames,
      sharedBindings, k27M1Tensors, k27M1Consts, List.lookup,
      hne `token_idx_tail (by simp), hne WarpSyncCut.phaseName (by simp),
      hne `last_head (by simp), hne `token_end_idx (by simp),
      hne `token_start_idx (by simp), hne `tokens_per_channel (by simp),
      hne `lane_id (by simp), hne `rank_id (by simp), hne `channel_id (by simp), hne `tx (by simp),
      hne WarpShuffle.exchangeName (by simp), hne WarpShuffle.occurrenceName (by simp),
      hne SyncCut.threadsName (by simp), hne `bx (by simp), hne `send_head (by simp),
      hne `num_ranks (by simp), hne `num_channels (by simp), hne `num_recv_tokens (by simp)]
  have hrb1 := k27_stmtsFx_rb1 l hl fEnt lib hfixTok hfreshTok
  let g1 : Expr.Frame :=
    ⟨σ, (`expected_head, .region (localScalarReg l "expected_head")) ::
        (`current_head, .region (localScalarReg l "current_head")) ::
        (`token_idx, .integer (-(l : Int))) :: fEnt.names,
     `expected_head :: `current_head :: fEnt.fixed, none⟩
  -- Inside `unit j 0 k27PostJ`:
  let gJ := Unroll.enter g1 `j 0
  have hluExJ : gJ.names.lookup WarpShuffle.exchangeName =
      some (.region (sharedExchangeRegion cta1 (128 / 32) 1 WarpShuffle.occurrenceBound)) := by
    have hne : ∀ k ∈ [`j, `expected_head, `current_head, `token_idx, `token_idx_tail,
        WarpSyncCut.phaseName, `last_head, `token_end_idx, `token_start_idx, `tokens_per_channel,
        `lane_id, `rank_id, `channel_id, `tx], (WarpShuffle.exchangeName == k) = Bool.false := by decide
    simp [gJ, Unroll.enter, g1, fEnt, f0, Cursor.frame, k27PostWaitCursor, k27PreNames, k27InitNames,
      sharedBindings, List.lookup,
      hne `j (by simp), hne `expected_head (by simp), hne `current_head (by simp),
      hne `token_idx (by simp), hne `token_idx_tail (by simp), hne WarpSyncCut.phaseName (by simp),
      hne `last_head (by simp), hne `token_end_idx (by simp), hne `token_start_idx (by simp),
      hne `tokens_per_channel (by simp), hne `lane_id (by simp), hne `rank_id (by simp),
      hne `channel_id (by simp), hne `tx (by simp)]
  have hluOccJ : gJ.names.lookup WarpShuffle.occurrenceName =
      some (.region (localScalarReg l "#warp_occurrence")) := by
    have hne : ∀ k ∈ [`j, `expected_head, `current_head, `token_idx, `token_idx_tail,
        WarpSyncCut.phaseName, `last_head, `token_end_idx, `token_start_idx, `tokens_per_channel,
        `lane_id, `rank_id, `channel_id, `tx, WarpShuffle.exchangeName],
        (WarpShuffle.occurrenceName == k) = Bool.false := by decide
    simp [gJ, Unroll.enter, g1, fEnt, f0, Cursor.frame, k27PostWaitCursor, k27PreNames, k27InitNames,
      sharedBindings, localScalarReg, List.lookup,
      hne `j (by simp), hne `expected_head (by simp), hne `current_head (by simp),
      hne `token_idx (by simp), hne `token_idx_tail (by simp), hne WarpSyncCut.phaseName (by simp),
      hne `last_head (by simp), hne `token_end_idx (by simp), hne `token_start_idx (by simp),
      hne `tokens_per_channel (by simp), hne `lane_id (by simp), hne `rank_id (by simp),
      hne `channel_id (by simp), hne `tx (by simp), hne WarpShuffle.exchangeName (by simp)]
  have hluLHJ : gJ.names.lookup `last_head = some (.region (localScalarReg l "last_head")) := by
    have hne : ∀ k ∈ [`j, `expected_head, `current_head, `token_idx, `token_idx_tail,
        WarpSyncCut.phaseName], (`last_head == k) = Bool.false := by decide
    simp [gJ, Unroll.enter, g1, fEnt, f0, Cursor.frame, k27PostWaitCursor, k27PreNames, List.lookup,
      hne `j (by simp), hne `expected_head (by simp), hne `current_head (by simp),
      hne `token_idx (by simp), hne `token_idx_tail (by simp), hne WarpSyncCut.phaseName (by simp)]
  have hoccEval : Expr.eval gJ (WarpShuffle.occurrence 0) = .ok (.integer 0) := by
    have h0 : Expr.eval gJ (.integer 0) = .ok (.integer 0) := by
      rw [Expr.eval]; simp [Bind.bind, Except.bind, Pure.pure, Except.pure]
    have hsub : Expr.subscripts gJ [.atIndex (.integer 0)] = .ok [.point 0] := by
      simp [Expr.subscripts, h0, Expr.integer, Bind.bind, Except.bind, Pure.pure, Except.pure]
    have hsel : (localScalarReg l "#warp_occurrence").select [.point 0] =
        .ok ⟨⟨.local cta1 l, ⟨"#warp_occurrence"⟩, 0⟩, [], .int, Bool.false⟩ := by
      simp [localScalarReg, Expr.Region.select, Expr.denseAxes, Bind.bind, Except.bind, Pure.pure, Except.pure]
    rw [WarpShuffle.occurrence, Expr.eval]
    simp only [Expr.lookupView, hluOccJ, hsub, hsel, Expr.read, List.isEmpty_nil, ↓reduceIte,
      Bind.bind, Except.bind, Pure.pure, Except.pure]
    have hmemJ : gJ.memory = σ := rfl
    rw [hmemJ, hOcc]
    rfl
  have hjMod : Expr.eval gJ (.binary .mod (.ident `j) (.integer 32)) = .ok (.integer 0) := by
    have hj : Expr.eval gJ (.ident `j) = .ok (.integer 0) := by
      rw [Expr.eval]; simp [gJ, Unroll.enter, Pure.pure, Except.pure]
    have h32 : Expr.eval gJ (.integer 32) = .ok (.integer 32) := by
      rw [Expr.eval]; simp [Bind.bind, Except.bind, Pure.pure, Except.pure]
    rw [Expr.eval]; simp only [hj, h32, show gJ.floats = none from rfl, Bind.bind, Except.bind]
    · decide
    · intro h; cases h
    · intro h; cases h
  have hcellEx : Expr.eval gJ
      (.index WarpShuffle.exchangeName
        [.atIndex (.integer 0), .atIndex (.integer 0), .atIndex (WarpShuffle.occurrence 0),
         .atIndex (.binary .mod (.ident `j) (.integer 32))]) = .ok (.integer 42) := by
    simpa [cell] using cell_eval_eq (f := gJ) (c := cta1) (numWarps := 128 / 32)
      (sites := 1) (bound := WarpShuffle.occurrenceBound) (w := 0) (i := 0) (occ := 0) (l := 0)
      (laneExpr := .binary .mod (.ident `j) (.integer 32)) (z := 42)
      hluExJ hoccEval hjMod hEx (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)
  -- Step J1: `head = #warp_exchange[0, 0, #warp_occurrence[0], j % 32]`
  have hfixHead : `head ∉ gJ.fixed := by
    simp [gJ, Unroll.enter, g1, fEnt, f0, Cursor.frame, k27PostWaitCursor, k27PreFixed, k27InitFixed,
      sharedBindings, k27M1Consts]; decide
  have hfreshHead : gJ.names.lookup `head = none := by
    have hne : ∀ k ∈ [`j, `expected_head, `current_head, `token_idx, `token_idx_tail,
        WarpSyncCut.phaseName, `last_head, `token_end_idx, `token_start_idx, `tokens_per_channel,
        `lane_id, `rank_id, `channel_id, `tx, WarpShuffle.exchangeName, WarpShuffle.occurrenceName,
        SyncCut.threadsName, `bx, `send_head, `num_ranks, `num_channels, `num_recv_tokens],
        (`head == k) = Bool.false := by decide
    simp [gJ, Unroll.enter, g1, fEnt, f0, Cursor.frame, k27PostWaitCursor, k27PreNames, k27InitNames,
      sharedBindings, k27M1Tensors, k27M1Consts, List.lookup,
      hne `j (by simp), hne `expected_head (by simp), hne `current_head (by simp),
      hne `token_idx (by simp), hne `token_idx_tail (by simp), hne WarpSyncCut.phaseName (by simp),
      hne `last_head (by simp), hne `token_end_idx (by simp), hne `token_start_idx (by simp),
      hne `tokens_per_channel (by simp), hne `lane_id (by simp), hne `rank_id (by simp),
      hne `channel_id (by simp), hne `tx (by simp), hne WarpShuffle.exchangeName (by simp),
      hne WarpShuffle.occurrenceName (by simp), hne SyncCut.threadsName (by simp), hne `bx (by simp),
      hne `send_head (by simp), hne `num_ranks (by simp), hne `num_channels (by simp),
      hne `num_recv_tokens (by simp)]
  let gJ1 : Expr.Frame := ⟨σ, (`head, .integer 42) :: gJ.names, gJ.fixed, none⟩
  have hj1Run : (stmtFx (k27Worker l) (k27PostJ[0]!) lib).run gJ = .ok gJ1 := by
    simp only [k27PostJ, List.getElem!_eq_getElem?_getD, List.getElem?_cons_zero, Option.getD_some,
      stmtFx, stepFx, Expr.step, hcellEx, Expr.assign, hfixHead, hfreshHead,
      Bind.bind, Except.bind, Pure.pure, Except.pure]; rfl
  have hj1Reads : (stmtFx (k27Worker l) (k27PostJ[0]!) lib).reads gJ =
      {⟨.local cta1 l, ⟨"#warp_occurrence"⟩, 0⟩, k27ExAddr 0} := by
    have h0 : Expr.eval gJ (.integer 0) = .ok (.integer 0) := by
      rw [Expr.eval]; simp [Bind.bind, Except.bind, Pure.pure, Except.pure]
    have hoccCell : Expr.indexCell gJ WarpShuffle.occurrenceName [.atIndex (.integer 0)] =
        {⟨.local cta1 l, ⟨"#warp_occurrence"⟩, 0⟩} := by
      have hsub : Expr.subscripts gJ [.atIndex (.integer 0)] = .ok [.point 0] := by
        simp [Expr.subscripts, h0, Expr.integer, Bind.bind, Except.bind, Pure.pure, Except.pure]
      have hsel : (localScalarReg l "#warp_occurrence").select [.point 0] =
          .ok ⟨⟨.local cta1 l, ⟨"#warp_occurrence"⟩, 0⟩, [], .int, Bool.false⟩ := by
        simp [localScalarReg, Expr.Region.select, Expr.denseAxes, Bind.bind, Except.bind, Pure.pure, Except.pure]
      simp [Expr.indexCell, Expr.lookupView, hluOccJ, hsub, hsel, Bind.bind, Except.bind]
    have hexCell : Expr.indexCell gJ WarpShuffle.exchangeName
        [.atIndex (.integer 0), .atIndex (.integer 0), .atIndex (WarpShuffle.occurrence 0),
         .atIndex (.binary .mod (.ident `j) (.integer 32))] = {k27ExAddr 0} := by
      have hsub : Expr.subscripts gJ
          [.atIndex (.integer 0), .atIndex (.integer 0), .atIndex (WarpShuffle.occurrence 0),
           .atIndex (.binary .mod (.ident `j) (.integer 32))] =
          .ok [.point 0, .point 0, .point 0, .point 0] := by
        simp [Expr.subscripts, h0, hoccEval, hjMod, Expr.integer, Bind.bind, Except.bind, Pure.pure, Except.pure]
      have hsel : (sharedExchangeRegion cta1 4 1 WarpShuffle.occurrenceBound).select
          [.point 0, .point 0, .point 0, .point 0] =
          .ok ⟨k27ExAddr 0, [], .int, Bool.false⟩ := by
        simpa [k27ExAddr] using sharedExchangeRegion_select cta1 4 1 WarpShuffle.occurrenceBound 0 0 0 0
          (by decide) (by decide) (by decide) (by decide)
      have hluExJ4 : gJ.names.lookup WarpShuffle.exchangeName =
          some (.region (sharedExchangeRegion cta1 4 1 WarpShuffle.occurrenceBound)) := hluExJ
      rw [Expr.indexCell]
      simp only [Expr.lookupView, hluExJ4, hsub, Bind.bind, Except.bind]
      rw [hsel]
    ext p
    simp only [k27PostJ, List.getElem!_eq_getElem?_getD, List.getElem?_cons_zero, Option.getD_some,
      stmtFx, stepFx, Expr.stepReads, Expr.evalReads, Expr.indexReads]
    rw [hexCell]
    simp only [WarpShuffle.occurrence, Expr.evalReads, Expr.indexReads, hoccCell, Set.empty_union, Set.union_empty,
      Set.mem_union, Set.mem_singleton_iff, Set.mem_insert_iff]
  have hj1Writes : (stmtFx (k27Worker l) (k27PostJ[0]!) lib).writes gJ = ∅ := by
    simp [k27PostJ, stmtFx, stepFx, Expr.stepWrites]
  -- Step J2: `#warp_occurrence[0] += 1`
  let σOcc1 : DistState := σ.putCell ⟨.local cta1 l, ⟨"#warp_occurrence"⟩, 0⟩ (VeriTile.Triton.MemCell.of .int 1)
  let gJ2 : Expr.Frame := ⟨σOcc1, gJ1.names, gJ.fixed, none⟩
  have hluOccJ1 : gJ1.names.lookup WarpShuffle.occurrenceName = some (.region (localScalarReg l "#warp_occurrence")) := by
    simp [gJ1, List.lookup, show (WarpShuffle.occurrenceName == `head) = Bool.false by decide, hluOccJ]
  have hoccCellJ1 : Expr.indexCell gJ1 WarpShuffle.occurrenceName [.atIndex (.integer 0)] =
      {⟨.local cta1 l, ⟨"#warp_occurrence"⟩, 0⟩} := by
    have h0 : Expr.eval gJ1 (.integer 0) = .ok (.integer 0) := by
      rw [Expr.eval]; simp [Bind.bind, Except.bind, Pure.pure, Except.pure]
    have hsub : Expr.subscripts gJ1 [.atIndex (.integer 0)] = .ok [.point 0] := by
      simp [Expr.subscripts, h0, Expr.integer, Bind.bind, Except.bind, Pure.pure, Except.pure]
    have hsel : (localScalarReg l "#warp_occurrence").select [.point 0] =
        .ok ⟨⟨.local cta1 l, ⟨"#warp_occurrence"⟩, 0⟩, [], .int, Bool.false⟩ := by
      simp [localScalarReg, Expr.Region.select, Expr.denseAxes, Bind.bind, Except.bind, Pure.pure, Except.pure]
    simp [Expr.indexCell, Expr.lookupView, hluOccJ1, hsub, hsel, Bind.bind, Except.bind]
  have hj2Run : (stmtFx (k27Worker l) (k27PostJ[1]!) lib).run gJ1 = .ok gJ2 := by
    have h0 : Expr.eval gJ1 (.integer 0) = .ok (.integer 0) := by
      rw [Expr.eval]; simp [Bind.bind, Except.bind, Pure.pure, Except.pure]
    have h1 : Expr.eval gJ1 (.integer 1) = .ok (.integer 1) := by
      rw [Expr.eval]; simp [Bind.bind, Except.bind, Pure.pure, Except.pure]
    have hsub : Expr.subscripts gJ1 [.atIndex (.integer 0)] = .ok [.point 0] := by
      simp [Expr.subscripts, h0, Expr.integer, Bind.bind, Except.bind, Pure.pure, Except.pure]
    have hsel : (localScalarReg l "#warp_occurrence").select [.point 0] =
        .ok ⟨⟨.local cta1 l, ⟨"#warp_occurrence"⟩, 0⟩, [], .int, Bool.false⟩ := by
      simp [localScalarReg, Expr.Region.select, Expr.denseAxes, Bind.bind, Except.bind, Pure.pure, Except.pure]
    have hocc1 : Expr.eval gJ1 (WarpShuffle.occurrence 0) = .ok (.integer 0) := by
      rw [WarpShuffle.occurrence, Expr.eval]
      simp only [Expr.lookupView, hluOccJ1, hsub, hsel, Expr.read, List.isEmpty_nil, ↓reduceIte,
        gJ1, hOcc, Bool.false_eq_true, Expr.narrow, Bind.bind, Except.bind, Pure.pure, Except.pure]
      rfl
    have hadd : Expr.binary none .add (.integer 0) (.integer 1) = .ok (.integer 1) := by decide
    have hNar1 : Expr.narrow 1 = 1 := by decide
    have hfl1 : gJ1.floats = none := rfl
    have hrhs : Expr.eval gJ1 (.binary .add (WarpShuffle.occurrence 0) (.integer 1)) = .ok (.integer 1) := by
      rw [Expr.eval]
      simp only [hocc1, h1, hfl1, hadd, Bind.bind, Except.bind]
      · intro h; cases h
      · intro h; cases h
    simp only [k27PostJ, List.getElem!_eq_getElem?_getD, List.getElem?_cons_succ, List.getElem?_cons_zero,
      Option.getD_some, WarpShuffle.advance, stmtFx, stepFx, Expr.step]
    simp only [hrhs, Expr.assign, Expr.lookupView, hluOccJ1, hsub, hsel,
      List.isEmpty_nil, Bool.false_eq_true, ↓reduceIte, hNar1,
      Bind.bind, Except.bind, Pure.pure, Except.pure]
    rfl
  have hj2Reads : (stmtFx (k27Worker l) (k27PostJ[1]!) lib).reads gJ1 = {⟨.local cta1 l, ⟨"#warp_occurrence"⟩, 0⟩} := by
    simp [k27PostJ, WarpShuffle.advance, WarpShuffle.occurrence, stmtFx, stepFx,
      Expr.stepReads, Expr.evalReads, Expr.indexReads, hoccCellJ1]
  have hj2Writes : (stmtFx (k27Worker l) (k27PostJ[1]!) lib).writes gJ1 = {⟨.local cta1 l, ⟨"#warp_occurrence"⟩, 0⟩} := by
    simp [k27PostJ, WarpShuffle.advance, stmtFx, stepFx, Expr.stepWrites, hoccCellJ1]
  -- Step J3: `if head < 0 ... else last_head[0] = head`
  let gJ3 : Expr.Frame := ⟨σFinal, gJ1.names, gJ.fixed, none⟩
  have hcondJ3 : Expr.eval gJ2 (.binary .lt (.ident `head) (.integer 0)) = .ok (.boolean Bool.false) := by
    have hhd : Expr.eval gJ2 (.ident `head) = .ok (.integer 42) := by
      rw [Expr.eval]; simp [gJ2, gJ1, List.lookup, Pure.pure, Except.pure]
    have h0 : Expr.eval gJ2 (.integer 0) = .ok (.integer 0) := by
      rw [Expr.eval]; simp [Bind.bind, Except.bind, Pure.pure, Except.pure]
    rw [Expr.eval]; simp only [hhd, h0, show gJ2.floats = none from rfl, Bind.bind, Except.bind]
    · decide
    · intro h; cases h
    · intro h; cases h
  have hluLHJ2 : gJ2.names.lookup `last_head = some (.region (localScalarReg l "last_head")) := by
    simp [gJ2, gJ1, List.lookup, show (`last_head == `head) = Bool.false by decide, hluLHJ]
  have hlhCellJ2 : Expr.indexCell gJ2 `last_head [.atIndex (.integer 0)] = {⟨.local cta1 l, ⟨"last_head"⟩, 0⟩} := by
    have h0 : Expr.eval gJ2 (.integer 0) = .ok (.integer 0) := by
      rw [Expr.eval]; simp [Bind.bind, Except.bind, Pure.pure, Except.pure]
    have hsub : Expr.subscripts gJ2 [.atIndex (.integer 0)] = .ok [.point 0] := by
      simp [Expr.subscripts, h0, Expr.integer, Bind.bind, Except.bind, Pure.pure, Except.pure]
    have hsel : (localScalarReg l "last_head").select [.point 0] =
        .ok ⟨⟨.local cta1 l, ⟨"last_head"⟩, 0⟩, [], .int, Bool.false⟩ := by
      simp [localScalarReg, Expr.Region.select, Expr.denseAxes, Bind.bind, Except.bind, Pure.pure, Except.pure]
    simp [Expr.indexCell, Expr.lookupView, hluLHJ2, hsub, hsel, Bind.bind, Except.bind]
  have hj3Run : (stmtFx (k27Worker l) (k27PostJ[2]!) lib).run gJ2 = .ok gJ3 := by
    have h0 : Expr.eval gJ2 (.integer 0) = .ok (.integer 0) := by
      rw [Expr.eval]; simp [Bind.bind, Except.bind, Pure.pure, Except.pure]
    have hsub : Expr.subscripts gJ2 [.atIndex (.integer 0)] = .ok [.point 0] := by
      simp [Expr.subscripts, h0, Expr.integer, Bind.bind, Except.bind, Pure.pure, Except.pure]
    have hsel : (localScalarReg l "last_head").select [.point 0] =
        .ok ⟨⟨.local cta1 l, ⟨"last_head"⟩, 0⟩, [], .int, Bool.false⟩ := by
      simp [localScalarReg, Expr.Region.select, Expr.denseAxes, Bind.bind, Except.bind, Pure.pure, Except.pure]
    have hhd : Expr.eval gJ2 (.ident `head) = .ok (.integer 42) := by
      rw [Expr.eval]; simp [gJ2, gJ1, List.lookup, Pure.pure, Except.pure]
    have hNar42 : Expr.narrow 42 = 42 := by decide
    simp only [k27PostJ, List.getElem!_eq_getElem?_getD, List.getElem?_cons_succ, List.getElem?_cons_zero,
      Option.getD_some, stmtFx, Fx.cond, hcondJ3, Bind.bind, Except.bind,
      Bool.false_eq_true, ↓reduceIte, stmtsFx, Fx.seq, Fx.ok, stepFx, Expr.step, hhd,
      Expr.assign, Expr.lookupView, hluLHJ2, hsub, hsel, List.isEmpty_nil, hNar42, Pure.pure, Except.pure]
    rfl
  have hj3Reads : (stmtFx (k27Worker l) (k27PostJ[2]!) lib).reads gJ2 = ∅ := by
    simp only [k27PostJ, List.getElem!_eq_getElem?_getD, List.getElem?_cons_succ, List.getElem?_cons_zero,
      Option.getD_some, stmtFx, Fx.cond, hcondJ3, Bool.false_eq_true, ↓reduceIte,
      stmtsFx, Fx.seq, Fx.ok, stepFx, Expr.stepReads, Expr.evalReads, Expr.indexReads, Set.empty_union]
    split <;> rfl
  have hj3Writes : (stmtFx (k27Worker l) (k27PostJ[2]!) lib).writes gJ2 = {⟨.local cta1 l, ⟨"last_head"⟩, 0⟩} := by
    simp only [k27PostJ, List.getElem!_eq_getElem?_getD, List.getElem?_cons_succ, List.getElem?_cons_zero,
      Option.getD_some, stmtFx, Fx.cond, hcondJ3, Bool.false_eq_true, ↓reduceIte,
      stmtsFx, Fx.seq, Fx.ok, stepFx, Expr.stepWrites, hlhCellJ2]
    split <;> simp
  -- Combine `stmtsFx k27PostJ`
  have hpostJRun : (stmtsFx (k27Worker l) k27PostJ lib).run gJ = .ok gJ3 := by
    have e1 := hj1Run; have e2 := hj2Run; have e3 := hj3Run
    simp only [k27PostJ, List.getElem!_eq_getElem?_getD, List.getElem?_cons_zero, List.getElem?_cons_succ,
      Option.getD_some] at e1 e2 e3
    simp only [k27PostJ, stmtsFx, Fx.seq, Fx.ok, Bind.bind, Except.bind, e1, e2, e3]
  have hfixJ : g1.fixed.contains `j = Bool.false := by
    simp [g1, fEnt, Unroll.enter, f0, Cursor.frame, k27PostWaitCursor, k27PreFixed, k27InitFixed,
      sharedBindings, k27M1Consts]; decide
  have hunitJ := stmtFx_unit0_step (k27Worker l) lib `j k27PostJ g1 gJ3 hfixJ hpostJRun
  -- Step postLoopBranch in `{ g1 with memory := σFinal }`
  let g2 : Expr.Frame := ⟨σFinal, g1.names, g1.fixed, none⟩
  have hluCh2 : g2.names.lookup `current_head = some (.region (localScalarReg l "current_head")) := by
    simp [g2, g1, List.lookup, show (`current_head == `expected_head) = Bool.false by decide]
  have hchCell2 : Expr.indexCell g2 `current_head [.atIndex (.integer 0)] = {⟨.local cta1 l, ⟨"current_head"⟩, 0⟩} := by
    have h0 : Expr.eval g2 (.integer 0) = .ok (.integer 0) := by
      rw [Expr.eval]; simp [Bind.bind, Except.bind, Pure.pure, Except.pure]
    have hsub : Expr.subscripts g2 [.atIndex (.integer 0)] = .ok [.point 0] := by
      simp [Expr.subscripts, h0, Expr.integer, Bind.bind, Except.bind, Pure.pure, Except.pure]
    have hsel : (localScalarReg l "current_head").select [.point 0] =
        .ok ⟨⟨.local cta1 l, ⟨"current_head"⟩, 0⟩, [], .int, Bool.false⟩ := by
      simp [localScalarReg, Expr.Region.select, Expr.denseAxes, Bind.bind, Except.bind, Pure.pure, Except.pure]
    simp [Expr.indexCell, Expr.lookupView, hluCh2, hsub, hsel, Bind.bind, Except.bind]
  have hchVal2 : (σFinal.cell ⟨.local cta1 l, ⟨"current_head"⟩, 0⟩).readAs .int =
      some (if l = 0 then 42 else -1) := by
    have hne1 : (⟨.local cta1 l, ⟨"current_head"⟩, 0⟩ : Addr) ≠ ⟨.local cta1 l, ⟨"last_head"⟩, 0⟩ := by
      intro h; have := congrArg (fun a => a.region.name) h; simp at this
    have hne2 : (⟨.local cta1 l, ⟨"current_head"⟩, 0⟩ : Addr) ≠ ⟨.local cta1 l, ⟨"#warp_occurrence"⟩, 0⟩ := by
      intro h; have := congrArg (fun a => a.region.name) h; simp at this
    simp [σFinal, DistState.putCell, Function.update, hne1, hne2, hCh]
  have hchEval2 : Expr.eval g2 (.index `current_head [.atIndex (.integer 0)]) =
      .ok (.integer (if l = 0 then 42 else -1)) := by
    have h0 : Expr.eval g2 (.integer 0) = .ok (.integer 0) := by
      rw [Expr.eval]; simp [Bind.bind, Except.bind, Pure.pure, Except.pure]
    have hsub : Expr.subscripts g2 [.atIndex (.integer 0)] = .ok [.point 0] := by
      simp [Expr.subscripts, h0, Expr.integer, Bind.bind, Except.bind, Pure.pure, Except.pure]
    have hsel : (localScalarReg l "current_head").select [.point 0] =
        .ok ⟨⟨.local cta1 l, ⟨"current_head"⟩, 0⟩, [], .int, Bool.false⟩ := by
      simp [localScalarReg, Expr.Region.select, Expr.denseAxes, Bind.bind, Except.bind, Pure.pure, Except.pure]
    rw [Expr.eval]
    simp only [Expr.lookupView, hluCh2, hsub, hsel, Expr.read, List.isEmpty_nil, ↓reduceIte,
      g2, hchVal2, Bool.false_eq_true, Expr.narrow, Bind.bind, Except.bind, Pure.pure, Except.pure]
    split <;> rfl
  have hpostCond : Expr.eval g2 (.binary .and
      (.binary .lt (.index `current_head [.atIndex (.integer 0)]) (.integer 0))
      (.binary .ge (.ident `token_idx) (.ident `token_start_idx))) = .ok (.boolean Bool.false) := by
    have h0 : Expr.eval g2 (.integer 0) = .ok (.integer 0) := by
      rw [Expr.eval]; simp [Bind.bind, Except.bind, Pure.pure, Except.pure]
    by_cases hl0 : l = 0
    · have hlt : Expr.eval g2 (.binary .lt (.index `current_head [.atIndex (.integer 0)]) (.integer 0)) =
          .ok (.boolean Bool.false) := by
        rw [Expr.eval]; simp only [hchEval2, hl0, ↓reduceIte, h0, show g2.floats = none from rfl, Bind.bind, Except.bind]
        · decide
        · intro h; cases h
        · intro h; cases h
      rw [Expr.eval]; simp [hlt, Expr.boolean, Bind.bind, Except.bind, Pure.pure, Except.pure]
    · have hlt : Expr.eval g2 (.binary .lt (.index `current_head [.atIndex (.integer 0)]) (.integer 0)) =
          .ok (.boolean Bool.true) := by
        rw [Expr.eval]; simp only [hchEval2, hl0, ↓reduceIte, h0, show g2.floats = none from rfl, Bind.bind, Except.bind]
        · decide
        · intro h; cases h
        · intro h; cases h
      have hge : Expr.eval g2 (.binary .ge (.ident `token_idx) (.ident `token_start_idx)) =
          .ok (.boolean Bool.false) := by
        have htok : Expr.eval g2 (.ident `token_idx) = .ok (.integer (-(l : Int))) := by
          rw [Expr.eval]; simp [g2, g1, List.lookup,
            show (`token_idx == `expected_head) = Bool.false by decide,
            show (`token_idx == `current_head) = Bool.false by decide,
            Pure.pure, Except.pure]
        have hst : Expr.eval g2 (.ident `token_start_idx) = .ok (.integer 0) := by
          have hne : ∀ k ∈ [`expected_head, `current_head, `token_idx, `token_idx_tail,
              WarpSyncCut.phaseName, `last_head, `token_end_idx], (`token_start_idx == k) = Bool.false := by decide
          rw [Expr.eval]; simp [g2, g1, fEnt, Unroll.enter, f0, Cursor.frame, k27PostWaitCursor, k27PreNames,
            List.lookup, hne `expected_head (by simp), hne `current_head (by simp), hne `token_idx (by simp),
            hne `token_idx_tail (by simp), hne WarpSyncCut.phaseName (by simp), hne `last_head (by simp),
            hne `token_end_idx (by simp), Pure.pure, Except.pure]
        have hbin : Expr.binary none .ge (.integer (-(l : Int))) (.integer 0) = .ok (.boolean Bool.false) := by
          have h : ∀ k : Fin 32, k.1 ≠ 0 → Expr.binary none .ge (.integer (-(k.1 : Int))) (.integer 0) = .ok (.boolean Bool.false) := by
            intro k hk; fin_cases k
            · exact absurd rfl hk
            all_goals rfl
          exact h ⟨l, hl⟩ hl0
        rw [Expr.eval]; simp only [htok, hst, show g2.floats = none from rfl, Bind.bind, Except.bind]
        · exact hbin
        · intro h; cases h
        · intro h; cases h
      rw [Expr.eval]; simp [hlt, hge, Expr.boolean, Bind.bind, Except.bind, Pure.pure, Except.pure]
  have hbrRun : (stmtFx (k27Worker l) k27PostLoopBranch lib).run g2 = .ok g2 := by
    simp [k27PostLoopBranch, stmtFx, Fx.cond, hpostCond, stmtsFx, Fx.ok, Bind.bind, Except.bind]
  have hbrReads : (stmtFx (k27Worker l) k27PostLoopBranch lib).reads g2 = {⟨.local cta1 l, ⟨"current_head"⟩, 0⟩} := by
    simp [k27PostLoopBranch, stmtFx, Fx.cond, hpostCond, stmtsFx, Fx.ok, Expr.evalReads, Expr.indexReads, hchCell2]
  have hbrWrites : (stmtFx (k27Worker l) k27PostLoopBranch lib).writes g2 = ∅ := by
    simp [k27PostLoopBranch, stmtFx, Fx.cond, hpostCond, stmtsFx, Fx.ok]
  -- Combine outer `unit token_idx_tail 0`
  have happ := stmtsFx_append (k27Worker l) lib (k27Rb1 l) [Unroll.unit `j 0 k27PostJ, k27PostLoopBranch] fEnt g1 hrb1.1
  have houterBodyRun : (stmtsFx (k27Worker l)
      (k27Rb1 l ++ [Unroll.unit `j 0 k27PostJ, k27PostLoopBranch]) lib).run fEnt = .ok g2 := by
    rw [happ.1]
    simp only [stmtsFx, Fx.seq, Fx.ok, Bind.bind, Except.bind, hunitJ.1]
    have hbr' : (stmtFx (k27Worker l) k27PostLoopBranch lib).run
        { memory := gJ3.memory, names := g1.names, fixed := g1.fixed, floats := g1.floats } = .ok g2 := hbrRun
    rw [hbr']
  have hfixOuter : f0.fixed.contains `token_idx_tail = Bool.false := by
    simp [f0, Cursor.frame, k27PostWaitCursor, k27PreFixed, k27InitFixed, sharedBindings, k27M1Consts]; decide
  have hunitOuter := stmtFx_unit0_step (k27Worker l) lib `token_idx_tail
    (k27Rb1 l ++ [Unroll.unit `j 0 k27PostJ, k27PostLoopBranch]) f0 g2 hfixOuter houterBodyRun
  have hnoUInner : Unroll.unitHead? [] (Unroll.unit `j 0 k27PostJ) = none := by
    rw [Unroll.unit, Unroll.unitHead?]
    simp only [k27PostJ, List.dropWhile]
    have hnr : Unroll.replayable (Statement.assign (Place.variable `head)
      (Value.index WarpShuffle.exchangeName
        [Index.atIndex (Value.integer 0), Index.atIndex (Value.integer 0),
         Index.atIndex (WarpShuffle.occurrence 0),
         Index.atIndex (Value.binary Binary.mod (Value.ident `j) (Value.integer 32))])) = Bool.false := rfl
    rw [hnr]
    simp [Cursor.site, Unroll.unitHead?]
  have hnoUOuter : Unroll.unitHead? [] (Unroll.unit `token_idx_tail 0
      (k27Rb1 l ++ [Unroll.unit `j 0 k27PostJ, k27PostLoopBranch])) = none := by
    have htok : Unroll.replayable (.assign (.variable `token_idx) (k27TokLit l)) = Bool.true := by
      cases l <;> rfl
    have hall1 : Unroll.replayable (.assign (.variable `current_head) (.call `T.alloc_var [])) = Bool.true := rfl
    have hall2 : Unroll.replayable (.assign (.variable `expected_head) (.call `T.alloc_var [])) = Bool.true := rfl
    have hnoU : Unroll.replayable (Unroll.unit `j 0 k27PostJ) = Bool.false := rfl
    have hnsJ : Cursor.site [] (Unroll.unit `j 0 k27PostJ) = Bool.false := rfl
    rw [Unroll.unit, Unroll.unitHead?]
    simp only [k27Rb1, List.cons_append, List.nil_append, List.dropWhile, List.takeWhile]
    rw [htok, hall1, hall2, hnoU]
    simp [hnsJ, hnoUInner]
  have hnoStop : Unroll.stop [] (Unroll.unit `token_idx_tail 0
      (k27Rb1 l ++ [Unroll.unit `j 0 k27PostJ, k27PostLoopBranch])) = Bool.false := by
    rw [Unroll.stop, hnoUOuter]; rfl
  have hnoStopInner : Unroll.stop [] (Unroll.unit `j 0 k27PostJ) = Bool.false := by
    rw [Unroll.stop, hnoUInner]; rfl
  have hstopNonLoop : ∀ s, (∀ a b c d, s ≠ .loop a b c d) → Cursor.site [] s = Bool.false →
      Unroll.stop [] s = Bool.false := by
    intro s hnl hns
    rw [Unroll.stop, hns, Bool.false_or]
    cases s <;> first | exact absurd rfl (hnl _ _ _ _) | simp [Unroll.unitHead?]
  have hnoTokStop : Unroll.stop [] (.assign (.variable `token_idx) (k27TokLit l)) = Bool.false :=
    hstopNonLoop _ (by intro _ _ _ _ h; cases h) (by cases l <;> rfl)
  have hnoTokAnyCtrl : Macro.anyNested (fun s => Unroll.stop [] s || CursorWhile.isLoopCtrl s)
      (.assign (.variable `token_idx) (k27TokLit l)) = Bool.false := by
    change (Unroll.stop [] (.assign (.variable `token_idx) (k27TokLit l)) || CursorWhile.isLoopCtrl _) = Bool.false
    rw [hnoTokStop]; rfl
  have hnoTokAnyStop : Macro.anyNested (Unroll.stop [])
      (.assign (.variable `token_idx) (k27TokLit l)) = Bool.false := hnoTokStop
  have hnoPostJCtrl : Macro.anyNestedList (fun s => Unroll.stop [] s || CursorWhile.isLoopCtrl s) k27PostJ = Bool.false := by
    simp [k27PostJ, WarpShuffle.advance, Macro.anyNestedList, Macro.anyNested, Unroll.stop, Cursor.site, Unroll.unitHead?, CursorWhile.isLoopCtrl]
  have hnoPostJStop : Macro.anyNestedList (Unroll.stop []) k27PostJ = Bool.false := by
    simp [k27PostJ, WarpShuffle.advance, Macro.anyNestedList, Macro.anyNested, Unroll.stop, Cursor.site, Unroll.unitHead?]
  have hnoBrCtrl : Macro.anyNested (fun s => Unroll.stop [] s || CursorWhile.isLoopCtrl s) k27PostLoopBranch = Bool.false := by
    simp [k27PostLoopBranch, Macro.anyNestedList, Macro.anyNested, Unroll.stop, Cursor.site, Unroll.unitHead?, CursorWhile.isLoopCtrl]
  have hnoBrStop : Macro.anyNested (Unroll.stop []) k27PostLoopBranch = Bool.false := by
    simp [k27PostLoopBranch, Macro.anyNestedList, Macro.anyNested, Unroll.stop, Cursor.site, Unroll.unitHead?]
  have hnoAll1Ctrl : Macro.anyNested (fun s => Unroll.stop [] s || CursorWhile.isLoopCtrl s)
      (.assign (.variable `current_head) (.call `T.alloc_var [])) = Bool.false := by
    simp [Macro.anyNested, Unroll.stop, Cursor.site, Unroll.unitHead?, CursorWhile.isLoopCtrl]
  have hnoAll2Ctrl : Macro.anyNested (fun s => Unroll.stop [] s || CursorWhile.isLoopCtrl s)
      (.assign (.variable `expected_head) (.call `T.alloc_var [])) = Bool.false := by
    simp [Macro.anyNested, Unroll.stop, Cursor.site, Unroll.unitHead?, CursorWhile.isLoopCtrl]
  have hnoAll1Stop : Macro.anyNested (Unroll.stop [])
      (.assign (.variable `current_head) (.call `T.alloc_var [])) = Bool.false := by
    simp [Macro.anyNested, Unroll.stop, Cursor.site, Unroll.unitHead?]
  have hnoAll2Stop : Macro.anyNested (Unroll.stop [])
      (.assign (.variable `expected_head) (.call `T.alloc_var [])) = Bool.false := by
    simp [Macro.anyNested, Unroll.stop, Cursor.site, Unroll.unitHead?]
  have hnoCtrl : CursorWhile.hasStopOrCtrl []
      [Unroll.unit `token_idx_tail 0 (k27Rb1 l ++ [Unroll.unit `j 0 k27PostJ, k27PostLoopBranch])] = Bool.false := by
    have h1 : Macro.anyNested (fun s => Unroll.stop [] s || CursorWhile.isLoopCtrl s)
        (Unroll.unit `j 0 k27PostJ) = Bool.false := by
      have hsi := hnoStopInner
      unfold Unroll.unit at hsi ⊢
      rw [Macro.anyNested]
      have hlc : CursorWhile.isLoopCtrl (Statement.loop [`j] `T.serial [Argument.pos (Value.integer 0), Argument.pos (Value.integer (0 + 1))] k27PostJ) = Bool.false := rfl
      simp only [hsi, hlc, Bool.false_or]
      exact hnoPostJCtrl
    simp only [CursorWhile.hasStopOrCtrl, Macro.anyNestedList, Bool.or_false]
    have hso := hnoStop
    unfold Unroll.unit at hso h1 ⊢
    rw [Macro.anyNested]
    have hlcO : CursorWhile.isLoopCtrl (Statement.loop [`token_idx_tail] `T.serial
        [Argument.pos (Value.integer 0), Argument.pos (Value.integer (0 + 1))]
        (k27Rb1 l ++ [Statement.loop [`j] `T.serial [Argument.pos (Value.integer 0), Argument.pos (Value.integer (0 + 1))] k27PostJ, k27PostLoopBranch])) = Bool.false := rfl
    simp only [hso, hlcO, Bool.false_or]
    simp only [k27Rb1, List.cons_append, List.nil_append, Macro.anyNestedList]
    rw [hnoTokAnyCtrl, hnoAll1Ctrl, hnoAll2Ctrl, h1, hnoBrCtrl]; rfl
  have hnoDyn : Unroll.dynamicCells? (Unroll.threadScalarCells (k27Worker l).allocs) []
      (Unroll.unit `token_idx_tail 0 (k27Rb1 l ++ [Unroll.unit `j 0 k27PostJ, k27PostLoopBranch])) = none := by
    have h1 : Macro.anyNested (Unroll.stop []) (Unroll.unit `j 0 k27PostJ) = Bool.false := by
      have hsi := hnoStopInner
      unfold Unroll.unit at hsi ⊢
      rw [Macro.anyNested]
      simp only [hsi, Bool.false_or]
      exact hnoPostJStop
    have hnoAny : Macro.anyNestedList (Unroll.stop [])
        (k27Rb1 l ++ [Unroll.unit `j 0 k27PostJ, k27PostLoopBranch]) = Bool.false := by
      simp only [k27Rb1, List.cons_append, List.nil_append, Macro.anyNestedList]
      rw [hnoTokAnyStop, hnoAll1Stop, hnoAll2Stop, h1, hnoBrStop]; rfl
    unfold Unroll.dynamicCells? Unroll.unit
    dsimp only [Unroll.unit] at hnoAny
    simp only [hnoAny, Bool.false_and, Bool.false_eq_true, ↓reduceIte]
    split
    · split <;> rfl
    · rfl
  have hcutEmpty : cutInWithPhase {} (k27Worker l) layout (Nested.resume (k27PostWaitCursor l) [])
      { f0 with memory := σFinal } = .ok .finish := by
    rw [cutInWithPhase]
    simp [Nested.resume, UnifiedLaunch.cutAfterWith, Cursor.rest, k27PostWaitCursor]
  have hchkEmpty : checkWithPhase {} (k27Worker l) layout (k27PostWaitCursor l) [] { f0 with memory := σFinal } = .ok () := by
    simp [checkWithPhase, hcutEmpty]
  have hwalk : (walkWithPhase {} (k27Worker l) layout fuel (k27PostWaitCursor l) lib).run f0 =
      .ok ({ f0 with memory := σFinal }, []) := by
    simp only [walkWithPhase, k27PostWaitCursor, k27PostWaitTodo, Unroll.unit, LocalWord.writeback,
      Walk.seq, Fx.ok, CursorWhile.walkL, CursorWhile.walkLWith, CursorWhile.walkSWith,
      bind, Except.bind, List.append_nil]
    have hs' := hnoStop; have hd' := hnoDyn; have hc' := hnoCtrl
    dsimp only [Unroll.unit] at hs' hd' hc'
    simp only [hs', hd', hc', Bool.false_eq_true, ↓reduceIte, Walk.fx]
    have hu' := hunitOuter.1
    dsimp only [Unroll.unit] at hu'
    rw [hu']
    change (Walk.leaf (checkWithPhase {} (k27Worker l) layout (k27PostWaitCursor l) []) []).run { f0 with memory := σFinal } = _
    simp [Walk.leaf, hchkEmpty]
  have hpostJReads : ∀ p ∈ (stmtsFx (k27Worker l) k27PostJ lib).reads gJ,
      p.space = .local cta1 l ∨ p = k27ExAddr 0 := by
    intro p hp
    have e1 := hj1Run; have e2 := hj2Run; have e3 := hj3Run
    have r1 := hj1Reads; have r2 := hj2Reads; have r3 := hj3Reads
    simp only [k27PostJ, List.getElem!_eq_getElem?_getD, List.getElem?_cons_zero, List.getElem?_cons_succ,
      Option.getD_some] at e1 e2 e3 r1 r2 r3
    simp only [k27PostJ, stmtsFx, Fx.seq, Fx.ok, e1, e2, e3, r2, r3, Set.union_empty,
      Set.mem_union, Set.mem_singleton_iff] at hp
    rcases hp with h1 | rfl
    · have h1' : p ∈ ({⟨.local cta1 l, ⟨"#warp_occurrence"⟩, 0⟩, k27ExAddr 0} : Set Addr) := by
        rw [← r1]; exact h1
      simp only [Set.mem_insert_iff, Set.mem_singleton_iff] at h1'
      rcases h1' with rfl | rfl
      · exact Or.inl rfl
      · exact Or.inr rfl
    · exact Or.inl rfl
  have hpostJReadsEx0 : k27ExAddr 0 ∈ (stmtsFx (k27Worker l) k27PostJ lib).reads gJ := by
    have e1 := hj1Run; have e2 := hj2Run; have e3 := hj3Run
    have r1 := hj1Reads
    simp only [k27PostJ, List.getElem!_eq_getElem?_getD, List.getElem?_cons_zero, List.getElem?_cons_succ,
      Option.getD_some] at e1 e2 e3 r1
    simp only [k27PostJ, stmtsFx, Fx.seq, Fx.ok, e1, e2, e3, r1, Set.mem_union, Set.mem_insert_iff,
      Set.mem_singleton_iff]
    exact Or.inl (Or.inr trivial)
  have hpostJWrites : ∀ p ∈ (stmtsFx (k27Worker l) k27PostJ lib).writes gJ,
      p.space = .local cta1 l := by
    intro p hp
    have e1 := hj1Run; have e2 := hj2Run; have e3 := hj3Run
    have w1 := hj1Writes; have w2 := hj2Writes; have w3 := hj3Writes
    simp only [k27PostJ, List.getElem!_eq_getElem?_getD, List.getElem?_cons_zero, List.getElem?_cons_succ,
      Option.getD_some] at e1 e2 e3 w1 w2 w3
    simp only [k27PostJ, stmtsFx, Fx.seq, Fx.ok, e1, e2, e3, w1, w2, w3, Set.empty_union, Set.union_empty,
      Set.mem_union, Set.mem_singleton_iff] at hp
    rcases hp with rfl | rfl <;> rfl
  refine ⟨programWithPhase_segment_run_of_walk hwalk, ?_, ?_, ?_,
    programWithPhase_next_finish_of_walk rfl hwalk⟩
  · intro p hp
    change p ∈ (walkWithPhase {} (k27Worker l) layout fuel (k27PostWaitCursor l) lib).reads f0 at hp
    simp only [walkWithPhase, k27PostWaitCursor, k27PostWaitTodo, Unroll.unit, LocalWord.writeback,
      Walk.seq, Walk.fx, Fx.seq, Fx.ok, CursorWhile.walkL, CursorWhile.walkLWith, CursorWhile.walkSWith,
      List.append_nil, Set.empty_union] at hp
    have hs' := hnoStop; have hd' := hnoDyn; have hc' := hnoCtrl
    dsimp only [Unroll.unit] at hs' hd' hc'
    simp only [hs', hd', hc', Bool.false_eq_true, ↓reduceIte] at hp
    have hu1 := hunitOuter.1; have hu2 := hunitOuter.2.1
    dsimp only [Unroll.unit] at hu1 hu2
    rw [hu1, hu2] at hp
    simp only [Walk.leaf, Fx.cond, Fx.ok, Set.mem_union] at hp
    rcases hp with hOuter | hLeaf
    · have happR := happ.2.1
      dsimp only [Unroll.unit, fEnt] at happR
      rw [happR, hrb1.2.1, Set.empty_union] at hOuter
      have huj1 := hunitJ.1; have huj2 := hunitJ.2.1
      dsimp only [Unroll.unit] at huj1 huj2
      have hbrRun' : (stmtFx (k27Worker l) k27PostLoopBranch lib).run
          { memory := gJ3.memory, names := g1.names, fixed := g1.fixed, floats := g1.floats } = .ok g2 := hbrRun
      have hbrReads' : (stmtFx (k27Worker l) k27PostLoopBranch lib).reads
          { memory := gJ3.memory, names := g1.names, fixed := g1.fixed, floats := g1.floats } =
          {⟨.local cta1 l, ⟨"current_head"⟩, 0⟩} := hbrReads
      simp only [stmtsFx, Fx.seq, Fx.ok, huj1, huj2, hbrRun', hbrReads',
        Set.union_empty, Set.mem_union, Set.mem_singleton_iff] at hOuter
      rcases hOuter with hJ | rfl
      · exact hpostJReads p hJ
      · exact Or.inl rfl
    · split at hLeaf <;> simp at hLeaf
  · change k27ExAddr 0 ∈ (walkWithPhase {} (k27Worker l) layout fuel (k27PostWaitCursor l) lib).reads f0
    simp only [walkWithPhase, k27PostWaitCursor, k27PostWaitTodo, Unroll.unit, LocalWord.writeback,
      Walk.seq, Walk.fx, Fx.seq, Fx.ok, CursorWhile.walkL, CursorWhile.walkLWith, CursorWhile.walkSWith,
      List.append_nil, Set.empty_union]
    have hs' := hnoStop; have hd' := hnoDyn; have hc' := hnoCtrl
    dsimp only [Unroll.unit] at hs' hd' hc'
    simp only [hs', hd', hc', Bool.false_eq_true, ↓reduceIte]
    have hu1 := hunitOuter.1; have hu2 := hunitOuter.2.1
    dsimp only [Unroll.unit] at hu1 hu2
    rw [hu1, hu2]
    refine Or.inl ?_
    have happR := happ.2.1
    dsimp only [Unroll.unit, fEnt] at happR
    rw [happR, hrb1.2.1, Set.empty_union]
    have huj1 := hunitJ.1; have huj2 := hunitJ.2.1
    dsimp only [Unroll.unit] at huj1 huj2
    simp only [stmtsFx, Fx.seq, Fx.ok, huj1, huj2, Set.mem_union]
    exact Or.inl hpostJReadsEx0
  · intro p hp
    change p ∈ (walkWithPhase {} (k27Worker l) layout fuel (k27PostWaitCursor l) lib).writes f0 at hp
    simp only [walkWithPhase, k27PostWaitCursor, k27PostWaitTodo, Unroll.unit, LocalWord.writeback,
      Walk.seq, Walk.fx, Fx.seq, Fx.ok, CursorWhile.walkL, CursorWhile.walkLWith, CursorWhile.walkSWith,
      List.append_nil, Set.empty_union] at hp
    have hs' := hnoStop; have hd' := hnoDyn; have hc' := hnoCtrl
    dsimp only [Unroll.unit] at hs' hd' hc'
    simp only [hs', hd', hc', Bool.false_eq_true, ↓reduceIte] at hp
    have hu1 := hunitOuter.1; have hu2 := hunitOuter.2.2
    dsimp only [Unroll.unit] at hu1 hu2
    rw [hu1, hu2] at hp
    simp only [Walk.leaf, Fx.cond, Fx.ok, Set.mem_union] at hp
    rcases hp with hOuter | hLeaf
    · have happW := happ.2.2
      dsimp only [Unroll.unit, fEnt] at happW
      rw [happW, hrb1.2.2, Set.empty_union] at hOuter
      have huj1 := hunitJ.1; have huj2 := hunitJ.2.2
      dsimp only [Unroll.unit] at huj1 huj2
      have hbrRun' : (stmtFx (k27Worker l) k27PostLoopBranch lib).run
          { memory := gJ3.memory, names := g1.names, fixed := g1.fixed, floats := g1.floats } = .ok g2 := hbrRun
      have hbrWrites' : (stmtFx (k27Worker l) k27PostLoopBranch lib).writes
          { memory := gJ3.memory, names := g1.names, fixed := g1.fixed, floats := g1.floats } = ∅ := hbrWrites
      simp only [stmtsFx, Fx.seq, Fx.ok, huj1, huj2, hbrRun', hbrWrites',
        Set.union_empty] at hOuter
      exact hpostJWrites p hOuter
    · split at hLeaf <;> simp at hLeaf


end K27FullB

namespace K27FullC

open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale
open VeriTile.TileLang.Scale.WarpShuffleShared

private def k27P := VeriTile.Bench.References.CachedNotifyCombinePatched.program
private def k27P' : Program := UnifiedLaunch.dropRankTensor k27P
private def bindersOf (p : Program) : List Name := match Alloc.parts p with | .ok pts => pts.binders | .error _ => [`bx]
private def k27M1Consts : List (Name × Expr.Scalar) :=
  [(`num_ranks, .integer 1), (`num_channels, .integer 1), (`num_recv_tokens, .integer 1)]
private def k27SendHeadAddr : Addr := ⟨.global 0, ⟨"send_head"⟩, 0⟩
private def sendHeadReg : Expr.Region :=
  ⟨k27SendHeadAddr, Expr.denseAxes [1, 1], .int, Bool.false⟩
private def k27M1Tensors : List (Name × Expr.Scalar) :=
  [(`send_head, .region sendHeadReg)]
private def mkArgs (T bx tx : Nat) (binders : List Name) (allocs : List Allocation := [])
    (tensors : List (Name × Expr.Scalar) := []) (consts : List (Name × Expr.Scalar) := []) : ScaleArgs :=
  { rank := 0, numRanks := 2, cta := ⟨0, [bx]⟩, grid := [2], binders := binders,
    threads := [T, 1, 1], threadCoord := [tx, 0, 0], tensors := tensors, allocs := allocs,
    consts := consts, support := Ops.supportConservative }
private def k27GenArgs (tx : Nat) : ScaleArgs := mkArgs 128 1 tx (bindersOf k27P') [] k27M1Tensors k27M1Consts
private def k27Allocs : Option (List Allocation) :=
  some [⟨`barrier_acq, .var (.string "int32") none⟩,
        ⟨`last_head, .var (.string "int32") none⟩,
        ⟨`current_head, .var (.string "int32") none⟩,
        ⟨`expected_head, .var (.string "int32") none⟩]
private def k27Worker (l : Nat) : Worker := (Nested.entry k27Allocs (k27GenArgs l)).worker
private def k27ExAddr (l : Nat) : Addr := sharedExchangeAddr cta1 1 WarpShuffle.occurrenceBound 0 0 0 l
private def localScalarReg (l : Nat) (nm : String) : Expr.Region :=
  ⟨⟨.local cta1 l, ⟨nm⟩, 0⟩, Expr.denseAxes [1], .int, Bool.false⟩

private def k27PostJ : List Statement :=
  [.assign (.variable `head)
     (.index WarpShuffle.exchangeName
       [.atIndex (.integer 0), .atIndex (.integer 0), .atIndex (WarpShuffle.occurrence 0),
        .atIndex (.binary .mod (.ident `j) (.integer 32))]),
   WarpShuffle.advance 0,
   .branch (.binary .lt (.ident `head) (.integer 0))
     [.branch (.binary .eq (.ident `lane_id) (.ident `j))
       [.assign (.index `expected_head [.atIndex (.integer 0)])
         (.binary .sub (.neg (.index `last_head [.atIndex (.integer 0)])) (.integer 1))] []]
     [.assign (.index `last_head [.atIndex (.integer 0)]) (.ident `head)]]

private def k27ForJBodyRew (l : Nat) : List Statement :=
  .assign (cellPlace 0 0 l) (.index `current_head [.atIndex (.integer 0)]) ::
  syncWarpStmt :: k27PostJ

private def k27ForJStmt (body : List Statement) : Statement :=
  .loop [`j] `T.serial
    [.pos (.call `T.min [.pos (.integer 32),
      .pos (.binary .add (.binary .sub (.ident `token_idx_tail) (.ident `token_start_idx)) (.integer 1))])]
    body

private def k27PostLoopBranch : Statement :=
  .branch (.binary .and
      (.binary .lt (.index `current_head [.atIndex (.integer 0)]) (.integer 0))
      (.binary .ge (.ident `token_idx) (.ident `token_start_idx)))
    [.assign (.index `send_head [.atIndex (.ident `token_idx), .atIndex (.ident `rank_id)])
      (.index `expected_head [.atIndex (.integer 0)])] []

private def k27LdStmt : Statement :=
  .invoke `T.ld [.pos (.index `send_head [.atIndex (.ident `token_idx), .atIndex (.ident `rank_id)]),
                 .pos (.index `current_head [.atIndex (.integer 0)]),
                 .keyword `nc (.boolean Bool.true)]

private def k27OuterBodyWith (forJBody : List Statement) : List Statement :=
  [.assign (.variable `token_idx) (.binary .sub (.ident `token_idx_tail) (.ident `lane_id)),
   .assign (.variable `current_head) (.call `T.alloc_var [.pos (.string "int32")]),
   .branch (.binary .ge (.ident `token_idx) (.ident `token_start_idx))
     [k27LdStmt]
     [.assign (.index `current_head [.atIndex (.integer 0)]) (.neg (.integer 1))],
   .assign (.variable `expected_head) (.call `T.alloc_var [.pos (.string "int32")]),
   .assign (.index `expected_head [.atIndex (.integer 0)]) (.integer 0),
   k27ForJStmt forJBody,
   k27PostLoopBranch]

private def k27OuterLoopWith (forJBody : List Statement) : Statement :=
  .loop [`token_idx_tail] `T.serial
    [.pos (.binary .sub (.ident `token_end_idx) (.integer 1)),
     .pos (.binary .sub (.ident `token_start_idx) (.integer 1)),
     .pos (.neg (.integer 32))]
    (k27OuterBodyWith forJBody)

private def k27TokLit (l : Nat) : Value :=
  if l = 0 then .integer 0 else .neg (.integer l)

private def k27Rb0 : List Statement :=
  [.assign (.variable `token_idx) (.integer 0),
   .assign (.variable `current_head) (.call `T.alloc_var [])]

private def k27Rb1 (l : Nat) : List Statement :=
  [.assign (.variable `token_idx) (k27TokLit l),
   .assign (.variable `current_head) (.call `T.alloc_var []),
   .assign (.variable `expected_head) (.call `T.alloc_var [])]

private def k27InitNames (l : Nat) : List (Name × Expr.Scalar) :=
  sharedBindings cta1 128 l 1 WarpShuffle.occurrenceBound ++
    [(SyncCut.threadsName, .integer 128), (`bx, .integer 1)] ++ k27M1Tensors ++ k27M1Consts

private def k27InitFixed (l : Nat) : List Name :=
  (sharedBindings cta1 128 l 1 WarpShuffle.occurrenceBound).map Prod.fst ++
    [SyncCut.threadsName, `send_head, `bx] ++ k27M1Consts.map Prod.fst

private def k27PreNames (l : Nat) : List (Name × Expr.Scalar) :=
  [(`last_head, .region (localScalarReg l "last_head")),
   (`token_end_idx, .integer 1),
   (`token_start_idx, .integer 0),
   (`tokens_per_channel, .integer 1),
   (`lane_id, .integer l),
   (`rank_id, .integer 0),
   (`channel_id, .integer 0),
   (`tx, .integer l)] ++ k27InitNames l

private def k27PreFixed (l : Nat) : List Name :=
  `last_head :: k27InitFixed l

private def k27PreMem (l : Nat) (σ : DistState) : DistState :=
  (σ.putCell ⟨.local cta1 l, ⟨"#warp_occurrence"⟩, 0⟩ (VeriTile.Triton.MemCell.of .int 0)).putCell
    ⟨.local cta1 l, ⟨"last_head"⟩, 0⟩ (VeriTile.Triton.MemCell.of .int 33554432)

private def k27PreFrame (l : Nat) (σ : DistState) : Expr.Frame :=
  ⟨k27PreMem l σ, k27PreNames l, k27PreFixed l, none⟩

private def k27AfterLdTail : List Statement :=
  [.assign (.variable `expected_head) (.call `T.alloc_var [.pos (.string "int32")]),
   .assign (.index `expected_head [.atIndex (.integer 0)]) (.integer 0),
   k27ForJStmt (k27ForJBodyRew 0),
   k27PostLoopBranch]

private def k27Lane0AfterLdTodo : List Statement :=
  [Unroll.unit `token_idx_tail 0
    (k27Rb0 ++ .assign (.index `current_head [.atIndex (.integer 0)]) (.integer 42) :: k27AfterLdTail)]

private def k27Lane0AfterLdCursor : Cursor :=
  { names := k27PreNames 0
    fixed := k27PreFixed 0
    floats := none
    pending := none
    todo := k27Lane0AfterLdTodo
    terminal := none
    signals := [] }

private def k27WaitTodo (l : Nat) : List Statement :=
  [Unroll.unit `token_idx_tail 0 (k27Rb1 l ++ [Unroll.unit `j 0 (syncWarpStmt :: k27PostJ), k27PostLoopBranch])]

private def k27WaitCursor (l : Nat) : Cursor :=
  { names := (WarpSyncCut.phaseName, .integer 1) :: k27PreNames l
    fixed := k27PreFixed l
    floats := none
    pending := none
    todo := k27WaitTodo l
    terminal := none
    signals := [] }

private theorem k27Worker_agent (l : Nat) (hl : l < 32) :
    (k27Worker l).agent = .thread cta1 0 l := by
  have hdiv : l / 32 = 0 := Nat.div_eq_of_lt hl
  simp only [k27Worker, Nested.entry, k27Allocs, k27GenArgs, mkArgs, ScaleArgs.worker,
    ScaleArgs.execContext, Worker.agent, ScaleArgs.warpIdx, ScaleArgs.linearThreadIdx,
    cta1, warpSize, Nat.mul_zero, Nat.add_zero, hdiv]

private theorem walkL_assign_step (ctx : Worker) (chk : List Statement → Expr.Frame → Except String Unit)
    (lib : Ops.Library) (fuel : Nat) {p : Place} {v : Value} {ss after : List Statement} {K : Walk}
    {f f' : Expr.Frame}
    (hns : Cursor.site [] (.assign p v) = Bool.false)
    (hrun : (stmtFx ctx (.assign p v) lib).run f = .ok f') :
    (CursorWhile.walkL ctx [] chk lib fuel none none (.assign p v :: ss) after K).run f =
      (CursorWhile.walkL ctx [] chk lib fuel none none ss after K).run f' ∧
    (CursorWhile.walkL ctx [] chk lib fuel none none (.assign p v :: ss) after K).reads f =
      (stmtFx ctx (.assign p v) lib).reads f ∪ (CursorWhile.walkL ctx [] chk lib fuel none none ss after K).reads f' ∧
    (CursorWhile.walkL ctx [] chk lib fuel none none (.assign p v :: ss) after K).writes f =
      (stmtFx ctx (.assign p v) lib).writes f ∪ (CursorWhile.walkL ctx [] chk lib fuel none none ss after K).writes f' := by
  have hstop : Unroll.stop [] (.assign p v) = Bool.false := by
    simp [Unroll.stop, hns, Unroll.unitHead?]
  have hctrl : CursorWhile.hasStopOrCtrl [] [.assign p v] = Bool.false := by
    simp [CursorWhile.hasStopOrCtrl, Macro.anyNestedList, Macro.anyNested, Unroll.stop,
      hns, Unroll.unitHead?, CursorWhile.isLoopCtrl]
  simp [CursorWhile.walkL, CursorWhile.walkLWith, CursorWhile.walkSWith,
    hstop, hctrl, Walk.seq, Walk.fx, Fx.seq, Bind.bind, Except.bind, hrun]

private theorem alloc_local_int32_step (l : Nat) (f : Expr.Frame) (lib : Ops.Library)
    (nm : Name) (s : String) (hsto : (k27Worker l).storage nm = s)
    (hfind : (k27Worker l).allocs.find? (·.name == nm) = some ⟨nm, .var (.string "int32") none⟩) :
    (stmtFx (k27Worker l) (.assign (.variable nm) (.call `T.alloc_var [.pos (.string "int32")])) lib).run f =
      .ok { f with names := (nm, .region (localScalarReg l s)) :: f.names, fixed := nm :: f.fixed } ∧
    (stmtFx (k27Worker l) (.assign (.variable nm) (.call `T.alloc_var [.pos (.string "int32")])) lib).reads f = ∅ ∧
    (stmtFx (k27Worker l) (.assign (.variable nm) (.call `T.alloc_var [.pos (.string "int32")])) lib).writes f = ∅ := by
  have htid : (k27Worker l).tid = some l := by
    simp [k27Worker, Nested.entry, k27Allocs, k27GenArgs, mkArgs, ScaleArgs.worker, ScaleArgs.execContext,
      Worker.tid, ScaleArgs.linearThreadIdx]
  have hcta : (k27Worker l).cta = cta1 := rfl
  refine ⟨?_, ?_, ?_⟩
  · simp only [stmtFx, hfind, allocFx, Exec.allocate, htid, hcta, hsto,
      localScalarReg, Exec.region, Expr.denseAxes,
      List.mapM, List.mapM.loop, Bind.bind, Except.bind, Pure.pure, Except.pure,
      Option.isSome, Option.getD]
    rfl
  · simp [stmtFx, hfind, allocFx]
  · simp [stmtFx, hfind, allocFx]

private theorem alloc_empty_step (l : Nat) (f : Expr.Frame) (lib : Ops.Library)
    (nm : Name) (s : String) (hsto : (k27Worker l).storage nm = s)
    (hfind : (k27Worker l).allocs.find? (·.name == nm) = some ⟨nm, .var (.string "int32") none⟩) :
    (stmtFx (k27Worker l) (.assign (.variable nm) (.call `T.alloc_var [])) lib).run f =
      .ok { f with names := (nm, .region (localScalarReg l s)) :: f.names, fixed := nm :: f.fixed } ∧
    (stmtFx (k27Worker l) (.assign (.variable nm) (.call `T.alloc_var [])) lib).reads f = ∅ ∧
    (stmtFx (k27Worker l) (.assign (.variable nm) (.call `T.alloc_var [])) lib).writes f = ∅ := by
  have htid : (k27Worker l).tid = some l := by
    simp [k27Worker, Nested.entry, k27Allocs, k27GenArgs, mkArgs, ScaleArgs.worker, ScaleArgs.execContext,
      Worker.tid, ScaleArgs.linearThreadIdx]
  have hcta : (k27Worker l).cta = cta1 := rfl
  refine ⟨?_, ?_, ?_⟩
  · simp only [stmtFx, hfind, allocFx, Exec.allocate, htid, hcta, hsto,
      localScalarReg, Exec.region, Expr.denseAxes,
      List.mapM, List.mapM.loop, Bind.bind, Except.bind, Pure.pure, Except.pure,
      Option.isSome, Option.getD]
    rfl
  · simp [stmtFx, hfind, allocFx]
  · simp [stmtFx, hfind, allocFx]

open private Expr.lookupView Expr.assign Expr.integer from VeriTile.TileLang.DSL.Expr in
private theorem assign_local0_int_step (ctx : Worker) (lib : Ops.Library) (f : Expr.Frame)
    (nm : Name) (addr : Addr) (val : Value) (z : Int)
    (hlu : f.names.lookup nm = some (.region ⟨addr, Expr.denseAxes [1], .int, Bool.false⟩))
    (heval : Expr.eval f val = .ok (.integer z))
    (hreads : Expr.evalReads f val = ∅) :
    (stmtFx ctx (.assign (.index nm [.atIndex (.integer 0)]) val) lib).run f =
      .ok { f with memory := f.memory.putCell addr (VeriTile.Triton.MemCell.of .int (Int32.ofInt z).toInt) } ∧
    (stmtFx ctx (.assign (.index nm [.atIndex (.integer 0)]) val) lib).reads f = ∅ ∧
    (stmtFx ctx (.assign (.index nm [.atIndex (.integer 0)]) val) lib).writes f = {addr} := by
  have h0 : Expr.eval f (.integer 0) = .ok (.integer 0) := by
    simp [Expr.eval, Bind.bind, Except.bind, Pure.pure, Except.pure]
  have hsub : Expr.subscripts f [.atIndex (.integer 0)] = .ok [.point 0] := by
    simp [Expr.subscripts, h0, Expr.integer, Bind.bind, Except.bind, Pure.pure, Except.pure]
  have hsel : (⟨addr, Expr.denseAxes [1], .int, Bool.false⟩ : Expr.Region).select [.point 0] =
      .ok ⟨addr, [], .int, Bool.false⟩ := by
    simp [Expr.Region.select, Expr.denseAxes, Bind.bind, Except.bind, Pure.pure, Except.pure]
  have hcell : Expr.indexCell f nm [.atIndex (.integer 0)] = {addr} := by
    simp [Expr.indexCell, Expr.lookupView, hlu, hsub, hsel, Bind.bind, Except.bind]
  have hidxr : Expr.indexReads f [.atIndex (.integer 0)] = ∅ := by
    simp [Expr.indexReads, Expr.evalReads]
  refine ⟨?_, ?_, ?_⟩
  · simp only [stmtFx, stepFx, Expr.step, Expr.assign, Expr.lookupView, hlu, hsub, hsel, heval,
      Bind.bind, Except.bind, Pure.pure, Except.pure]
    rfl
  · simp [stmtFx, stepFx, Expr.stepReads, hreads, hidxr]
  · simp [stmtFx, stepFx, Expr.stepWrites, hcell]

open private invokeWritesCell argVal keywordTouchesCell from VeriTile.TileLang.Scale.CursorLoop in
private theorem k27_forJ_dynamicCells (l : Nat) :
    Unroll.dynamicCells? (Unroll.threadScalarCells (k27Worker l).allocs) []
      (k27ForJStmt (k27ForJBodyRew l)) =
    some ({ schedule := .serial
            ranges := [{ binder := `j, start := .integer 0,
                         stop := .call `T.min [.pos (.integer 32),
                           .pos (.binary .add (.binary .sub (.ident `token_idx_tail) (.ident `token_start_idx)) (.integer 1))],
                         step := .integer 1 }]
            body := k27ForJBodyRew l },
          `j, k27ForJBodyRew l) := by
  have hstop : Macro.anyNestedList (Unroll.stop []) (k27ForJBodyRew l) = Bool.true := by
    simp [k27ForJBodyRew, syncWarpStmt, WarpShuffle.advance, Macro.anyNestedList, Macro.anyNested, Unroll.stop, Cursor.site]
  have hform : (k27ForJStmt (k27ForJBodyRew l)).loopForm =
      .ok { schedule := .serial
            ranges := [{ binder := `j, start := .integer 0,
                         stop := .call `T.min [.pos (.integer 32),
                           .pos (.binary .add (.binary .sub (.ident `token_idx_tail) (.ident `token_start_idx)) (.integer 1))],
                         step := .integer 1 }]
            body := k27ForJBodyRew l } := rfl
  have hadm : Unroll.headerAdmitted (Unroll.threadScalarCells (k27Worker l).allocs)
      { schedule := .serial
        ranges := [{ binder := `j, start := .integer 0,
                     stop := .call `T.min [.pos (.integer 32),
                       .pos (.binary .add (.binary .sub (.ident `token_idx_tail) (.ident `token_start_idx)) (.integer 1))],
                     step := .integer 1 }]
        body := k27ForJBodyRew l }
      (k27ForJBodyRew l) = Bool.true := by
    have hc : Unroll.headerCellsVs (loopValues
        { schedule := .serial
          ranges := [{ binder := `j, start := .integer 0,
                       stop := .call `T.min [.pos (.integer 32),
                         .pos (.binary .add (.binary .sub (.ident `token_idx_tail) (.ident `token_start_idx)) (.integer 1))],
                       step := .integer 1 }]
          body := k27ForJBodyRew l }) = some [] := by
      simp [Unroll.headerCellsVs, Unroll.headerCellsAs, Unroll.headerCellsV, loopValues]
    have hw : Unroll.writesCellL [] (k27ForJBodyRew l) = Bool.false := by
      simp [Unroll.writesCellL, Unroll.writesCellS, Unroll.valueWritesCell, Unroll.indicesWriteCell,
        Unroll.argsWriteCell, invokeWritesCell, argVal,
        k27ForJBodyRew, cellPlace, syncWarpStmt, k27PostJ, WarpShuffle.advance, WarpShuffle.occurrence]
    simp [Unroll.headerAdmitted, hc, hw]
  unfold Unroll.dynamicCells?
  dsimp only [k27ForJStmt] at hform ⊢
  rw [hform]
  simp only [hstop, hadm, Bool.and_self]
  rfl

private theorem k27_forJ_noStop (l : Nat) :
    Unroll.stop [] (k27ForJStmt (k27ForJBodyRew l)) = Bool.false := by
  rw [Unroll.stop, show Cursor.site [] (k27ForJStmt (k27ForJBodyRew l)) = Bool.false from rfl,
    Bool.false_or]
  simp [k27ForJStmt, Unroll.unitHead?]

open private invokeWritesCell argVal keywordTouchesCell from VeriTile.TileLang.Scale.CursorLoop in
private theorem k27_outer_dynamicCells (l : Nat) :
    Unroll.dynamicCells? (Unroll.threadScalarCells (k27Worker l).allocs) []
      (k27OuterLoopWith (k27ForJBodyRew l)) =
    some ({ schedule := .serial
            ranges := [{ binder := `token_idx_tail,
                         start := .binary .sub (.ident `token_end_idx) (.integer 1),
                         stop := .binary .sub (.ident `token_start_idx) (.integer 1),
                         step := .neg (.integer 32) }]
            body := k27OuterBodyWith (k27ForJBodyRew l) },
          `token_idx_tail, k27OuterBodyWith (k27ForJBodyRew l)) := by
  have hstop : Macro.anyNestedList (Unroll.stop []) (k27OuterBodyWith (k27ForJBodyRew l)) = Bool.true := by
    simp [k27OuterBodyWith, k27LdStmt, Macro.anyNestedList, Macro.anyNested, Unroll.stop, Cursor.site]
  have hform : (k27OuterLoopWith (k27ForJBodyRew l)).loopForm =
      .ok { schedule := .serial
            ranges := [{ binder := `token_idx_tail,
                         start := .binary .sub (.ident `token_end_idx) (.integer 1),
                         stop := .binary .sub (.ident `token_start_idx) (.integer 1),
                         step := .neg (.integer 32) }]
            body := k27OuterBodyWith (k27ForJBodyRew l) } := rfl
  have hadm : Unroll.headerAdmitted (Unroll.threadScalarCells (k27Worker l).allocs)
      { schedule := .serial
        ranges := [{ binder := `token_idx_tail,
                     start := .binary .sub (.ident `token_end_idx) (.integer 1),
                     stop := .binary .sub (.ident `token_start_idx) (.integer 1),
                     step := .neg (.integer 32) }]
        body := k27OuterBodyWith (k27ForJBodyRew l) }
      (k27OuterBodyWith (k27ForJBodyRew l)) = Bool.true := by
    have hc : Unroll.headerCellsVs (loopValues
        { schedule := .serial
          ranges := [{ binder := `token_idx_tail,
                       start := .binary .sub (.ident `token_end_idx) (.integer 1),
                       stop := .binary .sub (.ident `token_start_idx) (.integer 1),
                       step := .neg (.integer 32) }]
          body := k27OuterBodyWith (k27ForJBodyRew l) }) = some [] := by
      simp [Unroll.headerCellsVs, Unroll.headerCellsV, loopValues]
    have hw : Unroll.writesCellL [] (k27OuterBodyWith (k27ForJBodyRew l)) = Bool.false := by
      simp [Unroll.writesCellL, Unroll.writesCellS, Unroll.valueWritesCell, Unroll.indicesWriteCell,
        Unroll.argsWriteCell, invokeWritesCell, Unroll.dstTouchesCell, argVal, keywordTouchesCell,
        k27OuterBodyWith, k27LdStmt, k27ForJStmt, k27ForJBodyRew, cellPlace, syncWarpStmt, k27PostJ,
        k27PostLoopBranch, WarpShuffle.advance, WarpShuffle.occurrence]
    simp [Unroll.headerAdmitted, hc, hw]
  unfold Unroll.dynamicCells?
  dsimp only [k27OuterLoopWith] at hform ⊢
  rw [hform]
  simp only [hstop, hadm, Bool.and_self]
  rfl

private theorem k27_outer_noStop (l : Nat) :
    Unroll.stop [] (k27OuterLoopWith (k27ForJBodyRew l)) = Bool.false := by
  rw [Unroll.stop, show Cursor.site [] (k27OuterLoopWith (k27ForJBodyRew l)) = Bool.false from rfl,
    Bool.false_or]
  simp [k27OuterLoopWith, Unroll.unitHead?]

open private intBound from VeriTile.TileLang.Exec.Stmt in
private theorem k27_outer_dynPlan (l : Nat) (σ : DistState) :
    let lf : LoopForm :=
      { schedule := .serial
        ranges := [{ binder := `token_idx_tail,
                     start := .binary .sub (.ident `token_end_idx) (.integer 1),
                     stop := .binary .sub (.ident `token_start_idx) (.integer 1),
                     step := .neg (.integer 32) }]
        body := k27OuterBodyWith (k27ForJBodyRew l) }
    Unroll.dynPlan lf `token_idx_tail (k27PreFrame l σ) = .ok [0] ∧
    planReads (k27PreFrame l σ) lf = ∅ := by
  intro lf
  let f := k27PreFrame l σ
  have h1 : Expr.eval f (.binary .sub (.ident `token_end_idx) (.integer 1)) = .ok (.integer 0) := by
    have he : Expr.eval f (.ident `token_end_idx) = .ok (.integer 1) := by
      rw [Expr.eval]; simp [f, k27PreFrame, k27PreNames, List.lookup,
        show (`token_end_idx == `last_head) = Bool.false by decide, Pure.pure, Except.pure]
    have h1' : Expr.eval f (.integer 1) = .ok (.integer 1) := by
      rw [Expr.eval]; simp [Bind.bind, Except.bind, Pure.pure, Except.pure]
    rw [Expr.eval]; simp only [he, h1', show f.floats = none from rfl, Bind.bind, Except.bind]
    · decide
    · intro h; cases h
    · intro h; cases h
  have h2 : Expr.eval f (.binary .sub (.ident `token_start_idx) (.integer 1)) = .ok (.integer (-1)) := by
    have hs : Expr.eval f (.ident `token_start_idx) = .ok (.integer 0) := by
      rw [Expr.eval]; simp [f, k27PreFrame, k27PreNames, List.lookup,
        show (`token_start_idx == `last_head) = Bool.false by decide,
        show (`token_start_idx == `token_end_idx) = Bool.false by decide, Pure.pure, Except.pure]
    have h1' : Expr.eval f (.integer 1) = .ok (.integer 1) := by
      rw [Expr.eval]; simp [Bind.bind, Except.bind, Pure.pure, Except.pure]
    rw [Expr.eval]; simp only [hs, h1', show f.floats = none from rfl, Bind.bind, Except.bind]
    · decide
    · intro h; cases h
    · intro h; cases h
  have h3 : Expr.eval f (.neg (.integer 32)) = .ok (.integer (-32)) := by
    have h32 : Expr.eval f (.integer 32) = .ok (.integer 32) := by
      rw [Expr.eval]; simp [Bind.bind, Except.bind, Pure.pure, Except.pure]
    unfold Expr.eval; simp only [h32, Bind.bind, Except.bind]; rfl
  have hfix : `token_idx_tail ∉ f.fixed := by
    simp [f, k27PreFrame, k27PreFixed, k27InitFixed, sharedBindings, k27M1Consts]; decide
  have hfixC : f.fixed.contains `token_idx_tail = Bool.false := by
    simp [f, k27PreFrame, k27PreFixed, k27InitFixed, sharedBindings, k27M1Consts]; decide
  refine ⟨?_, ?_⟩
  · unfold Unroll.dynPlan
    have hpl : loopPlan f lf = .ok [[(`token_idx_tail, .integer 0)]] := by
      simp [loopPlan, loopPlanWith, intBound, lf, h1, h2, h3, hfix, hfixC,
        Bind.bind, Except.bind, Pure.pure, Except.pure]
    rw [hpl]
    simp [lf, Unroll.natValues, Bind.bind, Except.bind, Pure.pure, Except.pure]
    rfl
  · ext p; simp [planReads, lf, loopValues, Expr.evalReads]

open private intBound from VeriTile.TileLang.Exec.Stmt in
open private Expr.lookupView Expr.read Expr.narrow Expr.integer Expr.assign from VeriTile.TileLang.DSL.Expr in
/-- **Shared K27 inner-loop walk (`l < 32`):** from right after `current_head[0]` holds `chVal`
and `#warp_occurrence[0]` holds `0`, walks `expected_head = alloc_var`, `expected_head[0] = 0`,
and `for j in T.serial(T.min(32, token_idx_tail - token_start_idx + 1))` up to `syncWarpStmt`,
writing `chVal` into `k27ExAddr l` and returning `[Unroll.unit `j 0 (syncWarpStmt :: k27PostJ), k27PostLoopBranch]`. -/
private theorem k27_from_expectedHead_to_bump (l : Nat) (hl : l < 32) (σ : DistState)
    (chVal : Int) (hchNarrow : (Int32.ofInt chVal).toInt = chVal) (hchNarrow' : Expr.narrow chVal = chVal)
    (hOcc : (σ.cell ⟨.local cta1 l, ⟨"#warp_occurrence"⟩, 0⟩).readAs .int = some 0)
    (hCh : (σ.cell ⟨.local cta1 l, ⟨"current_head"⟩, 0⟩).readAs .int = some chVal)
    (chk : List Statement → Expr.Frame → Except String Unit)
    (lib : Ops.Library) (fuel : Nat) (K : Walk) :
    let fEnt := Unroll.enter (k27PreFrame l σ) `token_idx_tail 0
    let fIn : Expr.Frame :=
      ⟨σ, (`current_head, .region (localScalarReg l "current_head")) ::
          (`token_idx, .integer (-(l : Int))) :: fEnt.names,
       `current_head :: fEnt.fixed, none⟩
    let σOut : DistState :=
      (σ.putCell ⟨.local cta1 l, ⟨"expected_head"⟩, 0⟩ (VeriTile.Triton.MemCell.of .int 0)).putCell
        (k27ExAddr l) (VeriTile.Triton.MemCell.of .int chVal)
    let gOut : Expr.Frame :=
      ⟨σOut, (`expected_head, .region (localScalarReg l "expected_head")) :: fIn.names,
       `expected_head :: fIn.fixed, none⟩
    chk (syncWarpStmt :: k27PostJ) (Unroll.enter gOut `j 0) = .ok () →
    chk [Unroll.unit `j 0 (syncWarpStmt :: k27PostJ), k27PostLoopBranch] gOut = .ok () →
    let W := CursorWhile.walkL (k27Worker l) [] chk lib fuel none none
      [.assign (.variable `expected_head) (.call `T.alloc_var [.pos (.string "int32")]),
       .assign (.index `expected_head [.atIndex (.integer 0)]) (.integer 0),
       k27ForJStmt (k27ForJBodyRew l),
       k27PostLoopBranch] [] K
    W.run fIn = .ok (gOut, [Unroll.unit `j 0 (syncWarpStmt :: k27PostJ), k27PostLoopBranch]) ∧
    (∀ p ∈ W.reads fIn, p.space = .local cta1 l) ∧
    (∀ p ∈ W.writes fIn, p.space = .local cta1 l ∨ p = k27ExAddr l) ∧
    k27ExAddr l ∈ W.writes fIn := by
  intro fEnt fIn σOut gOut hchkSW hchkUnitJ W
  -- Step 1: `expected_head = T.alloc_var("int32")`
  have hallExp := alloc_local_int32_step l fIn lib `expected_head "expected_head" rfl (by
    simp [k27Worker, Nested.entry, k27Allocs, k27GenArgs, mkArgs, ScaleArgs.worker, ScaleArgs.execContext,
      ScalarAlloc.execAllocs, ScalarAlloc.execAlloc, List.find?,
      show (`last_head == `expected_head) = Bool.false by decide,
      show (`current_head == `expected_head) = Bool.false by decide])
  let f1 : Expr.Frame := ⟨σ, (`expected_head, .region (localScalarReg l "expected_head")) :: fIn.names,
    `expected_head :: fIn.fixed, none⟩
  -- Step 2: `expected_head[0] = 0`
  let σ1 : DistState := σ.putCell ⟨.local cta1 l, ⟨"expected_head"⟩, 0⟩ (VeriTile.Triton.MemCell.of .int 0)
  let f2 : Expr.Frame := ⟨σ1, f1.names, f1.fixed, none⟩
  have hwrExp := assign_local0_int_step (k27Worker l) lib f1 `expected_head
    ⟨.local cta1 l, ⟨"expected_head"⟩, 0⟩ (.integer 0) 0
    (by simp [f1, List.lookup, localScalarReg])
    (by rw [Expr.eval]; simp [Bind.bind, Except.bind, Pure.pure, Except.pure])
    (by simp [Expr.evalReads])
  -- Step 3: `for j in T.serial(T.min(32, token_idx_tail - token_start_idx + 1))`
  let lfJ : LoopForm :=
    { schedule := .serial
      ranges := [{ binder := `j, start := .integer 0,
                   stop := .call `T.min [.pos (.integer 32),
                     .pos (.binary .add (.binary .sub (.ident `token_idx_tail) (.ident `token_start_idx)) (.integer 1))],
                   step := .integer 1 }]
      body := k27ForJBodyRew l }
  have hdynJ := k27_forJ_dynamicCells l
  have hnsJ := k27_forJ_noStop l
  have hplanJ : Unroll.dynPlan lfJ `j f2 = .ok [0] ∧ planReads f2 lfJ = ∅ := by
    have h0 : Expr.eval f2 (.integer 0) = .ok (.integer 0) := by
      rw [Expr.eval]; simp [Bind.bind, Except.bind, Pure.pure, Except.pure]
    have h1 : Expr.eval f2 (.integer 1) = .ok (.integer 1) := by
      rw [Expr.eval]; simp [Bind.bind, Except.bind, Pure.pure, Except.pure]
    have h32 : Expr.eval f2 (.integer 32) = .ok (.integer 32) := by
      rw [Expr.eval]; simp [Bind.bind, Except.bind, Pure.pure, Except.pure]
    have ht : Expr.eval f2 (.ident `token_idx_tail) = .ok (.integer 0) := by
      rw [Expr.eval]; simp [f2, f1, fIn, fEnt, Unroll.enter, List.lookup,
        show (`token_idx_tail == `expected_head) = Bool.false by decide,
        show (`token_idx_tail == `current_head) = Bool.false by decide,
        show (`token_idx_tail == `token_idx) = Bool.false by decide,
        Pure.pure, Except.pure]
    have hst : Expr.eval f2 (.ident `token_start_idx) = .ok (.integer 0) := by
      have hne : ∀ k ∈ [`expected_head, `current_head, `token_idx, `token_idx_tail,
          `last_head, `token_end_idx], (`token_start_idx == k) = Bool.false := by decide
      rw [Expr.eval]; simp [f2, f1, fIn, fEnt, Unroll.enter, k27PreFrame, k27PreNames, List.lookup,
        hne `expected_head (by simp), hne `current_head (by simp), hne `token_idx (by simp),
        hne `token_idx_tail (by simp), hne `last_head (by simp), hne `token_end_idx (by simp),
        Pure.pure, Except.pure]
    have hsub : Expr.eval f2 (.binary .sub (.ident `token_idx_tail) (.ident `token_start_idx)) = .ok (.integer 0) := by
      rw [Expr.eval]; simp only [ht, hst, show f2.floats = none from rfl, Bind.bind, Except.bind]
      · decide
      · intro h; cases h
      · intro h; cases h
    have hadd : Expr.eval f2 (.binary .add (.binary .sub (.ident `token_idx_tail) (.ident `token_start_idx)) (.integer 1)) =
        .ok (.integer 1) := by
      rw [Expr.eval]; simp only [hsub, h1, show f2.floats = none from rfl, Bind.bind, Except.bind]
      · decide
      · intro h; cases h
      · intro h; cases h
    have hmin : Expr.eval f2 (.call `T.min [.pos (.integer 32),
        .pos (.binary .add (.binary .sub (.ident `token_idx_tail) (.ident `token_start_idx)) (.integer 1))]) =
        .ok (.integer 1) := by
      rw [Expr.eval]; simp only [h32, hadd, Bind.bind, Except.bind]; rfl
    have hfixJ : `j ∉ f2.fixed := by
      simp [f2, f1, fIn, fEnt, Unroll.enter, k27PreFrame, k27PreFixed, k27InitFixed, sharedBindings, k27M1Consts]
      decide
    have hfixJC : f2.fixed.contains `j = Bool.false := by
      simp [f2, f1, fIn, fEnt, Unroll.enter, k27PreFrame, k27PreFixed, k27InitFixed, sharedBindings, k27M1Consts]
      decide
    refine ⟨?_, ?_⟩
    · unfold Unroll.dynPlan
      have hpl : loopPlan f2 lfJ = .ok [[(`j, .integer 0)]] := by
        simp [loopPlan, loopPlanWith, intBound, lfJ, h0, hmin, h1, hfixJ, hfixJC,
          Bind.bind, Except.bind, Pure.pure, Except.pure]
      rw [hpl]
      simp [lfJ, Unroll.natValues, Bind.bind, Except.bind, Pure.pure, Except.pure]
      rfl
    · ext p; simp [planReads, lfJ, loopValues, Expr.evalReads, Expr.argReads]
  -- Inside `scopeW `j 0`: step `cellPlace 0 0 l = current_head[0]`, then stop at `syncWarpStmt`
  let gJ := Unroll.enter f2 `j 0
  have hluExJ : gJ.names.lookup WarpShuffle.exchangeName =
      some (.region (sharedExchangeRegion cta1 (128 / 32) 1 WarpShuffle.occurrenceBound)) := by
    have hne : ∀ k ∈ [`j, `expected_head, `current_head, `token_idx, `token_idx_tail,
        `last_head, `token_end_idx, `token_start_idx, `tokens_per_channel, `lane_id, `rank_id, `channel_id, `tx],
        (WarpShuffle.exchangeName == k) = Bool.false := by decide
    simp [gJ, Unroll.enter, f2, f1, fIn, fEnt, k27PreFrame, k27PreNames, k27InitNames, sharedBindings, List.lookup,
      hne `j (by simp), hne `expected_head (by simp), hne `current_head (by simp), hne `token_idx (by simp),
      hne `token_idx_tail (by simp), hne `last_head (by simp), hne `token_end_idx (by simp),
      hne `token_start_idx (by simp), hne `tokens_per_channel (by simp), hne `lane_id (by simp),
      hne `rank_id (by simp), hne `channel_id (by simp), hne `tx (by simp)]
  have hluOccJ : gJ.names.lookup WarpShuffle.occurrenceName =
      some (.region (localScalarReg l "#warp_occurrence")) := by
    have hne : ∀ k ∈ [`j, `expected_head, `current_head, `token_idx, `token_idx_tail,
        `last_head, `token_end_idx, `token_start_idx, `tokens_per_channel, `lane_id, `rank_id, `channel_id, `tx,
        WarpShuffle.exchangeName], (WarpShuffle.occurrenceName == k) = Bool.false := by decide
    simp [gJ, Unroll.enter, f2, f1, fIn, fEnt, k27PreFrame, k27PreNames, k27InitNames, sharedBindings,
      localScalarReg, List.lookup,
      hne `j (by simp), hne `expected_head (by simp), hne `current_head (by simp), hne `token_idx (by simp),
      hne `token_idx_tail (by simp), hne `last_head (by simp), hne `token_end_idx (by simp),
      hne `token_start_idx (by simp), hne `tokens_per_channel (by simp), hne `lane_id (by simp),
      hne `rank_id (by simp), hne `channel_id (by simp), hne `tx (by simp), hne WarpShuffle.exchangeName (by simp)]
  have hluChJ : gJ.names.lookup `current_head = some (.region (localScalarReg l "current_head")) := by
    simp [gJ, Unroll.enter, f2, f1, fIn, List.lookup,
      show (`current_head == `j) = Bool.false by decide,
      show (`current_head == `expected_head) = Bool.false by decide]
  have hoccVal1 : (σ1.cell ⟨.local cta1 l, ⟨"#warp_occurrence"⟩, 0⟩).readAs .int = some 0 := by
    have hne : (⟨.local cta1 l, ⟨"#warp_occurrence"⟩, 0⟩ : Addr) ≠ ⟨.local cta1 l, ⟨"expected_head"⟩, 0⟩ := by
      intro h; have := congrArg (fun a => a.region.name) h; simp at this
    simp [σ1, DistState.putCell, Function.update, hne, hOcc]
  have hchVal1 : (σ1.cell ⟨.local cta1 l, ⟨"current_head"⟩, 0⟩).readAs .int = some chVal := by
    have hne : (⟨.local cta1 l, ⟨"current_head"⟩, 0⟩ : Addr) ≠ ⟨.local cta1 l, ⟨"expected_head"⟩, 0⟩ := by
      intro h; have := congrArg (fun a => a.region.name) h; simp at this
    simp [σ1, DistState.putCell, Function.update, hne, hCh]
  have h0J : Expr.eval gJ (.integer 0) = .ok (.integer 0) := by
    rw [Expr.eval]; simp [Bind.bind, Except.bind, Pure.pure, Except.pure]
  have hmemJ : gJ.memory = σ1 := rfl
  have hoccEvalJ : Expr.eval gJ (WarpShuffle.occurrence 0) = .ok (.integer 0) := by
    have hsub : Expr.subscripts gJ [.atIndex (.integer 0)] = .ok [.point 0] := by
      simp [Expr.subscripts, h0J, Expr.integer, Bind.bind, Except.bind, Pure.pure, Except.pure]
    have hsel : (localScalarReg l "#warp_occurrence").select [.point 0] =
        .ok ⟨⟨.local cta1 l, ⟨"#warp_occurrence"⟩, 0⟩, [], .int, Bool.false⟩ := by
      simp [localScalarReg, Expr.Region.select, Expr.denseAxes, Bind.bind, Except.bind, Pure.pure, Except.pure]
    rw [WarpShuffle.occurrence, Expr.eval]
    simp only [Expr.lookupView, hluOccJ, hsub, hsel, Expr.read, List.isEmpty_nil, ↓reduceIte,
      hmemJ, hoccVal1, Bool.false_eq_true, Expr.narrow, Bind.bind, Except.bind, Pure.pure, Except.pure]
    rfl
  have hchEvalJ : Expr.eval gJ (.index `current_head [.atIndex (.integer 0)]) = .ok (.integer chVal) := by
    have hsub : Expr.subscripts gJ [.atIndex (.integer 0)] = .ok [.point 0] := by
      simp [Expr.subscripts, h0J, Expr.integer, Bind.bind, Except.bind, Pure.pure, Except.pure]
    have hsel : (localScalarReg l "current_head").select [.point 0] =
        .ok ⟨⟨.local cta1 l, ⟨"current_head"⟩, 0⟩, [], .int, Bool.false⟩ := by
      simp [localScalarReg, Expr.Region.select, Expr.denseAxes, Bind.bind, Except.bind, Pure.pure, Except.pure]
    rw [Expr.eval]
    simp only [Expr.lookupView, hluChJ, hsub, hsel, Expr.read, List.isEmpty_nil, ↓reduceIte,
      hmemJ, hchVal1, Bool.false_eq_true, hchNarrow', Bind.bind, Except.bind, Pure.pure, Except.pure]
  let gJ1 : Expr.Frame := ⟨σOut, gJ.names, gJ.fixed, none⟩
  have hwrExRun : (stmtFx (k27Worker l) (.assign (cellPlace 0 0 l) (.index `current_head [.atIndex (.integer 0)])) lib).run gJ =
      .ok gJ1 := by
    have h1 := cellPlace_step_eq (f := gJ) (c := cta1) (numWarps := 128 / 32) (sites := 1)
      (bound := WarpShuffle.occurrenceBound) (w := 0) (i := 0) (occ := 0) (l := l)
      (rhs := .index `current_head [.atIndex (.integer 0)]) (z := chVal)
      hluExJ hoccEvalJ hchEvalJ (by decide) (by decide) (by decide) (by decide) (by decide) hl
    simpa [stmtFx, gJ1, σOut, k27ExAddr, hchNarrow, hmemJ, gJ, Unroll.enter, f2] using h1
  have hoccCellJ : Expr.indexCell gJ WarpShuffle.occurrenceName [.atIndex (.integer 0)] =
      {⟨.local cta1 l, ⟨"#warp_occurrence"⟩, 0⟩} := by
    have hsub : Expr.subscripts gJ [.atIndex (.integer 0)] = .ok [.point 0] := by
      simp [Expr.subscripts, h0J, Expr.integer, Bind.bind, Except.bind, Pure.pure, Except.pure]
    have hsel : (localScalarReg l "#warp_occurrence").select [.point 0] =
        .ok ⟨⟨.local cta1 l, ⟨"#warp_occurrence"⟩, 0⟩, [], .int, Bool.false⟩ := by
      simp [localScalarReg, Expr.Region.select, Expr.denseAxes, Bind.bind, Except.bind, Pure.pure, Except.pure]
    simp [Expr.indexCell, Expr.lookupView, hluOccJ, hsub, hsel, Bind.bind, Except.bind]
  have hchCellJ : Expr.indexCell gJ `current_head [.atIndex (.integer 0)] =
      {⟨.local cta1 l, ⟨"current_head"⟩, 0⟩} := by
    have hsub : Expr.subscripts gJ [.atIndex (.integer 0)] = .ok [.point 0] := by
      simp [Expr.subscripts, h0J, Expr.integer, Bind.bind, Except.bind, Pure.pure, Except.pure]
    have hsel : (localScalarReg l "current_head").select [.point 0] =
        .ok ⟨⟨.local cta1 l, ⟨"current_head"⟩, 0⟩, [], .int, Bool.false⟩ := by
      simp [localScalarReg, Expr.Region.select, Expr.denseAxes, Bind.bind, Except.bind, Pure.pure, Except.pure]
    simp [Expr.indexCell, Expr.lookupView, hluChJ, hsub, hsel, Bind.bind, Except.bind]
  have hwrExReads : ∀ p ∈ (stmtFx (k27Worker l) (.assign (cellPlace 0 0 l) (.index `current_head [.atIndex (.integer 0)])) lib).reads gJ,
      p.space = .local cta1 l := by
    intro p hp
    simp only [stmtFx, stepFx, cellPlace, Expr.stepReads, Expr.evalReads, Expr.indexReads,
      WarpShuffle.occurrence, hoccCellJ, hchCellJ, Set.empty_union, Set.union_empty,
      Set.mem_union, Set.mem_singleton_iff] at hp
    rcases hp with rfl | rfl <;> rfl
  have hwrExWrites : (stmtFx (k27Worker l) (.assign (cellPlace 0 0 l) (.index `current_head [.atIndex (.integer 0)])) lib).writes gJ =
      {k27ExAddr l} := by
    have hlEval : Expr.eval gJ (.integer l) = .ok (.integer l) := by
      have hlt : l < 2147483648 := by omega
      rw [Expr.eval]; simp [hlt, Bind.bind, Except.bind, Pure.pure, Except.pure]
    have hsub : Expr.subscripts gJ
        [.atIndex (.integer 0), .atIndex (.integer 0), .atIndex (WarpShuffle.occurrence 0), .atIndex (.integer l)] =
        .ok [.point 0, .point 0, .point 0, .point l] := by
      simp [Expr.subscripts, h0J, hoccEvalJ, hlEval, Expr.integer, Bind.bind, Except.bind, Pure.pure, Except.pure]
    have hsel : (sharedExchangeRegion cta1 4 1 WarpShuffle.occurrenceBound).select
        [.point 0, .point 0, .point 0, .point l] = .ok ⟨k27ExAddr l, [], .int, Bool.false⟩ := by
      simpa [k27ExAddr] using sharedExchangeRegion_select cta1 4 1 WarpShuffle.occurrenceBound 0 0 0 l
        (by decide) (by decide) (by decide) hl
    have hluExJ4 : gJ.names.lookup WarpShuffle.exchangeName =
        some (.region (sharedExchangeRegion cta1 4 1 WarpShuffle.occurrenceBound)) := hluExJ
    simp only [stmtFx, stepFx, cellPlace, Expr.stepWrites, Expr.indexCell, Expr.lookupView,
      hluExJ4, hsub, Bind.bind, Except.bind]
    rw [hsel]
  -- Body of `for j` stops at `syncWarpStmt` with empty `scopeStop`
  have hbodyJ :
      let Wb := CursorWhile.walkL (k27Worker l) [] chk lib fuel none none (k27ForJBodyRew l) [] (.leaf (chk []) [])
      Wb.run gJ = .ok (gJ1, syncWarpStmt :: k27PostJ) ∧
      (∀ p ∈ Wb.reads gJ, p.space = .local cta1 l) ∧
      Wb.writes gJ = {k27ExAddr l} := by
    intro Wb
    have h1 := walkL_assign_step (k27Worker l) chk lib fuel (p := cellPlace 0 0 l)
      (v := .index `current_head [.atIndex (.integer 0)]) (ss := syncWarpStmt :: k27PostJ) (after := [])
      (K := .leaf (chk []) []) rfl hwrExRun
    have hstopSW : Unroll.stop [] syncWarpStmt = Bool.true := by
      simp [Unroll.stop, Cursor.site, syncWarpStmt]
    have hstopSW' : Unroll.stop [] (.invoke `T.sync_warp []) = Bool.true := hstopSW
    have hchkSW' : chk (.invoke `T.sync_warp [] :: k27PostJ) gJ1 = .ok () := hchkSW
    have hleaf :
        let Wl := CursorWhile.walkL (k27Worker l) [] chk lib fuel none none (syncWarpStmt :: k27PostJ) [] (.leaf (chk []) [])
        Wl.run gJ1 = .ok (gJ1, syncWarpStmt :: k27PostJ) ∧
        Wl.reads gJ1 = ∅ ∧ Wl.writes gJ1 = ∅ := by
      intro Wl
      refine ⟨?_, ?_, ?_⟩
      · simp [Wl, CursorWhile.walkL, CursorWhile.walkLWith, CursorWhile.walkSWith, syncWarpStmt,
          hstopSW', Walk.leaf, hchkSW', List.append_nil]
      · simp [Wl, CursorWhile.walkL, CursorWhile.walkLWith, CursorWhile.walkSWith, syncWarpStmt,
          hstopSW', Walk.leaf, Fx.cond, Fx.ok, List.append_nil]; split <;> rfl
      · simp [Wl, CursorWhile.walkL, CursorWhile.walkLWith, CursorWhile.walkSWith, syncWarpStmt,
          hstopSW', Walk.leaf, Fx.cond, Fx.ok, List.append_nil]; split <;> rfl
    refine ⟨?_, ?_, ?_⟩
    · show Wb.run gJ = _
      dsimp only [Wb, k27ForJBodyRew]
      exact h1.1.trans hleaf.1
    · intro p hp
      dsimp only [Wb, k27ForJBodyRew] at hp
      rw [h1.2.1, hleaf.2.1, Set.union_empty] at hp
      exact hwrExReads p hp
    · show Wb.writes gJ = _
      dsimp only [Wb, k27ForJBodyRew]
      rw [h1.2.2, hwrExWrites, hleaf.2.2, Set.union_empty]
  -- `scopeStop` for `j = 0` rebuilds `Rb = []`
  have hscJ : Unroll.scopeStop (k27Worker l) `j 0 gOut gJ1 (syncWarpStmt :: k27PostJ) =
      .ok (syncWarpStmt :: k27PostJ) := by
    have hlen : gJ1.names.length - (gOut.names.length + 1) = 0 := by
      simp [gJ1, gJ, Unroll.enter, gOut, f2, f1]
    unfold Unroll.scopeStop
    rw [hlen]
    simp [Unroll.replayWith?, stmtsFx, Fx.ok, Unroll.enter, gJ1, gJ, gOut, f2, f1]
  have hforJ :
      let Wj := CursorWhile.walkL (k27Worker l) [] chk lib fuel none none
        [k27ForJStmt (k27ForJBodyRew l), k27PostLoopBranch] [] K
      Wj.run f2 = .ok (gOut, [Unroll.unit `j 0 (syncWarpStmt :: k27PostJ), k27PostLoopBranch]) ∧
      (∀ p ∈ Wj.reads f2, p.space = .local cta1 l) ∧
      Wj.writes f2 = {k27ExAddr l} := by
    intro Wj
    have hswSite : (Cursor.site [] syncWarpStmt && (Macro.rebinds syncWarpStmt).isEmpty) = Bool.true := by
      decide
    have hbodyRun := hbodyJ.1
    have hbodyReads := hbodyJ.2.1
    have hbodyWrites := hbodyJ.2.2
    have hnsJ' := hnsJ
    have hdynJ' := hdynJ
    have hplanJ1 := hplanJ.1
    have hplanJ2 := hplanJ.2
    dsimp only [k27ForJStmt] at hnsJ' hdynJ' hplanJ1 hplanJ2
    have h1eq : (Expr.Frame.mk gJ1.memory f2.names f2.fixed f2.floats) = gOut := rfl
    refine ⟨?_, ?_, ?_⟩
    · show Wj.run f2 = _
      simp only [Wj, k27ForJStmt, CursorWhile.walkL, CursorWhile.walkLWith, CursorWhile.walkSWith,
        hnsJ', hdynJ', Bool.false_eq_true, ↓reduceIte, Walk.cond,
        Unroll.dynK, Unroll.scopeW, Unroll.units, List.map_nil, List.nil_append, List.append_nil,
        Bind.bind, Except.bind]
      rw [hplanJ1]
      dsimp only
      change (CursorWhile.walkL (k27Worker l) [] chk lib fuel none none (k27ForJBodyRew l) [] (.leaf (chk []) [])).run gJ >>= _ = _
      rw [hbodyRun]
      simp only [Unroll.iterCont, hswSite, Bool.true_or, ↓reduceIte, Walk.cond, Bind.bind, Except.bind]
      rw [h1eq, hscJ]
      simp [Walk.leaf, Unroll.units, hchkUnitJ]
    · intro p hp
      simp only [Wj, k27ForJStmt, CursorWhile.walkL, CursorWhile.walkLWith, CursorWhile.walkSWith,
        hnsJ', hdynJ', Bool.false_eq_true, ↓reduceIte, Walk.cond, Fx.cond,
        Unroll.dynK, Unroll.scopeW, Unroll.units, List.map_nil, List.nil_append, List.append_nil] at hp
      rw [hplanJ1, hplanJ2] at hp
      simp only [Set.empty_union, Set.mem_union] at hp
      rcases hp with hR | hRest
      · exact hbodyReads p hR
      · change p ∈ (match (CursorWhile.walkL (k27Worker l) [] chk lib fuel none none (k27ForJBodyRew l) [] (.leaf (chk []) [])).run gJ with
          | Except.ok gr => (Unroll.iterCont (k27Worker l) [] chk `j 0 [k27PostLoopBranch] _ gr.1 gr.2).reads { f2 with memory := gr.1.memory }
          | Except.error _ => ∅) at hRest
        rw [hbodyRun] at hRest
        simp only [Unroll.iterCont, hswSite, Bool.true_or, ↓reduceIte, Walk.cond, Fx.cond, Set.empty_union] at hRest
        rw [h1eq, hscJ] at hRest
        simp [Walk.leaf, Walk.fx, Unroll.units, Fx.cond, Fx.ok, hchkUnitJ] at hRest
    · show Wj.writes f2 = {k27ExAddr l}
      simp only [Wj, k27ForJStmt, CursorWhile.walkL, CursorWhile.walkLWith, CursorWhile.walkSWith,
        hnsJ', hdynJ', Bool.false_eq_true, ↓reduceIte, Walk.cond, Fx.cond,
        Unroll.dynK, Unroll.scopeW, Unroll.units, List.map_nil, List.nil_append, List.append_nil]
      rw [hplanJ1]
      dsimp only
      change (CursorWhile.walkL (k27Worker l) [] chk lib fuel none none (k27ForJBodyRew l) [] (.leaf (chk []) [])).writes gJ ∪
        (match (CursorWhile.walkL (k27Worker l) [] chk lib fuel none none (k27ForJBodyRew l) [] (.leaf (chk []) [])).run gJ with
          | Except.ok gr => (Unroll.iterCont (k27Worker l) [] chk `j 0 [k27PostLoopBranch] _ gr.1 gr.2).writes { f2 with memory := gr.1.memory }
          | Except.error _ => ∅) = _
      rw [hbodyWrites, hbodyRun]
      simp only [Unroll.iterCont, hswSite, Bool.true_or, ↓reduceIte, Walk.cond, Fx.cond]
      rw [h1eq, hscJ]
      simp [Walk.leaf, Walk.fx, Unroll.units, Fx.cond, Fx.ok, hchkUnitJ]
  -- Combine Steps 1, 2, 3
  have hw1 := walkL_assign_step (k27Worker l) chk lib fuel
    (p := .variable `expected_head) (v := .call `T.alloc_var [.pos (.string "int32")])
    (ss := [.assign (.index `expected_head [.atIndex (.integer 0)]) (.integer 0),
            k27ForJStmt (k27ForJBodyRew l), k27PostLoopBranch]) (after := []) (K := K) rfl hallExp.1
  have hf1eq : Expr.Frame.mk fIn.memory ((`expected_head, .region (localScalarReg l "expected_head")) :: fIn.names)
      (`expected_head :: fIn.fixed) fIn.floats = f1 := rfl
  have hw2 := walkL_assign_step (k27Worker l) chk lib fuel
    (p := .index `expected_head [.atIndex (.integer 0)]) (v := .integer 0)
    (ss := [k27ForJStmt (k27ForJBodyRew l), k27PostLoopBranch]) (after := []) (K := K) rfl hwrExp.1
  have h0int : (Int32.ofInt 0).toInt = 0 := rfl
  have hf2eq : Expr.Frame.mk (f1.memory.putCell ⟨.local cta1 l, ⟨"expected_head"⟩, 0⟩
      (VeriTile.Triton.MemCell.of .int (Int32.ofInt 0).toInt)) f1.names f1.fixed f1.floats = f2 := by
    rw [h0int]
  have htail :
      let W := CursorWhile.walkL (k27Worker l) [] chk lib fuel none none
        [.assign (.variable `expected_head) (.call `T.alloc_var [.pos (.string "int32")]),
         .assign (.index `expected_head [.atIndex (.integer 0)]) (.integer 0),
         k27ForJStmt (k27ForJBodyRew l),
         k27PostLoopBranch] [] K
      W.run fIn = .ok (gOut, [Unroll.unit `j 0 (syncWarpStmt :: k27PostJ), k27PostLoopBranch]) ∧
      (∀ p ∈ W.reads fIn, p.space = .local cta1 l) ∧
      (∀ p ∈ W.writes fIn, p.space = .local cta1 l ∨ p = k27ExAddr l) ∧
      k27ExAddr l ∈ W.writes fIn := by
    intro W
    refine ⟨?_, ?_, ?_, ?_⟩
    · show W.run fIn = _
      rw [hw1.1, hf1eq, hw2.1, hf2eq, hforJ.1]
    · intro p hp
      rw [hw1.2.1, hallExp.2.1, hf1eq, hw2.2.1, hwrExp.2.1, hf2eq, Set.empty_union, Set.empty_union] at hp
      exact hforJ.2.1 p hp
    · intro p hp
      rw [hw1.2.2, hallExp.2.2, hf1eq, hw2.2.2, hwrExp.2.2, hf2eq, hforJ.2.2, Set.empty_union,
        Set.mem_union, Set.mem_singleton_iff, Set.mem_singleton_iff] at hp
      rcases hp with rfl | rfl
      · exact Or.inl rfl
      · exact Or.inr rfl
    · rw [hw1.2.2, hallExp.2.2, hf1eq, hw2.2.2, hwrExp.2.2, hf2eq, hforJ.2.2]
      simp
  exact htail

private theorem k27Rb1_replayable (l : Nat) (hl : l < 32) :
    (k27Rb1 l).all Unroll.replayable = Bool.true := by
  have h : ∀ k : Fin 32, (k27Rb1 k.1).all Unroll.replayable = Bool.true := by
    intro k; fin_cases k <;> rfl
  exact h ⟨l, hl⟩

private theorem k27Wait_unitHead (l : Nat) (hl : l < 32) :
    Unroll.unitHead? []
      (Unroll.unit `token_idx_tail 0 (k27Rb1 l ++ [Unroll.unit `j 0 (syncWarpStmt :: k27PostJ), k27PostLoopBranch])) =
    some (`token_idx_tail, 0, k27Rb1 l, Unroll.unit `j 0 (syncWarpStmt :: k27PostJ), [k27PostLoopBranch]) := by
  have hu2 : Unroll.unitHead? [] (Unroll.unit `j 0 (syncWarpStmt :: k27PostJ)) =
      some (`j, 0, [], syncWarpStmt, k27PostJ) :=
    unitHead_syncWarp [] `j 0 k27PostJ (by decide)
  have htok : Unroll.replayable (.assign (.variable `token_idx) (k27TokLit l)) = Bool.true := by
    cases l <;> rfl
  have hall1 : Unroll.replayable (.assign (.variable `current_head) (.call `T.alloc_var [])) = Bool.true := rfl
  have hall2 : Unroll.replayable (.assign (.variable `expected_head) (.call `T.alloc_var [])) = Bool.true := rfl
  have hnoU : Unroll.replayable (Unroll.unit `j 0 (syncWarpStmt :: k27PostJ)) = Bool.false := rfl
  rw [Unroll.unit, Unroll.unitHead?]
  simp only [k27Rb1, List.cons_append, List.nil_append, List.dropWhile, List.takeWhile]
  rw [htok, hall1, hall2, hnoU]
  simp only [hu2, Option.isSome_some, Bool.or_true, show ((0 : Nat) + 1 == 0 + 1) = Bool.true by decide,
    Bool.and_self, show (0 : Nat) + 1 < 2 ^ 31 by omega, decide_true, ↓reduceIte]

open private Expr.negate Expr.int32 Expr.assign from VeriTile.TileLang.DSL.Expr in
private theorem k27_stmtsFx_rb1 (l : Nat) (hl : l < 32) (f : Expr.Frame) (lib : Ops.Library)
    (hfix : `token_idx ∉ f.fixed) (hfresh : f.names.lookup `token_idx = none) :
    let g : Expr.Frame :=
      ⟨f.memory,
       (`expected_head, .region (localScalarReg l "expected_head")) ::
       (`current_head, .region (localScalarReg l "current_head")) ::
       (`token_idx, .integer (-(l : Int))) :: f.names,
       `expected_head :: `current_head :: f.fixed, f.floats⟩
    (stmtsFx (k27Worker l) (k27Rb1 l) lib).run f = .ok g := by
  intro g
  have hlit : Expr.eval f (k27TokLit l) = .ok (.integer (-(l : Int))) := by
    cases l with
    | zero => simp [k27TokLit, Expr.eval, Bind.bind, Except.bind, Pure.pure, Except.pure]
    | succ m =>
      have hlt' : m + 1 < 2147483648 := by omega
      have hm : Expr.eval f (.integer (m + 1)) = .ok (.integer (m + 1)) := by
        rw [Expr.eval]; simp [hlt', Bind.bind, Except.bind, Pure.pure, Except.pure]
      have hneg : Expr.negate (.integer (m + 1)) = .ok (.integer (-((m + 1 : Nat) : Int))) := by
        simp [Expr.negate, Expr.int32, show m ≤ 2147483647 by omega,
          show (-1 : Int) < 2147483648 + (m : Int) by omega,
          Bind.bind, Except.bind, Pure.pure, Except.pure]
      rw [k27TokLit, if_neg (Nat.succ_ne_zero m), Expr.eval]
      simp only [hm, hneg, Bind.bind, Except.bind]
      intro _ h; cases h
  have hs1 : (stmtFx (k27Worker l) (.assign (.variable `token_idx) (k27TokLit l)) lib).run f =
      .ok ⟨f.memory, (`token_idx, .integer (-(l : Int))) :: f.names, f.fixed, f.floats⟩ := by
    have hfx : stmtFx (k27Worker l) (.assign (.variable `token_idx) (k27TokLit l)) lib =
        stepFx (.assign (.variable `token_idx) (k27TokLit l)) := by cases l <;> rfl
    rw [hfx]
    simp [stepFx, Expr.step, Expr.assign, hfix, hfresh, hlit, Bind.bind, Except.bind, Pure.pure, Except.pure]
  let f1 : Expr.Frame := ⟨f.memory, (`token_idx, .integer (-(l : Int))) :: f.names, f.fixed, f.floats⟩
  have hs2 := (alloc_empty_step l f1 lib `current_head "current_head" rfl (by
    simp [k27Worker, Nested.entry, k27Allocs, k27GenArgs, mkArgs, ScaleArgs.worker, ScaleArgs.execContext,
      ScalarAlloc.execAllocs, ScalarAlloc.execAlloc, List.find?,
      show (`last_head == `current_head) = Bool.false by decide])).1
  let f2 : Expr.Frame := ⟨f.memory, (`current_head, .region (localScalarReg l "current_head")) :: f1.names,
    `current_head :: f.fixed, f.floats⟩
  have hs3 := (alloc_empty_step l f2 lib `expected_head "expected_head" rfl (by
    simp [k27Worker, Nested.entry, k27Allocs, k27GenArgs, mkArgs, ScaleArgs.worker, ScaleArgs.execContext,
      ScalarAlloc.execAllocs, ScalarAlloc.execAlloc, List.find?,
      show (`last_head == `expected_head) = Bool.false by decide,
      show (`current_head == `expected_head) = Bool.false by decide])).1
  simp only [k27Rb1, stmtsFx, Fx.seq, Fx.ok, hs1, Bind.bind, Except.bind]
  have hf1 : Expr.Frame.mk f.memory ((`token_idx, .integer (-(l : Int))) :: f.names) f.fixed f.floats = f1 := rfl
  rw [hf1, hs2]
  dsimp only
  have hf2 : Expr.Frame.mk f1.memory ((`current_head, .region (localScalarReg l "current_head")) :: f1.names)
      (`current_head :: f1.fixed) f1.floats = f2 := rfl
  rw [hf2, hs3]

open private int32Lit from VeriTile.TileLang.Scale.CursorLoop in
private theorem k27_scopeStop_rb1 (l : Nat) (hl : l < 32) (σ : DistState) :
    let h : Expr.Frame := ⟨σ, k27PreNames l, k27PreFixed l, none⟩
    let fEnt := Unroll.enter h `token_idx_tail 0
    let g : Expr.Frame :=
      ⟨σ, (`expected_head, .region (localScalarReg l "expected_head")) ::
          (`current_head, .region (localScalarReg l "current_head")) ::
          (`token_idx, .integer (-(l : Int))) :: fEnt.names,
       `expected_head :: `current_head :: fEnt.fixed, none⟩
    Unroll.scopeStop (k27Worker l) `token_idx_tail 0 h g
      [Unroll.unit `j 0 (syncWarpStmt :: k27PostJ), k27PostLoopBranch] =
    .ok (k27Rb1 l ++ [Unroll.unit `j 0 (syncWarpStmt :: k27PostJ), k27PostLoopBranch]) := by
  intro h fEnt g
  have hlen : g.names.length - (h.names.length + 1) = 3 := by
    simp [g, fEnt, Unroll.enter, h]
  have hlit : int32Lit (-(l : Int)) = k27TokLit l := by
    cases l with
    | zero => rfl
    | succ n =>
      simp only [int32Lit, k27TokLit]
      have h1 : ¬ ((n : Int) ≤ -1) := by omega
      have h2 : (-1 + -(n : Int)).natAbs = n + 1 := by omega
      simp [h1, h2]
  have hrepW : Unroll.replayWith? h.names `token_idx_tail
      [(`expected_head, .region (localScalarReg l "expected_head")),
       (`current_head, .region (localScalarReg l "current_head")),
       (`token_idx, .integer (-(l : Int)))] = some (k27Rb1 l) := by
    simp [Unroll.replayWith?, k27Rb1, hlit, List.mapM, List.mapM.loop, Pure.pure, Bind.bind, Option.bind]
  have hrepAll := k27Rb1_replayable l hl
  have hfixTok : `token_idx ∉ fEnt.fixed := by
    simp [fEnt, Unroll.enter, h, k27PreFixed, k27InitFixed, sharedBindings, k27M1Consts]; decide
  have hfreshTok : fEnt.names.lookup `token_idx = none := by
    have hne : ∀ k ∈ [`token_idx_tail, `last_head, `token_end_idx,
        `token_start_idx, `tokens_per_channel, `lane_id, `rank_id, `channel_id, `tx,
        WarpShuffle.exchangeName, WarpShuffle.occurrenceName, SyncCut.threadsName, `bx,
        `send_head, `num_ranks, `num_channels, `num_recv_tokens], (`token_idx == k) = Bool.false := by decide
    simp [fEnt, Unroll.enter, h, k27PreNames, k27InitNames, sharedBindings, k27M1Tensors, k27M1Consts,
      List.lookup, hne `token_idx_tail (by simp), hne `last_head (by simp), hne `token_end_idx (by simp),
      hne `token_start_idx (by simp), hne `tokens_per_channel (by simp), hne `lane_id (by simp),
      hne `rank_id (by simp), hne `channel_id (by simp), hne `tx (by simp),
      hne WarpShuffle.exchangeName (by simp), hne WarpShuffle.occurrenceName (by simp),
      hne SyncCut.threadsName (by simp), hne `bx (by simp), hne `send_head (by simp),
      hne `num_ranks (by simp), hne `num_channels (by simp), hne `num_recv_tokens (by simp)]
  have hrb1 := k27_stmtsFx_rb1 l hl fEnt (Ops.libraryAt (k27Worker l).mode (k27Worker l).support (k27Worker l).rounding)
    hfixTok hfreshTok
  unfold Unroll.scopeStop
  rw [hlen]
  change (match Unroll.replayWith? h.names `token_idx_tail
      [(`expected_head, .region (localScalarReg l "expected_head")),
       (`current_head, .region (localScalarReg l "current_head")),
       (`token_idx, .integer (-(l : Int)))] with
    | some Rb =>
      if Rb.all Unroll.replayable then
        match (stmtsFx (k27Worker l) Rb).run fEnt with
        | Except.ok g' =>
          if g'.names = g.names ∧ g'.fixed = g.fixed ∧ g'.floats = g.floats then
            Except.ok (Rb ++ [Unroll.unit `j 0 (syncWarpStmt :: k27PostJ), k27PostLoopBranch])
          else Except.error Unroll.replayRefusal
        | Except.error _ => Except.error Unroll.replayRefusal
      else Except.error Unroll.replayRefusal
    | none => Except.error Unroll.replayRefusal) = _
  rw [hrepW]
  dsimp only
  rw [hrepAll, if_pos rfl, hrb1]
  simp [g, fEnt, Unroll.enter, h]

open private mapNext from VeriTile.TileLang.Scale.WarpShuffleShared in
/-- Shared bump-cut evaluation (`k = 0`) at `k27WaitTodo l` from `k27PreNames l` (no phase binding yet). -/
private theorem k27_cut_bump_eq (l : Nat) (hl : l < 32) (σ : DistState)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor)
    (hterm : p.terminal = none) (hsig : p.signals = []) :
    let f : Expr.Frame := ⟨σ, k27PreNames l, k27PreFixed l, none⟩
    cutInWithPhase {} (k27Worker l) layout (Nested.resume p (k27WaitTodo l)) f =
      .ok (.emitGroup ⟨.thread cta1 0 l, WarpSyncCut.half [] cta1 0 0, .noValue⟩ []
        (fun _ => .ok (k27WaitCursor l))) := by
  intro f
  let fEnt := Unroll.enter f `token_idx_tail 0
  have hfixTok : `token_idx ∉ fEnt.fixed := by
    simp [fEnt, Unroll.enter, f, k27PreFixed, k27InitFixed, sharedBindings, k27M1Consts]; decide
  have hfreshTok : fEnt.names.lookup `token_idx = none := by
    have hne : ∀ k ∈ [`token_idx_tail, `last_head, `token_end_idx,
        `token_start_idx, `tokens_per_channel, `lane_id, `rank_id, `channel_id, `tx,
        WarpShuffle.exchangeName, WarpShuffle.occurrenceName, SyncCut.threadsName, `bx,
        `send_head, `num_ranks, `num_channels, `num_recv_tokens], (`token_idx == k) = Bool.false := by decide
    simp [fEnt, Unroll.enter, f, k27PreNames, k27InitNames, sharedBindings, k27M1Tensors, k27M1Consts,
      List.lookup, hne `token_idx_tail (by simp), hne `last_head (by simp), hne `token_end_idx (by simp),
      hne `token_start_idx (by simp), hne `tokens_per_channel (by simp), hne `lane_id (by simp),
      hne `rank_id (by simp), hne `channel_id (by simp), hne `tx (by simp),
      hne WarpShuffle.exchangeName (by simp), hne WarpShuffle.occurrenceName (by simp),
      hne SyncCut.threadsName (by simp), hne `bx (by simp), hne `send_head (by simp),
      hne `num_ranks (by simp), hne `num_channels (by simp), hne `num_recv_tokens (by simp)]
  have hrb1 := k27_stmtsFx_rb1 l hl fEnt (Ops.libraryAt (k27Worker l).mode (k27Worker l).support (k27Worker l).rounding)
    hfixTok hfreshTok
  let g1 : Expr.Frame :=
    ⟨σ, (`expected_head, .region (localScalarReg l "expected_head")) ::
        (`current_head, .region (localScalarReg l "current_head")) ::
        (`token_idx, .integer (-(l : Int))) :: fEnt.names,
     `expected_head :: `current_head :: fEnt.fixed, none⟩
  have hu1 := k27Wait_unitHead l hl
  have hu2 : Unroll.unitHead? [] (Unroll.unit `j 0 (syncWarpStmt :: k27PostJ)) =
      some (`j, 0, [], syncWarpStmt, k27PostJ) :=
    unitHead_syncWarp [] `j 0 k27PostJ (by decide)
  have hfix1 : f.fixed.contains `token_idx_tail = Bool.false := by
    simp [f, k27PreFixed, k27InitFixed, sharedBindings, k27M1Consts]; decide
  have hfix2 : g1.fixed.contains `j = Bool.false := by
    simp [g1, fEnt, Unroll.enter, f, k27PreFixed, k27InitFixed, sharedBindings, k27M1Consts]; decide
  have hag := k27Worker_agent l hl
  have hres : (Cursor.start (Unroll.enter g1 `j 0) k27PostJ []).resolveWarpBarrier
      [] syncWarpStmt (k27Worker l).agent =
      .ok (.emitGroup ⟨.thread cta1 0 l, WarpSyncCut.half [] cta1 0 0, .noValue⟩ []
        (fun _ => .ok ((Cursor.start (Unroll.enter g1 `j 0) k27PostJ []).warpBarrierNext syncWarpStmt 0))) := by
    rw [hag]
    exact Cursor.resolveWarpBarrier_spec [] _ syncWarpStmt (c := cta1) (w := 0) (t := l)
      (threads := 128) (k := 0)
      (by
        have hne : ∀ k ∈ [`j, `expected_head, `current_head, `token_idx, `token_idx_tail,
            `last_head, `token_end_idx, `token_start_idx, `tokens_per_channel,
            `lane_id, `rank_id, `channel_id, `tx, WarpShuffle.exchangeName, WarpShuffle.occurrenceName],
            (SyncCut.threadsName == k) = Bool.false := by decide
        simp [WarpSyncCut.threadsOf, Cursor.start, Unroll.enter, g1, fEnt, f,
          k27PreNames, k27InitNames, sharedBindings, List.lookup,
          hne `j (by simp), hne `expected_head (by simp), hne `current_head (by simp),
          hne `token_idx (by simp), hne `token_idx_tail (by simp), hne `last_head (by simp),
          hne `token_end_idx (by simp), hne `token_start_idx (by simp),
          hne `tokens_per_channel (by simp), hne `lane_id (by simp), hne `rank_id (by simp),
          hne `channel_id (by simp), hne `tx (by simp),
          hne WarpShuffle.exchangeName (by simp), hne WarpShuffle.occurrenceName (by simp)])
      (by
        have hne : ∀ k ∈ [`j, `expected_head, `current_head, `token_idx, `token_idx_tail,
            `last_head, `token_end_idx, `token_start_idx, `tokens_per_channel,
            `lane_id, `rank_id, `channel_id, `tx, WarpShuffle.exchangeName, WarpShuffle.occurrenceName,
            SyncCut.threadsName, `bx, `send_head, `num_ranks, `num_channels, `num_recv_tokens],
            (WarpSyncCut.phaseName == k) = Bool.false := by decide
        simp [WarpSyncCut.phaseOf, Cursor.start, Unroll.enter, g1, fEnt, f,
          k27PreNames, k27InitNames, sharedBindings, k27M1Tensors, k27M1Consts, List.lookup,
          hne `j (by simp), hne `expected_head (by simp), hne `current_head (by simp),
          hne `token_idx (by simp), hne `token_idx_tail (by simp), hne `last_head (by simp),
          hne `token_end_idx (by simp), hne `token_start_idx (by simp),
          hne `tokens_per_channel (by simp), hne `lane_id (by simp), hne `rank_id (by simp),
          hne `channel_id (by simp), hne `tx (by simp), hne WarpShuffle.exchangeName (by simp),
          hne WarpShuffle.occurrenceName (by simp), hne SyncCut.threadsName (by simp), hne `bx (by simp),
          hne `send_head (by simp), hne `num_ranks (by simp), hne `num_channels (by simp),
          hne `num_recv_tokens (by simp)])
      (by decide) (by decide)
  have hrc : UnifiedLaunch.resolveCut {} (Cursor.start (Unroll.enter g1 `j 0) k27PostJ [])
      syncWarpStmt (k27Worker l).agent layout =
      .ok (.emitGroup ⟨.thread cta1 0 l, WarpSyncCut.half [] cta1 0 0, .noValue⟩ []
        (fun _ => .ok ((Cursor.start (Unroll.enter g1 `j 0) k27PostJ []).warpBarrierNext syncWarpStmt 0))) := by
    simpa [UnifiedLaunch.resolveCut, syncWarpStmt] using hres
  have hexitInner : exitAtWithPhase g1 (Unroll.enter g1 `j 0) `j 0 [] [k27PostLoopBranch]
      ((Cursor.start (Unroll.enter g1 `j 0) k27PostJ []).warpBarrierNext syncWarpStmt 0) =
      .ok { names := (WarpSyncCut.phaseName, .integer 1) :: g1.names
            fixed := g1.fixed, floats := none, pending := none
            todo := [Unroll.unit `j 0 (syncWarpStmt :: k27PostJ), k27PostLoopBranch]
            terminal := none, signals := [] } := by
    have hneP : (WarpSyncCut.phaseName == WarpSyncCut.phaseName) = Bool.true := by decide
    have hneAll : ∀ k ∈ [`j, `expected_head, `current_head, `token_idx, `token_idx_tail,
        `last_head, `token_end_idx, `token_start_idx, `tokens_per_channel, `lane_id, `rank_id,
        `channel_id, `tx, WarpShuffle.exchangeName, WarpShuffle.occurrenceName, SyncCut.threadsName,
        `bx, `send_head, `num_ranks, `num_channels, `num_recv_tokens],
        (WarpSyncCut.phaseName == k) = Bool.false := by decide
    simp [exitAtWithPhase, Unroll.exitAt, Unroll.exitTo, Cursor.warpBarrierNext, Cursor.start, Unroll.enter, g1, fEnt, f,
      k27PreNames, k27InitNames, sharedBindings, k27M1Tensors, k27M1Consts,
      List.lookup, hneP, hneAll `j (by simp), hneAll `expected_head (by simp),
      hneAll `current_head (by simp), hneAll `token_idx (by simp), hneAll `token_idx_tail (by simp),
      hneAll `last_head (by simp), hneAll `token_end_idx (by simp), hneAll `token_start_idx (by simp),
      hneAll `tokens_per_channel (by simp), hneAll `lane_id (by simp), hneAll `rank_id (by simp),
      hneAll `channel_id (by simp), hneAll `tx (by simp), hneAll WarpShuffle.exchangeName (by simp),
      hneAll WarpShuffle.occurrenceName (by simp), hneAll SyncCut.threadsName (by simp),
      hneAll `bx (by simp), hneAll `send_head (by simp), hneAll `num_ranks (by simp),
      hneAll `num_channels (by simp), hneAll `num_recv_tokens (by simp),
      show (0 : Nat) + 1 = 1 from rfl]
  have hexitOuter : exitAtWithPhase f g1 `token_idx_tail 0 (k27Rb1 l) []
      { names := (WarpSyncCut.phaseName, .integer 1) :: g1.names
        fixed := g1.fixed, floats := none, pending := none
        todo := [Unroll.unit `j 0 (syncWarpStmt :: k27PostJ), k27PostLoopBranch]
        terminal := none, signals := [] } =
      .ok (k27WaitCursor l) := by
    have hneP : (WarpSyncCut.phaseName == WarpSyncCut.phaseName) = Bool.true := by decide
    have hneAll : ∀ k ∈ [`expected_head, `current_head, `token_idx, `token_idx_tail,
        `last_head, `token_end_idx, `token_start_idx, `tokens_per_channel, `lane_id, `rank_id,
        `channel_id, `tx, WarpShuffle.exchangeName, WarpShuffle.occurrenceName, SyncCut.threadsName,
        `bx, `send_head, `num_ranks, `num_channels, `num_recv_tokens],
        (WarpSyncCut.phaseName == k) = Bool.false := by decide
    simp [exitAtWithPhase, Unroll.exitAt, Unroll.exitTo, k27WaitCursor, k27WaitTodo, g1, fEnt, Unroll.enter, f,
      k27PreNames, k27InitNames, sharedBindings, k27M1Tensors, k27M1Consts,
      List.lookup, hneP, hneAll `expected_head (by simp), hneAll `current_head (by simp),
      hneAll `token_idx (by simp), hneAll `token_idx_tail (by simp), hneAll `last_head (by simp),
      hneAll `token_end_idx (by simp), hneAll `token_start_idx (by simp),
      hneAll `tokens_per_channel (by simp), hneAll `lane_id (by simp), hneAll `rank_id (by simp),
      hneAll `channel_id (by simp), hneAll `tx (by simp), hneAll WarpShuffle.exchangeName (by simp),
      hneAll WarpShuffle.occurrenceName (by simp), hneAll SyncCut.threadsName (by simp),
      hneAll `bx (by simp), hneAll `send_head (by simp), hneAll `num_ranks (by simp),
      hneAll `num_channels (by simp), hneAll `num_recv_tokens (by simp)]
  have hcutInner : cutInWithPhase {} (k27Worker l) layout
      (Cursor.start g1 [Unroll.unit `j 0 (syncWarpStmt :: k27PostJ), k27PostLoopBranch] []) g1 =
      .ok (.emitGroup ⟨.thread cta1 0 l, WarpSyncCut.half [] cta1 0 0, .noValue⟩ []
        (fun _ => .ok { names := (WarpSyncCut.phaseName, .integer 1) :: g1.names
                        fixed := g1.fixed, floats := none, pending := none
                        todo := [Unroll.unit `j 0 (syncWarpStmt :: k27PostJ), k27PostLoopBranch]
                        terminal := none, signals := [] })) := by
    rw [cutInWithPhase]
    simp only [Cursor.start]
    split
    · rename_i i v Rb t S hu
      rw [hu2] at hu; cases hu
      have hrc' := hrc; dsimp only [Cursor.start] at hrc'
      simp only [hfix2, Bool.false_eq_true, ↓reduceIte, stmtsFx, Fx.ok,
        show (Unroll.unitHead? [] syncWarpStmt).isSome = Bool.false from by simp [Unroll.unitHead?, syncWarpStmt],
        hrc', Functor.map, Except.map, mapNext, Bind.bind, Except.bind]
      congr 2; funext x; simpa [Cursor.start] using hexitInner
    · rename_i hu; rw [hu2] at hu; cases hu
  cases p with | mk p1 p2 p3 p4 p5 p6 p7 =>
  simp only at hterm hsig; subst hterm; subst hsig
  rw [cutInWithPhase]
  simp only [Nested.resume, k27WaitTodo]
  split
  · rename_i i v Rb t S hu
    rw [hu1] at hu; cases hu
    simp only [hfix1, Bool.false_eq_true, ↓reduceIte]
    change (match (stmtsFx (k27Worker l) (k27Rb1 l)).run fEnt with
      | Except.ok g => mapNext (fun c => c >>= exitAtWithPhase f g `token_idx_tail 0 (k27Rb1 l) []) <$>
          if (Unroll.unitHead? [] (Unroll.unit `j 0 (syncWarpStmt :: k27PostJ))).isSome then
            cutInWithPhase {} (k27Worker l) layout (Cursor.start g [Unroll.unit `j 0 (syncWarpStmt :: k27PostJ), k27PostLoopBranch] []) g
          else UnifiedLaunch.resolveCut {} (Cursor.start g [k27PostLoopBranch] []) (Unroll.unit `j 0 (syncWarpStmt :: k27PostJ)) (k27Worker l).agent layout
      | Except.error e => Except.error e) = _
    rw [hrb1]
    have hg1eq : Expr.Frame.mk fEnt.memory
        ((`expected_head, .region (localScalarReg l "expected_head")) ::
         (`current_head, .region (localScalarReg l "current_head")) ::
         (`token_idx, .integer (-(l : Int))) :: fEnt.names)
        (`expected_head :: `current_head :: fEnt.fixed) fEnt.floats = g1 := rfl
    simp only [hg1eq, hu2, Option.isSome_some, ↓reduceIte, hcutInner, Functor.map, Except.map, mapNext,
      Bind.bind, Except.bind]
    congr 2; funext x; exact hexitOuter
  · rename_i hu; rw [hu1] at hu; cases hu

private theorem k27_check_syncWarp_ok (l : Nat) (hl : l < 32) (σ : DistState)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor)
    (hterm : p.terminal = none) (hsig : p.signals = []) :
    let fEnt := Unroll.enter (k27PreFrame l σ) `token_idx_tail 0
    let gOut : Expr.Frame :=
      ⟨σ, (`expected_head, .region (localScalarReg l "expected_head")) ::
          (`current_head, .region (localScalarReg l "current_head")) ::
          (`token_idx, .integer (-(l : Int))) :: fEnt.names,
       `expected_head :: `current_head :: fEnt.fixed, none⟩
    checkWithPhase {} (k27Worker l) layout p (syncWarpStmt :: k27PostJ) (Unroll.enter gOut `j 0) = .ok () := by
  intro fEnt gOut
  let gJ := Unroll.enter gOut `j 0
  have hag := k27Worker_agent l hl
  have hres : (Cursor.start gJ k27PostJ []).resolveWarpBarrier [] syncWarpStmt (k27Worker l).agent =
      .ok (.emitGroup ⟨.thread cta1 0 l, WarpSyncCut.half [] cta1 0 0, .noValue⟩ []
        (fun _ => .ok ((Cursor.start gJ k27PostJ []).warpBarrierNext syncWarpStmt 0))) := by
    rw [hag]
    exact Cursor.resolveWarpBarrier_spec [] _ syncWarpStmt (c := cta1) (w := 0) (t := l)
      (threads := 128) (k := 0)
      (by
        have hne : ∀ k ∈ [`j, `expected_head, `current_head, `token_idx, `token_idx_tail,
            `last_head, `token_end_idx, `token_start_idx, `tokens_per_channel,
            `lane_id, `rank_id, `channel_id, `tx, WarpShuffle.exchangeName, WarpShuffle.occurrenceName],
            (SyncCut.threadsName == k) = Bool.false := by decide
        simp [WarpSyncCut.threadsOf, Cursor.start, gJ, Unroll.enter, gOut, fEnt, k27PreFrame,
          k27PreNames, k27InitNames, sharedBindings, List.lookup,
          hne `j (by simp), hne `expected_head (by simp), hne `current_head (by simp),
          hne `token_idx (by simp), hne `token_idx_tail (by simp), hne `last_head (by simp),
          hne `token_end_idx (by simp), hne `token_start_idx (by simp),
          hne `tokens_per_channel (by simp), hne `lane_id (by simp), hne `rank_id (by simp),
          hne `channel_id (by simp), hne `tx (by simp),
          hne WarpShuffle.exchangeName (by simp), hne WarpShuffle.occurrenceName (by simp)])
      (by
        have hne : ∀ k ∈ [`j, `expected_head, `current_head, `token_idx, `token_idx_tail,
            `last_head, `token_end_idx, `token_start_idx, `tokens_per_channel,
            `lane_id, `rank_id, `channel_id, `tx, WarpShuffle.exchangeName, WarpShuffle.occurrenceName,
            SyncCut.threadsName, `bx, `send_head, `num_ranks, `num_channels, `num_recv_tokens],
            (WarpSyncCut.phaseName == k) = Bool.false := by decide
        simp [WarpSyncCut.phaseOf, Cursor.start, gJ, Unroll.enter, gOut, fEnt, k27PreFrame,
          k27PreNames, k27InitNames, sharedBindings, k27M1Tensors, k27M1Consts, List.lookup,
          hne `j (by simp), hne `expected_head (by simp), hne `current_head (by simp),
          hne `token_idx (by simp), hne `token_idx_tail (by simp), hne `last_head (by simp),
          hne `token_end_idx (by simp), hne `token_start_idx (by simp),
          hne `tokens_per_channel (by simp), hne `lane_id (by simp), hne `rank_id (by simp),
          hne `channel_id (by simp), hne `tx (by simp), hne WarpShuffle.exchangeName (by simp),
          hne WarpShuffle.occurrenceName (by simp), hne SyncCut.threadsName (by simp), hne `bx (by simp),
          hne `send_head (by simp), hne `num_ranks (by simp), hne `num_channels (by simp),
          hne `num_recv_tokens (by simp)])
      (by decide) (by decide)
  cases p with | mk p1 p2 p3 p4 p5 p6 p7 =>
  simp only at hterm hsig; subst hterm; subst hsig
  unfold checkWithPhase
  rw [cutInWithPhase]
  simp only [Nested.resume]
  rw [show Unroll.unitHead? [] syncWarpStmt = none from by simp [Unroll.unitHead?, syncWarpStmt]]
  simp only [UnifiedLaunch.cutAfterWith, Cursor.rest, UnifiedLaunch.resolveCut, syncWarpStmt,
    List.dropWhile, Cursor.site]
  simpa [syncWarpStmt] using congrArg (Functor.map (fun _ => ())) hres

open private mapNext from VeriTile.TileLang.Scale.WarpShuffleShared in
private theorem k27_check_unitJ_ok (l : Nat) (hl : l < 32) (σ : DistState)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor)
    (hterm : p.terminal = none) (hsig : p.signals = []) :
    let fEnt := Unroll.enter (k27PreFrame l σ) `token_idx_tail 0
    let gOut : Expr.Frame :=
      ⟨σ, (`expected_head, .region (localScalarReg l "expected_head")) ::
          (`current_head, .region (localScalarReg l "current_head")) ::
          (`token_idx, .integer (-(l : Int))) :: fEnt.names,
       `expected_head :: `current_head :: fEnt.fixed, none⟩
    checkWithPhase {} (k27Worker l) layout p
      [Unroll.unit `j 0 (syncWarpStmt :: k27PostJ), k27PostLoopBranch] gOut = .ok () := by
  intro fEnt gOut
  have hu2 : Unroll.unitHead? [] (Unroll.unit `j 0 (syncWarpStmt :: k27PostJ)) =
      some (`j, 0, [], syncWarpStmt, k27PostJ) :=
    unitHead_syncWarp [] `j 0 k27PostJ (by decide)
  have hfix2 : gOut.fixed.contains `j = Bool.false := by
    simp [gOut, fEnt, Unroll.enter, k27PreFrame, k27PreFixed, k27InitFixed, sharedBindings, k27M1Consts]; decide
  have hag := k27Worker_agent l hl
  have hres : (Cursor.start (Unroll.enter gOut `j 0) k27PostJ []).resolveWarpBarrier
      [] syncWarpStmt (k27Worker l).agent =
      .ok (.emitGroup ⟨.thread cta1 0 l, WarpSyncCut.half [] cta1 0 0, .noValue⟩ []
        (fun _ => .ok ((Cursor.start (Unroll.enter gOut `j 0) k27PostJ []).warpBarrierNext syncWarpStmt 0))) := by
    rw [hag]
    exact Cursor.resolveWarpBarrier_spec [] _ syncWarpStmt (c := cta1) (w := 0) (t := l)
      (threads := 128) (k := 0)
      (by
        have hne : ∀ k ∈ [`j, `expected_head, `current_head, `token_idx, `token_idx_tail,
            `last_head, `token_end_idx, `token_start_idx, `tokens_per_channel,
            `lane_id, `rank_id, `channel_id, `tx, WarpShuffle.exchangeName, WarpShuffle.occurrenceName],
            (SyncCut.threadsName == k) = Bool.false := by decide
        simp [WarpSyncCut.threadsOf, Cursor.start, Unroll.enter, gOut, fEnt, k27PreFrame,
          k27PreNames, k27InitNames, sharedBindings, List.lookup,
          hne `j (by simp), hne `expected_head (by simp), hne `current_head (by simp),
          hne `token_idx (by simp), hne `token_idx_tail (by simp), hne `last_head (by simp),
          hne `token_end_idx (by simp), hne `token_start_idx (by simp),
          hne `tokens_per_channel (by simp), hne `lane_id (by simp), hne `rank_id (by simp),
          hne `channel_id (by simp), hne `tx (by simp),
          hne WarpShuffle.exchangeName (by simp), hne WarpShuffle.occurrenceName (by simp)])
      (by
        have hne : ∀ k ∈ [`j, `expected_head, `current_head, `token_idx, `token_idx_tail,
            `last_head, `token_end_idx, `token_start_idx, `tokens_per_channel,
            `lane_id, `rank_id, `channel_id, `tx, WarpShuffle.exchangeName, WarpShuffle.occurrenceName,
            SyncCut.threadsName, `bx, `send_head, `num_ranks, `num_channels, `num_recv_tokens],
            (WarpSyncCut.phaseName == k) = Bool.false := by decide
        simp [WarpSyncCut.phaseOf, Cursor.start, Unroll.enter, gOut, fEnt, k27PreFrame,
          k27PreNames, k27InitNames, sharedBindings, k27M1Tensors, k27M1Consts, List.lookup,
          hne `j (by simp), hne `expected_head (by simp), hne `current_head (by simp),
          hne `token_idx (by simp), hne `token_idx_tail (by simp), hne `last_head (by simp),
          hne `token_end_idx (by simp), hne `token_start_idx (by simp),
          hne `tokens_per_channel (by simp), hne `lane_id (by simp), hne `rank_id (by simp),
          hne `channel_id (by simp), hne `tx (by simp), hne WarpShuffle.exchangeName (by simp),
          hne WarpShuffle.occurrenceName (by simp), hne SyncCut.threadsName (by simp), hne `bx (by simp),
          hne `send_head (by simp), hne `num_ranks (by simp), hne `num_channels (by simp),
          hne `num_recv_tokens (by simp)])
      (by decide) (by decide)
  have hrc : UnifiedLaunch.resolveCut {} (Cursor.start (Unroll.enter gOut `j 0) k27PostJ [])
      syncWarpStmt (k27Worker l).agent layout =
      .ok (.emitGroup ⟨.thread cta1 0 l, WarpSyncCut.half [] cta1 0 0, .noValue⟩ []
        (fun _ => .ok ((Cursor.start (Unroll.enter gOut `j 0) k27PostJ []).warpBarrierNext syncWarpStmt 0))) := by
    simpa [UnifiedLaunch.resolveCut, syncWarpStmt] using hres
  cases p with | mk p1 p2 p3 p4 p5 p6 p7 =>
  simp only at hterm hsig; subst hterm; subst hsig
  unfold checkWithPhase
  rw [cutInWithPhase]
  simp only [Nested.resume]
  rw [hu2]
  simp only [hfix2, Bool.false_eq_true, ↓reduceIte, stmtsFx, Fx.ok,
    show (Unroll.unitHead? [] syncWarpStmt).isSome = Bool.false from by simp [Unroll.unitHead?, syncWarpStmt],
    hrc, Functor.map, Except.map]

private theorem programWithPhase_segment_run_of_walk {slot : UnifiedLaunch.CutSlot} {ctx : Worker}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {fuel : Nat} {lib : Ops.Library}
    {p : Cursor} {σ σ' : DistState} {r : List Statement} {f' : Expr.Frame}
    (h : (walkWithPhase slot ctx layout fuel p lib).run (p.frame σ) = .ok (f', r))
    (hm : f'.memory = σ') :
    ((programWithPhase slot ctx layout fuel lib).segment (.ok p)).run σ = some σ' := by
  simp only [programWithPhase, Fx.segment, Walk.fx, Cursor.frame]
  have hf : ({ memory := σ, names := p.names, fixed := p.fixed, floats := p.floats } : Expr.Frame) = p.frame σ := rfl
  rw [hf, h]
  simp only [Functor.map, Except.map, Except.toOption, Option.map]
  exact congrArg some hm

private theorem programWithPhase_next_of_walk {slot : UnifiedLaunch.CutSlot} {ctx : Worker}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {fuel : Nat} {lib : Ops.Library}
    {p : Cursor} {σ : DistState} {r : List Statement} {f' : Expr.Frame} {nxt : Next (Except String Cursor)}
    (hw : (walkWithPhase slot ctx layout fuel p lib).run (p.frame σ) = .ok (f', r))
    (hc : cutInWithPhase slot ctx layout (Nested.resume p r) f' = .ok nxt) :
    (programWithPhase slot ctx layout fuel lib).next (.ok p) σ = nxt := by
  simp [programWithPhase, hw, hc, Bind.bind, Except.bind, Except.toOption]

private def k27Lane0AfterLdMem (σ : DistState) : DistState :=
  ((σ.putCell ⟨.local cta1 0, ⟨"current_head"⟩, 0⟩ (VeriTile.Triton.MemCell.of .int 42)).putCell
    ⟨.local cta1 0, ⟨"expected_head"⟩, 0⟩ (VeriTile.Triton.MemCell.of .int 0)).putCell
    (k27ExAddr 0) (VeriTile.Triton.MemCell.of .int 42)

open private invokeWritesCell argVal keywordTouchesCell from VeriTile.TileLang.Scale.CursorLoop in
open private intBound from VeriTile.TileLang.Exec.Stmt in
open private Expr.assign from VeriTile.TileLang.DSL.Expr in
/-- **Lane 0 post-`T.ld` step (`k27Lane0AfterLdCursor` → `k27WaitCursor 0`):**
Writes `current_head[0] = 42`, `expected_head[0] = 0`, `k27ExAddr 0 = 42`, reads only
lane 0's local space, and emits `WarpSyncCut.half [] cta1 0 0` (`bump 0`). -/
private theorem k27_lane0_afterLd_step (σ : DistState)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (fuel : Nat) (lib : Ops.Library)
    (hOcc : (σ.cell ⟨.local cta1 0, ⟨"#warp_occurrence"⟩, 0⟩).readAs .int = some 0) :
    let pr := programWithPhase {} (k27Worker 0) layout fuel lib
    (pr.segment (.ok k27Lane0AfterLdCursor)).run σ = some (k27Lane0AfterLdMem σ) ∧
    (∀ p ∈ (pr.segment (.ok k27Lane0AfterLdCursor)).reads σ, p.space = .local cta1 0) ∧
    (∀ p ∈ (pr.segment (.ok k27Lane0AfterLdCursor)).writes σ,
      p.space = .local cta1 0 ∨ p = k27ExAddr 0) ∧
    k27ExAddr 0 ∈ (pr.segment (.ok k27Lane0AfterLdCursor)).writes σ ∧
    pr.next (.ok k27Lane0AfterLdCursor) σ =
      .emitGroup ⟨.thread cta1 0 0, WarpSyncCut.half [] cta1 0 0, .noValue⟩ []
        (fun _ => .ok (k27WaitCursor 0)) := by
  intro pr
  let p := k27Lane0AfterLdCursor
  let f0 := p.frame σ
  let body := k27Rb0 ++ .assign (.index `current_head [.atIndex (.integer 0)]) (.integer 42) :: k27AfterLdTail
  let lfU : LoopForm :=
    { schedule := .serial
      ranges := [{ binder := `token_idx_tail, start := .integer 0, stop := .integer (0 + 1), step := .integer 1 }]
      body := body }
  have hnoStop : Unroll.stop [] (Unroll.unit `token_idx_tail 0 body) = Bool.false := by
    unfold Unroll.stop Unroll.unit Unroll.unitHead?
    simp [body, k27Rb0, Cursor.site, Unroll.replayable, Unroll.replayValue, List.dropWhile]
    rw [Unroll.unitHead?]; intro _ _ _ _ h; cases h
  have hdynU : Unroll.dynamicCells? (Unroll.threadScalarCells (k27Worker 0).allocs) []
      (Unroll.unit `token_idx_tail 0 body) = some (lfU, `token_idx_tail, body) := by
    have hstop : Macro.anyNestedList (Unroll.stop []) body = Bool.true := by
      simp [body, k27Rb0, k27AfterLdTail, k27ForJStmt, k27ForJBodyRew, syncWarpStmt,
        Macro.anyNestedList, Macro.anyNested, Unroll.stop, Cursor.site]
    have hform : (Unroll.unit `token_idx_tail 0 body).loopForm = .ok lfU := rfl
    have hadm : Unroll.headerAdmitted (Unroll.threadScalarCells (k27Worker 0).allocs) lfU body = Bool.true := by
      have hc : Unroll.headerCellsVs (loopValues lfU) = some [] := by
        simp [Unroll.headerCellsVs, Unroll.headerCellsV, loopValues, lfU]
      have hw : Unroll.writesCellL [] body = Bool.false := by
        simp [Unroll.writesCellL, Unroll.writesCellS, Unroll.valueWritesCell, Unroll.indicesWriteCell,
          Unroll.argsWriteCell, invokeWritesCell, Unroll.dstTouchesCell, argVal, keywordTouchesCell,
          body, k27Rb0, k27AfterLdTail, k27ForJStmt, k27ForJBodyRew, cellPlace, syncWarpStmt, k27PostJ,
          k27PostLoopBranch, WarpShuffle.advance, WarpShuffle.occurrence]
      simp [Unroll.headerAdmitted, hc, hw]
    unfold Unroll.dynamicCells?
    dsimp only [Unroll.unit] at hform ⊢
    rw [hform]
    simp only [hstop, hadm, Bool.and_self]
    rfl
  have hplanU : Unroll.dynPlan lfU `token_idx_tail f0 = .ok [0] ∧ planReads f0 lfU = ∅ := by
    have h0 : Expr.eval f0 (.integer 0) = .ok (.integer 0) := by
      rw [Expr.eval]; simp [Bind.bind, Except.bind, Pure.pure, Except.pure]
    have h1 : Expr.eval f0 (.integer 1) = .ok (.integer 1) := by
      rw [Expr.eval]; simp [Bind.bind, Except.bind, Pure.pure, Except.pure]
    have hfix : `token_idx_tail ∉ f0.fixed := by
      simp [f0, p, k27Lane0AfterLdCursor, Cursor.frame, k27PreFixed, k27InitFixed, sharedBindings, k27M1Consts]; decide
    have hfixC : f0.fixed.contains `token_idx_tail = Bool.false := by
      simp [f0, p, k27Lane0AfterLdCursor, Cursor.frame, k27PreFixed, k27InitFixed, sharedBindings, k27M1Consts]; decide
    refine ⟨?_, ?_⟩
    · unfold Unroll.dynPlan
      have hpl : loopPlan f0 lfU = .ok [[(`token_idx_tail, .integer 0)]] := by
        simp [loopPlan, loopPlanWith, intBound, lfU, h0, h1, hfix, hfixC,
          Bind.bind, Except.bind, Pure.pure, Except.pure]
      rw [hpl]
      simp [lfU, Unroll.natValues, Bind.bind, Except.bind, Pure.pure, Except.pure]
      rfl
    · ext q; simp [planReads, lfU, loopValues, Expr.evalReads]
  let fEnt := Unroll.enter f0 `token_idx_tail 0
  have hfixTok : `token_idx ∉ fEnt.fixed := by
    simp [fEnt, Unroll.enter, f0, p, k27Lane0AfterLdCursor, Cursor.frame, k27PreFixed, k27InitFixed,
      sharedBindings, k27M1Consts]; decide
  have hfreshTok : fEnt.names.lookup `token_idx = none := by
    have hne : ∀ k ∈ [`token_idx_tail, `last_head, `token_end_idx,
        `token_start_idx, `tokens_per_channel, `lane_id, `rank_id, `channel_id, `tx,
        WarpShuffle.exchangeName, WarpShuffle.occurrenceName, SyncCut.threadsName, `bx,
        `send_head, `num_ranks, `num_channels, `num_recv_tokens], (`token_idx == k) = Bool.false := by decide
    simp [fEnt, Unroll.enter, f0, p, k27Lane0AfterLdCursor, Cursor.frame, k27PreNames, k27InitNames,
      sharedBindings, k27M1Tensors, k27M1Consts, List.lookup,
      hne `token_idx_tail (by simp), hne `last_head (by simp), hne `token_end_idx (by simp),
      hne `token_start_idx (by simp), hne `tokens_per_channel (by simp), hne `lane_id (by simp),
      hne `rank_id (by simp), hne `channel_id (by simp), hne `tx (by simp),
      hne WarpShuffle.exchangeName (by simp), hne WarpShuffle.occurrenceName (by simp),
      hne SyncCut.threadsName (by simp), hne `bx (by simp), hne `send_head (by simp),
      hne `num_ranks (by simp), hne `num_channels (by simp), hne `num_recv_tokens (by simp)]
  let f1 : Expr.Frame := ⟨σ, (`token_idx, .integer 0) :: fEnt.names, fEnt.fixed, none⟩
  have hs1 : (stmtFx (k27Worker 0) (.assign (.variable `token_idx) (.integer 0)) lib).run fEnt = .ok f1 ∧
      (stmtFx (k27Worker 0) (.assign (.variable `token_idx) (.integer 0)) lib).reads fEnt = ∅ ∧
      (stmtFx (k27Worker 0) (.assign (.variable `token_idx) (.integer 0)) lib).writes fEnt = ∅ := by
    have h0 : Expr.eval fEnt (.integer 0) = .ok (.integer 0) := by
      rw [Expr.eval]; simp [Bind.bind, Except.bind, Pure.pure, Except.pure]
    simp [stmtFx, stepFx, Expr.step, Expr.assign, Expr.stepReads, Expr.stepWrites, Expr.evalReads,
      hfixTok, hfreshTok, h0, Bind.bind, Except.bind, Pure.pure, Except.pure]
    rfl
  let f2 : Expr.Frame := ⟨σ, (`current_head, .region (localScalarReg 0 "current_head")) :: f1.names,
    `current_head :: f1.fixed, none⟩
  have hs2 := alloc_empty_step 0 f1 lib `current_head "current_head" rfl (by
    simp [k27Worker, Nested.entry, k27Allocs, k27GenArgs, mkArgs, ScaleArgs.worker, ScaleArgs.execContext,
      ScalarAlloc.execAllocs, ScalarAlloc.execAlloc, List.find?,
      show (`last_head == `current_head) = Bool.false by decide])
  let σCh : DistState := σ.putCell ⟨.local cta1 0, ⟨"current_head"⟩, 0⟩ (VeriTile.Triton.MemCell.of .int 42)
  let f3 : Expr.Frame := ⟨σCh, f2.names, f2.fixed, none⟩
  have hs3 := assign_local0_int_step (k27Worker 0) lib f2 `current_head
    ⟨.local cta1 0, ⟨"current_head"⟩, 0⟩ (.integer 42) 42
    (by simp [f2, List.lookup, localScalarReg])
    (by rw [Expr.eval]; simp [Bind.bind, Except.bind, Pure.pure, Except.pure])
    (by simp [Expr.evalReads])
  have hOccCh : (σCh.cell ⟨.local cta1 0, ⟨"#warp_occurrence"⟩, 0⟩).readAs .int = some 0 := by
    have hne : (⟨.local cta1 0, ⟨"#warp_occurrence"⟩, 0⟩ : Addr) ≠ ⟨.local cta1 0, ⟨"current_head"⟩, 0⟩ := by
      intro h; have := congrArg (fun a => a.region.name) h; simp at this
    simp [σCh, DistState.putCell, Function.update, hne, hOcc]
  have hChCh : (σCh.cell ⟨.local cta1 0, ⟨"current_head"⟩, 0⟩).readAs .int = some 42 := by
    simp [σCh, DistState.putCell, Function.update]
  let σOut : DistState := k27Lane0AfterLdMem σ
  let gOut : Expr.Frame := ⟨σOut, (`expected_head, .region (localScalarReg 0 "expected_head")) :: f3.names,
    `expected_head :: f3.fixed, none⟩
  have htail := k27_from_expectedHead_to_bump 0 (by decide) σCh 42 rfl (by decide) hOccCh hChCh
    (checkWithPhase {} (k27Worker 0) layout p) lib fuel (.leaf (checkWithPhase {} (k27Worker 0) layout p []) [])
    (by simpa [f3, f2, f1, fEnt, f0, p, k27Lane0AfterLdCursor, Cursor.frame, k27PreFrame, Unroll.enter] using
      k27_check_syncWarp_ok 0 (by decide) σOut layout p rfl rfl)
    (by simpa [f3, f2, f1, fEnt, f0, p, k27Lane0AfterLdCursor, Cursor.frame, k27PreFrame, Unroll.enter] using
      k27_check_unitJ_ok 0 (by decide) σOut layout p rfl rfl)
  -- Walk of `body`
  have hbody :
      let Wb := CursorWhile.walkL (k27Worker 0) [] (checkWithPhase {} (k27Worker 0) layout p) lib fuel none none
        body [] (.leaf (checkWithPhase {} (k27Worker 0) layout p []) [])
      Wb.run fEnt = .ok (gOut, [Unroll.unit `j 0 (syncWarpStmt :: k27PostJ), k27PostLoopBranch]) ∧
      (∀ q ∈ Wb.reads fEnt, q.space = .local cta1 0) ∧
      (∀ q ∈ Wb.writes fEnt, q.space = .local cta1 0 ∨ q = k27ExAddr 0) ∧
      k27ExAddr 0 ∈ Wb.writes fEnt := by
    intro Wb
    have hw1 := walkL_assign_step (k27Worker 0) (checkWithPhase {} (k27Worker 0) layout p) lib fuel
      (p := .variable `token_idx) (v := .integer 0)
      (ss := .assign (.variable `current_head) (.call `T.alloc_var []) ::
             .assign (.index `current_head [.atIndex (.integer 0)]) (.integer 42) :: k27AfterLdTail)
      (after := []) (K := .leaf (checkWithPhase {} (k27Worker 0) layout p []) []) rfl hs1.1
    have hw2 := walkL_assign_step (k27Worker 0) (checkWithPhase {} (k27Worker 0) layout p) lib fuel
      (p := .variable `current_head) (v := .call `T.alloc_var [])
      (ss := .assign (.index `current_head [.atIndex (.integer 0)]) (.integer 42) :: k27AfterLdTail)
      (after := []) (K := .leaf (checkWithPhase {} (k27Worker 0) layout p []) []) rfl hs2.1
    have hf2eq : Expr.Frame.mk f1.memory ((`current_head, .region (localScalarReg 0 "current_head")) :: f1.names)
        (`current_head :: f1.fixed) f1.floats = f2 := rfl
    have hw3 := walkL_assign_step (k27Worker 0) (checkWithPhase {} (k27Worker 0) layout p) lib fuel
      (p := .index `current_head [.atIndex (.integer 0)]) (v := .integer 42)
      (ss := k27AfterLdTail) (after := []) (K := .leaf (checkWithPhase {} (k27Worker 0) layout p []) []) rfl hs3.1
    have h42 : (Int32.ofInt 42).toInt = 42 := rfl
    have hf3eq : Expr.Frame.mk (f2.memory.putCell ⟨.local cta1 0, ⟨"current_head"⟩, 0⟩
        (VeriTile.Triton.MemCell.of .int (Int32.ofInt 42).toInt)) f2.names f2.fixed f2.floats = f3 := by rw [h42]
    have ht1 : (CursorWhile.walkL (k27Worker 0) [] (checkWithPhase {} (k27Worker 0) layout p) lib fuel none none
        k27AfterLdTail [] (.leaf (checkWithPhase {} (k27Worker 0) layout p []) [])).run f3 =
        .ok (gOut, [Unroll.unit `j 0 (syncWarpStmt :: k27PostJ), k27PostLoopBranch]) := htail.1
    refine ⟨?_, ?_, ?_, ?_⟩
    · show Wb.run fEnt = _
      dsimp only [Wb, body, k27Rb0, List.cons_append, List.nil_append]
      rw [hw1.1, hw2.1, hf2eq, hw3.1, hf3eq, ht1]
    · intro q hq
      dsimp only [Wb, body, k27Rb0, List.cons_append, List.nil_append] at hq
      rw [hw1.2.1, hs1.2.1, hw2.2.1, hs2.2.1, hf2eq, hw3.2.1, hs3.2.1, hf3eq,
        Set.empty_union, Set.empty_union, Set.empty_union] at hq
      exact htail.2.1 q hq
    · intro q hq
      dsimp only [Wb, body, k27Rb0, List.cons_append, List.nil_append] at hq
      rw [hw1.2.2, hs1.2.2, hw2.2.2, hs2.2.2, hf2eq, hw3.2.2, hs3.2.2, hf3eq,
        Set.empty_union, Set.empty_union, Set.mem_union, Set.mem_singleton_iff] at hq
      rcases hq with rfl | hrest
      · exact Or.inl rfl
      · exact htail.2.2.1 q hrest
    · show k27ExAddr 0 ∈ Wb.writes fEnt
      dsimp only [Wb, body, k27Rb0, List.cons_append, List.nil_append]
      rw [hw1.2.2, hs1.2.2, hw2.2.2, hs2.2.2, hf2eq, hw3.2.2, hs3.2.2, hf3eq]
      exact Or.inr (Or.inr (Or.inr htail.2.2.2))
  have hcutBump := k27_cut_bump_eq 0 (by decide) σOut layout p rfl rfl
  have hchkBump : checkWithPhase {} (k27Worker 0) layout p (k27WaitTodo 0) ⟨σOut, k27PreNames 0, k27PreFixed 0, none⟩ = .ok () := by
    simp [checkWithPhase, hcutBump]
  have hscOuter : Unroll.scopeStop (k27Worker 0) `token_idx_tail 0 ⟨σOut, k27PreNames 0, k27PreFixed 0, none⟩ gOut
      [Unroll.unit `j 0 (syncWarpStmt :: k27PostJ), k27PostLoopBranch] =
      .ok (k27Rb1 0 ++ [Unroll.unit `j 0 (syncWarpStmt :: k27PostJ), k27PostLoopBranch]) :=
    k27_scopeStop_rb1 0 (by decide) σOut
  have hu2 : Unroll.unitHead? [] (Unroll.unit `j 0 (syncWarpStmt :: k27PostJ)) =
      some (`j, 0, [], syncWarpStmt, k27PostJ) := unitHead_syncWarp [] `j 0 k27PostJ (by decide)
  have hwalk : (walkWithPhase {} (k27Worker 0) layout fuel p lib).run f0 =
      .ok (⟨σOut, k27PreNames 0, k27PreFixed 0, none⟩, k27WaitTodo 0) := by
    have hns' := hnoStop; have hd' := hdynU
    dsimp only [Unroll.unit] at hns' hd'
    have hptodo : p.todo = [Statement.loop [`token_idx_tail] `T.serial [Argument.pos (Value.integer 0), Argument.pos (Value.integer (0 + 1))] body] := rfl
    have hpsig : p.signals = [] := rfl
    have hwbp : LocalWord.writeback (k27Worker 0) p.pending = Fx.ok := rfl
    simp only [walkWithPhase, hptodo, hpsig, hwbp,
      Walk.seq, Fx.ok, CursorWhile.walkL, CursorWhile.walkLWith, CursorWhile.walkSWith,
      hns', hd', Bool.false_eq_true, ↓reduceIte, Walk.cond,
      Unroll.dynK, Unroll.scopeW, Unroll.units, List.map_nil, List.nil_append, List.append_nil,
      Bind.bind, Except.bind]
    rw [hplanU.1]
    dsimp only
    change (CursorWhile.walkL (k27Worker 0) [] (checkWithPhase {} (k27Worker 0) layout p) lib fuel none none
      body [] (.leaf (checkWithPhase {} (k27Worker 0) layout p []) [])).run fEnt >>= _ = _
    rw [hbody.1]
    simp only [Unroll.iterCont, hu2, Option.isSome_some, Bool.or_true, ↓reduceIte, Walk.cond, Bind.bind, Except.bind]
    have hf0eq : Expr.Frame.mk gOut.memory f0.names f0.fixed f0.floats = ⟨σOut, k27PreNames 0, k27PreFixed 0, none⟩ := rfl
    rw [hf0eq, hscOuter]
    dsimp only [k27WaitTodo] at hchkBump
    simp [Walk.leaf, Unroll.units, hchkBump, k27WaitTodo]
  refine ⟨programWithPhase_segment_run_of_walk hwalk rfl, ?_, ?_, ?_,
    programWithPhase_next_of_walk hwalk hcutBump⟩
  · intro q hq
    change q ∈ (walkWithPhase {} (k27Worker 0) layout fuel p lib).reads f0 at hq
    have hns' := hnoStop; have hd' := hdynU
    dsimp only [Unroll.unit] at hns' hd'
    have hptodo : p.todo = [Statement.loop [`token_idx_tail] `T.serial [Argument.pos (Value.integer 0), Argument.pos (Value.integer (0 + 1))] body] := rfl
    have hpsig : p.signals = [] := rfl
    have hwbp : LocalWord.writeback (k27Worker 0) p.pending = Fx.ok := rfl
    simp only [walkWithPhase, hptodo, hpsig, hwbp,
      Walk.seq, Walk.fx, Fx.seq, Fx.ok, CursorWhile.walkL, CursorWhile.walkLWith, CursorWhile.walkSWith,
      hns', hd', Bool.false_eq_true, ↓reduceIte, Walk.cond, Fx.cond,
      Unroll.dynK, Unroll.scopeW, Unroll.units, List.map_nil, List.nil_append, List.append_nil,
      Set.empty_union] at hq
    rw [hplanU.1, hplanU.2] at hq
    simp only [Set.empty_union, Set.mem_union] at hq
    rcases hq with hR | hRest
    · exact hbody.2.1 q hR
    · change q ∈ (match (CursorWhile.walkL (k27Worker 0) [] (checkWithPhase {} (k27Worker 0) layout p) lib fuel none none
          body [] (.leaf (checkWithPhase {} (k27Worker 0) layout p []) [])).run fEnt with
        | .ok gr => (Unroll.iterCont (k27Worker 0) [] (checkWithPhase {} (k27Worker 0) layout p) `token_idx_tail 0 [] _ gr.1 gr.2).reads { f0 with memory := gr.1.memory }
        | .error _ => ∅) at hRest
      rw [hbody.1] at hRest
      simp only [Unroll.iterCont, hu2, Option.isSome_some, Bool.or_true, ↓reduceIte, Walk.cond, Fx.cond, Set.empty_union] at hRest
      have hf0eq : Expr.Frame.mk gOut.memory f0.names f0.fixed f0.floats = ⟨σOut, k27PreNames 0, k27PreFixed 0, none⟩ := rfl
      rw [hf0eq, hscOuter] at hRest
      dsimp only [k27WaitTodo] at hchkBump
      simp [Walk.leaf, Walk.fx, Unroll.units, Fx.cond, Fx.ok, hchkBump] at hRest
  · intro q hq
    change q ∈ (walkWithPhase {} (k27Worker 0) layout fuel p lib).writes f0 at hq
    have hns' := hnoStop; have hd' := hdynU
    dsimp only [Unroll.unit] at hns' hd'
    have hptodo : p.todo = [Statement.loop [`token_idx_tail] `T.serial [Argument.pos (Value.integer 0), Argument.pos (Value.integer (0 + 1))] body] := rfl
    have hpsig : p.signals = [] := rfl
    have hwbp : LocalWord.writeback (k27Worker 0) p.pending = Fx.ok := rfl
    simp only [walkWithPhase, hptodo, hpsig, hwbp,
      Walk.seq, Walk.fx, Fx.seq, Fx.ok, CursorWhile.walkL, CursorWhile.walkLWith, CursorWhile.walkSWith,
      hns', hd', Bool.false_eq_true, ↓reduceIte, Walk.cond, Fx.cond,
      Unroll.dynK, Unroll.scopeW, Unroll.units, List.map_nil, List.nil_append, List.append_nil,
      Set.empty_union] at hq
    rw [hplanU.1] at hq
    simp only [Set.mem_union] at hq
    rcases hq with hW | hRest
    · exact hbody.2.2.1 q hW
    · change q ∈ (match (CursorWhile.walkL (k27Worker 0) [] (checkWithPhase {} (k27Worker 0) layout p) lib fuel none none
          body [] (.leaf (checkWithPhase {} (k27Worker 0) layout p []) [])).run fEnt with
        | .ok gr => (Unroll.iterCont (k27Worker 0) [] (checkWithPhase {} (k27Worker 0) layout p) `token_idx_tail 0 [] _ gr.1 gr.2).writes { f0 with memory := gr.1.memory }
        | .error _ => ∅) at hRest
      rw [hbody.1] at hRest
      simp only [Unroll.iterCont, hu2, Option.isSome_some, Bool.or_true, ↓reduceIte, Walk.cond, Fx.cond] at hRest
      have hf0eq : Expr.Frame.mk gOut.memory f0.names f0.fixed f0.floats = ⟨σOut, k27PreNames 0, k27PreFixed 0, none⟩ := rfl
      rw [hf0eq, hscOuter] at hRest
      dsimp only [k27WaitTodo] at hchkBump
      simp [Walk.leaf, Walk.fx, Unroll.units, Fx.cond, Fx.ok, hchkBump] at hRest
  · change k27ExAddr 0 ∈ (walkWithPhase {} (k27Worker 0) layout fuel p lib).writes f0
    have hns' := hnoStop; have hd' := hdynU
    dsimp only [Unroll.unit] at hns' hd'
    have hptodo : p.todo = [Statement.loop [`token_idx_tail] `T.serial [Argument.pos (Value.integer 0), Argument.pos (Value.integer (0 + 1))] body] := rfl
    have hpsig : p.signals = [] := rfl
    have hwbp : LocalWord.writeback (k27Worker 0) p.pending = Fx.ok := rfl
    simp only [walkWithPhase, hptodo, hpsig, hwbp,
      Walk.seq, Walk.fx, Fx.seq, Fx.ok, CursorWhile.walkL, CursorWhile.walkLWith, CursorWhile.walkSWith,
      hns', hd', Bool.false_eq_true, ↓reduceIte, Walk.cond, Fx.cond,
      Unroll.dynK, Unroll.scopeW, Unroll.units, List.map_nil, List.nil_append, List.append_nil,
      Set.empty_union]
    rw [hplanU.1]
    exact Or.inl hbody.2.2.2


private theorem walkL_branch_step (ctx : Worker) (chk : List Statement → Expr.Frame → Except String Unit)
    (lib : Ops.Library) (fuel : Nat) (c : Value) (yes no after : List Statement) (K : Walk)
    (f : Expr.Frame) (b : Bool)
    (hctrl : (CursorWhile.hasStopOrCtrl [] yes || CursorWhile.hasStopOrCtrl [] no) = Bool.true)
    (heval : Expr.eval f c = .ok (.boolean b)) :
    let arm := if b then yes else no
    (CursorWhile.walkL ctx [] chk lib fuel none none (.branch c yes no :: after) [] K).run f =
      (CursorWhile.walkL ctx [] chk lib fuel none none arm after (CursorWhile.walkL ctx [] chk lib fuel none none after [] K)).run f ∧
    (CursorWhile.walkL ctx [] chk lib fuel none none (.branch c yes no :: after) [] K).reads f =
      Expr.evalReads f c ∪ (CursorWhile.walkL ctx [] chk lib fuel none none arm after (CursorWhile.walkL ctx [] chk lib fuel none none after [] K)).reads f ∧
    (CursorWhile.walkL ctx [] chk lib fuel none none (.branch c yes no :: after) [] K).writes f =
      (CursorWhile.walkL ctx [] chk lib fuel none none arm after (CursorWhile.walkL ctx [] chk lib fuel none none after [] K)).writes f := by
  have hstop : Unroll.stop [] (.branch c yes no) = Bool.false := by
    simp [Unroll.stop, Cursor.site, Unroll.unitHead?]
  cases b <;>
    simp [CursorWhile.walkL, CursorWhile.walkLWith, CursorWhile.walkSWith,
      hstop, hctrl, Walk.cond, Walk.fx, Fx.cond, Bind.bind, Except.bind, heval, List.append_nil]

open private Expr.binary Expr.assign Expr.negate Expr.int32 from VeriTile.TileLang.DSL.Expr in
private theorem k27_bin_sub_zero (l : Nat) (hl : l < 32) :
    Expr.binary none .sub (.integer 0) (.integer l) = .ok (.integer (-(l : Int))) := by
  have h : ∀ k : Fin 32, Expr.binary none .sub (.integer 0) (.integer k.1) = .ok (.integer (-(k.1 : Int))) := by
    intro k; fin_cases k <;> rfl
  exact h ⟨l, hl⟩

open private Expr.binary from VeriTile.TileLang.DSL.Expr in
private theorem k27_bin_ge_neg_zero (l : Nat) (hl : l < 32) (hl0 : l ≠ 0) :
    Expr.binary none .ge (.integer (-(l : Int))) (.integer 0) = .ok (.boolean Bool.false) := by
  have h : ∀ k : Fin 32, k.1 ≠ 0 →
      Expr.binary none .ge (.integer (-(k.1 : Int))) (.integer 0) = .ok (.boolean Bool.false) := by
    intro k hk; fin_cases k
    · exact absurd rfl hk
    all_goals rfl
  exact h ⟨l, hl⟩ hl0

private def k27LaneGe1AfterInitMem (l : Nat) (σ : DistState) : DistState :=
  (((k27PreMem l σ).putCell ⟨.local cta1 l, ⟨"current_head"⟩, 0⟩ (VeriTile.Triton.MemCell.of .int (-1))).putCell
    ⟨.local cta1 l, ⟨"expected_head"⟩, 0⟩ (VeriTile.Triton.MemCell.of .int 0)).putCell
    (k27ExAddr l) (VeriTile.Triton.MemCell.of .int (-1))

open private Expr.binary Expr.assign Expr.negate Expr.int32 from VeriTile.TileLang.DSL.Expr in
/-- **Parametric outer-loop walk for lanes `1 ≤ l < 32`:**
Starting from `k27PreFrame l σ` (the exact output of `k27_prefix_walk l`), walks `k27OuterLoopWith (k27ForJBodyRew l)`
to `k27WaitTodo l` with memory `k27LaneGe1AfterInitMem l σ`, reading only `.local cta1 l` and
writing only `.local cta1 l ∪ {k27ExAddr l}`. -/
private theorem k27_lane_ge1_init_outer (l : Nat) (hl : l < 32) (hl0 : l ≠ 0) (σ : DistState)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (fuel : Nat) (lib : Ops.Library)
    (p : Cursor) (hterm : p.terminal = none) (hsig : p.signals = []) (K : Walk) :
    let chk := checkWithPhase {} (k27Worker l) layout p
    let Wloop := CursorWhile.walkL (k27Worker l) [] chk lib fuel none none
      [k27OuterLoopWith (k27ForJBodyRew l)] [] K
    Wloop.run (k27PreFrame l σ) =
      .ok (⟨k27LaneGe1AfterInitMem l σ, k27PreNames l, k27PreFixed l, none⟩, k27WaitTodo l) ∧
    (∀ q ∈ Wloop.reads (k27PreFrame l σ), q.space = .local cta1 l) ∧
    (∀ q ∈ Wloop.writes (k27PreFrame l σ), q.space = .local cta1 l ∨ q = k27ExAddr l) := by
  intro chk Wloop
  let f0 := k27PreFrame l σ
  let fEnt := Unroll.enter f0 `token_idx_tail 0
  have hfixTok : `token_idx ∉ fEnt.fixed := by
    simp [fEnt, Unroll.enter, f0, k27PreFrame, k27PreFixed, k27InitFixed, sharedBindings, k27M1Consts]; decide
  have hfreshTok : fEnt.names.lookup `token_idx = none := by
    have hne : ∀ k ∈ [`token_idx_tail, `last_head, `token_end_idx,
        `token_start_idx, `tokens_per_channel, `lane_id, `rank_id, `channel_id, `tx,
        WarpShuffle.exchangeName, WarpShuffle.occurrenceName, SyncCut.threadsName, `bx,
        `send_head, `num_ranks, `num_channels, `num_recv_tokens], (`token_idx == k) = Bool.false := by decide
    simp [fEnt, Unroll.enter, f0, k27PreFrame, k27PreNames, k27InitNames, sharedBindings, k27M1Tensors, k27M1Consts,
      List.lookup, hne `token_idx_tail (by simp), hne `last_head (by simp), hne `token_end_idx (by simp),
      hne `token_start_idx (by simp), hne `tokens_per_channel (by simp), hne `lane_id (by simp),
      hne `rank_id (by simp), hne `channel_id (by simp), hne `tx (by simp),
      hne WarpShuffle.exchangeName (by simp), hne WarpShuffle.occurrenceName (by simp),
      hne SyncCut.threadsName (by simp), hne `bx (by simp), hne `send_head (by simp),
      hne `num_ranks (by simp), hne `num_channels (by simp), hne `num_recv_tokens (by simp)]
  -- Step 1: `token_idx = token_idx_tail - lane_id` -> `-l`
  have hevTok : Expr.eval fEnt (.binary .sub (.ident `token_idx_tail) (.ident `lane_id)) =
      .ok (.integer (-(l : Int))) := by
    have ht : Expr.eval fEnt (.ident `token_idx_tail) = .ok (.integer 0) := by
      rw [Expr.eval]; simp [fEnt, Unroll.enter, Pure.pure, Except.pure]
    have hlEv : Expr.eval fEnt (.ident `lane_id) = .ok (.integer l) := by
      have hne : ∀ k ∈ [`token_idx_tail, `last_head, `token_end_idx, `token_start_idx, `tokens_per_channel],
          (`lane_id == k) = Bool.false := by decide
      rw [Expr.eval]; simp [fEnt, Unroll.enter, f0, k27PreFrame, k27PreNames, List.lookup,
        hne `token_idx_tail (by simp), hne `last_head (by simp), hne `token_end_idx (by simp),
        hne `token_start_idx (by simp), hne `tokens_per_channel (by simp), Pure.pure, Except.pure]
    rw [Expr.eval]; simp only [ht, hlEv, show fEnt.floats = none from rfl, Bind.bind, Except.bind]
    · exact k27_bin_sub_zero l hl
    · intro h; cases h
    · intro h; cases h
  let f1 : Expr.Frame := ⟨k27PreMem l σ, (`token_idx, .integer (-(l : Int))) :: fEnt.names, fEnt.fixed, none⟩
  have hs1 : (stmtFx (k27Worker l) (.assign (.variable `token_idx) (.binary .sub (.ident `token_idx_tail) (.ident `lane_id))) lib).run fEnt = .ok f1 ∧
      (stmtFx (k27Worker l) (.assign (.variable `token_idx) (.binary .sub (.ident `token_idx_tail) (.ident `lane_id))) lib).reads fEnt = ∅ ∧
      (stmtFx (k27Worker l) (.assign (.variable `token_idx) (.binary .sub (.ident `token_idx_tail) (.ident `lane_id))) lib).writes fEnt = ∅ := by
    simp [stmtFx, stepFx, Expr.step, Expr.assign, Expr.stepReads, Expr.stepWrites, Expr.evalReads,
      hfixTok, hfreshTok, hevTok, Bind.bind, Except.bind, Pure.pure, Except.pure]
    rfl
  -- Step 2: `current_head = T.alloc_var("int32")`
  let f2 : Expr.Frame := ⟨k27PreMem l σ, (`current_head, .region (localScalarReg l "current_head")) :: f1.names,
    `current_head :: f1.fixed, none⟩
  have hs2 := alloc_local_int32_step l f1 lib `current_head "current_head" rfl (by
    simp [k27Worker, Nested.entry, k27Allocs, k27GenArgs, mkArgs, ScaleArgs.worker, ScaleArgs.execContext,
      ScalarAlloc.execAllocs, ScalarAlloc.execAlloc, List.find?,
      show (`last_head == `current_head) = Bool.false by decide])
  -- Step 3: `if token_idx >= token_start_idx` -> `false`, takes `no = [current_head[0] = -1]`
  have hcondGe : Expr.eval f2 (.binary .ge (.ident `token_idx) (.ident `token_start_idx)) = .ok (.boolean Bool.false) := by
    have ht : Expr.eval f2 (.ident `token_idx) = .ok (.integer (-(l : Int))) := by
      rw [Expr.eval]; simp [f2, f1, List.lookup, show (`token_idx == `current_head) = Bool.false by decide,
        Pure.pure, Except.pure]
    have hst : Expr.eval f2 (.ident `token_start_idx) = .ok (.integer 0) := by
      have hne : ∀ k ∈ [`current_head, `token_idx, `token_idx_tail, `last_head, `token_end_idx],
          (`token_start_idx == k) = Bool.false := by decide
      rw [Expr.eval]; simp [f2, f1, fEnt, Unroll.enter, f0, k27PreFrame, k27PreNames, List.lookup,
        hne `current_head (by simp), hne `token_idx (by simp), hne `token_idx_tail (by simp),
        hne `last_head (by simp), hne `token_end_idx (by simp), Pure.pure, Except.pure]
    rw [Expr.eval]; simp only [ht, hst, show f2.floats = none from rfl, Bind.bind, Except.bind]
    · exact k27_bin_ge_neg_zero l hl hl0
    · intro h; cases h
    · intro h; cases h
  let σCh : DistState := (k27PreMem l σ).putCell ⟨.local cta1 l, ⟨"current_head"⟩, 0⟩ (VeriTile.Triton.MemCell.of .int (-1))
  let f3 : Expr.Frame := ⟨σCh, f2.names, f2.fixed, none⟩
  have hevNeg1 : Expr.eval f2 (.neg (.integer 1)) = .ok (.integer (-1)) := by
    have h1 : Expr.eval f2 (.integer 1) = .ok (.integer 1) := by
      rw [Expr.eval]; simp [Bind.bind, Except.bind, Pure.pure, Except.pure]
    unfold Expr.eval; simp only [h1, Bind.bind, Except.bind]; rfl
  have hs3 := assign_local0_int_step (k27Worker l) lib f2 `current_head
    ⟨.local cta1 l, ⟨"current_head"⟩, 0⟩ (.neg (.integer 1)) (-1)
    (by simp [f2, List.lookup, localScalarReg]) hevNeg1 (by simp [Expr.evalReads])
  have hOccCh : (σCh.cell ⟨.local cta1 l, ⟨"#warp_occurrence"⟩, 0⟩).readAs .int = some 0 := by
    have hne1 : (⟨.local cta1 l, ⟨"#warp_occurrence"⟩, 0⟩ : Addr) ≠ ⟨.local cta1 l, ⟨"current_head"⟩, 0⟩ := by
      intro h; have := congrArg (fun a => a.region.name) h; simp at this
    have hne2 : (⟨.local cta1 l, ⟨"#warp_occurrence"⟩, 0⟩ : Addr) ≠ ⟨.local cta1 l, ⟨"last_head"⟩, 0⟩ := by
      intro h; have := congrArg (fun a => a.region.name) h; simp at this
    simp [σCh, k27PreMem, DistState.putCell, Function.update, hne1, hne2]
  have hChCh : (σCh.cell ⟨.local cta1 l, ⟨"current_head"⟩, 0⟩).readAs .int = some (-1) := by
    simp [σCh, DistState.putCell, Function.update]
  let σOut : DistState := k27LaneGe1AfterInitMem l σ
  let gOut : Expr.Frame := ⟨σOut, (`expected_head, .region (localScalarReg l "expected_head")) :: f3.names,
    `expected_head :: f3.fixed, none⟩
  have htail := k27_from_expectedHead_to_bump l hl σCh (-1) rfl (by decide) hOccCh hChCh
    chk lib fuel (.leaf (chk []) [])
    (by simpa [f3, f2, f1, fEnt, f0, k27PreFrame, Unroll.enter] using
      k27_check_syncWarp_ok l hl σOut layout p hterm hsig)
    (by simpa [f3, f2, f1, fEnt, f0, k27PreFrame, Unroll.enter] using
      k27_check_unitJ_ok l hl σOut layout p hterm hsig)
  have hctrlBr : (CursorWhile.hasStopOrCtrl [] [k27LdStmt] ||
      CursorWhile.hasStopOrCtrl [] [.assign (.index `current_head [.atIndex (.integer 0)]) (.neg (.integer 1))]) = Bool.true := by
    simp [CursorWhile.hasStopOrCtrl, Macro.anyNestedList, Macro.anyNested, Unroll.stop, Cursor.site, k27LdStmt]
  let tailL : List Statement :=
    [.assign (.variable `expected_head) (.call `T.alloc_var [.pos (.string "int32")]),
     .assign (.index `expected_head [.atIndex (.integer 0)]) (.integer 0),
     k27ForJStmt (k27ForJBodyRew l), k27PostLoopBranch]
  have hbody :
      let Wb := CursorWhile.walkL (k27Worker l) [] chk lib fuel none none
        (k27OuterBodyWith (k27ForJBodyRew l)) [] (.leaf (chk []) [])
      Wb.run fEnt = .ok (gOut, [Unroll.unit `j 0 (syncWarpStmt :: k27PostJ), k27PostLoopBranch]) ∧
      (∀ q ∈ Wb.reads fEnt, q.space = .local cta1 l) ∧
      (∀ q ∈ Wb.writes fEnt, q.space = .local cta1 l ∨ q = k27ExAddr l) := by
    intro Wb
    have hw1 := walkL_assign_step (k27Worker l) chk lib fuel
      (p := .variable `token_idx) (v := .binary .sub (.ident `token_idx_tail) (.ident `lane_id))
      (ss := .assign (.variable `current_head) (.call `T.alloc_var [.pos (.string "int32")]) ::
             .branch (.binary .ge (.ident `token_idx) (.ident `token_start_idx)) [k27LdStmt]
               [.assign (.index `current_head [.atIndex (.integer 0)]) (.neg (.integer 1))] :: tailL)
      (after := []) (K := .leaf (chk []) []) rfl hs1.1
    have hw2 := walkL_assign_step (k27Worker l) chk lib fuel
      (p := .variable `current_head) (v := .call `T.alloc_var [.pos (.string "int32")])
      (ss := .branch (.binary .ge (.ident `token_idx) (.ident `token_start_idx)) [k27LdStmt]
               [.assign (.index `current_head [.atIndex (.integer 0)]) (.neg (.integer 1))] :: tailL)
      (after := []) (K := .leaf (chk []) []) rfl hs2.1
    have hf2eq : Expr.Frame.mk f1.memory ((`current_head, .region (localScalarReg l "current_head")) :: f1.names)
        (`current_head :: f1.fixed) f1.floats = f2 := rfl
    have hwBr := walkL_branch_step (k27Worker l) chk lib fuel
      (.binary .ge (.ident `token_idx) (.ident `token_start_idx)) [k27LdStmt]
      [.assign (.index `current_head [.atIndex (.integer 0)]) (.neg (.integer 1))] tailL
      (.leaf (chk []) []) f2 Bool.false hctrlBr hcondGe
    have hw3 := walkL_assign_step (k27Worker l) chk lib fuel
      (p := .index `current_head [.atIndex (.integer 0)]) (v := .neg (.integer 1))
      (ss := []) (after := tailL)
      (K := CursorWhile.walkL (k27Worker l) [] chk lib fuel none none tailL [] (.leaf (chk []) [])) rfl hs3.1
    have hm1 : (Int32.ofInt (-1)).toInt = -1 := rfl
    have hf3eq : Expr.Frame.mk (f2.memory.putCell ⟨.local cta1 l, ⟨"current_head"⟩, 0⟩
        (VeriTile.Triton.MemCell.of .int (Int32.ofInt (-1)).toInt)) f2.names f2.fixed f2.floats = f3 := by rw [hm1]
    have hnilWalk : ∀ K', CursorWhile.walkL (k27Worker l) [] chk lib fuel none none [] tailL K' = K' := fun _ => rfl
    refine ⟨?_, ?_, ?_⟩
    · show Wb.run fEnt = _
      dsimp only [Wb, k27OuterBodyWith]
      rw [hw1.1, hw2.1, hf2eq, hwBr.1]
      simp only [Bool.false_eq_true, ↓reduceIte]
      rw [hw3.1, hnilWalk, hf3eq]
      exact htail.1
    · intro q hq
      dsimp only [Wb, k27OuterBodyWith] at hq
      rw [hw1.2.1, hs1.2.1, hw2.2.1, hs2.2.1, hf2eq, hwBr.2.1] at hq
      simp only [Expr.evalReads, Bool.false_eq_true, ↓reduceIte, Set.empty_union] at hq
      rw [hw3.2.1, hs3.2.1, hnilWalk, hf3eq, Set.empty_union] at hq
      exact htail.2.1 q hq
    · intro q hq
      dsimp only [Wb, k27OuterBodyWith] at hq
      rw [hw1.2.2, hs1.2.2, hw2.2.2, hs2.2.2, hf2eq, hwBr.2.2] at hq
      simp only [Bool.false_eq_true, ↓reduceIte, Set.empty_union] at hq
      rw [hw3.2.2, hs3.2.2, hnilWalk, hf3eq, Set.mem_union, Set.mem_singleton_iff] at hq
      rcases hq with rfl | hrest
      · exact Or.inl rfl
      · exact htail.2.2.1 q hrest
  have hcutBump := k27_cut_bump_eq l hl σOut layout p hterm hsig
  have hchkBump : chk (k27WaitTodo l) ⟨σOut, k27PreNames l, k27PreFixed l, none⟩ = .ok () := by
    simp [chk, checkWithPhase, hcutBump]
  have hscOuter : Unroll.scopeStop (k27Worker l) `token_idx_tail 0 ⟨σOut, k27PreNames l, k27PreFixed l, none⟩ gOut
      [Unroll.unit `j 0 (syncWarpStmt :: k27PostJ), k27PostLoopBranch] =
      .ok (k27Rb1 l ++ [Unroll.unit `j 0 (syncWarpStmt :: k27PostJ), k27PostLoopBranch]) :=
    k27_scopeStop_rb1 l hl σOut
  have hu2 : Unroll.unitHead? [] (Unroll.unit `j 0 (syncWarpStmt :: k27PostJ)) =
      some (`j, 0, [], syncWarpStmt, k27PostJ) := unitHead_syncWarp [] `j 0 k27PostJ (by decide)
  have hnsO' := k27_outer_noStop l
  have hdynO' := k27_outer_dynamicCells l
  have hplanO := k27_outer_dynPlan l σ
  dsimp only [k27OuterLoopWith] at hnsO' hdynO'
  refine ⟨?_, ?_, ?_⟩
  · show Wloop.run f0 = _
    simp only [Wloop, k27OuterLoopWith, CursorWhile.walkL, CursorWhile.walkLWith, CursorWhile.walkSWith,
      hnsO', hdynO', Bool.false_eq_true, ↓reduceIte, Walk.cond,
      Unroll.dynK, Unroll.scopeW, Unroll.units, List.map_nil, List.nil_append, List.append_nil,
      Bind.bind, Except.bind]
    rw [hplanO.1]
    dsimp only
    change (CursorWhile.walkL (k27Worker l) [] chk lib fuel none none
      (k27OuterBodyWith (k27ForJBodyRew l)) [] (.leaf (chk []) [])).run fEnt >>= _ = _
    rw [hbody.1]
    simp only [Unroll.iterCont, hu2, Option.isSome_some, Bool.or_true, ↓reduceIte, Walk.cond, Bind.bind, Except.bind]
    have hf0eq : Expr.Frame.mk gOut.memory f0.names f0.fixed f0.floats = ⟨σOut, k27PreNames l, k27PreFixed l, none⟩ := rfl
    rw [hf0eq, hscOuter]
    dsimp only [k27WaitTodo] at hchkBump
    simp [Walk.leaf, Unroll.units, hchkBump, k27WaitTodo, σOut]
  · intro q hq
    simp only [Wloop, k27OuterLoopWith, CursorWhile.walkL, CursorWhile.walkLWith, CursorWhile.walkSWith,
      hnsO', hdynO', Bool.false_eq_true, ↓reduceIte, Walk.cond, Fx.cond,
      Unroll.dynK, Unroll.scopeW, Unroll.units, List.map_nil, List.nil_append, List.append_nil] at hq
    rw [hplanO.1, hplanO.2] at hq
    simp only [Set.empty_union, Set.mem_union] at hq
    rcases hq with hR | hRest
    · exact hbody.2.1 q hR
    · change q ∈ (match (CursorWhile.walkL (k27Worker l) [] chk lib fuel none none
          (k27OuterBodyWith (k27ForJBodyRew l)) [] (.leaf (chk []) [])).run fEnt with
        | .ok gr => (Unroll.iterCont (k27Worker l) [] chk `token_idx_tail 0 [] _ gr.1 gr.2).reads { f0 with memory := gr.1.memory }
        | .error _ => ∅) at hRest
      rw [hbody.1] at hRest
      simp only [Unroll.iterCont, hu2, Option.isSome_some, Bool.or_true, ↓reduceIte, Walk.cond, Fx.cond, Set.empty_union] at hRest
      have hf0eq : Expr.Frame.mk gOut.memory f0.names f0.fixed f0.floats = ⟨σOut, k27PreNames l, k27PreFixed l, none⟩ := rfl
      rw [hf0eq, hscOuter] at hRest
      dsimp only [k27WaitTodo] at hchkBump
      simp [Walk.leaf, Walk.fx, Unroll.units, Fx.cond, Fx.ok, hchkBump] at hRest
  · intro q hq
    simp only [Wloop, k27OuterLoopWith, CursorWhile.walkL, CursorWhile.walkLWith, CursorWhile.walkSWith,
      hnsO', hdynO', Bool.false_eq_true, ↓reduceIte, Walk.cond, Fx.cond,
      Unroll.dynK, Unroll.scopeW, Unroll.units, List.map_nil, List.nil_append, List.append_nil] at hq
    rw [hplanO.1] at hq
    simp only [Set.mem_union] at hq
    rcases hq with hW | hRest
    · exact hbody.2.2 q hW
    · change q ∈ (match (CursorWhile.walkL (k27Worker l) [] chk lib fuel none none
          (k27OuterBodyWith (k27ForJBodyRew l)) [] (.leaf (chk []) [])).run fEnt with
        | .ok gr => (Unroll.iterCont (k27Worker l) [] chk `token_idx_tail 0 [] _ gr.1 gr.2).writes { f0 with memory := gr.1.memory }
        | .error _ => ∅) at hRest
      rw [hbody.1] at hRest
      simp only [Unroll.iterCont, hu2, Option.isSome_some, Bool.or_true, ↓reduceIte, Walk.cond, Fx.cond] at hRest
      have hf0eq : Expr.Frame.mk gOut.memory f0.names f0.fixed f0.floats = ⟨σOut, k27PreNames l, k27PreFixed l, none⟩ := rfl
      rw [hf0eq, hscOuter] at hRest
      dsimp only [k27WaitTodo] at hchkBump
      simp [Walk.leaf, Walk.fx, Unroll.units, Fx.cond, Fx.ok, hchkBump] at hRest



end K27FullC

namespace K27FullD

open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale
open VeriTile.TileLang.Scale.WarpShuffleShared


private def k27P := VeriTile.Bench.References.CachedNotifyCombinePatched.program
private def k27P' : Program := UnifiedLaunch.dropRankTensor k27P
private def bindersOf (p : Program) : List Name := match Alloc.parts p with | .ok pts => pts.binders | .error _ => [`bx]
private def k27M1Consts : List (Name × Expr.Scalar) :=
  [(`num_ranks, .integer 1), (`num_channels, .integer 1), (`num_recv_tokens, .integer 1)]
private def k27SendHeadAddr : Addr := ⟨.global 0, ⟨"send_head"⟩, 0⟩
private def sendHeadReg : Expr.Region :=
  ⟨k27SendHeadAddr, Expr.denseAxes [1, 1], .int, Bool.false⟩
private def k27M1Tensors : List (Name × Expr.Scalar) :=
  [(`send_head, .region sendHeadReg)]
private def mkArgs (T bx tx : Nat) (binders : List Name) (allocs : List Allocation := [])
    (tensors : List (Name × Expr.Scalar) := []) (consts : List (Name × Expr.Scalar) := []) : ScaleArgs :=
  { rank := 0, numRanks := 2, cta := ⟨0, [bx]⟩, grid := [2], binders := binders,
    threads := [T, 1, 1], threadCoord := [tx, 0, 0], tensors := tensors, allocs := allocs,
    consts := consts, support := Ops.supportConservative }
private def k27GenArgs (tx : Nat) : ScaleArgs := mkArgs 128 1 tx (bindersOf k27P') [] k27M1Tensors k27M1Consts
private def k27Allocs : Option (List Allocation) :=
  some [⟨`barrier_acq, .var (.string "int32") none⟩,
        ⟨`last_head, .var (.string "int32") none⟩,
        ⟨`current_head, .var (.string "int32") none⟩,
        ⟨`expected_head, .var (.string "int32") none⟩]
private def k27Worker (l : Nat) : Worker := (Nested.entry k27Allocs (k27GenArgs l)).worker
private def k27ExAddr (l : Nat) : Addr := sharedExchangeAddr cta1 1 WarpShuffle.occurrenceBound 0 0 0 l
private def localScalarReg (l : Nat) (nm : String) : Expr.Region :=
  ⟨⟨.local cta1 l, ⟨nm⟩, 0⟩, Expr.denseAxes [1], .int, Bool.false⟩

private def k27PostJ : List Statement :=
  [.assign (.variable `head)
     (.index WarpShuffle.exchangeName
       [.atIndex (.integer 0), .atIndex (.integer 0), .atIndex (WarpShuffle.occurrence 0),
        .atIndex (.binary .mod (.ident `j) (.integer 32))]),
   WarpShuffle.advance 0,
   .branch (.binary .lt (.ident `head) (.integer 0))
     [.branch (.binary .eq (.ident `lane_id) (.ident `j))
       [.assign (.index `expected_head [.atIndex (.integer 0)])
         (.binary .sub (.neg (.index `last_head [.atIndex (.integer 0)])) (.integer 1))] []]
     [.assign (.index `last_head [.atIndex (.integer 0)]) (.ident `head)]]

private def k27ForJBodyRew (l : Nat) : List Statement :=
  .assign (cellPlace 0 0 l) (.index `current_head [.atIndex (.integer 0)]) ::
  syncWarpStmt :: k27PostJ

private def k27ForJStmt (body : List Statement) : Statement :=
  .loop [`j] `T.serial
    [.pos (.call `T.min [.pos (.integer 32),
      .pos (.binary .add (.binary .sub (.ident `token_idx_tail) (.ident `token_start_idx)) (.integer 1))])]
    body

private def k27PostLoopBranch : Statement :=
  .branch (.binary .and
      (.binary .lt (.index `current_head [.atIndex (.integer 0)]) (.integer 0))
      (.binary .ge (.ident `token_idx) (.ident `token_start_idx)))
    [.assign (.index `send_head [.atIndex (.ident `token_idx), .atIndex (.ident `rank_id)])
      (.index `expected_head [.atIndex (.integer 0)])] []

private def k27LdStmt : Statement :=
  .invoke `T.ld [.pos (.index `send_head [.atIndex (.ident `token_idx), .atIndex (.ident `rank_id)]),
                 .pos (.index `current_head [.atIndex (.integer 0)]),
                 .keyword `nc (.boolean Bool.true)]

private def k27AfterLdTail : List Statement :=
  [.assign (.variable `expected_head) (.call `T.alloc_var [.pos (.string "int32")]),
   .assign (.index `expected_head [.atIndex (.integer 0)]) (.integer 0),
   k27ForJStmt (k27ForJBodyRew 0),
   k27PostLoopBranch]

private def k27Rb0 : List Statement :=
  [.assign (.variable `token_idx) (.integer 0),
   .assign (.variable `current_head) (.call `T.alloc_var [])]

private def k27InitNames (l : Nat) : List (Name × Expr.Scalar) :=
  sharedBindings cta1 128 l 1 WarpShuffle.occurrenceBound ++
    [(SyncCut.threadsName, .integer 128), (`bx, .integer 1)] ++ k27M1Tensors ++ k27M1Consts

private def k27InitFixed (l : Nat) : List Name :=
  (sharedBindings cta1 128 l 1 WarpShuffle.occurrenceBound).map Prod.fst ++
    [SyncCut.threadsName, `send_head, `bx] ++ k27M1Consts.map Prod.fst

private def k27PreNames (l : Nat) : List (Name × Expr.Scalar) :=
  [(`last_head, .region (localScalarReg l "last_head")),
   (`token_end_idx, .integer 1),
   (`token_start_idx, .integer 0),
   (`tokens_per_channel, .integer 1),
   (`lane_id, .integer l),
   (`rank_id, .integer 0),
   (`channel_id, .integer 0),
   (`tx, .integer l)] ++ k27InitNames l

private def k27PreFixed (l : Nat) : List Name :=
  `last_head :: k27InitFixed l

private def k27Lane0LdTodo : List Statement :=
  [Unroll.unit `token_idx_tail 0 (k27Rb0 ++ k27LdStmt :: k27AfterLdTail)]

private def k27Lane0AfterLdTodo : List Statement :=
  [Unroll.unit `token_idx_tail 0
    (k27Rb0 ++ .assign (.index `current_head [.atIndex (.integer 0)]) (.integer 42) :: k27AfterLdTail)]

private def k27Lane0AfterLdCursor : Cursor :=
  { names := k27PreNames 0
    fixed := k27PreFixed 0
    floats := none
    pending := none
    todo := k27Lane0AfterLdTodo
    terminal := none
    signals := [] }

private theorem k27_alloc_empty_step (l : Nat) (f : Expr.Frame) (lib : Ops.Library)
    (nm : Name) (s : String) (hsto : (k27Worker l).storage nm = s)
    (hfind : (k27Worker l).allocs.find? (·.name == nm) = some ⟨nm, .var (.string "int32") none⟩) :
    (stmtFx (k27Worker l) (.assign (.variable nm) (.call `T.alloc_var [])) lib).run f =
      .ok { f with names := (nm, .region (localScalarReg l s)) :: f.names, fixed := nm :: f.fixed } := by
  have htid : (k27Worker l).tid = some l := by
    simp [k27Worker, Nested.entry, k27Allocs, k27GenArgs, mkArgs, ScaleArgs.worker, ScaleArgs.execContext,
      Worker.tid, ScaleArgs.linearThreadIdx]
  have hcta : (k27Worker l).cta = cta1 := rfl
  simp only [stmtFx, hfind, allocFx, Exec.allocate, htid, hcta, hsto,
    localScalarReg, Exec.region, Expr.denseAxes,
    List.mapM, List.mapM.loop, Bind.bind, Except.bind, Pure.pure, Except.pure,
    Option.isSome, Option.getD]
  rfl

open private Expr.assign from VeriTile.TileLang.DSL.Expr in
private theorem k27_stmtsFx_rb0 (f : Expr.Frame) (lib : Ops.Library)
    (hfix : `token_idx ∉ f.fixed) (hfresh : f.names.lookup `token_idx = none) :
    let g : Expr.Frame :=
      ⟨f.memory,
       (`current_head, .region (localScalarReg 0 "current_head")) ::
       (`token_idx, .integer 0) :: f.names,
       `current_head :: f.fixed, f.floats⟩
    (stmtsFx (k27Worker 0) k27Rb0 lib).run f = .ok g := by
  intro g
  have h0 : Expr.eval f (.integer 0) = .ok (.integer 0) := by
    rw [Expr.eval]; simp [Bind.bind, Except.bind, Pure.pure, Except.pure]
  have hs1 : (stmtFx (k27Worker 0) (.assign (.variable `token_idx) (.integer 0)) lib).run f =
      .ok ⟨f.memory, (`token_idx, .integer 0) :: f.names, f.fixed, f.floats⟩ := by
    simp [stmtFx, stepFx, Expr.step, Expr.assign, hfix, hfresh, h0,
      Bind.bind, Except.bind, Pure.pure, Except.pure]
  let f1 : Expr.Frame := ⟨f.memory, (`token_idx, .integer 0) :: f.names, f.fixed, f.floats⟩
  have hs2 := k27_alloc_empty_step 0 f1 lib `current_head "current_head" rfl (by
    simp [k27Worker, Nested.entry, k27Allocs, k27GenArgs, mkArgs, ScaleArgs.worker, ScaleArgs.execContext,
      ScalarAlloc.execAllocs, ScalarAlloc.execAlloc, List.find?,
      show (`last_head == `current_head) = Bool.false by decide])
  simp only [k27Rb0, stmtsFx, Fx.seq, Fx.ok, hs1, Bind.bind, Except.bind]
  have hf1 : Expr.Frame.mk f.memory ((`token_idx, .integer 0) :: f.names) f.fixed f.floats = f1 := rfl
  rw [hf1, hs2]

private theorem k27_scopeStop_rb0 (σ : DistState) :
    let h : Expr.Frame := ⟨σ, k27PreNames 0, k27PreFixed 0, none⟩
    let fEnt := Unroll.enter h `token_idx_tail 0
    let g : Expr.Frame :=
      ⟨σ, (`current_head, .region (localScalarReg 0 "current_head")) ::
          (`token_idx, .integer 0) :: fEnt.names,
       `current_head :: fEnt.fixed, none⟩
    Unroll.scopeStop (k27Worker 0) `token_idx_tail 0 h g (k27LdStmt :: k27AfterLdTail) =
      .ok (k27Rb0 ++ k27LdStmt :: k27AfterLdTail) := by
  intro h fEnt g
  have hlen : g.names.length - (h.names.length + 1) = 2 := by
    simp [g, fEnt, Unroll.enter, h]
  have hrepW : Unroll.replayWith? h.names `token_idx_tail
      [(`current_head, .region (localScalarReg 0 "current_head")),
       (`token_idx, .integer 0)] = some k27Rb0 := by
    simp [Unroll.replayWith?, k27Rb0, List.mapM, List.mapM.loop, Pure.pure, Bind.bind, Option.bind]
    rfl
  have hrepAll : k27Rb0.all Unroll.replayable = Bool.true := rfl
  have hfixTok : `token_idx ∉ fEnt.fixed := by
    simp [fEnt, Unroll.enter, h, k27PreFixed, k27InitFixed, sharedBindings, k27M1Consts]; decide
  have hfreshTok : fEnt.names.lookup `token_idx = none := by
    have hne : ∀ k ∈ [`token_idx_tail, `last_head, `token_end_idx,
        `token_start_idx, `tokens_per_channel, `lane_id, `rank_id, `channel_id, `tx,
        WarpShuffle.exchangeName, WarpShuffle.occurrenceName, SyncCut.threadsName, `bx,
        `send_head, `num_ranks, `num_channels, `num_recv_tokens], (`token_idx == k) = Bool.false := by decide
    simp [fEnt, Unroll.enter, h, k27PreNames, k27InitNames, sharedBindings, k27M1Tensors, k27M1Consts,
      List.lookup, hne `token_idx_tail (by simp), hne `last_head (by simp), hne `token_end_idx (by simp),
      hne `token_start_idx (by simp), hne `tokens_per_channel (by simp), hne `lane_id (by simp),
      hne `rank_id (by simp), hne `channel_id (by simp), hne `tx (by simp),
      hne WarpShuffle.exchangeName (by simp), hne WarpShuffle.occurrenceName (by simp),
      hne SyncCut.threadsName (by simp), hne `bx (by simp), hne `send_head (by simp),
      hne `num_ranks (by simp), hne `num_channels (by simp), hne `num_recv_tokens (by simp)]
  have hrb0 := k27_stmtsFx_rb0 fEnt (Ops.libraryAt (k27Worker 0).mode (k27Worker 0).support (k27Worker 0).rounding)
    hfixTok hfreshTok
  unfold Unroll.scopeStop
  rw [hlen]
  change (match Unroll.replayWith? h.names `token_idx_tail
      [(`current_head, .region (localScalarReg 0 "current_head")),
       (`token_idx, .integer 0)] with
    | some Rb =>
      if Rb.all Unroll.replayable then
        match (stmtsFx (k27Worker 0) Rb).run fEnt with
        | .ok g' =>
          if g'.names = g.names ∧ g'.fixed = g.fixed ∧ g'.floats = g.floats then
            Except.ok (Rb ++ k27LdStmt :: k27AfterLdTail)
          else Except.error Unroll.replayRefusal
        | .error _ => Except.error Unroll.replayRefusal
      else Except.error Unroll.replayRefusal
    | none => Except.error Unroll.replayRefusal) = _
  rw [hrepW]
  dsimp only
  rw [hrepAll, if_pos rfl, hrb0]
  simp [g, fEnt, Unroll.enter, h]

private theorem k27_ld_unitHead :
    Unroll.unitHead? [] (Unroll.unit `token_idx_tail 0 (k27Rb0 ++ k27LdStmt :: k27AfterLdTail)) =
      some (`token_idx_tail, 0, k27Rb0, k27LdStmt, k27AfterLdTail) := by
  have hdw : List.dropWhile Unroll.replayable (k27Rb0 ++ k27LdStmt :: k27AfterLdTail) = k27LdStmt :: k27AfterLdTail := rfl
  have htw : List.takeWhile Unroll.replayable (k27Rb0 ++ k27LdStmt :: k27AfterLdTail) = k27Rb0 := rfl
  have hcoords : Params.argumentsCoords
      [.pos (.index `send_head [.atIndex (.ident `token_idx), .atIndex (.ident `rank_id)]),
       .pos (.index `current_head [.atIndex (.integer 0)]),
       .keyword `nc (.boolean Bool.true)] = [] := by decide
  rw [Unroll.unit, Unroll.unitHead?]
  rw [hdw, htw]
  simp [Cursor.site, k27LdStmt, Macro.rebinds, hcoords]

open private mapNext from VeriTile.TileLang.Scale.WarpShuffleShared in
open private scaleArg? ncDefaultsOK from VeriTile.TileLang.DSL.Accepted in
open private Expr.integer from VeriTile.TileLang.DSL.Expr in
/-- Exact `cutInWithPhase` resolution of lane 0's `T.ld(send_head[0, 0], current_head[0], nc=True)`. -/
private theorem k27_cut_ld_eq (σ : DistState)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor)
    (hterm : p.terminal = none) (hsig : p.signals = []) :
    let f : Expr.Frame := ⟨σ, k27PreNames 0, k27PreFixed 0, none⟩
    ∃ k, cutInWithPhase {} (k27Worker 0) layout (Nested.resume p k27Lane0LdTodo) f =
        .ok (.emitGroup ⟨.thread cta1 0 0, .access .load k27SendHeadAddr .plain, .noValue⟩ [] k) ∧
      k [some (VeriTile.Triton.MemCell.of .int 42)] = .ok k27Lane0AfterLdCursor := by
  intro f
  let fEnt := Unroll.enter f `token_idx_tail 0
  have hfixTok : `token_idx ∉ fEnt.fixed := by
    simp [fEnt, Unroll.enter, f, k27PreFixed, k27InitFixed, sharedBindings, k27M1Consts]; decide
  have hfreshTok : fEnt.names.lookup `token_idx = none := by
    have hne : ∀ k ∈ [`token_idx_tail, `last_head, `token_end_idx,
        `token_start_idx, `tokens_per_channel, `lane_id, `rank_id, `channel_id, `tx,
        WarpShuffle.exchangeName, WarpShuffle.occurrenceName, SyncCut.threadsName, `bx,
        `send_head, `num_ranks, `num_channels, `num_recv_tokens], (`token_idx == k) = Bool.false := by decide
    simp [fEnt, Unroll.enter, f, k27PreNames, k27InitNames, sharedBindings, k27M1Tensors, k27M1Consts,
      List.lookup, hne `token_idx_tail (by simp), hne `last_head (by simp), hne `token_end_idx (by simp),
      hne `token_start_idx (by simp), hne `tokens_per_channel (by simp), hne `lane_id (by simp),
      hne `rank_id (by simp), hne `channel_id (by simp), hne `tx (by simp),
      hne WarpShuffle.exchangeName (by simp), hne WarpShuffle.occurrenceName (by simp),
      hne SyncCut.threadsName (by simp), hne `bx (by simp), hne `send_head (by simp),
      hne `num_ranks (by simp), hne `num_channels (by simp), hne `num_recv_tokens (by simp)]
  have hrb0 := k27_stmtsFx_rb0 fEnt (Ops.libraryAt (k27Worker 0).mode (k27Worker 0).support (k27Worker 0).rounding)
    hfixTok hfreshTok
  let g1 : Expr.Frame :=
    ⟨σ, (`current_head, .region (localScalarReg 0 "current_head")) ::
        (`token_idx, .integer 0) :: fEnt.names,
     `current_head :: fEnt.fixed, none⟩
  let q1 : Cursor := Cursor.start g1 k27AfterLdTail []
  have hfix1 : f.fixed.contains `token_idx_tail = Bool.false := by
    simp [f, k27PreFixed, k27InitFixed, sharedBindings, k27M1Consts]; decide
  have hag : (k27Worker 0).agent = .thread cta1 0 0 := rfl
  -- Resolve `Cursor.resolveLd` on `k27LdStmt` at `q1`
  have hslot : q1.memCell (.index `current_head [.atIndex (.integer 0)]) =
      .ok ⟨⟨.local cta1 0, ⟨"current_head"⟩, 0⟩, [], .int, Bool.false⟩ := by
    have h0 : Expr.eval (q1.frame (.single default)) (.integer 0) = .ok (.integer 0) := by
      rw [Expr.eval]; simp [Bind.bind, Except.bind, Pure.pure, Except.pure]
    have hsub : Expr.subscripts (q1.frame (.single default)) [.atIndex (.integer 0)] = .ok [.point 0] := by
      simp [Expr.subscripts, h0, Expr.integer, Bind.bind, Except.bind, Pure.pure, Except.pure]
    have hsel : (localScalarReg 0 "current_head").select [.point 0] =
        .ok ⟨⟨.local cta1 0, ⟨"current_head"⟩, 0⟩, [], .int, Bool.false⟩ := by
      simp [localScalarReg, Expr.Region.select, Expr.denseAxes, Bind.bind, Except.bind, Pure.pure, Except.pure]
    have hlu : q1.names.lookup `current_head = some (.region (localScalarReg 0 "current_head")) := by
      simp [q1, Cursor.start, g1, List.lookup]
    simp [Cursor.memCell, Params.indicesNames, Params.valueNames, hlu, hsub, hsel,
      Bind.bind, Except.bind, Pure.pure, Except.pure]
  have hsrc : q1.memCell (.index `send_head [.atIndex (.ident `token_idx), .atIndex (.ident `rank_id)]) =
      .ok ⟨k27SendHeadAddr, [], .int, Bool.false⟩ := by
    have htok : Expr.eval (q1.frame (.single default)) (.ident `token_idx) = .ok (.integer 0) := by
      rw [Expr.eval]; simp [q1, Cursor.start, Cursor.frame, g1, List.lookup,
        show (`token_idx == `current_head) = Bool.false by decide, Pure.pure, Except.pure]
    have hrk : Expr.eval (q1.frame (.single default)) (.ident `rank_id) = .ok (.integer 0) := by
      have hne : ∀ k ∈ [`current_head, `token_idx, `token_idx_tail, `last_head, `token_end_idx,
          `token_start_idx, `tokens_per_channel, `lane_id], (`rank_id == k) = Bool.false := by decide
      rw [Expr.eval]; simp [q1, Cursor.start, Cursor.frame, g1, fEnt, Unroll.enter, f, k27PreNames,
        List.lookup, hne `current_head (by simp), hne `token_idx (by simp), hne `token_idx_tail (by simp),
        hne `last_head (by simp), hne `token_end_idx (by simp), hne `token_start_idx (by simp),
        hne `tokens_per_channel (by simp), hne `lane_id (by simp), Pure.pure, Except.pure]
    have hsub : Expr.subscripts (q1.frame (.single default))
        [.atIndex (.ident `token_idx), .atIndex (.ident `rank_id)] = .ok [.point 0, .point 0] := by
      simp [Expr.subscripts, htok, hrk, Expr.integer, Bind.bind, Except.bind, Pure.pure, Except.pure]
    have hlu : q1.names.lookup `send_head = some (.region sendHeadReg) := by
      have hne : ∀ k ∈ [`current_head, `token_idx, `token_idx_tail, `last_head, `token_end_idx,
          `token_start_idx, `tokens_per_channel, `lane_id, `rank_id, `channel_id, `tx,
          WarpShuffle.exchangeName, WarpShuffle.occurrenceName, SyncCut.threadsName, `bx],
          (`send_head == k) = Bool.false := by decide
      simp [q1, Cursor.start, g1, fEnt, Unroll.enter, f, k27PreNames, k27InitNames, sharedBindings,
        k27M1Tensors, List.lookup, hne `current_head (by simp), hne `token_idx (by simp),
        hne `token_idx_tail (by simp), hne `last_head (by simp), hne `token_end_idx (by simp),
        hne `token_start_idx (by simp), hne `tokens_per_channel (by simp), hne `lane_id (by simp),
        hne `rank_id (by simp), hne `channel_id (by simp), hne `tx (by simp),
        hne WarpShuffle.exchangeName (by simp), hne WarpShuffle.occurrenceName (by simp),
        hne SyncCut.threadsName (by simp), hne `bx (by simp)]
    have hsel : sendHeadReg.select [.point 0, .point 0] = .ok ⟨k27SendHeadAddr, [], .int, Bool.false⟩ := by
      simp [sendHeadReg, Expr.Region.select, Expr.denseAxes, Bind.bind, Except.bind, Pure.pure, Except.pure]
    have hpn : (Params.indicesNames [.atIndex (.ident `token_idx), .atIndex (.ident `rank_id)]).isEmpty = Bool.true := by
      decide
    simp [Cursor.memCell, hpn, hlu, hsub, hsel,
      Bind.bind, Except.bind, Pure.pure, Except.pure]
  have hsrcOf : MemCut.sourceOf q1.names = .tileScale71e7145 := by
    have hne : ∀ k ∈ [`current_head, `token_idx, `token_idx_tail, `last_head, `token_end_idx,
        `token_start_idx, `tokens_per_channel, `lane_id, `rank_id, `channel_id, `tx,
        WarpShuffle.exchangeName, WarpShuffle.occurrenceName, SyncCut.threadsName, `bx,
        `send_head, `num_ranks, `num_channels, `num_recv_tokens],
        (MemCut.deepEPName == k) = Bool.false := by decide
    simp [MemCut.sourceOf, q1, Cursor.start, g1, fEnt, Unroll.enter, f, k27PreNames, k27InitNames,
      sharedBindings, k27M1Tensors, k27M1Consts, List.lookup,
      hne `current_head (by simp), hne `token_idx (by simp), hne `token_idx_tail (by simp),
      hne `last_head (by simp), hne `token_end_idx (by simp), hne `token_start_idx (by simp),
      hne `tokens_per_channel (by simp), hne `lane_id (by simp), hne `rank_id (by simp),
      hne `channel_id (by simp), hne `tx (by simp), hne WarpShuffle.exchangeName (by simp),
      hne WarpShuffle.occurrenceName (by simp), hne SyncCut.threadsName (by simp), hne `bx (by simp),
      hne `send_head (by simp), hne `num_ranks (by simp), hne `num_channels (by simp),
      hne `num_recv_tokens (by simp)]
  have hresLd : q1.resolveLd (.thread cta1 0 0)
      [.pos (.index `send_head [.atIndex (.ident `token_idx), .atIndex (.ident `rank_id)]),
       .pos (.index `current_head [.atIndex (.integer 0)]),
       .keyword `nc (.boolean Bool.true)] =
      .ok (.emitGroup ⟨.thread cta1 0 0, .access .load k27SendHeadAddr .plain, .noValue⟩ [] fun
        | [some cell] => do
          let v ← MemCut.loadValue cell
          return { q1 with todo := .assign (.index `current_head [.atIndex (.integer 0)]) v :: q1.todo }
        | _ => .error "expected a single ld result") := by
    let ldArgs : List Argument :=
      [.pos (.index `send_head [.atIndex (.ident `token_idx), .atIndex (.ident `rank_id)]),
       .pos (.index `current_head [.atIndex (.integer 0)]),
       .keyword `nc (.boolean Bool.true)]
    have ha0 : scaleArg? ldArgs `src 0 = some (.index `send_head [.atIndex (.ident `token_idx), .atIndex (.ident `rank_id)]) := rfl
    have ha1 : scaleArg? ldArgs `value 1 = some (.index `current_head [.atIndex (.integer 0)]) := rfl
    have ha2 : scaleArg? ldArgs `scope 2 = none := rfl
    have ha3 : scaleArg? ldArgs `sem 3 = none := rfl
    have ha4 : scaleArg? ldArgs `na 4 = none := rfl
    have ha5 : scaleArg? ldArgs `nc 5 = some (.boolean Bool.true) := rfl
    have ha6 : scaleArg? ldArgs `src_pe 6 = none := rfl
    have hargs : (TileSignature.binds ⟨[`src, `value, `scope, `sem, `na, `nc, `src_pe], 2, 7⟩ ldArgs &&
        ncDefaultsOK ldArgs) = Bool.true := by decide
    change q1.resolveLd (.thread cta1 0 0) ldArgs = _
    unfold Cursor.resolveLd
    simp only [hargs, Bool.not_true, ↓reduceIte, ha0, ha1, ha2, ha3, ha4, ha5, ha6,
      Option.getD, MemCut.naLiteral, hslot, hsrc, Cursor.peArg, MemCut.peer, hsrcOf,
      k27SendHeadAddr, cta1, Agent.rankOf, Mem.lower, MemCut.args,
      Bind.bind, Except.bind, Pure.pure, Except.pure]
    rfl
  have hrc : UnifiedLaunch.resolveCut {} q1 k27LdStmt (k27Worker 0).agent layout =
      .ok (.emitGroup ⟨.thread cta1 0 0, .access .load k27SendHeadAddr .plain, .noValue⟩ [] fun
        | [some cell] => do
          let v ← MemCut.loadValue cell
          return { q1 with todo := .assign (.index `current_head [.atIndex (.integer 0)]) v :: q1.todo }
        | _ => .error "expected a single ld result") := by
    rw [hag]
    simpa [UnifiedLaunch.resolveCut, k27LdStmt, Cursor.resolveCut] using hresLd
  refine ⟨fun res => (match res with
      | [some cell] => do
        let v ← MemCut.loadValue cell
        return { q1 with todo := .assign (.index `current_head [.atIndex (.integer 0)]) v :: q1.todo }
      | _ => .error "expected a single ld result") >>= exitAtWithPhase f g1 `token_idx_tail 0 k27Rb0 [],
    ?_, ?_⟩
  · cases p with | mk p1 p2 p3 p4 p5 p6 p7 =>
    simp only at hterm hsig; subst hterm; subst hsig
    rw [cutInWithPhase]
    simp only [Nested.resume, k27Lane0LdTodo]
    rw [k27_ld_unitHead]
    simp only [hfix1, Bool.false_eq_true, ↓reduceIte]
    change (match (stmtsFx (k27Worker 0) k27Rb0).run fEnt with
      | Except.ok g => mapNext (fun c => c >>= exitAtWithPhase f g `token_idx_tail 0 k27Rb0 []) <$>
          if (Unroll.unitHead? [] k27LdStmt).isSome then
            cutInWithPhase {} (k27Worker 0) layout (Cursor.start g (k27LdStmt :: k27AfterLdTail) []) g
          else UnifiedLaunch.resolveCut {} (Cursor.start g k27AfterLdTail []) k27LdStmt (k27Worker 0).agent layout
      | Except.error e => Except.error e) = _
    rw [hrb0]
    have hg1eq : Expr.Frame.mk fEnt.memory ((`current_head, .region (localScalarReg 0 "current_head")) ::
        (`token_idx, .integer 0) :: fEnt.names) (`current_head :: fEnt.fixed) fEnt.floats = g1 := rfl
    simp only [hg1eq, show (Unroll.unitHead? [] k27LdStmt).isSome = Bool.false from by simp [Unroll.unitHead?, k27LdStmt],
      Bool.false_eq_true, ↓reduceIte]
    change (mapNext (fun c => c >>= exitAtWithPhase f g1 `token_idx_tail 0 k27Rb0 []) <$>
        UnifiedLaunch.resolveCut {} q1 k27LdStmt (k27Worker 0).agent layout) = _
    rw [hrc]
    rfl
  · have hlv : MemCut.loadValue (VeriTile.Triton.MemCell.of .int 42) = .ok (.integer 42) := by
      simp [MemCut.loadValue, MemCut.literal, VeriTile.Triton.MemCell.readAs, VeriTile.Triton.MemCell.of]
    have hneP : ∀ k ∈ [`current_head, `token_idx, `token_idx_tail, `last_head, `token_end_idx,
        `token_start_idx, `tokens_per_channel, `lane_id, `rank_id, `channel_id, `tx,
        WarpShuffle.exchangeName, WarpShuffle.occurrenceName, SyncCut.threadsName, `bx,
        `send_head, `num_ranks, `num_channels, `num_recv_tokens],
        (WarpSyncCut.phaseName == k) = Bool.false := by decide
    simp only [hlv, Bind.bind, Except.bind, Pure.pure, Except.pure, exitAtWithPhase, q1, Cursor.start,
      g1, fEnt, Unroll.enter, f, k27PreNames, k27InitNames, sharedBindings, k27M1Tensors, k27M1Consts,
      List.lookup, hneP `current_head (by simp), hneP `token_idx (by simp), hneP `token_idx_tail (by simp),
      hneP `last_head (by simp), hneP `token_end_idx (by simp), hneP `token_start_idx (by simp),
      hneP `tokens_per_channel (by simp), hneP `lane_id (by simp), hneP `rank_id (by simp),
      hneP `channel_id (by simp), hneP `tx (by simp), hneP WarpShuffle.exchangeName (by simp),
      hneP WarpShuffle.occurrenceName (by simp), hneP SyncCut.threadsName (by simp), hneP `bx (by simp),
      hneP `send_head (by simp), hneP `num_ranks (by simp), hneP `num_channels (by simp),
      hneP `num_recv_tokens (by simp), List.append_nil]
    rfl


private def k27OuterBodyWith (forJBody : List Statement) : List Statement :=
  [.assign (.variable `token_idx) (.binary .sub (.ident `token_idx_tail) (.ident `lane_id)),
   .assign (.variable `current_head) (.call `T.alloc_var [.pos (.string "int32")]),
   .branch (.binary .ge (.ident `token_idx) (.ident `token_start_idx))
     [k27LdStmt]
     [.assign (.index `current_head [.atIndex (.integer 0)]) (.neg (.integer 1))],
   .assign (.variable `expected_head) (.call `T.alloc_var [.pos (.string "int32")]),
   .assign (.index `expected_head [.atIndex (.integer 0)]) (.integer 0),
   k27ForJStmt forJBody,
   k27PostLoopBranch]

private def k27OuterLoopWith (forJBody : List Statement) : Statement :=
  .loop [`token_idx_tail] `T.serial
    [.pos (.binary .sub (.ident `token_end_idx) (.integer 1)),
     .pos (.binary .sub (.ident `token_start_idx) (.integer 1)),
     .pos (.neg (.integer 32))]
    (k27OuterBodyWith forJBody)

private def k27PreMem (l : Nat) (σ : DistState) : DistState :=
  (σ.putCell ⟨.local cta1 l, ⟨"#warp_occurrence"⟩, 0⟩ (VeriTile.Triton.MemCell.of .int 0)).putCell
    ⟨.local cta1 l, ⟨"last_head"⟩, 0⟩ (VeriTile.Triton.MemCell.of .int 33554432)

private def k27PreFrame (l : Nat) (σ : DistState) : Expr.Frame :=
  ⟨k27PreMem l σ, k27PreNames l, k27PreFixed l, none⟩

private theorem walkL_assign_step_d (ctx : Worker) (chk : List Statement → Expr.Frame → Except String Unit)
    (lib : Ops.Library) (fuel : Nat) {p : Place} {v : Value} {ss after : List Statement} {K : Walk}
    {f f' : Expr.Frame}
    (hns : Cursor.site [] (.assign p v) = Bool.false)
    (hrun : (stmtFx ctx (.assign p v) lib).run f = .ok f') :
    (CursorWhile.walkL ctx [] chk lib fuel none none (.assign p v :: ss) after K).run f =
      (CursorWhile.walkL ctx [] chk lib fuel none none ss after K).run f' ∧
    (CursorWhile.walkL ctx [] chk lib fuel none none (.assign p v :: ss) after K).reads f =
      (stmtFx ctx (.assign p v) lib).reads f ∪ (CursorWhile.walkL ctx [] chk lib fuel none none ss after K).reads f' ∧
    (CursorWhile.walkL ctx [] chk lib fuel none none (.assign p v :: ss) after K).writes f =
      (stmtFx ctx (.assign p v) lib).writes f ∪ (CursorWhile.walkL ctx [] chk lib fuel none none ss after K).writes f' := by
  have hstop : Unroll.stop [] (.assign p v) = Bool.false := by
    simp [Unroll.stop, hns, Unroll.unitHead?]
  have hctrl : CursorWhile.hasStopOrCtrl [] [.assign p v] = Bool.false := by
    simp [CursorWhile.hasStopOrCtrl, Macro.anyNestedList, Macro.anyNested, Unroll.stop,
      hns, Unroll.unitHead?, CursorWhile.isLoopCtrl]
  simp [CursorWhile.walkL, CursorWhile.walkLWith, CursorWhile.walkSWith,
    hstop, hctrl, Walk.seq, Walk.fx, Fx.seq, Bind.bind, Except.bind, hrun]

private theorem walkL_branch_step_d (ctx : Worker) (chk : List Statement → Expr.Frame → Except String Unit)
    (lib : Ops.Library) (fuel : Nat) (c : Value) (yes no after : List Statement) (K : Walk)
    (f : Expr.Frame) (b : Bool)
    (hctrl : (CursorWhile.hasStopOrCtrl [] yes || CursorWhile.hasStopOrCtrl [] no) = Bool.true)
    (heval : Expr.eval f c = .ok (.boolean b)) :
    let arm := if b then yes else no
    (CursorWhile.walkL ctx [] chk lib fuel none none (.branch c yes no :: after) [] K).run f =
      (CursorWhile.walkL ctx [] chk lib fuel none none arm after (CursorWhile.walkL ctx [] chk lib fuel none none after [] K)).run f ∧
    (CursorWhile.walkL ctx [] chk lib fuel none none (.branch c yes no :: after) [] K).reads f =
      Expr.evalReads f c ∪ (CursorWhile.walkL ctx [] chk lib fuel none none arm after (CursorWhile.walkL ctx [] chk lib fuel none none after [] K)).reads f ∧
    (CursorWhile.walkL ctx [] chk lib fuel none none (.branch c yes no :: after) [] K).writes f =
      (CursorWhile.walkL ctx [] chk lib fuel none none arm after (CursorWhile.walkL ctx [] chk lib fuel none none after [] K)).writes f := by
  have hstop : Unroll.stop [] (.branch c yes no) = Bool.false := by
    simp [Unroll.stop, Cursor.site, Unroll.unitHead?]
  cases b <;>
    simp [CursorWhile.walkL, CursorWhile.walkLWith, CursorWhile.walkSWith,
      hstop, hctrl, Walk.cond, Walk.fx, Fx.cond, Bind.bind, Except.bind, heval, List.append_nil]

open private invokeWritesCell argVal keywordTouchesCell from VeriTile.TileLang.Scale.CursorLoop in
open private intBound from VeriTile.TileLang.Exec.Stmt in
open private scaleArg? ncDefaultsOK from VeriTile.TileLang.DSL.Accepted in
open private Expr.assign Expr.integer from VeriTile.TileLang.DSL.Expr in
/-- **Lane 0 outer-loop walk (`k27PreFrame 0 σ` → `k27Lane0LdTodo`):**
Walks `k27OuterLoopWith (k27ForJBodyRew 0)` to `k27Lane0LdTodo` with memory `k27PreMem 0 σ`,
empty reads `∅`, and empty writes `∅`. -/
private theorem k27_lane0_init_outer (σ : DistState)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (fuel : Nat) (lib : Ops.Library)
    (p : Cursor) (hterm : p.terminal = none) (hsig : p.signals = []) (K : Walk) :
    let chk := checkWithPhase {} (k27Worker 0) layout p
    let Wloop := CursorWhile.walkL (k27Worker 0) [] chk lib fuel none none
      [k27OuterLoopWith (k27ForJBodyRew 0)] [] K
    Wloop.run (k27PreFrame 0 σ) = .ok (k27PreFrame 0 σ, k27Lane0LdTodo) ∧
    Wloop.reads (k27PreFrame 0 σ) = ∅ ∧
    Wloop.writes (k27PreFrame 0 σ) = ∅ := by
  intro chk Wloop
  let f0 := k27PreFrame 0 σ
  let fEnt := Unroll.enter f0 `token_idx_tail 0
  have hfixTok : `token_idx ∉ fEnt.fixed := by
    simp [fEnt, Unroll.enter, f0, k27PreFrame, k27PreFixed, k27InitFixed, sharedBindings, k27M1Consts]; decide
  have hfreshTok : fEnt.names.lookup `token_idx = none := by
    have hne : ∀ k ∈ [`token_idx_tail, `last_head, `token_end_idx,
        `token_start_idx, `tokens_per_channel, `lane_id, `rank_id, `channel_id, `tx,
        WarpShuffle.exchangeName, WarpShuffle.occurrenceName, SyncCut.threadsName, `bx,
        `send_head, `num_ranks, `num_channels, `num_recv_tokens], (`token_idx == k) = Bool.false := by decide
    simp [fEnt, Unroll.enter, f0, k27PreFrame, k27PreNames, k27InitNames, sharedBindings, k27M1Tensors, k27M1Consts,
      List.lookup, hne `token_idx_tail (by simp), hne `last_head (by simp), hne `token_end_idx (by simp),
      hne `token_start_idx (by simp), hne `tokens_per_channel (by simp), hne `lane_id (by simp),
      hne `rank_id (by simp), hne `channel_id (by simp), hne `tx (by simp),
      hne WarpShuffle.exchangeName (by simp), hne WarpShuffle.occurrenceName (by simp),
      hne SyncCut.threadsName (by simp), hne `bx (by simp), hne `send_head (by simp),
      hne `num_ranks (by simp), hne `num_channels (by simp), hne `num_recv_tokens (by simp)]
  have hevTok : Expr.eval fEnt (.binary .sub (.ident `token_idx_tail) (.ident `lane_id)) = .ok (.integer 0) := by
    have ht : Expr.eval fEnt (.ident `token_idx_tail) = .ok (.integer 0) := by
      rw [Expr.eval]; simp [fEnt, Unroll.enter, Pure.pure, Except.pure]
    have hlEv : Expr.eval fEnt (.ident `lane_id) = .ok (.integer 0) := by
      have hne : ∀ k ∈ [`token_idx_tail, `last_head, `token_end_idx, `token_start_idx, `tokens_per_channel],
          (`lane_id == k) = Bool.false := by decide
      rw [Expr.eval]; simp [fEnt, Unroll.enter, f0, k27PreFrame, k27PreNames, List.lookup,
        hne `token_idx_tail (by simp), hne `last_head (by simp), hne `token_end_idx (by simp),
        hne `token_start_idx (by simp), hne `tokens_per_channel (by simp), Pure.pure, Except.pure]
    rw [Expr.eval]; simp only [ht, hlEv, show fEnt.floats = none from rfl, Bind.bind, Except.bind]
    · decide
    · intro h; cases h
    · intro h; cases h
  let f1 : Expr.Frame := ⟨k27PreMem 0 σ, (`token_idx, .integer 0) :: fEnt.names, fEnt.fixed, none⟩
  have hs1 : (stmtFx (k27Worker 0) (.assign (.variable `token_idx) (.binary .sub (.ident `token_idx_tail) (.ident `lane_id))) lib).run fEnt = .ok f1 ∧
      (stmtFx (k27Worker 0) (.assign (.variable `token_idx) (.binary .sub (.ident `token_idx_tail) (.ident `lane_id))) lib).reads fEnt = ∅ ∧
      (stmtFx (k27Worker 0) (.assign (.variable `token_idx) (.binary .sub (.ident `token_idx_tail) (.ident `lane_id))) lib).writes fEnt = ∅ := by
    simp [stmtFx, stepFx, Expr.step, Expr.assign, Expr.stepReads, Expr.stepWrites, Expr.evalReads,
      hfixTok, hfreshTok, hevTok, Bind.bind, Except.bind, Pure.pure, Except.pure]
    rfl
  let f2 : Expr.Frame := ⟨k27PreMem 0 σ, (`current_head, .region (localScalarReg 0 "current_head")) :: f1.names,
    `current_head :: f1.fixed, none⟩
  have hs2 : (stmtFx (k27Worker 0) (.assign (.variable `current_head) (.call `T.alloc_var [.pos (.string "int32")])) lib).run f1 = .ok f2 ∧
      (stmtFx (k27Worker 0) (.assign (.variable `current_head) (.call `T.alloc_var [.pos (.string "int32")])) lib).reads f1 = ∅ ∧
      (stmtFx (k27Worker 0) (.assign (.variable `current_head) (.call `T.alloc_var [.pos (.string "int32")])) lib).writes f1 = ∅ := by
    have hfind : (k27Worker 0).allocs.find? (·.name == `current_head) = some ⟨`current_head, .var (.string "int32") none⟩ := by
      simp [k27Worker, Nested.entry, k27Allocs, k27GenArgs, mkArgs, ScaleArgs.worker, ScaleArgs.execContext,
        ScalarAlloc.execAllocs, ScalarAlloc.execAlloc, List.find?, show (`last_head == `current_head) = Bool.false by decide]
    have htid : (k27Worker 0).tid = some 0 := by
      simp [k27Worker, Nested.entry, k27Allocs, k27GenArgs, mkArgs, ScaleArgs.worker, ScaleArgs.execContext,
        Worker.tid, ScaleArgs.linearThreadIdx]
    refine ⟨?_, by simp [stmtFx, hfind, allocFx], by simp [stmtFx, hfind, allocFx]⟩
    simp only [stmtFx, hfind, allocFx, Exec.allocate, htid, show (k27Worker 0).cta = cta1 from rfl,
      show (k27Worker 0).storage `current_head = "current_head" from rfl, localScalarReg, Exec.region,
      Expr.denseAxes, List.mapM, List.mapM.loop, Bind.bind, Except.bind, Pure.pure, Except.pure,
      Option.isSome, Option.getD]
    rfl
  have hcondGe : Expr.eval f2 (.binary .ge (.ident `token_idx) (.ident `token_start_idx)) = .ok (.boolean Bool.true) := by
    have ht : Expr.eval f2 (.ident `token_idx) = .ok (.integer 0) := by
      rw [Expr.eval]; simp [f2, f1, List.lookup, show (`token_idx == `current_head) = Bool.false by decide,
        Pure.pure, Except.pure]
    have hst : Expr.eval f2 (.ident `token_start_idx) = .ok (.integer 0) := by
      have hne : ∀ k ∈ [`current_head, `token_idx, `token_idx_tail, `last_head, `token_end_idx],
          (`token_start_idx == k) = Bool.false := by decide
      rw [Expr.eval]; simp [f2, f1, fEnt, Unroll.enter, f0, k27PreFrame, k27PreNames, List.lookup,
        hne `current_head (by simp), hne `token_idx (by simp), hne `token_idx_tail (by simp),
        hne `last_head (by simp), hne `token_end_idx (by simp), Pure.pure, Except.pure]
    rw [Expr.eval]; simp only [ht, hst, show f2.floats = none from rfl, Bind.bind, Except.bind]
    · decide
    · intro h; cases h
    · intro h; cases h
  -- Check `chk (k27LdStmt :: k27AfterLdTail) f2 = .ok ()`
  have hchkLdInner : chk (k27LdStmt :: k27AfterLdTail) f2 = .ok () := by
    obtain ⟨k, hcut, _⟩ := k27_cut_ld_eq (k27PreMem 0 σ) layout p hterm hsig
    -- Direct check at `f2` via `cutInWithPhase` -> `cutAfterWith` -> `resolveLd`
    have hslot : (Cursor.start f2 k27AfterLdTail []).memCell (.index `current_head [.atIndex (.integer 0)]) =
        .ok ⟨⟨.local cta1 0, ⟨"current_head"⟩, 0⟩, [], .int, Bool.false⟩ := by
      have h0 : Expr.eval ((Cursor.start f2 k27AfterLdTail []).frame (.single default)) (.integer 0) = .ok (.integer 0) := by
        rw [Expr.eval]; simp [Bind.bind, Except.bind, Pure.pure, Except.pure]
      have hsub : Expr.subscripts ((Cursor.start f2 k27AfterLdTail []).frame (.single default)) [.atIndex (.integer 0)] = .ok [.point 0] := by
        simp [Expr.subscripts, h0, Expr.integer, Bind.bind, Except.bind, Pure.pure, Except.pure]
      have hsel : (localScalarReg 0 "current_head").select [.point 0] =
          .ok ⟨⟨.local cta1 0, ⟨"current_head"⟩, 0⟩, [], .int, Bool.false⟩ := by
        simp [localScalarReg, Expr.Region.select, Expr.denseAxes, Bind.bind, Except.bind, Pure.pure, Except.pure]
      have hlu : (Cursor.start f2 k27AfterLdTail []).names.lookup `current_head = some (.region (localScalarReg 0 "current_head")) := by
        simp [Cursor.start, f2, List.lookup]
      simp [Cursor.memCell, Params.indicesNames, Params.valueNames, hlu, hsub, hsel,
        Bind.bind, Except.bind, Pure.pure, Except.pure]
    have hsrc : (Cursor.start f2 k27AfterLdTail []).memCell
        (.index `send_head [.atIndex (.ident `token_idx), .atIndex (.ident `rank_id)]) =
        .ok ⟨k27SendHeadAddr, [], .int, Bool.false⟩ := by
      have htok : Expr.eval ((Cursor.start f2 k27AfterLdTail []).frame (.single default)) (.ident `token_idx) = .ok (.integer 0) := by
        rw [Expr.eval]; simp [Cursor.start, Cursor.frame, f2, f1, List.lookup,
          show (`token_idx == `current_head) = Bool.false by decide, Pure.pure, Except.pure]
      have hrk : Expr.eval ((Cursor.start f2 k27AfterLdTail []).frame (.single default)) (.ident `rank_id) = .ok (.integer 0) := by
        have hne : ∀ k ∈ [`current_head, `token_idx, `token_idx_tail, `last_head, `token_end_idx,
            `token_start_idx, `tokens_per_channel, `lane_id], (`rank_id == k) = Bool.false := by decide
        rw [Expr.eval]; simp [Cursor.start, Cursor.frame, f2, f1, fEnt, Unroll.enter, f0, k27PreFrame, k27PreNames,
          List.lookup, hne `current_head (by simp), hne `token_idx (by simp), hne `token_idx_tail (by simp),
          hne `last_head (by simp), hne `token_end_idx (by simp), hne `token_start_idx (by simp),
          hne `tokens_per_channel (by simp), hne `lane_id (by simp), Pure.pure, Except.pure]
      have hsub : Expr.subscripts ((Cursor.start f2 k27AfterLdTail []).frame (.single default))
          [.atIndex (.ident `token_idx), .atIndex (.ident `rank_id)] = .ok [.point 0, .point 0] := by
        simp [Expr.subscripts, htok, hrk, Expr.integer, Bind.bind, Except.bind, Pure.pure, Except.pure]
      have hlu : (Cursor.start f2 k27AfterLdTail []).names.lookup `send_head = some (.region sendHeadReg) := by
        have hne : ∀ k ∈ [`current_head, `token_idx, `token_idx_tail, `last_head, `token_end_idx,
            `token_start_idx, `tokens_per_channel, `lane_id, `rank_id, `channel_id, `tx,
            WarpShuffle.exchangeName, WarpShuffle.occurrenceName, SyncCut.threadsName, `bx],
            (`send_head == k) = Bool.false := by decide
        simp [Cursor.start, f2, f1, fEnt, Unroll.enter, f0, k27PreFrame, k27PreNames, k27InitNames, sharedBindings,
          k27M1Tensors, List.lookup, hne `current_head (by simp), hne `token_idx (by simp),
          hne `token_idx_tail (by simp), hne `last_head (by simp), hne `token_end_idx (by simp),
          hne `token_start_idx (by simp), hne `tokens_per_channel (by simp), hne `lane_id (by simp),
          hne `rank_id (by simp), hne `channel_id (by simp), hne `tx (by simp),
          hne WarpShuffle.exchangeName (by simp), hne WarpShuffle.occurrenceName (by simp),
          hne SyncCut.threadsName (by simp), hne `bx (by simp)]
      have hsel : sendHeadReg.select [.point 0, .point 0] = .ok ⟨k27SendHeadAddr, [], .int, Bool.false⟩ := by
        simp [sendHeadReg, Expr.Region.select, Expr.denseAxes, Bind.bind, Except.bind, Pure.pure, Except.pure]
      have hpn : (Params.indicesNames [.atIndex (.ident `token_idx), .atIndex (.ident `rank_id)]).isEmpty = Bool.true := by
        decide
      simp [Cursor.memCell, hpn, hlu, hsub, hsel,
        Bind.bind, Except.bind, Pure.pure, Except.pure]
    have hsrcOf : MemCut.sourceOf (Cursor.start f2 k27AfterLdTail []).names = .tileScale71e7145 := by
      have hne : ∀ k ∈ [`current_head, `token_idx, `token_idx_tail, `last_head, `token_end_idx,
          `token_start_idx, `tokens_per_channel, `lane_id, `rank_id, `channel_id, `tx,
          WarpShuffle.exchangeName, WarpShuffle.occurrenceName, SyncCut.threadsName, `bx,
          `send_head, `num_ranks, `num_channels, `num_recv_tokens],
          (MemCut.deepEPName == k) = Bool.false := by decide
      simp [MemCut.sourceOf, Cursor.start, f2, f1, fEnt, Unroll.enter, f0, k27PreFrame, k27PreNames, k27InitNames,
        sharedBindings, k27M1Tensors, k27M1Consts, List.lookup,
        hne `current_head (by simp), hne `token_idx (by simp), hne `token_idx_tail (by simp),
        hne `last_head (by simp), hne `token_end_idx (by simp), hne `token_start_idx (by simp),
        hne `tokens_per_channel (by simp), hne `lane_id (by simp), hne `rank_id (by simp),
        hne `channel_id (by simp), hne `tx (by simp), hne WarpShuffle.exchangeName (by simp),
        hne WarpShuffle.occurrenceName (by simp), hne SyncCut.threadsName (by simp), hne `bx (by simp),
        hne `send_head (by simp), hne `num_ranks (by simp), hne `num_channels (by simp),
        hne `num_recv_tokens (by simp)]
    let ldArgs : List Argument :=
      [.pos (.index `send_head [.atIndex (.ident `token_idx), .atIndex (.ident `rank_id)]),
       .pos (.index `current_head [.atIndex (.integer 0)]),
       .keyword `nc (.boolean Bool.true)]
    have ha0 : scaleArg? ldArgs `src 0 = some (.index `send_head [.atIndex (.ident `token_idx), .atIndex (.ident `rank_id)]) := rfl
    have ha1 : scaleArg? ldArgs `value 1 = some (.index `current_head [.atIndex (.integer 0)]) := rfl
    have ha2 : scaleArg? ldArgs `scope 2 = none := rfl
    have ha3 : scaleArg? ldArgs `sem 3 = none := rfl
    have ha4 : scaleArg? ldArgs `na 4 = none := rfl
    have ha5 : scaleArg? ldArgs `nc 5 = some (.boolean Bool.true) := rfl
    have ha6 : scaleArg? ldArgs `src_pe 6 = none := rfl
    have hargs : (TileSignature.binds ⟨[`src, `value, `scope, `sem, `na, `nc, `src_pe], 2, 7⟩ ldArgs &&
        ncDefaultsOK ldArgs) = Bool.true := by decide
    cases p with | mk p1 p2 p3 p4 p5 p6 p7 =>
    simp only at hterm hsig; subst hterm; subst hsig
    unfold chk checkWithPhase
    rw [cutInWithPhase]
    simp only [Nested.resume]
    rw [show Unroll.unitHead? [] k27LdStmt = none from by simp [Unroll.unitHead?, k27LdStmt]]
    have hsiteLd : Cursor.site [] (.invoke `T.ld ldArgs) = Bool.true := rfl
    simp only [UnifiedLaunch.cutAfterWith, Cursor.rest, UnifiedLaunch.resolveCut, k27LdStmt, Cursor.resolveCut,
      show [.pos (.index `send_head [.atIndex (.ident `token_idx), .atIndex (.ident `rank_id)]),
            .pos (.index `current_head [.atIndex (.integer 0)]),
            .keyword `nc (.boolean Bool.true)] = ldArgs from rfl,
      List.dropWhile, hsiteLd, Bool.not_true, ↓reduceIte,
      show (k27Worker 0).agent = .thread cta1 0 0 from rfl, Cursor.resolveLd,
      hargs, ha0, ha1, ha2, ha3, ha4, ha5, ha6, Option.getD,
      MemCut.naLiteral, hslot, hsrc, Cursor.peArg, MemCut.peer, hsrcOf,
      k27SendHeadAddr, cta1, Agent.rankOf, Mem.lower, MemCut.args,
      Bind.bind, Except.bind, Pure.pure, Except.pure, Functor.map, Except.map]
    rfl
  have hctrlBr : (CursorWhile.hasStopOrCtrl [] [k27LdStmt] ||
      CursorWhile.hasStopOrCtrl [] [.assign (.index `current_head [.atIndex (.integer 0)]) (.neg (.integer 1))]) = Bool.true := by
    simp [CursorWhile.hasStopOrCtrl, Macro.anyNestedList, Macro.anyNested, Unroll.stop, Cursor.site, k27LdStmt]
  have hstopLd : Unroll.stop [] k27LdStmt = Bool.true := by simp [Unroll.stop, Cursor.site, k27LdStmt]
  have hbody :
      let Wb := CursorWhile.walkL (k27Worker 0) [] chk lib fuel none none
        (k27OuterBodyWith (k27ForJBodyRew 0)) [] (.leaf (chk []) [])
      Wb.run fEnt = .ok (f2, k27LdStmt :: k27AfterLdTail) ∧
      Wb.reads fEnt = ∅ ∧ Wb.writes fEnt = ∅ := by
    intro Wb
    have hw1 := walkL_assign_step_d (k27Worker 0) chk lib fuel
      (p := .variable `token_idx) (v := .binary .sub (.ident `token_idx_tail) (.ident `lane_id))
      (ss := .assign (.variable `current_head) (.call `T.alloc_var [.pos (.string "int32")]) ::
             .branch (.binary .ge (.ident `token_idx) (.ident `token_start_idx)) [k27LdStmt]
               [.assign (.index `current_head [.atIndex (.integer 0)]) (.neg (.integer 1))] :: k27AfterLdTail)
      (after := []) (K := .leaf (chk []) []) rfl hs1.1
    have hw2 := walkL_assign_step_d (k27Worker 0) chk lib fuel
      (p := .variable `current_head) (v := .call `T.alloc_var [.pos (.string "int32")])
      (ss := .branch (.binary .ge (.ident `token_idx) (.ident `token_start_idx)) [k27LdStmt]
               [.assign (.index `current_head [.atIndex (.integer 0)]) (.neg (.integer 1))] :: k27AfterLdTail)
      (after := []) (K := .leaf (chk []) []) rfl hs2.1
    have hwBr := walkL_branch_step_d (k27Worker 0) chk lib fuel
      (.binary .ge (.ident `token_idx) (.ident `token_start_idx)) [k27LdStmt]
      [.assign (.index `current_head [.atIndex (.integer 0)]) (.neg (.integer 1))] k27AfterLdTail
      (.leaf (chk []) []) f2 Bool.true hctrlBr hcondGe
    have hstopLd' : Unroll.stop [] (.invoke `T.ld
        [.pos (.index `send_head [.atIndex (.ident `token_idx), .atIndex (.ident `rank_id)]),
         .pos (.index `current_head [.atIndex (.integer 0)]),
         .keyword `nc (.boolean Bool.true)]) = Bool.true := hstopLd
    refine ⟨?_, ?_, ?_⟩
    · show Wb.run fEnt = _
      change (CursorWhile.walkL (k27Worker 0) [] chk lib fuel none none
        (.assign (.variable `token_idx) (.binary .sub (.ident `token_idx_tail) (.ident `lane_id)) ::
         .assign (.variable `current_head) (.call `T.alloc_var [.pos (.string "int32")]) ::
         .branch (.binary .ge (.ident `token_idx) (.ident `token_start_idx)) [k27LdStmt]
           [.assign (.index `current_head [.atIndex (.integer 0)]) (.neg (.integer 1))] :: k27AfterLdTail)
        [] (.leaf (chk []) [])).run fEnt = _
      rw [hw1.1, hw2.1, hwBr.1]
      simp [CursorWhile.walkL, CursorWhile.walkLWith, CursorWhile.walkSWith, k27LdStmt, hstopLd', Walk.leaf,
        show chk (.invoke `T.ld [.pos (.index `send_head [.atIndex (.ident `token_idx), .atIndex (.ident `rank_id)]),
          .pos (.index `current_head [.atIndex (.integer 0)]), .keyword `nc (.boolean Bool.true)] :: k27AfterLdTail) f2 = .ok () from hchkLdInner]
    · show Wb.reads fEnt = ∅
      change (CursorWhile.walkL (k27Worker 0) [] chk lib fuel none none
        (.assign (.variable `token_idx) (.binary .sub (.ident `token_idx_tail) (.ident `lane_id)) ::
         .assign (.variable `current_head) (.call `T.alloc_var [.pos (.string "int32")]) ::
         .branch (.binary .ge (.ident `token_idx) (.ident `token_start_idx)) [k27LdStmt]
           [.assign (.index `current_head [.atIndex (.integer 0)]) (.neg (.integer 1))] :: k27AfterLdTail)
        [] (.leaf (chk []) [])).reads fEnt = ∅
      rw [hw1.2.1, hs1.2.1, hw2.2.1, hs2.2.1, hwBr.2.1]
      simp [Expr.evalReads, CursorWhile.walkL, CursorWhile.walkLWith, CursorWhile.walkSWith, k27LdStmt, hstopLd', Walk.leaf,
        Fx.cond, Fx.ok, Set.empty_union, Set.union_empty]
      split <;> rfl
    · show Wb.writes fEnt = ∅
      change (CursorWhile.walkL (k27Worker 0) [] chk lib fuel none none
        (.assign (.variable `token_idx) (.binary .sub (.ident `token_idx_tail) (.ident `lane_id)) ::
         .assign (.variable `current_head) (.call `T.alloc_var [.pos (.string "int32")]) ::
         .branch (.binary .ge (.ident `token_idx) (.ident `token_start_idx)) [k27LdStmt]
           [.assign (.index `current_head [.atIndex (.integer 0)]) (.neg (.integer 1))] :: k27AfterLdTail)
        [] (.leaf (chk []) [])).writes fEnt = ∅
      rw [hw1.2.2, hs1.2.2, hw2.2.2, hs2.2.2, hwBr.2.2]
      simp [CursorWhile.walkL, CursorWhile.walkLWith, CursorWhile.walkSWith, k27LdStmt, hstopLd', Walk.leaf,
        Fx.cond, Fx.ok, Set.empty_union, Set.union_empty]
      split <;> rfl
  obtain ⟨_, hcutLd, _⟩ := k27_cut_ld_eq (k27PreMem 0 σ) layout p hterm hsig
  have hchkLd : chk k27Lane0LdTodo f0 = .ok () := by
    simp [chk, checkWithPhase, f0, k27PreFrame, hcutLd]
  have hsc0 := k27_scopeStop_rb0 (k27PreMem 0 σ)
  have hldSite : (Cursor.site [] k27LdStmt && (Macro.rebinds k27LdStmt).isEmpty) = Bool.true := by
    decide
  have hnsO : Unroll.stop [] (k27OuterLoopWith (k27ForJBodyRew 0)) = Bool.false := by
    rw [Unroll.stop, show Cursor.site [] (k27OuterLoopWith (k27ForJBodyRew 0)) = Bool.false from rfl, Bool.false_or]
    simp [k27OuterLoopWith, Unroll.unitHead?]
  let lfO : LoopForm :=
    { schedule := .serial
      ranges := [{ binder := `token_idx_tail,
                   start := .binary .sub (.ident `token_end_idx) (.integer 1),
                   stop := .binary .sub (.ident `token_start_idx) (.integer 1),
                   step := .neg (.integer 32) }]
      body := k27OuterBodyWith (k27ForJBodyRew 0) }
  have hdynO : Unroll.dynamicCells? (Unroll.threadScalarCells (k27Worker 0).allocs) []
      (k27OuterLoopWith (k27ForJBodyRew 0)) = some (lfO, `token_idx_tail, k27OuterBodyWith (k27ForJBodyRew 0)) := by
    have hstop : Macro.anyNestedList (Unroll.stop []) (k27OuterBodyWith (k27ForJBodyRew 0)) = Bool.true := by
      simp [k27OuterBodyWith, k27LdStmt, Macro.anyNestedList, Macro.anyNested, Unroll.stop, Cursor.site]
    have hform : (k27OuterLoopWith (k27ForJBodyRew 0)).loopForm = .ok lfO := rfl
    have hadm : Unroll.headerAdmitted (Unroll.threadScalarCells (k27Worker 0).allocs) lfO
        (k27OuterBodyWith (k27ForJBodyRew 0)) = Bool.true := by
      have hc : Unroll.headerCellsVs (loopValues lfO) = some [] := by
        simp [Unroll.headerCellsVs, Unroll.headerCellsV, loopValues, lfO]
      have hw : Unroll.writesCellL [] (k27OuterBodyWith (k27ForJBodyRew 0)) = Bool.false := by
        simp [Unroll.writesCellL, Unroll.writesCellS, Unroll.valueWritesCell, Unroll.indicesWriteCell,
          Unroll.argsWriteCell, invokeWritesCell, Unroll.dstTouchesCell, argVal, keywordTouchesCell,
          k27OuterBodyWith, k27LdStmt, k27ForJStmt, k27ForJBodyRew, cellPlace, syncWarpStmt, k27PostJ,
          k27PostLoopBranch, WarpShuffle.advance, WarpShuffle.occurrence]
      simp [Unroll.headerAdmitted, hc, hw]
    unfold Unroll.dynamicCells?
    dsimp only [k27OuterLoopWith] at hform ⊢
    rw [hform]
    simp only [hstop, hadm, Bool.and_self]; rfl
  have hplanO : Unroll.dynPlan lfO `token_idx_tail f0 = .ok [0] ∧ planReads f0 lfO = ∅ := by
    have h1 : Expr.eval f0 (.binary .sub (.ident `token_end_idx) (.integer 1)) = .ok (.integer 0) := by
      have he : Expr.eval f0 (.ident `token_end_idx) = .ok (.integer 1) := by
        rw [Expr.eval]; simp [f0, k27PreFrame, k27PreNames, List.lookup,
          show (`token_end_idx == `last_head) = Bool.false by decide, Pure.pure, Except.pure]
      have h1' : Expr.eval f0 (.integer 1) = .ok (.integer 1) := by
        rw [Expr.eval]; simp [Bind.bind, Except.bind, Pure.pure, Except.pure]
      rw [Expr.eval]; simp only [he, h1', show f0.floats = none from rfl, Bind.bind, Except.bind]
      · decide
      · intro h; cases h
      · intro h; cases h
    have h2 : Expr.eval f0 (.binary .sub (.ident `token_start_idx) (.integer 1)) = .ok (.integer (-1)) := by
      have hs : Expr.eval f0 (.ident `token_start_idx) = .ok (.integer 0) := by
        rw [Expr.eval]; simp [f0, k27PreFrame, k27PreNames, List.lookup,
          show (`token_start_idx == `last_head) = Bool.false by decide,
          show (`token_start_idx == `token_end_idx) = Bool.false by decide, Pure.pure, Except.pure]
      have h1' : Expr.eval f0 (.integer 1) = .ok (.integer 1) := by
        rw [Expr.eval]; simp [Bind.bind, Except.bind, Pure.pure, Except.pure]
      rw [Expr.eval]; simp only [hs, h1', show f0.floats = none from rfl, Bind.bind, Except.bind]
      · decide
      · intro h; cases h
      · intro h; cases h
    have h3 : Expr.eval f0 (.neg (.integer 32)) = .ok (.integer (-32)) := by
      have h32 : Expr.eval f0 (.integer 32) = .ok (.integer 32) := by
        rw [Expr.eval]; simp [Bind.bind, Except.bind, Pure.pure, Except.pure]
      unfold Expr.eval; simp only [h32, Bind.bind, Except.bind]; rfl
    have hfix : `token_idx_tail ∉ f0.fixed := by
      simp [f0, k27PreFrame, k27PreFixed, k27InitFixed, sharedBindings, k27M1Consts]; decide
    have hfixC : f0.fixed.contains `token_idx_tail = Bool.false := by
      simp [f0, k27PreFrame, k27PreFixed, k27InitFixed, sharedBindings, k27M1Consts]; decide
    refine ⟨?_, by ext q; simp [planReads, lfO, loopValues, Expr.evalReads]⟩
    unfold Unroll.dynPlan
    have hpl : loopPlan f0 lfO = .ok [[(`token_idx_tail, .integer 0)]] := by
      simp [loopPlan, loopPlanWith, intBound, lfO, h1, h2, h3, hfix, hfixC,
        Bind.bind, Except.bind, Pure.pure, Except.pure]
    rw [hpl]
    simp [lfO, Unroll.natValues, Bind.bind, Except.bind, Pure.pure, Except.pure]; rfl
  have hnsO' := hnsO
  have hdynO' := hdynO
  dsimp only [k27OuterLoopWith] at hnsO' hdynO'
  have hsc0' : Unroll.scopeStop (k27Worker 0) `token_idx_tail 0
      { memory := f2.memory, names := f0.names, fixed := f0.fixed, floats := f0.floats } f2
      (k27LdStmt :: k27AfterLdTail) = .ok (k27Rb0 ++ k27LdStmt :: k27AfterLdTail) := hsc0
  refine ⟨?_, ?_, ?_⟩
  · show Wloop.run f0 = _
    simp only [Wloop, k27OuterLoopWith, CursorWhile.walkL, CursorWhile.walkLWith, CursorWhile.walkSWith,
      hnsO', hdynO', Bool.false_eq_true, ↓reduceIte, Walk.cond, hplanO.1,
      Unroll.dynK, Unroll.scopeW, Unroll.units, List.map_nil, List.nil_append, List.append_nil,
      Bind.bind, Except.bind]
    change (CursorWhile.walkL (k27Worker 0) [] chk lib fuel none none
      (k27OuterBodyWith (k27ForJBodyRew 0)) [] (.leaf (chk []) [])).run fEnt >>= _ = _
    rw [hbody.1]
    simp only [Unroll.iterCont, hldSite, Bool.true_or, ↓reduceIte, Walk.cond, Bind.bind, Except.bind]
    rw [hsc0']
    have hf2eq0 : Expr.Frame.mk f2.memory f0.names f0.fixed f0.floats = f0 := rfl
    rw [hf2eq0]
    dsimp only [k27Lane0LdTodo] at hchkLd
    simp [Walk.leaf, hchkLd]
    exact ⟨rfl, rfl⟩
  · show Wloop.reads f0 = ∅
    simp only [Wloop, k27OuterLoopWith, CursorWhile.walkL, CursorWhile.walkLWith, CursorWhile.walkSWith,
      hnsO', hdynO', Bool.false_eq_true, ↓reduceIte, Walk.cond, Fx.cond, hplanO.1, hplanO.2,
      Unroll.dynK, Unroll.scopeW, Unroll.units, List.map_nil, List.nil_append, List.append_nil,
      Set.empty_union]
    change (CursorWhile.walkL (k27Worker 0) [] chk lib fuel none none
      (k27OuterBodyWith (k27ForJBodyRew 0)) [] (.leaf (chk []) [])).reads fEnt ∪
      (match (CursorWhile.walkL (k27Worker 0) [] chk lib fuel none none
        (k27OuterBodyWith (k27ForJBodyRew 0)) [] (.leaf (chk []) [])).run fEnt with
      | Except.ok gr => (Unroll.iterCont (k27Worker 0) [] chk `token_idx_tail 0 [] _ gr.1 gr.2).reads { f0 with memory := gr.1.memory }
      | Except.error _ => ∅) = ∅
    rw [hbody.2.1, hbody.1, Set.empty_union]
    simp only [Unroll.iterCont, hldSite, Bool.true_or, ↓reduceIte, Walk.cond, Fx.cond, Set.empty_union]
    rw [hsc0']
    have hf2eq0 : Expr.Frame.mk f2.memory f0.names f0.fixed f0.floats = f0 := rfl
    rw [hf2eq0]
    dsimp only [k27Lane0LdTodo] at hchkLd
    simp [Walk.leaf, Walk.fx, Fx.cond, Fx.ok, hchkLd]
  · show Wloop.writes f0 = ∅
    simp only [Wloop, k27OuterLoopWith, CursorWhile.walkL, CursorWhile.walkLWith, CursorWhile.walkSWith,
      hnsO', hdynO', Bool.false_eq_true, ↓reduceIte, Walk.cond, Fx.cond, hplanO.1,
      Unroll.dynK, Unroll.scopeW, Unroll.units, List.map_nil, List.nil_append, List.append_nil]
    change (CursorWhile.walkL (k27Worker 0) [] chk lib fuel none none
      (k27OuterBodyWith (k27ForJBodyRew 0)) [] (.leaf (chk []) [])).writes fEnt ∪
      (match (CursorWhile.walkL (k27Worker 0) [] chk lib fuel none none
        (k27OuterBodyWith (k27ForJBodyRew 0)) [] (.leaf (chk []) [])).run fEnt with
      | Except.ok gr => (Unroll.iterCont (k27Worker 0) [] chk `token_idx_tail 0 [] _ gr.1 gr.2).writes { f0 with memory := gr.1.memory }
      | Except.error _ => ∅) = ∅
    rw [hbody.2.2, hbody.1, Set.empty_union]
    simp only [Unroll.iterCont, hldSite, Bool.true_or, ↓reduceIte, Walk.cond, Fx.cond]
    rw [hsc0']
    have hf2eq0 : Expr.Frame.mk f2.memory f0.names f0.fixed f0.floats = f0 := rfl
    rw [hf2eq0]
    dsimp only [k27Lane0LdTodo] at hchkLd
    simp [Walk.leaf, Walk.fx, Fx.cond, Fx.ok, hchkLd]


open private Expr.binary from VeriTile.TileLang.DSL.Expr in
private theorem k27_bin_sub_zero (l : Nat) (hl : l < 32) :
    Expr.binary none .sub (.integer 0) (.integer l) = .ok (.integer (-(l : Int))) := by
  have h : ∀ k : Fin 32, Expr.binary none .sub (.integer 0) (.integer k.1) = .ok (.integer (-(k.1 : Int))) := by
    intro k; fin_cases k <;> rfl
  exact h ⟨l, hl⟩

open private Expr.binary from VeriTile.TileLang.DSL.Expr in
private theorem k27_bin_ge_neg_zero (l : Nat) (hl : l < 32) (hl0 : l ≠ 0) :
    Expr.binary none .ge (.integer (-(l : Int))) (.integer 0) = .ok (.boolean Bool.false) := by
  have h : ∀ k : Fin 32, k.1 ≠ 0 →
      Expr.binary none .ge (.integer (-(k.1 : Int))) (.integer 0) = .ok (.boolean Bool.false) := by
    intro k hk; fin_cases k
    · exact absurd rfl hk
    all_goals rfl
  exact h ⟨l, hl⟩ hl0


end K27FullD

namespace K27FullDrf

open Lean VeriTile VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale
open VeriTile.TileLang.Scale.WarpShuffleShared

private def k27SendHeadAddr : Addr := ⟨.global 0, ⟨"send_head"⟩, 0⟩
private def k27ExAddr (l : Nat) : Addr := sharedExchangeAddr cta1 1 WarpShuffle.occurrenceBound 0 0 0 l
private def k27Warp0Members : List Agent := (List.range 32).map (fun j => Agent.thread cta1 0 j)

private def k27PhaseCounter : Counter := WarpSyncCut.phaseObject [] cta1 0
private def k27BumpEv : Event := WarpSyncCut.half [] cta1 0 0
private def k27WaitEv : Event := WarpSyncCut.half [] cta1 0 1
private def k27BumpEm (j : Nat) : Emission := ⟨.thread cta1 0 j, k27BumpEv, .noValue⟩
private def k27WaitEm (j : Nat) : Emission := ⟨.thread cta1 0 j, k27WaitEv, .noValue⟩
private def k27LdEm : Emission := ⟨.thread cta1 0 0, .access .load k27SendHeadAddr .plain, .noValue⟩

/-- Finite-state phase of each lane `0..31` along every reachable run from `l.initial σInit`. -/
private inductive K27LanePhase where
  | init
  | ldWait
  | afterLd
  | bumpWait
  | waitSeg
  | waitWait
  | postWait
  | done
  deriving DecidableEq

private def K27LanePhase.bumped : K27LanePhase → Bool
  | .waitSeg | .waitWait | .postWait | .done => Bool.true
  | _ => Bool.false

/-- Abstract interface of the 5 proven parametric K27 lane-step lemmas. -/
private structure K27StepSpecs (l : Dist.Launch (Except String Cursor)) where
  initCur : Nat → Cursor
  afterLdCur : Cursor
  waitCur : Nat → Cursor
  postWaitCur : Nat → Cursor
  hCurNe : ∀ j < 32, initCur j ≠ postWaitCur j ∧ waitCur j ≠ postWaitCur j ∧ initCur j ≠ waitCur j
  hRoster : l.roster k27PhaseCounter = some k27Warp0Members
  hInitCnt : l.initialCount k27PhaseCounter = 0
  hStartWarp0 : ∀ j < 32, l.start (.thread cta1 0 j) = some (.ok (initCur j))
  hStartOther : ∀ a, (∀ j < 32, a ≠ .thread cta1 0 j) → l.start a = none
  hLane0Init : ∀ σ,
    let pr := l.program (.thread cta1 0 0)
    (pr.segment (.ok (initCur 0))).agent = .thread cta1 0 0 ∧
    (∃ σ', (pr.segment (.ok (initCur 0))).run σ = some σ' ∧
      (σ'.cell k27SendHeadAddr).readAs .int = (σ.cell k27SendHeadAddr).readAs .int ∧
      (σ'.cell ⟨.local cta1 0, ⟨"#warp_occurrence"⟩, 0⟩).readAs .int = some 0 ∧
      (∀ p, p.space ≠ .local cta1 0 → σ'.cell p = σ.cell p)) ∧
    (pr.segment (.ok (initCur 0))).reads σ = ∅ ∧
    (∀ p ∈ (pr.segment (.ok (initCur 0))).writes σ, p.space = .local cta1 0) ∧
    (∃ k, pr.next (.ok (initCur 0)) σ = .emitGroup k27LdEm [] k ∧
      k [some (VeriTile.Triton.MemCell.of .int 42)] = .ok afterLdCur)
  hLane0AfterLd : ∀ σ,
    (σ.cell ⟨.local cta1 0, ⟨"#warp_occurrence"⟩, 0⟩).readAs .int = some 0 →
    let pr := l.program (.thread cta1 0 0)
    (pr.segment (.ok afterLdCur)).agent = .thread cta1 0 0 ∧
    (∃ σ', (pr.segment (.ok afterLdCur)).run σ = some σ' ∧
      (σ'.cell k27SendHeadAddr).readAs .int = (σ.cell k27SendHeadAddr).readAs .int ∧
      (σ'.cell ⟨.local cta1 0, ⟨"#warp_occurrence"⟩, 0⟩).readAs .int = some 0 ∧
      (σ'.cell ⟨.local cta1 0, ⟨"current_head"⟩, 0⟩).readAs .int = some 42 ∧
      (σ'.cell (k27ExAddr 0)).readAs .int = some 42 ∧
      (∀ p, p.space ≠ .local cta1 0 → p ≠ k27ExAddr 0 → σ'.cell p = σ.cell p)) ∧
    (∀ p ∈ (pr.segment (.ok afterLdCur)).reads σ, p.space = .local cta1 0) ∧
    (∀ p ∈ (pr.segment (.ok afterLdCur)).writes σ, p.space = .local cta1 0 ∨ p = k27ExAddr 0) ∧
    (k27ExAddr 0 ∈ (pr.segment (.ok afterLdCur)).writes σ) ∧
    pr.next (.ok afterLdCur) σ = .emitGroup (k27BumpEm 0) [] (fun _ => .ok (waitCur 0))
  hLaneGe1Init : ∀ j, j < 32 → j ≠ 0 → ∀ σ,
    let pr := l.program (.thread cta1 0 j)
    (pr.segment (.ok (initCur j))).agent = .thread cta1 0 j ∧
    (∃ σ', (pr.segment (.ok (initCur j))).run σ = some σ' ∧
      (σ'.cell k27SendHeadAddr).readAs .int = (σ.cell k27SendHeadAddr).readAs .int ∧
      (σ'.cell ⟨.local cta1 j, ⟨"#warp_occurrence"⟩, 0⟩).readAs .int = some 0 ∧
      (σ'.cell ⟨.local cta1 j, ⟨"current_head"⟩, 0⟩).readAs .int = some (-1) ∧
      (∀ p, p.space ≠ .local cta1 j → p ≠ k27ExAddr j → σ'.cell p = σ.cell p)) ∧
    (∀ p ∈ (pr.segment (.ok (initCur j))).reads σ, p.space = .local cta1 j) ∧
    (∀ p ∈ (pr.segment (.ok (initCur j))).writes σ, p.space = .local cta1 j ∨ p = k27ExAddr j) ∧
    pr.next (.ok (initCur j)) σ = .emitGroup (k27BumpEm j) [] (fun _ => .ok (waitCur j))
  hLaneWait : ∀ j, j < 32 → ∀ σ,
    let pr := l.program (.thread cta1 0 j)
    (pr.segment (.ok (waitCur j))).agent = .thread cta1 0 j ∧
    (pr.segment (.ok (waitCur j))).run σ = some σ ∧
    (pr.segment (.ok (waitCur j))).reads σ = ∅ ∧
    (pr.segment (.ok (waitCur j))).writes σ = ∅ ∧
    pr.next (.ok (waitCur j)) σ = .emitGroup (k27WaitEm j) [] (fun _ => .ok (postWaitCur j))
  hLanePostWait : ∀ j, j < 32 → ∀ σ,
    (σ.cell (k27ExAddr 0)).readAs .int = some 42 →
    (σ.cell ⟨.local cta1 j, ⟨"#warp_occurrence"⟩, 0⟩).readAs .int = some 0 →
    (σ.cell ⟨.local cta1 j, ⟨"current_head"⟩, 0⟩).readAs .int = some (if j = 0 then 42 else -1) →
    let pr := l.program (.thread cta1 0 j)
    (pr.segment (.ok (postWaitCur j))).agent = .thread cta1 0 j ∧
    (∃ σ', (pr.segment (.ok (postWaitCur j))).run σ = some σ' ∧
      (σ'.cell ⟨.local cta1 j, ⟨"last_head"⟩, 0⟩).readAs .int = some 42 ∧
      (∀ p, p.space ≠ .local cta1 j → σ'.cell p = σ.cell p)) ∧
    (∀ p ∈ (pr.segment (.ok (postWaitCur j))).reads σ, p.space = .local cta1 j ∨ p = k27ExAddr 0) ∧
    (∀ p ∈ (pr.segment (.ok (postWaitCur j))).writes σ, p.space = .local cta1 j) ∧
    pr.next (.ok (postWaitCur j)) σ = .finish

private def phaseArrivals (h : History) (who : Agent) : Nat :=
  (h.filterMap Occurrence.event?).countP
    (fun ae => decide (ae.1 = who ∧ ae.2.bump? = some ⟨k27PhaseCounter, .add, 1, .atomic .cta .release⟩))

private def totalPhaseBumps (h : History) : Nat :=
  (h.filterMap Occurrence.event?).countP
    (fun ae => decide (ae.2.bump? = some ⟨k27PhaseCounter, .add, 1, .atomic .cta .release⟩))

/-- Every occurrence in `h` is either a `.segment` or `.issued` by some warp-0 lane, and every
access is classified cleanly so `¬ Dist.DataRace l h` follows directly. -/
private structure K27InvData {l : Dist.Launch (Except String Cursor)} (S : K27StepSpecs l)
    (s : Dist.Config (Except String Cursor)) where
  pending_nil : s.pending = []
  sendHead_val : s.mem.cell k27SendHeadAddr = VeriTile.Triton.MemCell.of .int 42
  non_warp0_none : ∀ a, (∀ j < 32, a ≠ .thread cta1 0 j) → s.pc a = none
  ph : Fin 32 → K27LanePhase
  pc_match : ∀ j : Fin 32,
    match ph j with
    | .init => s.pc (.thread cta1 0 j.1) = some (.ready (.ok (S.initCur j.1)))
    | .ldWait => j.1 = 0 ∧ ∃ k, s.pc (.thread cta1 0 j.1) = some (.waiting k27LdEm [] k) ∧
        k [some (VeriTile.Triton.MemCell.of .int 42)] = .ok S.afterLdCur
    | .afterLd => j.1 = 0 ∧ s.pc (.thread cta1 0 j.1) = some (.ready (.ok S.afterLdCur))
    | .bumpWait => s.pc (.thread cta1 0 j.1) = some (.waiting (k27BumpEm j.1) [] (fun _ => .ok (S.waitCur j.1)))
    | .waitSeg => s.pc (.thread cta1 0 j.1) = some (.ready (.ok (S.waitCur j.1)))
    | .waitWait => s.pc (.thread cta1 0 j.1) = some (.waiting (k27WaitEm j.1) [] (fun _ => .ok (S.postWaitCur j.1)))
    | .postWait => s.pc (.thread cta1 0 j.1) = some (.ready (.ok (S.postWaitCur j.1)))
    | .done => s.pc (.thread cta1 0 j.1) = none
  occ_zero : ∀ j : Fin 32,
    ph j ∈ [K27LanePhase.ldWait, .afterLd, .bumpWait, .waitSeg, .waitWait, .postWait] →
    (s.mem.cell ⟨.local cta1 j.1, ⟨"#warp_occurrence"⟩, 0⟩).readAs .int = some 0
  ch_val : ∀ j : Fin 32,
    ph j ∈ [K27LanePhase.bumpWait, .waitSeg, .waitWait, .postWait] →
    (s.mem.cell ⟨.local cta1 j.1, ⟨"current_head"⟩, 0⟩).readAs .int = some (if j.1 = 0 then 42 else -1)
  ex0_val :
    ph ⟨0, by decide⟩ ∈ [K27LanePhase.bumpWait, .waitSeg, .waitWait, .postWait, .done] →
    (s.mem.cell (k27ExAddr 0)).readAs .int = some 42
  -- History properties
  hist_prog : ∀ (i : Nat) (x : Occurrence), s.history[i]? = some x → ∃ j < 32, x.program? = some (.thread cta1 0 j) ∧ x.owner = .thread cta1 0 j
  no_initiate : ∀ x ∈ s.history, ∀ a t, x.event? ≠ some (a, .initiate t)
  bumps_only_warp0 : ∀ x ∈ s.history, ∀ ae ∈ x.event?, ∀ b ∈ ae.2.bump?,
    b.counter = k27PhaseCounter →
      ae.1 ∈ k27Warp0Members ∧ ae.2 = k27BumpEv
  bump_count_lane : ∀ j : Fin 32,
    phaseArrivals s.history (.thread cta1 0 j.1) = if (ph j).bumped then 1 else 0
  count_eq : s.toMachine.count? l.initialCount k27PhaseCounter =
    some ((List.finRange 32).countP (fun j => (ph j).bumped))
  -- Lane 0 write and bump ordering
  ex0_no_write_early :
    ph ⟨0, by decide⟩ ∈ [K27LanePhase.init, .ldWait, .afterLd] →
    ∀ (i : Nat) (x : Occurrence) (k : AccessKind) (m : Dist.Mode), s.history[i]? = some x → x.access (k27ExAddr 0) k m → k.writes = Bool.false
  ex0_write_unique :
    ph ⟨0, by decide⟩ ∈ [K27LanePhase.bumpWait, .waitSeg, .waitWait, .postWait, .done] →
    ∃ iw0 < s.history.length,
      (∃ x : Occurrence, s.history[iw0]? = some x ∧ x.program? = some (.thread cta1 0 0)) ∧
      (∀ (i : Nat) (x : Occurrence) (k : AccessKind) (m : Dist.Mode), s.history[i]? = some x → x.access (k27ExAddr 0) k m → k.writes = Bool.true → i = iw0) ∧
      ((ph ⟨0, by decide⟩).bumped = Bool.true →
        ∃ ib0 < s.history.length, iw0 < ib0 ∧
          s.history[ib0]? = some (.issued (.thread cta1 0 0) (k27BumpEm 0)) ∧
          phaseArrivals (s.history.take (ib0 + 1)) (.thread cta1 0 0) = 1)
  -- Wait occurrence recorded for any lane in postWait or done
  wait_recorded : ∀ j : Fin 32,
    ph j ∈ [K27LanePhase.postWait, .done] →
    ∃ jw < s.history.length,
      s.history[jw]? = some (.issued (.thread cta1 0 j.1) (k27WaitEm j.1)) ∧
      (∀ who ∈ k27Warp0Members, 1 ≤ phaseArrivals (s.history.take jw) who) ∧
      (∃ iw0 ib0, iw0 < ib0 ∧ ib0 < jw ∧
        (∃ x : Occurrence, s.history[iw0]? = some x ∧ x.program? = some (.thread cta1 0 0)) ∧
        (∀ (i : Nat) (x : Occurrence) (k : AccessKind) (m : Dist.Mode), s.history[i]? = some x → x.access (k27ExAddr 0) k m → k.writes = Bool.true → i = iw0) ∧
        s.history[ib0]? = some (.issued (.thread cta1 0 0) (k27BumpEm 0)) ∧
        phaseArrivals (s.history.take (ib0 + 1)) (.thread cta1 0 0) = 1)
  -- Access classification for every history entry
  access_ok : ∀ (i : Nat) (x : Occurrence) (p : Addr) (k : AccessKind) (m : Dist.Mode), s.history[i]? = some x → x.access p k m →
    (∃ j < 32, p.space = .local cta1 j ∧ x.program? = some (.thread cta1 0 j)) ∨
    (p = k27SendHeadAddr ∧ k.writes = Bool.false) ∨
    (∃ j < 32, j ≠ 0 ∧ p = k27ExAddr j ∧ x.program? = some (.thread cta1 0 j)) ∨
    (p = k27ExAddr 0 ∧ k.writes = Bool.true ∧ x.program? = some (.thread cta1 0 0)) ∨
    (p = k27ExAddr 0 ∧ k.writes = Bool.false ∧
      ∃ j < 32, x.program? = some (.thread cta1 0 j) ∧
      ∃ iw0 ib0 jw, iw0 < ib0 ∧ ib0 < jw ∧ jw < i ∧
        (∃ xw : Occurrence, s.history[iw0]? = some xw ∧ xw.program? = some (.thread cta1 0 0)) ∧
        (∀ (iw : Nat) (xw : Occurrence) (kw : AccessKind) (mw : Dist.Mode), s.history[iw]? = some xw → xw.access (k27ExAddr 0) kw mw → kw.writes = Bool.true → iw = iw0) ∧
        s.history[ib0]? = some (.issued (.thread cta1 0 0) (k27BumpEm 0)) ∧
        s.history[jw]? = some (.issued (.thread cta1 0 j) (k27WaitEm j)) ∧
        phaseArrivals (s.history.take (ib0 + 1)) (.thread cta1 0 0) = 1 ∧
        ∀ who ∈ k27Warp0Members, 1 ≤ phaseArrivals (s.history.take jw) who)

private def K27Inv {l : Dist.Launch (Except String Cursor)} (S : K27StepSpecs l)
    (s : Dist.Config (Except String Cursor)) : Prop := Nonempty (K27InvData S s)

/-- **`K27Inv` implies `¬ Dist.DataRace l s.history`!** -/
private theorem k27Inv_no_dataRace {l : Dist.Launch (Except String Cursor)} {S : K27StepSpecs l}
    {s : Dist.Config (Except String Cursor)} (hinv : K27Inv S s) :
    ¬ Dist.DataRace l s.history := by
  obtain ⟨inv⟩ := hinv
  rintro ⟨i, j, x, y, p, k, k', m, m', hij, hi, hj, hax, hay, hwr, _, hnohb⟩
  have hpo : ∀ a, x.program? = some a → y.program? = some a → Dist.HB l s.history p i j :=
    fun a hx hy => .single ⟨x, y, hi, hj, hij, Or.inl ⟨a, hx, hy⟩⟩
  rcases inv.access_ok i x p k m hi hax with
      ⟨lx, _, hspX, hpx⟩ | ⟨rfl, hkwX⟩ | ⟨lx, _, hlx0, rfl, hpx⟩ | ⟨rfl, _, hpx⟩ | ⟨rfl, hkwX, _, _, _, _, _, _, _, _, _, _, _, _, _, _⟩
  · -- x accesses `.local cta1 lx`
    rcases inv.access_ok j y p k' m' hj hay with
        ⟨ly, _, hspY, hpy⟩ | ⟨rfl, _⟩ | ⟨ly, _, _, rfl, _⟩ | ⟨rfl, _, _⟩ | ⟨rfl, _, _⟩
    · have heq : lx = ly := by
        rw [hspX] at hspY; cases hspY; rfl
      subst heq; exact hnohb (hpo _ hpx hpy)
    · simp [k27SendHeadAddr] at hspX
    · simp [k27ExAddr, sharedExchangeAddr] at hspX
    · simp [k27ExAddr, sharedExchangeAddr] at hspX
    · simp [k27ExAddr, sharedExchangeAddr] at hspX
  · -- x reads `k27SendHeadAddr`
    rcases inv.access_ok j y k27SendHeadAddr k' m' hj hay with
        ⟨ly, _, hspY, _⟩ | ⟨_, hkwY⟩ | ⟨ly, _, _, hEq, _⟩ | ⟨hEq, _, _⟩ | ⟨hEq, _, _⟩
    · simp [k27SendHeadAddr] at hspY
    · simp [hkwX, hkwY] at hwr
    · have := congrArg Addr.space hEq; simp [k27SendHeadAddr, k27ExAddr, sharedExchangeAddr] at this
    · have := congrArg Addr.space hEq; simp [k27SendHeadAddr, k27ExAddr, sharedExchangeAddr] at this
    · have := congrArg Addr.space hEq; simp [k27SendHeadAddr, k27ExAddr, sharedExchangeAddr] at this
  · -- x accesses `k27ExAddr lx` (`lx ≠ 0`)
    rcases inv.access_ok j y (k27ExAddr lx) k' m' hj hay with
        ⟨ly, _, hspY, _⟩ | ⟨hEq, _⟩ | ⟨ly, _, _, hEq, hpy⟩ | ⟨hEq, _, _⟩ | ⟨hEq, _, _⟩
    · simp [k27ExAddr, sharedExchangeAddr] at hspY
    · have := congrArg Addr.space hEq; simp [k27SendHeadAddr, k27ExAddr, sharedExchangeAddr] at this
    · have heq : lx = ly := by
        have := congrArg Addr.offset hEq
        simp [k27ExAddr, sharedExchangeAddr] at this
        omega
      subst heq; exact hnohb (hpo _ hpx hpy)
    · have := congrArg Addr.offset hEq
      simp [k27ExAddr, sharedExchangeAddr] at this
      exact hlx0 (by omega)
    · have := congrArg Addr.offset hEq
      simp [k27ExAddr, sharedExchangeAddr] at this
      exact hlx0 (by omega)
  · -- x writes `k27ExAddr 0`
    rcases inv.access_ok j y (k27ExAddr 0) k' m' hj hay with
        ⟨ly, _, hspY, _⟩ | ⟨hEq, _⟩ | ⟨ly, _, hly0, hEq, _⟩ | ⟨_, _, hpy⟩ |
        ⟨_, _, ly, hly32, hpy, iw0, ib0, jw, hwb, hbw, hwrj, ⟨xw, hxw, hpxw⟩, huniq, hib0, hjw, harr0, harrAll⟩
    · simp [k27ExAddr, sharedExchangeAddr] at hspY
    · have := congrArg Addr.space hEq; simp [k27SendHeadAddr, k27ExAddr, sharedExchangeAddr] at this
    · have := congrArg Addr.offset hEq; simp [k27ExAddr, sharedExchangeAddr] at this; exact hly0 (by omega)
    · exact hnohb (hpo _ hpx hpy)
    · have hiw : i = iw0 := huniq i x k m hi hax (by assumption)
      subst hiw
      have hnodup : k27Warp0Members.Nodup :=
        List.Nodup.map (fun a b h => by cases h; rfl) List.nodup_range
      have hlen : k27Warp0Members.length = WarpSyncCut.width := by
        simp [k27Warp0Members, WarpSyncCut.width]
      have h0mem : .thread cta1 0 0 ∈ k27Warp0Members :=
        List.mem_map.mpr ⟨0, List.mem_range.mpr (by omega), rfl⟩
      have hjmem : .thread cta1 0 ly ∈ k27Warp0Members :=
        List.mem_map.mpr ⟨ly, List.mem_range.mpr hly32, rfl⟩
      have honly : ∀ z ∈ s.history.take jw, ∀ ae ∈ z.event?, ∀ b ∈ ae.2.bump?,
          b.counter = WarpSyncCut.phaseObject [] cta1 0 →
            ae.1 ∈ k27Warp0Members ∧
              ae.2 = .bump ⟨WarpSyncCut.phaseObject [] cta1 0, .add, 1, .atomic .cta .release⟩ := by
        intro z hz ae hae b hb hc
        exact inv.bumps_only_warp0 z (List.mem_of_mem_take hz) ae hae b hb hc
      have hhb : Dist.HB l s.history (k27ExAddr 0) i j :=
        sharedExchange_write_read_hb (r := 0) S.hRoster hnodup hlen h0mem hjmem S.hInitCnt
          hwb hbw hwrj hi hpx hib0 hjw hj hpy honly harr0 harrAll
      exact hnohb hhb
  · -- x reads `k27ExAddr 0`
    rcases inv.access_ok i x (k27ExAddr 0) k m hi hax with
        ⟨_, _, hspX, _⟩ | ⟨hEq, _⟩ | ⟨lx, _, hlx0, hEq, _⟩ | ⟨_, hkwX', _⟩ |
        ⟨_, _, _, _, _, iw0, ib0, jw, hwb, hbw, hwrx, _, huniq, _, _, _, _⟩
    · simp [k27ExAddr, sharedExchangeAddr] at hspX
    · have := congrArg Addr.space hEq; simp [k27SendHeadAddr, k27ExAddr, sharedExchangeAddr] at this
    · have := congrArg Addr.offset hEq; simp [k27ExAddr, sharedExchangeAddr] at this; exact hlx0 (by omega)
    · rw [hkwX] at hkwX'; cases hkwX'
    · rcases inv.access_ok j y (k27ExAddr 0) k' m' hj hay with
          ⟨ly, _, hspY, _⟩ | ⟨hEq, _⟩ | ⟨ly, _, hly0, hEq, _⟩ | ⟨_, hkwY, _⟩ | ⟨_, hkwY, _⟩
      · simp [k27ExAddr, sharedExchangeAddr] at hspY
      · have := congrArg Addr.space hEq; simp [k27SendHeadAddr, k27ExAddr, sharedExchangeAddr] at this
      · have := congrArg Addr.offset hEq; simp [k27ExAddr, sharedExchangeAddr] at this; exact hly0 (by omega)
      · have hjwEq : j = iw0 := huniq j y k' m' hj hay hkwY
        omega
      · simp [hkwX, hkwY] at hwr

/-! ### Helper lemmas for `K27Inv` preservation -/

private theorem countP_finRange_update {n : Nat} (f : Fin n → Bool) (j : Fin n)
    (hf : f j = Bool.false) :
    (List.finRange n).countP (fun i => if i = j then Bool.true else f i) =
    (List.finRange n).countP f + 1 := by
  have hmem : j ∈ List.finRange n := List.mem_finRange j
  have hnodup : (List.finRange n).Nodup := List.nodup_finRange n
  suffices ∀ (L : List (Fin n)), L.Nodup →
      L.countP (fun i => if i = j then Bool.true else f i) =
      L.countP f + (if j ∈ L then 1 else 0) by
    simpa [hmem] using this (List.finRange n) hnodup
  intro L hnd
  induction L with
  | nil => simp
  | cons x xs ih =>
    rw [List.nodup_cons] at hnd
    have ih' := ih hnd.2
    rw [List.countP_cons, List.countP_cons, ih']
    by_cases hxj : x = j
    · subst hxj
      simp [hf, hnd.1]
    · have hne : j ≠ x := Ne.symm hxj
      simp [hxj, hne]
      cases f x <;> omega

private theorem countP_finRange_eq_all {n : Nat} (f : Fin n → Bool)
    (h : n ≤ (List.finRange n).countP f) : ∀ i : Fin n, f i = Bool.true := by
  have hle : (List.finRange n).countP f ≤ (List.finRange n).length := List.countP_le_length
  have hlen : (List.finRange n).length = n := List.length_finRange
  have heq : (List.finRange n).countP f = (List.finRange n).length := by omega
  have hall := List.countP_eq_length.mp heq
  intro i
  exact hall i (List.mem_finRange i)

private theorem phaseArrivals_append_nonBump (h : History) (occ : Occurrence) (who : Agent)
    (hnb : ∀ ae ∈ occ.event?, ae.2.bump? ≠ some ⟨k27PhaseCounter, .add, 1, .atomic .cta .release⟩) :
    phaseArrivals (h ++ [occ]) who = phaseArrivals h who := by
  unfold phaseArrivals
  rw [List.filterMap_append, List.countP_append]
  cases hev : occ.event? with
  | none => simp [hev]
  | some ae =>
    have hne := hnb ae hev
    simp [hev, hne]

private theorem phaseArrivals_append_bump (h : History) (j : Nat) (who : Agent) :
    phaseArrivals (h ++ [.issued (.thread cta1 0 j) (k27BumpEm j)]) who =
      phaseArrivals h who + if .thread cta1 0 j = who then 1 else 0 := by
  unfold phaseArrivals
  rw [List.filterMap_append, List.countP_append]
  simp only [List.filterMap_cons, List.filterMap_nil, Occurrence.event?, k27BumpEm, k27BumpEv,
    WarpSyncCut.half, Event.bump?, k27PhaseCounter, List.countP_cons, List.countP_nil]
  by_cases heq : .thread cta1 0 j = who
  · simp [heq]
  · simp [heq]

private theorem counterValue_append_nonBump (init : Counter → Nat) (tr : Trace) (ae : Agent × Event)
    (hnb : ∀ b ∈ ae.2.bump?, b.counter ≠ k27PhaseCounter) :
    Counter.value init (tr ++ [ae]) k27PhaseCounter = Counter.value init tr k27PhaseCounter := by
  simp only [Counter.value, List.foldl_append, List.foldl_cons, List.foldl_nil]
  cases hb : ae.2.bump? with
  | none => rfl
  | some b =>
    have hne := hnb b hb
    simp [hne]

private theorem counterValue_append_bump (init : Counter → Nat) (tr : Trace) (j : Nat) :
    Counter.value init (tr ++ [(.thread cta1 0 j, k27BumpEv)]) k27PhaseCounter =
      Counter.value init tr k27PhaseCounter + 1 := by
  simp [Counter.value, List.foldl_append, List.foldl_cons, List.foldl_nil,
    k27BumpEv, WarpSyncCut.half, Event.bump?, k27PhaseCounter, SignalOp.apply]

private theorem k27ExAddr_ne_sendHead (j : Nat) : k27ExAddr j ≠ k27SendHeadAddr := by
  intro h; have := congrArg Addr.space h; simp [k27ExAddr, sharedExchangeAddr, k27SendHeadAddr] at this

private theorem k27ExAddr_space_ne_local (j k : Nat) : (k27ExAddr j).space ≠ .local cta1 k := by
  simp [k27ExAddr, sharedExchangeAddr]

private theorem k27SendHead_space_ne_local (k : Nat) : k27SendHeadAddr.space ≠ .local cta1 k := by
  simp [k27SendHeadAddr]

private theorem k27ExAddr_ne_ex0 {j : Nat} (hj : j ≠ 0) : k27ExAddr j ≠ k27ExAddr 0 := by
  intro h; have := congrArg Addr.offset h; simp [k27ExAddr, sharedExchangeAddr] at this; omega

/-- **`K27Inv` holds at `l.initial σInit`!** -/
private theorem k27Inv_init {l : Dist.Launch (Except String Cursor)} (S : K27StepSpecs l)
    (σInit : DistState) (hSH : σInit.cell k27SendHeadAddr = VeriTile.Triton.MemCell.of .int 42) :
    K27Inv S (l.initial σInit) := by
  refine Nonempty.intro
    { pending_nil := rfl
      sendHead_val := hSH
      non_warp0_none := fun a ha => by
        simp [Launch.initial, S.hStartOther a ha]
      ph := fun _ => .init
      pc_match := fun j => by
        simp [Launch.initial, S.hStartWarp0 j.1 j.2]
      occ_zero := fun _ h => by simp at h
      ch_val := fun _ h => by simp at h
      ex0_val := fun h => by simp at h
      hist_prog := fun i x hx => by simp [Launch.initial] at hx
      no_initiate := fun x hx => by simp [Launch.initial] at hx
      bumps_only_warp0 := fun x hx => by simp [Launch.initial] at hx
      bump_count_lane := fun j => by simp [Launch.initial, phaseArrivals, K27LanePhase.bumped]
      count_eq := by
        have hz : (List.finRange 32).countP (fun _ => (K27LanePhase.init).bumped) = 0 := by rw [List.countP_eq_zero]; intro _ _; simp [K27LanePhase.bumped]
        simp [Launch.initial, Machine.count?, k27PhaseCounter, WarpSyncCut.phaseObject, Counter.value, Machine.trace, hz]
        simpa [k27PhaseCounter, WarpSyncCut.phaseObject] using S.hInitCnt
      ex0_no_write_early := fun _ i x _ _ hx => by simp [Launch.initial] at hx
      ex0_write_unique := fun h => by simp at h
      wait_recorded := fun _ h => by simp at h
      access_ok := fun i x _ _ _ hx => by simp [Launch.initial] at hx }

/-- **`K27Inv` is preserved by EVERY `Dist.step l s c s'`!** -/
private theorem k27Inv_step_seg_init {l : Dist.Launch (Except String Cursor)} {S : K27StepSpecs l}
    {s : Dist.Config (Except String Cursor)} (inv : K27InvData S s)
    {a : Agent} {pc : Except String Cursor} {seg : Segment} {mem : DistState}
    (atPC : s.pc a = some (.ready pc)) (code : seg = (l.program a).segment pc)
    (owner : seg.agent = a) (access : ∀ p ∈ seg.reads s.mem ∪ seg.writes s.mem, AccessibleAt l.symm a p ∧ ¬ InFlight s.toMachine.trace p)
    (success : seg.run s.mem = some mem)
    (j : Fin 32) (ha : a = .thread cta1 0 j.1) (hph : inv.ph j = .init) :
    K27Inv S { s with
      mem := mem
      history := s.history ++ [.segment a (seg.reads s.mem) (seg.writes s.mem)]
      pc := Function.update s.pc a (((l.program a).next pc s.mem).cursor) } := by
  subst ha
  have htake_append : ∀ (L : List Occurrence) (o : Occurrence) (n : Nat),
      n ≤ L.length → (L ++ [o]).take n = L.take n := by
    intro L o n hn; rw [List.take_append_of_le_length hn]
  have hget_lt : ∀ (L : List Occurrence) (o : Occurrence) (i : Nat),
      i < L.length → (L ++ [o])[i]? = L[i]? := by
    intro L o i hi; exact List.getElem?_append_left hi
  have hget_eq : ∀ (L : List Occurrence) (o : Occurrence),
      (L ++ [o])[L.length]? = some o := by
    intro L o; simp [List.getElem?_append_right]
  have hpcj := inv.pc_match j
  rw [hph] at hpcj; rw [hpcj] at atPC
  have hpcEq : pc = .ok (S.initCur j.1) := by cases atPC; rfl
  subst hpcEq
  by_cases hj0 : j.1 = 0
  · -- Lane 0 `init → ldWait`
    have hjFin : j = ⟨0, by decide⟩ := Fin.ext hj0
    subst hjFin
    obtain ⟨_, ⟨σ', hrun, _, hocc0, hframe⟩, hreads0, hwrites0, kLd, hnextLd, hk42⟩ := S.hLane0Init s.mem
    have hmeq : mem = σ' := Option.some.inj (success.symm.trans (by rw [code, hrun])); subst mem
    let occ : Occurrence := .segment (.thread cta1 0 0) (seg.reads s.mem) (seg.writes s.mem)
    let ph' : Fin 32 → K27LanePhase := Function.update inv.ph ⟨0, by decide⟩ .ldWait
    have hbumpedEq : ∀ i : Fin 32, (ph' i).bumped = (inv.ph i).bumped := by
      intro i; by_cases hi : i = ⟨0, by decide⟩
      · subst hi; simp only [ph', Function.update_self, hph, K27LanePhase.bumped]
      · simp only [ph', Function.update_of_ne hi]
    have hSH' : σ'.cell k27SendHeadAddr = VeriTile.Triton.MemCell.of .int 42 := by
      rw [hframe _ (k27SendHead_space_ne_local 0)]; exact inv.sendHead_val
    refine Nonempty.intro
      { pending_nil := inv.pending_nil
        sendHead_val := hSH'
        non_warp0_none := fun b hb => by
          have hne : b ≠ .thread cta1 0 0 := hb 0 (by decide)
          simp [Function.update, hne, inv.non_warp0_none b hb]
        ph := ph'
        pc_match := fun i => by
          by_cases hi : i = ⟨0, by decide⟩
          · subst hi
            simp [ph', Function.update, hnextLd, Next.cursor, hk42]
          · have hne : Agent.thread cta1 0 i.1 ≠ .thread cta1 0 0 := by
              intro h; apply hi; exact Fin.ext (by injection h)
            have hpi := inv.pc_match i
            simpa only [ph', Function.update_of_ne hi, Function.update_of_ne hne] using hpi
        occ_zero := fun i hi => by
          by_cases h0 : i = ⟨0, by decide⟩
          · subst h0; exact hocc0
          · simp only [ph', Function.update_of_ne h0] at hi
            have hne : (⟨.local cta1 i.1, ⟨"#warp_occurrence"⟩, 0⟩ : Addr).space ≠ .local cta1 0 := by
              intro h; apply h0; exact Fin.ext (by injection h)
            rw [hframe _ hne]; exact inv.occ_zero i hi
        ch_val := fun i hi => by
          by_cases h0 : i = ⟨0, by decide⟩
          · subst h0; simp [ph'] at hi
          · simp only [ph', Function.update_of_ne h0] at hi
            have hne : (⟨.local cta1 i.1, ⟨"current_head"⟩, 0⟩ : Addr).space ≠ .local cta1 0 := by
              intro h; apply h0; exact Fin.ext (by injection h)
            rw [hframe _ hne]; exact inv.ch_val i hi
        ex0_val := fun hi => by simp [ph'] at hi
        hist_prog := fun i x hx => by
          by_cases hlt : i < s.history.length
          · rw [hget_lt _ _ _ hlt] at hx; exact inv.hist_prog i x hx
          · have hle : i = s.history.length := by
              have hlt' : i < (s.history ++ [occ]).length := List.getElem?_eq_some_iff.mp hx |>.1
              simp at hlt'; omega
            subst hle; rw [hget_eq] at hx; cases hx
            exact ⟨0, by decide, rfl, rfl⟩
        no_initiate := fun x hx a t hev => by
          rcases List.mem_append.mp hx with hx1 | hx2
          · exact inv.no_initiate x hx1 a t hev
          · simp at hx2; subst hx2; simp [occ, Occurrence.event?] at hev
        bumps_only_warp0 := fun x hx ae hae => by
          rcases List.mem_append.mp hx with hx1 | hx2
          · exact inv.bumps_only_warp0 x hx1 ae hae
          · simp at hx2; subst hx2; simp [occ, Occurrence.event?] at hae
        bump_count_lane := fun i => by
          rw [hbumpedEq i]
          rw [phaseArrivals_append_nonBump s.history occ _ (by intro ae hae; simp [occ, Occurrence.event?] at hae)]
          exact inv.bump_count_lane i
        count_eq := by
          have hcp : (List.finRange 32).countP (fun i => (ph' i).bumped) =
              (List.finRange 32).countP (fun i => (inv.ph i).bumped) :=
            List.countP_congr (fun i _ => by rw [hbumpedEq i])
          rw [hcp]
          have htr : ({ mem := σ', history := s.history ++ [occ], pending := s.pending } : Machine).trace =
              s.toMachine.trace := by
            simp [Machine.trace, List.filterMap_append, occ, Occurrence.event?]
          have hc := inv.count_eq; simp only [Machine.count?, k27PhaseCounter, WarpSyncCut.phaseObject] at hc ⊢; dsimp only [occ] at htr; rw [htr]; exact hc
        ex0_no_write_early := fun _ i x k m hx hax => by
          by_cases hlt : i < s.history.length
          · rw [hget_lt _ _ _ hlt] at hx
            exact inv.ex0_no_write_early (by rw [hph]; decide) i x k m hx hax
          · have hle : i = s.history.length := by
              have hlt' : i < (s.history ++ [occ]).length := List.getElem?_eq_some_iff.mp hx |>.1
              simp at hlt'; omega
            subst hle; rw [hget_eq] at hx; cases hx
            cases k <;> cases m <;> simp [occ, Occurrence.access] at hax
            · rfl
            · rw [code] at hax; exact absurd (hwrites0 _ hax) (k27ExAddr_space_ne_local 0 0)
        ex0_write_unique := fun hi => by simp [ph'] at hi
        wait_recorded := fun i hi => by
          have hne : i ≠ ⟨0, by decide⟩ := by intro h; subst h; simp [ph'] at hi
          simp only [ph', Function.update_of_ne hne] at hi
          obtain ⟨jw, hjw, hjwev, hall, iw0, ib0, hwb, hbw, hxw, huniq, hib0, harr0⟩ := inv.wait_recorded i hi
          refine ⟨jw, by simp; omega, by rw [hget_lt _ _ _ hjw]; exact hjwev,
            by rw [htake_append _ _ _ (Nat.le_of_lt hjw)]; exact hall,
            iw0, ib0, hwb, hbw, by obtain ⟨x, hx, hp⟩ := hxw; exact ⟨x, by rw [hget_lt _ _ _ (by omega)]; exact hx, hp⟩,
            fun iw xw kw mw hix hax hkw => ?_,
            by rw [hget_lt _ _ _ (by omega)]; exact hib0,
            by rw [htake_append _ _ _ (by omega)]; exact harr0⟩
          by_cases hlt : iw < s.history.length
          · rw [hget_lt _ _ _ hlt] at hix; exact huniq iw xw kw mw hix hax hkw
          · have hle : iw = s.history.length := by
              have hlt' : iw < (s.history ++ [occ]).length := List.getElem?_eq_some_iff.mp hix |>.1
              simp at hlt'; omega
            subst hle; rw [hget_eq] at hix; cases hix
            cases kw <;> cases mw <;> simp [occ, Occurrence.access, AccessKind.writes] at hax hkw
            rw [code] at hax; exact absurd (hwrites0 _ hax) (k27ExAddr_space_ne_local 0 0)
        access_ok := fun i x p k m hx hax => by
          by_cases hlt : i < s.history.length
          · rw [hget_lt _ _ _ hlt] at hx
            rcases inv.access_ok i x p k m hx hax with c1 | c2 | c3 | c4 |
              ⟨rfl, hkw, jl, hjl, hpx, iw0, ib0, jw, hwb, hbw, hwr, hxw, huniq, hib0, hjw, harr0, hall⟩
            · exact Or.inl c1
            · exact Or.inr (Or.inl c2)
            · exact Or.inr (Or.inr (Or.inl c3))
            · exact Or.inr (Or.inr (Or.inr (Or.inl c4)))
            · refine Or.inr (Or.inr (Or.inr (Or.inr ⟨rfl, hkw, jl, hjl, hpx, iw0, ib0, jw, hwb, hbw, hwr,
                by obtain ⟨xw, hxw1, hpxw⟩ := hxw; exact ⟨xw, by rw [hget_lt _ _ _ (by omega)]; exact hxw1, hpxw⟩,
                fun iw xw kw mw hix haw hkww => ?_,
                by rw [hget_lt _ _ _ (by omega)]; exact hib0,
                by rw [hget_lt _ _ _ (by omega)]; exact hjw,
                by rw [htake_append _ _ _ (by omega)]; exact harr0,
                by rw [htake_append _ _ _ (by omega)]; exact hall⟩)))
              by_cases hlt' : iw < s.history.length
              · rw [hget_lt _ _ _ hlt'] at hix; exact huniq iw xw kw mw hix haw hkww
              · have hle : iw = s.history.length := by
                  have hlt2 : iw < (s.history ++ [occ]).length := List.getElem?_eq_some_iff.mp hix |>.1
                  simp at hlt2; omega
                subst hle; rw [hget_eq] at hix; cases hix
                cases kw <;> cases mw <;> simp [occ, Occurrence.access, AccessKind.writes] at haw hkww
                rw [code] at haw; exact absurd (hwrites0 _ haw) (k27ExAddr_space_ne_local 0 0)
          · have hle : i = s.history.length := by
              have hlt' : i < (s.history ++ [occ]).length := List.getElem?_eq_some_iff.mp hx |>.1
              simp at hlt'; omega
            subst hle; rw [hget_eq] at hx; cases hx
            cases k <;> cases m <;> simp [occ, Occurrence.access] at hax
            · rw [code, hreads0] at hax; exact False.elim hax
            · rw [code] at hax; exact Or.inl ⟨0, by decide, hwrites0 _ hax, rfl⟩ }
  · -- Lane `j ≥ 1`: `init → bumpWait`
    obtain ⟨_, ⟨σ', hrun, _, hoccJ, hchJ, hframe⟩, hreadsJ, hwritesJ, hnextJ⟩ := S.hLaneGe1Init j.1 j.2 hj0 s.mem
    have hmeq : mem = σ' := Option.some.inj (success.symm.trans (by rw [code, hrun])); subst mem
    let occ : Occurrence := .segment (.thread cta1 0 j.1) (seg.reads s.mem) (seg.writes s.mem)
    let ph' : Fin 32 → K27LanePhase := Function.update inv.ph j .bumpWait
    have hjNe0 : j ≠ ⟨0, by decide⟩ := fun h => hj0 (congrArg Fin.val h)
    have hbumpedEq : ∀ i : Fin 32, (ph' i).bumped = (inv.ph i).bumped := by
      intro i; by_cases hi : i = j
      · subst hi; simp only [ph', Function.update_self, hph, K27LanePhase.bumped]
      · simp only [ph', Function.update_of_ne hi]
    have hSH' : σ'.cell k27SendHeadAddr = VeriTile.Triton.MemCell.of .int 42 := by
      rw [hframe _ (k27SendHead_space_ne_local j.1) (k27ExAddr_ne_sendHead j.1).symm]; exact inv.sendHead_val
    have hnoWrEx0 : ∀ x k m, x = occ → x.access (k27ExAddr 0) k m → k.writes = Bool.false := by
      intro x k m rfl hax
      cases k <;> cases m <;> simp [occ, Occurrence.access] at hax
      · rfl
      · rw [code] at hax
        rcases hwritesJ _ hax with hsp | heq
        · exact absurd hsp (k27ExAddr_space_ne_local 0 j.1)
        · exact absurd heq (k27ExAddr_ne_ex0 hj0).symm
    refine Nonempty.intro
      { pending_nil := inv.pending_nil
        sendHead_val := hSH'
        non_warp0_none := fun b hb => by
          have hne : b ≠ .thread cta1 0 j.1 := hb j.1 j.2
          simp [Function.update, hne, inv.non_warp0_none b hb]
        ph := ph'
        pc_match := fun i => by
          by_cases hi : i = j
          · subst hi; simp [ph', Function.update, hnextJ, Next.cursor]
          · have hne : Agent.thread cta1 0 i.1 ≠ .thread cta1 0 j.1 := by
              intro h; apply hi; exact Fin.ext (by injection h)
            have hpi := inv.pc_match i
            simpa only [ph', Function.update_of_ne hi, Function.update_of_ne hne] using hpi
        occ_zero := fun i hi => by
          by_cases hij : i = j
          · subst hij; exact hoccJ
          · simp only [ph', Function.update_of_ne hij] at hi
            have hne1 : (⟨.local cta1 i.1, ⟨"#warp_occurrence"⟩, 0⟩ : Addr).space ≠ .local cta1 j.1 := by
              intro h; apply hij; exact Fin.ext (by injection h)
            have hne2 : (⟨.local cta1 i.1, ⟨"#warp_occurrence"⟩, 0⟩ : Addr) ≠ k27ExAddr j.1 := by
              intro h; exact k27ExAddr_space_ne_local j.1 i.1 (congrArg Addr.space h).symm
            rw [hframe _ hne1 hne2]; exact inv.occ_zero i hi
        ch_val := fun i hi => by
          by_cases hij : i = j
          · subst hij; simpa [hj0] using hchJ
          · simp only [ph', Function.update_of_ne hij] at hi
            have hne1 : (⟨.local cta1 i.1, ⟨"current_head"⟩, 0⟩ : Addr).space ≠ .local cta1 j.1 := by
              intro h; apply hij; exact Fin.ext (by injection h)
            have hne2 : (⟨.local cta1 i.1, ⟨"current_head"⟩, 0⟩ : Addr) ≠ k27ExAddr j.1 := by
              intro h; exact k27ExAddr_space_ne_local j.1 i.1 (congrArg Addr.space h).symm
            rw [hframe _ hne1 hne2]; exact inv.ch_val i hi
        ex0_val := fun hi => by
          simp only [ph', Function.update_of_ne hjNe0.symm] at hi
          rw [hframe _ (k27ExAddr_space_ne_local 0 j.1) (k27ExAddr_ne_ex0 hj0).symm]
          exact inv.ex0_val hi
        hist_prog := fun i x hx => by
          by_cases hlt : i < s.history.length
          · rw [hget_lt _ _ _ hlt] at hx; exact inv.hist_prog i x hx
          · have hle : i = s.history.length := by
              have hlt' : i < (s.history ++ [occ]).length := List.getElem?_eq_some_iff.mp hx |>.1
              simp at hlt'; omega
            subst hle; rw [hget_eq] at hx; cases hx
            exact ⟨j.1, j.2, rfl, rfl⟩
        no_initiate := fun x hx a t hev => by
          rcases List.mem_append.mp hx with hx1 | hx2
          · exact inv.no_initiate x hx1 a t hev
          · simp at hx2; subst hx2; simp [occ, Occurrence.event?] at hev
        bumps_only_warp0 := fun x hx ae hae => by
          rcases List.mem_append.mp hx with hx1 | hx2
          · exact inv.bumps_only_warp0 x hx1 ae hae
          · simp at hx2; subst hx2; simp [occ, Occurrence.event?] at hae
        bump_count_lane := fun i => by
          rw [hbumpedEq i]
          rw [phaseArrivals_append_nonBump s.history occ _ (by intro ae hae; simp [occ, Occurrence.event?] at hae)]
          exact inv.bump_count_lane i
        count_eq := by
          have hcp : (List.finRange 32).countP (fun i => (ph' i).bumped) =
              (List.finRange 32).countP (fun i => (inv.ph i).bumped) :=
            List.countP_congr (fun i _ => by rw [hbumpedEq i])
          rw [hcp]
          have htr : ({ mem := σ', history := s.history ++ [occ], pending := s.pending } : Machine).trace =
              s.toMachine.trace := by
            simp [Machine.trace, List.filterMap_append, occ, Occurrence.event?]
          have hc := inv.count_eq; simp only [Machine.count?, k27PhaseCounter, WarpSyncCut.phaseObject] at hc ⊢; dsimp only [occ] at htr; rw [htr]; exact hc
        ex0_no_write_early := fun hi i x k m hx hax => by
          simp only [ph', Function.update_of_ne hjNe0.symm] at hi
          by_cases hlt : i < s.history.length
          · rw [hget_lt _ _ _ hlt] at hx; exact inv.ex0_no_write_early hi i x k m hx hax
          · have hle : i = s.history.length := by
              have hlt' : i < (s.history ++ [occ]).length := List.getElem?_eq_some_iff.mp hx |>.1
              simp at hlt'; omega
            subst hle; rw [hget_eq] at hx; cases hx
            exact hnoWrEx0 occ k m rfl hax
        ex0_write_unique := fun hi => by
          simp only [ph', Function.update_of_ne hjNe0.symm] at hi
          obtain ⟨iw0, hiw0, hxw, huniq, hbmp⟩ := inv.ex0_write_unique hi
          refine ⟨iw0, by simp; omega,
            by obtain ⟨x, hx, hp⟩ := hxw; exact ⟨x, by rw [hget_lt _ _ _ hiw0]; exact hx, hp⟩,
            fun iw xw kw mw hix hax hkw => ?_,
            fun hb => ?_⟩
          · by_cases hlt : iw < s.history.length
            · rw [hget_lt _ _ _ hlt] at hix; exact huniq iw xw kw mw hix hax hkw
            · have hle : iw = s.history.length := by
                have hlt' : iw < (s.history ++ [occ]).length := List.getElem?_eq_some_iff.mp hix |>.1
                simp at hlt'; omega
              subst hle; rw [hget_eq] at hix; cases hix
              have := hnoWrEx0 occ kw mw rfl hax; simp [this] at hkw
          · rw [hbumpedEq ⟨0, by decide⟩] at hb
            obtain ⟨ib0, hib0, hlt, hev, harr⟩ := hbmp hb
            exact ⟨ib0, by simp; omega, hlt, by rw [hget_lt _ _ _ hib0]; exact hev,
              by rw [htake_append _ _ _ (by omega)]; exact harr⟩
        wait_recorded := fun i hi => by
          have hne : i ≠ j := by intro h; subst h; simp [ph'] at hi
          simp only [ph', Function.update_of_ne hne] at hi
          obtain ⟨jw, hjw, hjwev, hall, iw0, ib0, hwb, hbw, hxw, huniq, hib0, harr0⟩ := inv.wait_recorded i hi
          refine ⟨jw, by simp; omega, by rw [hget_lt _ _ _ hjw]; exact hjwev,
            by rw [htake_append _ _ _ (Nat.le_of_lt hjw)]; exact hall,
            iw0, ib0, hwb, hbw, by obtain ⟨x, hx, hp⟩ := hxw; exact ⟨x, by rw [hget_lt _ _ _ (by omega)]; exact hx, hp⟩,
            fun iw xw kw mw hix hax hkw => ?_,
            by rw [hget_lt _ _ _ (by omega)]; exact hib0,
            by rw [htake_append _ _ _ (by omega)]; exact harr0⟩
          by_cases hlt : iw < s.history.length
          · rw [hget_lt _ _ _ hlt] at hix; exact huniq iw xw kw mw hix hax hkw
          · have hle : iw = s.history.length := by
              have hlt' : iw < (s.history ++ [occ]).length := List.getElem?_eq_some_iff.mp hix |>.1
              simp at hlt'; omega
            subst hle; rw [hget_eq] at hix; cases hix
            have := hnoWrEx0 occ kw mw rfl hax; simp [this] at hkw
        access_ok := fun i x p k m hx hax => by
          by_cases hlt : i < s.history.length
          · rw [hget_lt _ _ _ hlt] at hx
            rcases inv.access_ok i x p k m hx hax with c1 | c2 | c3 | c4 |
              ⟨rfl, hkw, jl, hjl, hpx, iw0, ib0, jw, hwb, hbw, hwr, hxw, huniq, hib0, hjw, harr0, hall⟩
            · exact Or.inl c1
            · exact Or.inr (Or.inl c2)
            · exact Or.inr (Or.inr (Or.inl c3))
            · exact Or.inr (Or.inr (Or.inr (Or.inl c4)))
            · refine Or.inr (Or.inr (Or.inr (Or.inr ⟨rfl, hkw, jl, hjl, hpx, iw0, ib0, jw, hwb, hbw, hwr,
                by obtain ⟨xw, hxw1, hpxw⟩ := hxw; exact ⟨xw, by rw [hget_lt _ _ _ (by omega)]; exact hxw1, hpxw⟩,
                fun iw xw kw mw hix haw hkww => ?_,
                by rw [hget_lt _ _ _ (by omega)]; exact hib0,
                by rw [hget_lt _ _ _ (by omega)]; exact hjw,
                by rw [htake_append _ _ _ (by omega)]; exact harr0,
                by rw [htake_append _ _ _ (by omega)]; exact hall⟩)))
              by_cases hlt' : iw < s.history.length
              · rw [hget_lt _ _ _ hlt'] at hix; exact huniq iw xw kw mw hix haw hkww
              · have hle : iw = s.history.length := by
                  have hlt2 : iw < (s.history ++ [occ]).length := List.getElem?_eq_some_iff.mp hix |>.1
                  simp at hlt2; omega
                subst hle; rw [hget_eq] at hix; cases hix
                have := hnoWrEx0 occ kw mw rfl haw; simp [this] at hkww
          · have hle : i = s.history.length := by
              have hlt' : i < (s.history ++ [occ]).length := List.getElem?_eq_some_iff.mp hx |>.1
              simp at hlt'; omega
            subst hle; rw [hget_eq] at hx; cases hx
            cases k <;> cases m <;> simp [occ, Occurrence.access] at hax
            · rw [code] at hax; exact Or.inl ⟨j.1, j.2, hreadsJ _ hax, rfl⟩
            · rw [code] at hax
              rcases hwritesJ _ hax with hsp | rfl
              · exact Or.inl ⟨j.1, j.2, hsp, rfl⟩
              · exact Or.inr (Or.inr (Or.inl ⟨j.1, j.2, hj0, rfl, rfl⟩)) }

private theorem k27Inv_step_seg_afterLd {l : Dist.Launch (Except String Cursor)} {S : K27StepSpecs l}
    {s : Dist.Config (Except String Cursor)} (inv : K27InvData S s)
    {a : Agent} {pc : Except String Cursor} {seg : Segment} {mem : DistState}
    (atPC : s.pc a = some (.ready pc)) (code : seg = (l.program a).segment pc)
    (owner : seg.agent = a) (access : ∀ p ∈ seg.reads s.mem ∪ seg.writes s.mem, AccessibleAt l.symm a p ∧ ¬ InFlight s.toMachine.trace p)
    (success : seg.run s.mem = some mem)
    (j : Fin 32) (ha : a = .thread cta1 0 j.1) (hph : inv.ph j = .afterLd) :
    K27Inv S { s with
      mem := mem
      history := s.history ++ [.segment a (seg.reads s.mem) (seg.writes s.mem)]
      pc := Function.update s.pc a (((l.program a).next pc s.mem).cursor) } := by
  subst ha
  have htake_append : ∀ (L : List Occurrence) (o : Occurrence) (n : Nat),
      n ≤ L.length → (L ++ [o]).take n = L.take n := by
    intro L o n hn; rw [List.take_append_of_le_length hn]
  have hget_lt : ∀ (L : List Occurrence) (o : Occurrence) (i : Nat),
      i < L.length → (L ++ [o])[i]? = L[i]? := by
    intro L o i hi; exact List.getElem?_append_left hi
  have hget_eq : ∀ (L : List Occurrence) (o : Occurrence),
      (L ++ [o])[L.length]? = some o := by
    intro L o; simp [List.getElem?_append_right]
  have hpcj := inv.pc_match j
  rw [hph] at hpcj; obtain ⟨hj0, hpc0⟩ := hpcj
  have hjFin : j = ⟨0, by decide⟩ := Fin.ext hj0
  subst hjFin
  rw [hpc0] at atPC
  have hpcEq : pc = .ok S.afterLdCur := by cases atPC; rfl
  subst hpcEq
  have hocc0 : (s.mem.cell ⟨.local cta1 0, ⟨"#warp_occurrence"⟩, 0⟩).readAs .int = some 0 :=
    inv.occ_zero ⟨0, by decide⟩ (by rw [hph]; decide)
  obtain ⟨_, ⟨σ', hrun, _, hocc0', hch0', hex0', hframe⟩, hreads0, hwrites0, _, hnext0⟩ :=
    S.hLane0AfterLd s.mem hocc0
  have hmeq : mem = σ' := Option.some.inj (success.symm.trans (by rw [code, hrun])); subst mem
  let occ : Occurrence := .segment (.thread cta1 0 0) (seg.reads s.mem) (seg.writes s.mem)
  let ph' : Fin 32 → K27LanePhase := Function.update inv.ph ⟨0, by decide⟩ .bumpWait
  have hbumpedEq : ∀ i : Fin 32, (ph' i).bumped = (inv.ph i).bumped := by
    intro i; by_cases hi : i = ⟨0, by decide⟩
    · subst hi; simp only [ph', Function.update_self, hph, K27LanePhase.bumped]
    · simp only [ph', Function.update_of_ne hi]
  have hSH' : σ'.cell k27SendHeadAddr = VeriTile.Triton.MemCell.of .int 42 := by
    rw [hframe _ (k27SendHead_space_ne_local 0) (k27ExAddr_ne_sendHead 0).symm]; exact inv.sendHead_val
  have hnoWaitAny : ∀ i : Fin 32, inv.ph i ∉ [K27LanePhase.postWait, .done] := by
    intro i hi
    obtain ⟨_, _, _, _, iw0, _, _, _, _, _, hib0, _⟩ := inv.wait_recorded i hi
    have h0 := inv.bump_count_lane ⟨0, by decide⟩
    simp only [hph, K27LanePhase.bumped, Bool.false_eq_true, ↓reduceIte] at h0
    have hpos : 0 < phaseArrivals s.history (.thread cta1 0 0) := by
      unfold phaseArrivals
      apply List.countP_pos_iff.mpr
      refine ⟨(.thread cta1 0 0, k27BumpEv), List.mem_filterMap.mpr ⟨.issued (.thread cta1 0 0) (k27BumpEm 0), List.mem_of_getElem? hib0, rfl⟩, ?_⟩
      simp [k27BumpEv, WarpSyncCut.half, Event.bump?, k27PhaseCounter]
    omega
  refine Nonempty.intro
    { pending_nil := inv.pending_nil
      sendHead_val := hSH'
      non_warp0_none := fun b hb => by
        have hne : b ≠ .thread cta1 0 0 := hb 0 (by decide)
        simp [Function.update, hne, inv.non_warp0_none b hb]
      ph := ph'
      pc_match := fun i => by
        by_cases hi : i = ⟨0, by decide⟩
        · subst hi; simp [ph', Function.update, hnext0, Next.cursor]
        · have hne : Agent.thread cta1 0 i.1 ≠ .thread cta1 0 0 := by
            intro h; apply hi; exact Fin.ext (by injection h)
          have hpi := inv.pc_match i
          simpa only [ph', Function.update_of_ne hi, Function.update_of_ne hne] using hpi
      occ_zero := fun i hi => by
        by_cases h0 : i = ⟨0, by decide⟩
        · subst h0; exact hocc0'
        · simp only [ph', Function.update_of_ne h0] at hi
          have hne1 : (⟨.local cta1 i.1, ⟨"#warp_occurrence"⟩, 0⟩ : Addr).space ≠ .local cta1 0 := by
            intro h; apply h0; exact Fin.ext (by injection h)
          have hne2 : (⟨.local cta1 i.1, ⟨"#warp_occurrence"⟩, 0⟩ : Addr) ≠ k27ExAddr 0 := by
            intro h; exact k27ExAddr_space_ne_local 0 i.1 (congrArg Addr.space h).symm
          rw [hframe _ hne1 hne2]; exact inv.occ_zero i hi
      ch_val := fun i hi => by
        by_cases h0 : i = ⟨0, by decide⟩
        · subst h0; simpa using hch0'
        · simp only [ph', Function.update_of_ne h0] at hi
          have hne1 : (⟨.local cta1 i.1, ⟨"current_head"⟩, 0⟩ : Addr).space ≠ .local cta1 0 := by
            intro h; apply h0; exact Fin.ext (by injection h)
          have hne2 : (⟨.local cta1 i.1, ⟨"current_head"⟩, 0⟩ : Addr) ≠ k27ExAddr 0 := by
            intro h; exact k27ExAddr_space_ne_local 0 i.1 (congrArg Addr.space h).symm
          rw [hframe _ hne1 hne2]; exact inv.ch_val i hi
      ex0_val := fun _ => hex0'
      hist_prog := fun i x hx => by
        by_cases hlt : i < s.history.length
        · rw [hget_lt _ _ _ hlt] at hx; exact inv.hist_prog i x hx
        · have hle : i = s.history.length := by
            have hlt' : i < (s.history ++ [occ]).length := List.getElem?_eq_some_iff.mp hx |>.1
            simp at hlt'; omega
          subst hle; rw [hget_eq] at hx; cases hx
          exact ⟨0, by decide, rfl, rfl⟩
      no_initiate := fun x hx a t hev => by
        rcases List.mem_append.mp hx with hx1 | hx2
        · exact inv.no_initiate x hx1 a t hev
        · simp at hx2; subst hx2; simp [occ, Occurrence.event?] at hev
      bumps_only_warp0 := fun x hx ae hae => by
        rcases List.mem_append.mp hx with hx1 | hx2
        · exact inv.bumps_only_warp0 x hx1 ae hae
        · simp at hx2; subst hx2; simp [occ, Occurrence.event?] at hae
      bump_count_lane := fun i => by
        rw [hbumpedEq i]
        rw [phaseArrivals_append_nonBump s.history occ _ (by intro ae hae; simp [occ, Occurrence.event?] at hae)]
        exact inv.bump_count_lane i
      count_eq := by
        have hcp : (List.finRange 32).countP (fun i => (ph' i).bumped) =
            (List.finRange 32).countP (fun i => (inv.ph i).bumped) :=
          List.countP_congr (fun i _ => by rw [hbumpedEq i])
        rw [hcp]
        have htr : ({ mem := σ', history := s.history ++ [occ], pending := s.pending } : Machine).trace =
            s.toMachine.trace := by
          simp [Machine.trace, List.filterMap_append, occ, Occurrence.event?]
        have hc := inv.count_eq; simp only [Machine.count?, k27PhaseCounter, WarpSyncCut.phaseObject] at hc ⊢; dsimp only [occ] at htr; rw [htr]; exact hc
      ex0_no_write_early := fun hi => by simp [ph'] at hi
      ex0_write_unique := fun _ =>
        ⟨s.history.length, by simp, ⟨occ, hget_eq _ _, rfl⟩,
         fun i x k m hx hax hkw => by
           by_cases hlt : i < s.history.length
           · rw [hget_lt _ _ _ hlt] at hx
             have := inv.ex0_no_write_early (by rw [hph]; decide) i x k m hx hax
             simp [this] at hkw
           · have hlt' : i < (s.history ++ [occ]).length := List.getElem?_eq_some_iff.mp hx |>.1
             simp at hlt'; omega,
         fun hb => by simp [ph', K27LanePhase.bumped] at hb⟩
      wait_recorded := fun i hi => by
        by_cases h0 : i = ⟨0, by decide⟩
        · subst h0; simp [ph'] at hi
        · simp only [ph', Function.update_of_ne h0] at hi
          exact absurd hi (hnoWaitAny i)
      access_ok := fun i x p k m hx hax => by
        by_cases hlt : i < s.history.length
        · rw [hget_lt _ _ _ hlt] at hx
          rcases inv.access_ok i x p k m hx hax with c1 | c2 | c3 | c4 |
            ⟨rfl, _, _, _, _, _, ib0, _, _, _, _, _, _, hib0, _, _, _⟩
          · exact Or.inl c1
          · exact Or.inr (Or.inl c2)
          · exact Or.inr (Or.inr (Or.inl c3))
          · exact Or.inr (Or.inr (Or.inr (Or.inl c4)))
          · -- Impossible: lane 0 hasn't bumped yet!
            have h0 := inv.bump_count_lane ⟨0, by decide⟩
            simp only [hph, K27LanePhase.bumped, Bool.false_eq_true, ↓reduceIte] at h0
            have hpos : 0 < phaseArrivals s.history (.thread cta1 0 0) := by
              unfold phaseArrivals
              apply List.countP_pos_iff.mpr
              refine ⟨(.thread cta1 0 0, k27BumpEv), List.mem_filterMap.mpr ⟨.issued (.thread cta1 0 0) (k27BumpEm 0), List.mem_of_getElem? hib0, rfl⟩, ?_⟩
              simp [k27BumpEv, WarpSyncCut.half, Event.bump?, k27PhaseCounter]
            omega
        · have hle : i = s.history.length := by
            have hlt' : i < (s.history ++ [occ]).length := List.getElem?_eq_some_iff.mp hx |>.1
            simp at hlt'; omega
          subst hle; rw [hget_eq] at hx; cases hx
          cases k <;> cases m <;> simp [occ, Occurrence.access] at hax
          · rw [code] at hax; exact Or.inl ⟨0, by decide, hreads0 _ hax, rfl⟩
          · rw [code] at hax
            rcases hwrites0 _ hax with hsp | rfl
            · exact Or.inl ⟨0, by decide, hsp, rfl⟩
            · exact Or.inr (Or.inr (Or.inr (Or.inl ⟨rfl, rfl, rfl⟩))) }

private theorem k27Inv_step_seg_waitSeg {l : Dist.Launch (Except String Cursor)} {S : K27StepSpecs l}
    {s : Dist.Config (Except String Cursor)} (inv : K27InvData S s)
    {a : Agent} {pc : Except String Cursor} {seg : Segment} {mem : DistState}
    (atPC : s.pc a = some (.ready pc)) (code : seg = (l.program a).segment pc)
    (owner : seg.agent = a) (access : ∀ p ∈ seg.reads s.mem ∪ seg.writes s.mem, AccessibleAt l.symm a p ∧ ¬ InFlight s.toMachine.trace p)
    (success : seg.run s.mem = some mem)
    (j : Fin 32) (ha : a = .thread cta1 0 j.1) (hph : inv.ph j = .waitSeg) :
    K27Inv S { s with
      mem := mem
      history := s.history ++ [.segment a (seg.reads s.mem) (seg.writes s.mem)]
      pc := Function.update s.pc a (((l.program a).next pc s.mem).cursor) } := by
  subst ha
  have htake_append : ∀ (L : List Occurrence) (o : Occurrence) (n : Nat),
      n ≤ L.length → (L ++ [o]).take n = L.take n := by
    intro L o n hn; rw [List.take_append_of_le_length hn]
  have hget_lt : ∀ (L : List Occurrence) (o : Occurrence) (i : Nat),
      i < L.length → (L ++ [o])[i]? = L[i]? := by
    intro L o i hi; exact List.getElem?_append_left hi
  have hget_eq : ∀ (L : List Occurrence) (o : Occurrence),
      (L ++ [o])[L.length]? = some o := by
    intro L o; simp [List.getElem?_append_right]
  have hpcj := inv.pc_match j
  rw [hph] at hpcj; rw [hpcj] at atPC
  have hpcEq : pc = .ok (S.waitCur j.1) := by cases atPC; rfl
  subst hpcEq
  obtain ⟨_, hrun, hreads, hwrites, hnext⟩ := S.hLaneWait j.1 j.2 s.mem
  have hmeq : mem = s.mem := Option.some.inj (success.symm.trans (by rw [code, hrun])); subst mem
  let occ : Occurrence := .segment (.thread cta1 0 j.1) (seg.reads s.mem) (seg.writes s.mem)
  let ph' : Fin 32 → K27LanePhase := Function.update inv.ph j .waitWait
  have hbumpedEq : ∀ i : Fin 32, (ph' i).bumped = (inv.ph i).bumped := by
    intro i; by_cases hi : i = j
    · subst hi; simp only [ph', Function.update_self, hph, K27LanePhase.bumped]
    · simp only [ph', Function.update_of_ne hi]
  have hnoAcc : ∀ p k m, ¬ occ.access p k m := by
    intro p k m hax
    cases k <;> cases m <;> simp [occ, Occurrence.access, code, hreads, hwrites] at hax
  refine Nonempty.intro
    { pending_nil := inv.pending_nil
      sendHead_val := inv.sendHead_val
      non_warp0_none := fun b hb => by
        have hne : b ≠ .thread cta1 0 j.1 := hb j.1 j.2
        simp [Function.update, hne, inv.non_warp0_none b hb]
      ph := ph'
      pc_match := fun i => by
        by_cases hi : i = j
        · subst hi; simp [ph', Function.update, hnext, Next.cursor]
        · have hne : Agent.thread cta1 0 i.1 ≠ .thread cta1 0 j.1 := by
            intro h; apply hi; exact Fin.ext (by injection h)
          have hpi := inv.pc_match i
          simpa only [ph', Function.update_of_ne hi, Function.update_of_ne hne] using hpi
      occ_zero := fun i hi => by
        by_cases hij : i = j
        · subst hij; exact inv.occ_zero i (by rw [hph]; decide)
        · simp only [ph', Function.update_of_ne hij] at hi; exact inv.occ_zero i hi
      ch_val := fun i hi => by
        by_cases hij : i = j
        · subst hij; exact inv.ch_val i (by rw [hph]; decide)
        · simp only [ph', Function.update_of_ne hij] at hi; exact inv.ch_val i hi
      ex0_val := fun hi => by
        by_cases h0 : ⟨0, by decide⟩ = j
        · subst h0; exact inv.ex0_val (by rw [hph]; decide)
        · simp only [ph', Function.update_of_ne h0] at hi; exact inv.ex0_val hi
      hist_prog := fun i x hx => by
        by_cases hlt : i < s.history.length
        · rw [hget_lt _ _ _ hlt] at hx; exact inv.hist_prog i x hx
        · have hle : i = s.history.length := by
            have hlt' : i < (s.history ++ [occ]).length := List.getElem?_eq_some_iff.mp hx |>.1
            simp at hlt'; omega
          subst hle; rw [hget_eq] at hx; cases hx
          exact ⟨j.1, j.2, rfl, rfl⟩
      no_initiate := fun x hx a t hev => by
        rcases List.mem_append.mp hx with hx1 | hx2
        · exact inv.no_initiate x hx1 a t hev
        · simp at hx2; subst hx2; simp [occ, Occurrence.event?] at hev
      bumps_only_warp0 := fun x hx ae hae => by
        rcases List.mem_append.mp hx with hx1 | hx2
        · exact inv.bumps_only_warp0 x hx1 ae hae
        · simp at hx2; subst hx2; simp [occ, Occurrence.event?] at hae
      bump_count_lane := fun i => by
        rw [hbumpedEq i]
        rw [phaseArrivals_append_nonBump s.history occ _ (by intro ae hae; simp [occ, Occurrence.event?] at hae)]
        exact inv.bump_count_lane i
      count_eq := by
        have hcp : (List.finRange 32).countP (fun i => (ph' i).bumped) =
            (List.finRange 32).countP (fun i => (inv.ph i).bumped) :=
          List.countP_congr (fun i _ => by rw [hbumpedEq i])
        rw [hcp]
        have htr : ({ mem := s.mem, history := s.history ++ [occ], pending := s.pending } : Machine).trace =
            s.toMachine.trace := by
          simp [Machine.trace, List.filterMap_append, occ, Occurrence.event?]
        have hc := inv.count_eq; simp only [Machine.count?, k27PhaseCounter, WarpSyncCut.phaseObject] at hc ⊢; dsimp only [occ] at htr; rw [htr]; exact hc
      ex0_no_write_early := fun hi i x k m hx hax => by
        have hne : ⟨0, by decide⟩ ≠ j := by intro h; subst h; simp [ph'] at hi
        simp only [ph', Function.update_of_ne hne] at hi
        by_cases hlt : i < s.history.length
        · rw [hget_lt _ _ _ hlt] at hx; exact inv.ex0_no_write_early hi i x k m hx hax
        · have hle : i = s.history.length := by
            have hlt' : i < (s.history ++ [occ]).length := List.getElem?_eq_some_iff.mp hx |>.1
            simp at hlt'; omega
          subst hle; rw [hget_eq] at hx; cases hx; exact absurd hax (hnoAcc _ _ _)
      ex0_write_unique := fun hi => by
        have hi' : inv.ph ⟨0, by decide⟩ ∈ [K27LanePhase.bumpWait, .waitSeg, .waitWait, .postWait, .done] := by
          by_cases h0 : ⟨0, by decide⟩ = j
          · subst h0; rw [hph]; decide
          · simp only [ph', Function.update_of_ne h0] at hi; exact hi
        obtain ⟨iw0, hiw0, hxw, huniq, hbmp⟩ := inv.ex0_write_unique hi'
        refine ⟨iw0, by simp; omega,
          by obtain ⟨x, hx, hp⟩ := hxw; exact ⟨x, by rw [hget_lt _ _ _ hiw0]; exact hx, hp⟩,
          fun iw xw kw mw hix hax hkw => ?_,
          fun hb => ?_⟩
        · by_cases hlt : iw < s.history.length
          · rw [hget_lt _ _ _ hlt] at hix; exact huniq iw xw kw mw hix hax hkw
          · have hle : iw = s.history.length := by
              have hlt' : iw < (s.history ++ [occ]).length := List.getElem?_eq_some_iff.mp hix |>.1
              simp at hlt'; omega
            subst hle; rw [hget_eq] at hix; cases hix; exact absurd hax (hnoAcc _ _ _)
        · rw [hbumpedEq ⟨0, by decide⟩] at hb
          obtain ⟨ib0, hib0, hlt, hev, harr⟩ := hbmp hb
          exact ⟨ib0, by simp; omega, hlt, by rw [hget_lt _ _ _ hib0]; exact hev,
            by rw [htake_append _ _ _ (by omega)]; exact harr⟩
      wait_recorded := fun i hi => by
        have hne : i ≠ j := by intro h; subst h; simp [ph'] at hi
        simp only [ph', Function.update_of_ne hne] at hi
        obtain ⟨jw, hjw, hjwev, hall, iw0, ib0, hwb, hbw, hxw, huniq, hib0, harr0⟩ := inv.wait_recorded i hi
        refine ⟨jw, by simp; omega, by rw [hget_lt _ _ _ hjw]; exact hjwev,
          by rw [htake_append _ _ _ (Nat.le_of_lt hjw)]; exact hall,
          iw0, ib0, hwb, hbw, by obtain ⟨x, hx, hp⟩ := hxw; exact ⟨x, by rw [hget_lt _ _ _ (by omega)]; exact hx, hp⟩,
          fun iw xw kw mw hix hax hkw => ?_,
          by rw [hget_lt _ _ _ (by omega)]; exact hib0,
          by rw [htake_append _ _ _ (by omega)]; exact harr0⟩
        by_cases hlt : iw < s.history.length
        · rw [hget_lt _ _ _ hlt] at hix; exact huniq iw xw kw mw hix hax hkw
        · have hle : iw = s.history.length := by
            have hlt' : iw < (s.history ++ [occ]).length := List.getElem?_eq_some_iff.mp hix |>.1
            simp at hlt'; omega
          subst hle; rw [hget_eq] at hix; cases hix; exact absurd hax (hnoAcc _ _ _)
      access_ok := fun i x p k m hx hax => by
        by_cases hlt : i < s.history.length
        · rw [hget_lt _ _ _ hlt] at hx
          rcases inv.access_ok i x p k m hx hax with c1 | c2 | c3 | c4 |
            ⟨rfl, hkw, jl, hjl, hpx, iw0, ib0, jw, hwb, hbw, hwr, hxw, huniq, hib0, hjw, harr0, hall⟩
          · exact Or.inl c1
          · exact Or.inr (Or.inl c2)
          · exact Or.inr (Or.inr (Or.inl c3))
          · exact Or.inr (Or.inr (Or.inr (Or.inl c4)))
          · refine Or.inr (Or.inr (Or.inr (Or.inr ⟨rfl, hkw, jl, hjl, hpx, iw0, ib0, jw, hwb, hbw, hwr,
              by obtain ⟨xw, hxw1, hpxw⟩ := hxw; exact ⟨xw, by rw [hget_lt _ _ _ (by omega)]; exact hxw1, hpxw⟩,
              fun iw xw kw mw hix haw hkww => ?_,
              by rw [hget_lt _ _ _ (by omega)]; exact hib0,
              by rw [hget_lt _ _ _ (by omega)]; exact hjw,
              by rw [htake_append _ _ _ (by omega)]; exact harr0,
              by rw [htake_append _ _ _ (by omega)]; exact hall⟩)))
            by_cases hlt' : iw < s.history.length
            · rw [hget_lt _ _ _ hlt'] at hix; exact huniq iw xw kw mw hix haw hkww
            · have hle : iw = s.history.length := by
                have hlt2 : iw < (s.history ++ [occ]).length := List.getElem?_eq_some_iff.mp hix |>.1
                simp at hlt2; omega
              subst hle; rw [hget_eq] at hix; cases hix; exact absurd haw (hnoAcc _ _ _)
        · have hle : i = s.history.length := by
            have hlt' : i < (s.history ++ [occ]).length := List.getElem?_eq_some_iff.mp hx |>.1
            simp at hlt'; omega
          subst hle; rw [hget_eq] at hx; cases hx; exact absurd hax (hnoAcc _ _ _) }

private theorem k27Inv_step_seg_postWait {l : Dist.Launch (Except String Cursor)} {S : K27StepSpecs l}
    {s : Dist.Config (Except String Cursor)} (inv : K27InvData S s)
    {a : Agent} {pc : Except String Cursor} {seg : Segment} {mem : DistState}
    (atPC : s.pc a = some (.ready pc)) (code : seg = (l.program a).segment pc)
    (owner : seg.agent = a) (access : ∀ p ∈ seg.reads s.mem ∪ seg.writes s.mem, AccessibleAt l.symm a p ∧ ¬ InFlight s.toMachine.trace p)
    (success : seg.run s.mem = some mem)
    (j : Fin 32) (ha : a = .thread cta1 0 j.1) (hph : inv.ph j = .postWait) :
    K27Inv S { s with
      mem := mem
      history := s.history ++ [.segment a (seg.reads s.mem) (seg.writes s.mem)]
      pc := Function.update s.pc a (((l.program a).next pc s.mem).cursor) } := by
  subst ha
  have htake_append : ∀ (L : List Occurrence) (o : Occurrence) (n : Nat),
      n ≤ L.length → (L ++ [o]).take n = L.take n := by
    intro L o n hn; rw [List.take_append_of_le_length hn]
  have hget_lt : ∀ (L : List Occurrence) (o : Occurrence) (i : Nat),
      i < L.length → (L ++ [o])[i]? = L[i]? := by
    intro L o i hi; exact List.getElem?_append_left hi
  have hget_eq : ∀ (L : List Occurrence) (o : Occurrence),
      (L ++ [o])[L.length]? = some o := by
    intro L o; simp [List.getElem?_append_right]
  have hpcj := inv.pc_match j
  rw [hph] at hpcj; rw [hpcj] at atPC
  have hpcEq : pc = .ok (S.postWaitCur j.1) := by cases atPC; rfl
  subst hpcEq
  obtain ⟨jw, hjw, hjwev, hallW, iw0W, ib0W, hwbW, hbwW, hxwW, huniqW, hib0W, harr0W⟩ :=
    inv.wait_recorded j (by rw [hph]; decide)
  have h0Bumped : (inv.ph ⟨0, by decide⟩).bumped = Bool.true := by
    have h0c := inv.bump_count_lane ⟨0, by decide⟩
    have h0pos : 0 < phaseArrivals s.history (.thread cta1 0 0) := by
      unfold phaseArrivals
      apply List.countP_pos_iff.mpr
      refine ⟨(.thread cta1 0 0, k27BumpEv), List.mem_filterMap.mpr ⟨.issued (.thread cta1 0 0) (k27BumpEm 0), List.mem_of_getElem? hib0W, rfl⟩, ?_⟩
      simp [k27BumpEv, WarpSyncCut.half, Event.bump?, k27PhaseCounter]
    revert h0c; cases (inv.ph ⟨0, by decide⟩).bumped <;> intro h0c
    · simp at h0c; omega
    · rfl
  have h0InPost : inv.ph ⟨0, by decide⟩ ∈ [K27LanePhase.bumpWait, .waitSeg, .waitWait, .postWait, .done] := by
    cases h0p : inv.ph ⟨0, by decide⟩ <;> (rw [h0p] at h0Bumped; simp [K27LanePhase.bumped] at h0Bumped ⊢)
  have hex0 := inv.ex0_val h0InPost
  have hoccJ := inv.occ_zero j (by rw [hph]; decide)
  have hchJ := inv.ch_val j (by rw [hph]; decide)
  obtain ⟨_, ⟨σ', hrun, _, hframe⟩, hreadsJ, hwritesJ, hnextJ⟩ :=
    S.hLanePostWait j.1 j.2 s.mem hex0 hoccJ hchJ
  have hmeq : mem = σ' := Option.some.inj (success.symm.trans (by rw [code, hrun])); subst mem
  let occ : Occurrence := .segment (.thread cta1 0 j.1) (seg.reads s.mem) (seg.writes s.mem)
  let ph' : Fin 32 → K27LanePhase := Function.update inv.ph j .done
  have hbumpedEq : ∀ i : Fin 32, (ph' i).bumped = (inv.ph i).bumped := by
    intro i; by_cases hi : i = j
    · subst hi; simp only [ph', Function.update_self, hph, K27LanePhase.bumped]
    · simp only [ph', Function.update_of_ne hi]
  have hSH' : σ'.cell k27SendHeadAddr = VeriTile.Triton.MemCell.of .int 42 := by
    rw [hframe _ (k27SendHead_space_ne_local j.1)]; exact inv.sendHead_val
  have hnoWrEx0 : ∀ x k m, x = occ → x.access (k27ExAddr 0) k m → k.writes = Bool.false := by
    intro x k m rfl hax
    cases k <;> cases m <;> simp [occ, Occurrence.access] at hax
    · rfl
    · rw [code] at hax; exact absurd (hwritesJ _ hax) (k27ExAddr_space_ne_local 0 j.1)
  refine Nonempty.intro
    { pending_nil := inv.pending_nil
      sendHead_val := hSH'
      non_warp0_none := fun b hb => by
        have hne : b ≠ .thread cta1 0 j.1 := hb j.1 j.2
        simp [Function.update, hne, inv.non_warp0_none b hb]
      ph := ph'
      pc_match := fun i => by
        by_cases hi : i = j
        · subst hi; simp [ph', Function.update, hnextJ, Next.cursor]
        · have hne : Agent.thread cta1 0 i.1 ≠ .thread cta1 0 j.1 := by
            intro h; apply hi; exact Fin.ext (by injection h)
          have hpi := inv.pc_match i
          simpa only [ph', Function.update_of_ne hi, Function.update_of_ne hne] using hpi
      occ_zero := fun i hi => by
        have hne : i ≠ j := by intro h; subst h; simp [ph'] at hi
        simp only [ph', Function.update_of_ne hne] at hi
        have hsp : (⟨.local cta1 i.1, ⟨"#warp_occurrence"⟩, 0⟩ : Addr).space ≠ .local cta1 j.1 := by
          intro h; apply hne; exact Fin.ext (by injection h)
        rw [hframe _ hsp]; exact inv.occ_zero i hi
      ch_val := fun i hi => by
        have hne : i ≠ j := by intro h; subst h; simp [ph'] at hi
        simp only [ph', Function.update_of_ne hne] at hi
        have hsp : (⟨.local cta1 i.1, ⟨"current_head"⟩, 0⟩ : Addr).space ≠ .local cta1 j.1 := by
          intro h; apply hne; exact Fin.ext (by injection h)
        rw [hframe _ hsp]; exact inv.ch_val i hi
      ex0_val := fun _ => by
        rw [hframe _ (k27ExAddr_space_ne_local 0 j.1)]; exact hex0
      hist_prog := fun i x hx => by
        by_cases hlt : i < s.history.length
        · rw [hget_lt _ _ _ hlt] at hx; exact inv.hist_prog i x hx
        · have hle : i = s.history.length := by
            have hlt' : i < (s.history ++ [occ]).length := List.getElem?_eq_some_iff.mp hx |>.1
            simp at hlt'; omega
          subst hle; rw [hget_eq] at hx; cases hx
          exact ⟨j.1, j.2, rfl, rfl⟩
      no_initiate := fun x hx a t hev => by
        rcases List.mem_append.mp hx with hx1 | hx2
        · exact inv.no_initiate x hx1 a t hev
        · simp at hx2; subst hx2; simp [occ, Occurrence.event?] at hev
      bumps_only_warp0 := fun x hx ae hae => by
        rcases List.mem_append.mp hx with hx1 | hx2
        · exact inv.bumps_only_warp0 x hx1 ae hae
        · simp at hx2; subst hx2; simp [occ, Occurrence.event?] at hae
      bump_count_lane := fun i => by
        rw [hbumpedEq i]
        rw [phaseArrivals_append_nonBump s.history occ _ (by intro ae hae; simp [occ, Occurrence.event?] at hae)]
        exact inv.bump_count_lane i
      count_eq := by
        have hcp : (List.finRange 32).countP (fun i => (ph' i).bumped) =
            (List.finRange 32).countP (fun i => (inv.ph i).bumped) :=
          List.countP_congr (fun i _ => by rw [hbumpedEq i])
        rw [hcp]
        have htr : ({ mem := σ', history := s.history ++ [occ], pending := s.pending } : Machine).trace =
            s.toMachine.trace := by
          simp [Machine.trace, List.filterMap_append, occ, Occurrence.event?]
        have hc := inv.count_eq; simp only [Machine.count?, k27PhaseCounter, WarpSyncCut.phaseObject] at hc ⊢; dsimp only [occ] at htr; rw [htr]; exact hc
      ex0_no_write_early := fun hi => by
        by_cases h0 : ⟨0, by decide⟩ = j
        · subst h0; simp [ph'] at hi
        · simp only [ph', Function.update_of_ne h0] at hi
          cases h0p : inv.ph ⟨0, by decide⟩ <;> (rw [h0p] at hi h0InPost; simp at hi h0InPost)
      ex0_write_unique := fun _ => by
        obtain ⟨iw0, hiw0, hxw, huniq, hbmp⟩ := inv.ex0_write_unique h0InPost
        refine ⟨iw0, by simp; omega,
          by obtain ⟨x, hx, hp⟩ := hxw; exact ⟨x, by rw [hget_lt _ _ _ hiw0]; exact hx, hp⟩,
          fun iw xw kw mw hix hax hkw => ?_,
          fun hb => ?_⟩
        · by_cases hlt : iw < s.history.length
          · rw [hget_lt _ _ _ hlt] at hix; exact huniq iw xw kw mw hix hax hkw
          · have hle : iw = s.history.length := by
              have hlt' : iw < (s.history ++ [occ]).length := List.getElem?_eq_some_iff.mp hix |>.1
              simp at hlt'; omega
            subst hle; rw [hget_eq] at hix; cases hix
            have := hnoWrEx0 occ kw mw rfl hax; simp [this] at hkw
        · rw [hbumpedEq ⟨0, by decide⟩] at hb
          obtain ⟨ib0, hib0, hlt, hev, harr⟩ := hbmp hb
          exact ⟨ib0, by simp; omega, hlt, by rw [hget_lt _ _ _ hib0]; exact hev,
            by rw [htake_append _ _ _ (by omega)]; exact harr⟩
      wait_recorded := fun i hi => by
        have hi' : inv.ph i ∈ [K27LanePhase.postWait, .done] := by
          by_cases hij : i = j
          · subst hij; simp [hph]
          · simp only [ph', Function.update_of_ne hij] at hi; exact hi
        obtain ⟨jw', hjw', hjwev', hall', iw0', ib0', hwb', hbw', hxw', huniq', hib0', harr0'⟩ :=
          inv.wait_recorded i hi'
        refine ⟨jw', by simp; omega, by rw [hget_lt _ _ _ hjw']; exact hjwev',
          by rw [htake_append _ _ _ (Nat.le_of_lt hjw')]; exact hall',
          iw0', ib0', hwb', hbw',
          by obtain ⟨x, hx, hp⟩ := hxw'; exact ⟨x, by rw [hget_lt _ _ _ (by omega)]; exact hx, hp⟩,
          fun iw xw kw mw hix hax hkw => ?_,
          by rw [hget_lt _ _ _ (by omega)]; exact hib0',
          by rw [htake_append _ _ _ (by omega)]; exact harr0'⟩
        by_cases hlt : iw < s.history.length
        · rw [hget_lt _ _ _ hlt] at hix; exact huniq' iw xw kw mw hix hax hkw
        · have hle : iw = s.history.length := by
            have hlt' : iw < (s.history ++ [occ]).length := List.getElem?_eq_some_iff.mp hix |>.1
            simp at hlt'; omega
          subst hle; rw [hget_eq] at hix; cases hix
          have := hnoWrEx0 occ kw mw rfl hax; simp [this] at hkw
      access_ok := fun i x p k m hx hax => by
        by_cases hlt : i < s.history.length
        · rw [hget_lt _ _ _ hlt] at hx
          rcases inv.access_ok i x p k m hx hax with c1 | c2 | c3 | c4 |
            ⟨rfl, hkw, jl, hjl, hpx, iw0, ib0, jw', hwb, hbw, hwr, hxw, huniq, hib0, hjw', harr0, hall⟩
          · exact Or.inl c1
          · exact Or.inr (Or.inl c2)
          · exact Or.inr (Or.inr (Or.inl c3))
          · exact Or.inr (Or.inr (Or.inr (Or.inl c4)))
          · refine Or.inr (Or.inr (Or.inr (Or.inr ⟨rfl, hkw, jl, hjl, hpx, iw0, ib0, jw', hwb, hbw, hwr,
              by obtain ⟨xw, hxw1, hpxw⟩ := hxw; exact ⟨xw, by rw [hget_lt _ _ _ (by omega)]; exact hxw1, hpxw⟩,
              fun iw xw kw mw hix haw hkww => ?_,
              by rw [hget_lt _ _ _ (by omega)]; exact hib0,
              by rw [hget_lt _ _ _ (by omega)]; exact hjw',
              by rw [htake_append _ _ _ (by omega)]; exact harr0,
              by rw [htake_append _ _ _ (by omega)]; exact hall⟩)))
            by_cases hlt' : iw < s.history.length
            · rw [hget_lt _ _ _ hlt'] at hix; exact huniq iw xw kw mw hix haw hkww
            · have hle : iw = s.history.length := by
                have hlt2 : iw < (s.history ++ [occ]).length := List.getElem?_eq_some_iff.mp hix |>.1
                simp at hlt2; omega
              subst hle; rw [hget_eq] at hix; cases hix
              have := hnoWrEx0 occ kw mw rfl haw; simp [this] at hkww
        · have hle : i = s.history.length := by
            have hlt' : i < (s.history ++ [occ]).length := List.getElem?_eq_some_iff.mp hx |>.1
            simp at hlt'; omega
          subst hle; rw [hget_eq] at hx; cases hx
          cases k <;> cases m <;> simp [occ, Occurrence.access] at hax
          · rw [code] at hax
            rcases hreadsJ _ hax with hsp | rfl
            · exact Or.inl ⟨j.1, j.2, hsp, rfl⟩
            · refine Or.inr (Or.inr (Or.inr (Or.inr ⟨rfl, rfl, j.1, j.2, rfl, iw0W, ib0W, jw, hwbW, hbwW, hjw,
                by obtain ⟨xw, hxw1, hpxw⟩ := hxwW; exact ⟨xw, by rw [hget_lt _ _ _ (by omega)]; exact hxw1, hpxw⟩,
                fun iw xw kw mw hix haw hkww => ?_,
                by rw [hget_lt _ _ _ (by omega)]; exact hib0W,
                by rw [hget_lt _ _ _ hjw]; exact hjwev,
                by rw [htake_append _ _ _ (by omega)]; exact harr0W,
                by rw [htake_append _ _ _ (Nat.le_of_lt hjw)]; exact hallW⟩)))
              by_cases hlt' : iw < s.history.length
              · rw [hget_lt _ _ _ hlt'] at hix; exact huniqW iw xw kw mw hix haw hkww
              · have hle2 : iw = s.history.length := by
                  have hlt2 : iw < (s.history ++ [occ]).length := List.getElem?_eq_some_iff.mp hix |>.1
                  simp at hlt2; omega
                subst hle2; rw [hget_eq] at hix; cases hix
                have := hnoWrEx0 occ kw mw rfl haw; simp [this] at hkww
          · rw [code] at hax; exact Or.inl ⟨j.1, j.2, hwritesJ _ hax, rfl⟩ }

private theorem k27Inv_step_fire_ldWait {l : Dist.Launch (Except String Cursor)} {S : K27StepSpecs l}
    {s : Dist.Config (Except String Cursor)} (inv : K27InvData S s)
    {a : Agent} {h : Emission} {t : List Emission} {k : List (Option VeriTile.Triton.MemCell) → Except String Cursor}
    {final : Machine} {values : List (Option VeriTile.Triton.MemCell)}
    (atPC : s.pc a = some (.waiting h t k))
    (owned : ∀ e ∈ h :: t, e.actor.within a)
    (events : FireGroup l a s.toMachine (h :: t) final values)
    (j : Fin 32) (ha : a = .thread cta1 0 j.1) (hph : inv.ph j = .ldWait) :
    K27Inv S ⟨final, Function.update s.pc a (some (.ready (k values)))⟩ := by
  subst ha
  have htake_append : ∀ (L : List Occurrence) (o : Occurrence) (n : Nat),
      n ≤ L.length → (L ++ [o]).take n = L.take n := by
    intro L o n hn; rw [List.take_append_of_le_length hn]
  have hget_lt : ∀ (L : List Occurrence) (o : Occurrence) (i : Nat),
      i < L.length → (L ++ [o])[i]? = L[i]? := by
    intro L o i hi; exact List.getElem?_append_left hi
  have hget_eq : ∀ (L : List Occurrence) (o : Occurrence),
      (L ++ [o])[L.length]? = some o := by
    intro L o; simp [List.getElem?_append_right]
  have hpcj := inv.pc_match j
  rw [hph] at hpcj; obtain ⟨hj0, kLd, hpc0, hk42⟩ := hpcj
  have hjFin : j = ⟨0, by decide⟩ := Fin.ext hj0
  subst hjFin
  rw [hpc0] at atPC
  obtain ⟨rfl, rfl, rfl⟩ : h = k27LdEm ∧ t = [] ∧ k = kLd := by cases atPC; exact ⟨rfl, rfl, rfl⟩
  cases events with
  | cons _ _ _ hfire hrest =>
    cases hrest
    cases hfire with
    | load =>
      have hvalEq : [some (s.mem.cell k27SendHeadAddr)] = [some (VeriTile.Triton.MemCell.of .int 42)] := by
        rw [inv.sendHead_val]
      let occ : Occurrence := .issued (.thread cta1 0 0) k27LdEm
      let ph' : Fin 32 → K27LanePhase := Function.update inv.ph ⟨0, by decide⟩ .afterLd
      have hbumpedEq : ∀ i : Fin 32, (ph' i).bumped = (inv.ph i).bumped := by
        intro i; by_cases hi : i = ⟨0, by decide⟩
        · subst hi; simp only [ph', Function.update_self, hph, K27LanePhase.bumped]
        · simp only [ph', Function.update_of_ne hi]
      have hnoWrEx0 : ∀ x k m, x = occ → x.access (k27ExAddr 0) k m → k.writes = Bool.false := by
        intro x k m rfl hax
        simp [occ, k27LdEm, Occurrence.access, Event.accesses] at hax
        exact absurd hax.2.1 (k27ExAddr_ne_sendHead 0)
      refine Nonempty.intro
        { pending_nil := inv.pending_nil
          sendHead_val := inv.sendHead_val
          non_warp0_none := fun b hb => by
            have hne : b ≠ .thread cta1 0 0 := hb 0 (by decide)
            simp [Function.update, hne, inv.non_warp0_none b hb]
          ph := ph'
          pc_match := fun i => by
            by_cases hi : i = ⟨0, by decide⟩
            · subst hi; simp [ph', Function.update, hvalEq, hk42]
            · have hne : Agent.thread cta1 0 i.1 ≠ .thread cta1 0 0 := by
                intro h; apply hi; exact Fin.ext (by injection h)
              have hpi := inv.pc_match i
              simpa only [ph', Function.update_of_ne hi, Function.update_of_ne hne] using hpi
          occ_zero := fun i hi => by
            by_cases h0 : i = ⟨0, by decide⟩
            · subst h0
              -- wait: lane 0 ALREADY set `#warp_occurrence[0] = 0` in `init → ldWait`!
              -- So `ldWait` must ALSO be included in `occ_zero`!
              exact inv.occ_zero ⟨0, by decide⟩ (by rw [hph]; decide)
            · simp only [ph', Function.update_of_ne h0] at hi; exact inv.occ_zero i hi
          ch_val := fun i hi => by
            have hne : i ≠ ⟨0, by decide⟩ := by intro h; subst h; simp [ph'] at hi
            simp only [ph', Function.update_of_ne hne] at hi; exact inv.ch_val i hi
          ex0_val := fun hi => by simp [ph'] at hi
          hist_prog := fun i x hx => by
            by_cases hlt : i < s.history.length
            · rw [hget_lt _ _ _ hlt] at hx; exact inv.hist_prog i x hx
            · have hle : i = s.history.length := by
                have hlt' : i < (s.history ++ [occ]).length := List.getElem?_eq_some_iff.mp hx |>.1
                simp at hlt'; omega
              subst hle; rw [hget_eq] at hx; cases hx
              exact ⟨0, by decide, rfl, rfl⟩
          no_initiate := fun x hx a t hev => by
            rcases List.mem_append.mp hx with hx1 | hx2
            · exact inv.no_initiate x hx1 a t hev
            · simp at hx2; subst hx2; simp [occ, k27LdEm, Occurrence.event?] at hev
          bumps_only_warp0 := fun x hx ae hae b hb => by
            rcases List.mem_append.mp hx with hx1 | hx2
            · exact inv.bumps_only_warp0 x hx1 ae hae b hb
            · simp at hx2; subst hx2
              simp [occ, k27LdEm, Occurrence.event?] at hae
              subst hae; simp [Event.bump?] at hb
          bump_count_lane := fun i => by
            rw [hbumpedEq i]
            rw [phaseArrivals_append_nonBump s.history occ _ (by
              intro ae hae; simp [occ, k27LdEm, Occurrence.event?] at hae; subst hae; simp [Event.bump?])]
            exact inv.bump_count_lane i
          count_eq := by
            have hcp : (List.finRange 32).countP (fun i => (ph' i).bumped) =
                (List.finRange 32).countP (fun i => (inv.ph i).bumped) :=
              List.countP_congr (fun i _ => by rw [hbumpedEq i])
            rw [hcp]
            have htr : ({ mem := s.mem, history := s.history ++ [occ], pending := s.pending } : Machine).trace =
                s.toMachine.trace ++ [(.thread cta1 0 0, .access .load k27SendHeadAddr .plain)] := by
              simp [Machine.trace, List.filterMap_append, occ, k27LdEm, Occurrence.event?]
            have hcv := counterValue_append_nonBump l.initialCount s.toMachine.trace
              (.thread cta1 0 0, .access .load k27SendHeadAddr .plain) (by intro b hb; simp [Event.bump?] at hb)
            have hc := inv.count_eq; simp only [Machine.count?, k27PhaseCounter, WarpSyncCut.phaseObject] at hc ⊢; dsimp only [occ] at htr; dsimp only [k27PhaseCounter, WarpSyncCut.phaseObject] at hcv; rw [htr, hcv]; exact hc
          ex0_no_write_early := fun _ i x k m hx hax => by
            by_cases hlt : i < s.history.length
            · rw [hget_lt _ _ _ hlt] at hx
              exact inv.ex0_no_write_early (by rw [hph]; decide) i x k m hx hax
            · have hle : i = s.history.length := by
                have hlt' : i < (s.history ++ [occ]).length := List.getElem?_eq_some_iff.mp hx |>.1
                simp at hlt'; omega
              subst hle; rw [hget_eq] at hx; cases hx
              exact hnoWrEx0 occ k m rfl hax
          ex0_write_unique := fun hi => by simp [ph'] at hi
          wait_recorded := fun i hi => by
            have hne : i ≠ ⟨0, by decide⟩ := by intro h; subst h; simp [ph'] at hi
            simp only [ph', Function.update_of_ne hne] at hi
            obtain ⟨jw, hjw, hjwev, hall, iw0, ib0, hwb, hbw, hxw, huniq, hib0, harr0⟩ := inv.wait_recorded i hi
            refine ⟨jw, by simp; omega, by rw [hget_lt _ _ _ hjw]; exact hjwev,
              by rw [htake_append _ _ _ (Nat.le_of_lt hjw)]; exact hall,
              iw0, ib0, hwb, hbw, by obtain ⟨x, hx, hp⟩ := hxw; exact ⟨x, by rw [hget_lt _ _ _ (by omega)]; exact hx, hp⟩,
              fun iw xw kw mw hix hax hkw => ?_,
              by rw [hget_lt _ _ _ (by omega)]; exact hib0,
              by rw [htake_append _ _ _ (by omega)]; exact harr0⟩
            by_cases hlt : iw < s.history.length
            · rw [hget_lt _ _ _ hlt] at hix; exact huniq iw xw kw mw hix hax hkw
            · have hle : iw = s.history.length := by
                have hlt' : iw < (s.history ++ [occ]).length := List.getElem?_eq_some_iff.mp hix |>.1
                simp at hlt'; omega
              subst hle; rw [hget_eq] at hix; cases hix
              have := hnoWrEx0 occ kw mw rfl hax; simp [this] at hkw
          access_ok := fun i x p k m hx hax => by
            by_cases hlt : i < s.history.length
            · rw [hget_lt _ _ _ hlt] at hx
              rcases inv.access_ok i x p k m hx hax with c1 | c2 | c3 | c4 |
                ⟨rfl, hkw, jl, hjl, hpx, iw0, ib0, jw, hwb, hbw, hwr, hxw, huniq, hib0, hjw, harr0, hall⟩
              · exact Or.inl c1
              · exact Or.inr (Or.inl c2)
              · exact Or.inr (Or.inr (Or.inl c3))
              · exact Or.inr (Or.inr (Or.inr (Or.inl c4)))
              · refine Or.inr (Or.inr (Or.inr (Or.inr ⟨rfl, hkw, jl, hjl, hpx, iw0, ib0, jw, hwb, hbw, hwr,
                  by obtain ⟨xw, hxw1, hpxw⟩ := hxw; exact ⟨xw, by rw [hget_lt _ _ _ (by omega)]; exact hxw1, hpxw⟩,
                  fun iw xw kw mw hix haw hkww => ?_,
                  by rw [hget_lt _ _ _ (by omega)]; exact hib0,
                  by rw [hget_lt _ _ _ (by omega)]; exact hjw,
                  by rw [htake_append _ _ _ (by omega)]; exact harr0,
                  by rw [htake_append _ _ _ (by omega)]; exact hall⟩)))
                by_cases hlt' : iw < s.history.length
                · rw [hget_lt _ _ _ hlt'] at hix; exact huniq iw xw kw mw hix haw hkww
                · have hle : iw = s.history.length := by
                    have hlt2 : iw < (s.history ++ [occ]).length := List.getElem?_eq_some_iff.mp hix |>.1
                    simp at hlt2; omega
                  subst hle; rw [hget_eq] at hix; cases hix
                  have := hnoWrEx0 occ kw mw rfl haw; simp [this] at hkww
            · have hle : i = s.history.length := by
                have hlt' : i < (s.history ++ [occ]).length := List.getElem?_eq_some_iff.mp hx |>.1
                simp at hlt'; omega
              subst hle; rw [hget_eq] at hx; cases hx
              simp [occ, k27LdEm, Occurrence.access, Event.accesses] at hax
              obtain ⟨rfl, rfl, rfl⟩ := hax
              exact Or.inr (Or.inl ⟨rfl, rfl⟩) }

private theorem k27Inv_step_fire_bumpWait {l : Dist.Launch (Except String Cursor)} {S : K27StepSpecs l}
    {s : Dist.Config (Except String Cursor)} (inv : K27InvData S s)
    {a : Agent} {h : Emission} {t : List Emission} {k : List (Option VeriTile.Triton.MemCell) → Except String Cursor}
    {final : Machine} {values : List (Option VeriTile.Triton.MemCell)}
    (atPC : s.pc a = some (.waiting h t k))
    (owned : ∀ e ∈ h :: t, e.actor.within a)
    (events : FireGroup l a s.toMachine (h :: t) final values)
    (j : Fin 32) (ha : a = .thread cta1 0 j.1) (hph : inv.ph j = .bumpWait) :
    K27Inv S ⟨final, Function.update s.pc a (some (.ready (k values)))⟩ := by
  subst ha
  have htake_append : ∀ (L : List Occurrence) (o : Occurrence) (n : Nat),
      n ≤ L.length → (L ++ [o]).take n = L.take n := by
    intro L o n hn; rw [List.take_append_of_le_length hn]
  have hget_lt : ∀ (L : List Occurrence) (o : Occurrence) (i : Nat),
      i < L.length → (L ++ [o])[i]? = L[i]? := by
    intro L o i hi; exact List.getElem?_append_left hi
  have hget_eq : ∀ (L : List Occurrence) (o : Occurrence),
      (L ++ [o])[L.length]? = some o := by
    intro L o; simp [List.getElem?_append_right]
  have hpcj := inv.pc_match j
  rw [hph] at hpcj; rw [hpcj] at atPC
  obtain ⟨rfl, rfl, rfl⟩ : h = k27BumpEm j.1 ∧ t = [] ∧ k = (fun _ => .ok (S.waitCur j.1)) := by
    cases atPC; exact ⟨rfl, rfl, rfl⟩
  cases events with
  | cons _ _ _ hfire hrest =>
    cases hrest
    cases hfire with
    | bump =>
      let occ : Occurrence := .issued (.thread cta1 0 j.1) (k27BumpEm j.1)
      let ph' : Fin 32 → K27LanePhase := Function.update inv.ph j .waitSeg
      have hnoAcc : ∀ p k m, ¬ occ.access p k m := by
        intro p k m hax
        simp [occ, k27BumpEm, k27BumpEv, WarpSyncCut.half, WarpSyncCut.phaseObject, k27PhaseCounter, Occurrence.access, Event.accesses, Bump.accesses] at hax
      have hbumpF : (inv.ph j).bumped = Bool.false := by rw [hph]; rfl
      have hcpUpd : (List.finRange 32).countP (fun i => (ph' i).bumped) =
          (List.finRange 32).countP (fun i => (inv.ph i).bumped) + 1 := by
        have hfn : (fun i => (ph' i).bumped) = (fun i => if i = j then Bool.true else (inv.ph i).bumped) := by
          funext i; by_cases hi : i = j
          · subst hi; simp [ph', K27LanePhase.bumped]
          · simp [ph', hi]
        rw [hfn]
        exact countP_finRange_update (fun i => (inv.ph i).bumped) j hbumpF
      refine Nonempty.intro
        { pending_nil := inv.pending_nil
          sendHead_val := inv.sendHead_val
          non_warp0_none := fun b hb => by
            have hne : b ≠ .thread cta1 0 j.1 := hb j.1 j.2
            simp [Function.update, hne, inv.non_warp0_none b hb]
          ph := ph'
          pc_match := fun i => by
            by_cases hi : i = j
            · subst hi; simp [ph', Function.update]
            · have hne : Agent.thread cta1 0 i.1 ≠ .thread cta1 0 j.1 := by
                intro h; apply hi; exact Fin.ext (by injection h)
              have hpi := inv.pc_match i
              simpa only [ph', Function.update_of_ne hi, Function.update_of_ne hne] using hpi
          occ_zero := fun i hi => by
            by_cases hij : i = j
            · subst hij; exact inv.occ_zero i (by rw [hph]; decide)
            · simp only [ph', Function.update_of_ne hij] at hi; exact inv.occ_zero i hi
          ch_val := fun i hi => by
            by_cases hij : i = j
            · subst hij; exact inv.ch_val i (by rw [hph]; decide)
            · simp only [ph', Function.update_of_ne hij] at hi; exact inv.ch_val i hi
          ex0_val := fun hi => by
            by_cases h0 : ⟨0, by decide⟩ = j
            · subst h0; exact inv.ex0_val (by rw [hph]; decide)
            · simp only [ph', Function.update_of_ne h0] at hi; exact inv.ex0_val hi
          hist_prog := fun i x hx => by
            by_cases hlt : i < s.history.length
            · rw [hget_lt _ _ _ hlt] at hx; exact inv.hist_prog i x hx
            · have hle : i = s.history.length := by
                have hlt' : i < (s.history ++ [occ]).length := List.getElem?_eq_some_iff.mp hx |>.1
                simp at hlt'; omega
              subst hle; rw [hget_eq] at hx; cases hx
              exact ⟨j.1, j.2, rfl, rfl⟩
          no_initiate := fun x hx a t hev => by
            rcases List.mem_append.mp hx with hx1 | hx2
            · exact inv.no_initiate x hx1 a t hev
            · simp at hx2; subst hx2; simp [occ, k27BumpEm, k27BumpEv, WarpSyncCut.half, Occurrence.event?] at hev
          bumps_only_warp0 := fun x hx ae hae b hb hc => by
            rcases List.mem_append.mp hx with hx1 | hx2
            · exact inv.bumps_only_warp0 x hx1 ae hae b hb hc
            · simp at hx2; subst hx2
              simp [occ, k27BumpEm, Occurrence.event?] at hae
              subst hae
              exact ⟨List.mem_map.mpr ⟨j.1, List.mem_range.mpr j.2, rfl⟩, rfl⟩
          bump_count_lane := fun i => by
            rw [phaseArrivals_append_bump s.history j.1 (.thread cta1 0 i.1)]
            by_cases hij : i = j
            · subst hij
              have hprev := inv.bump_count_lane i
              simp [ph', hph, K27LanePhase.bumped] at hprev ⊢
              omega
            · have hne : Agent.thread cta1 0 j.1 ≠ .thread cta1 0 i.1 := by
                intro h; apply hij; injection h with _ _ h1; exact Fin.ext h1.symm
              have hprev := inv.bump_count_lane i
              simp [ph', hij, hne, hprev]
          count_eq := by
            rw [hcpUpd]
            have htr : ∀ m, ({ mem := m, history := s.history ++ [occ], pending := s.pending } : Machine).trace =
                s.toMachine.trace ++ [(.thread cta1 0 j.1, k27BumpEv)] := fun _ => by
              simp [Machine.trace, List.filterMap_append, occ, k27BumpEm, Occurrence.event?]
            have hcv := counterValue_append_bump l.initialCount s.toMachine.trace j.1
            have hold := inv.count_eq
            simp only [Machine.count?, k27PhaseCounter, WarpSyncCut.phaseObject, Option.some.injEq] at hold ⊢
            dsimp only [occ] at htr; dsimp only [k27PhaseCounter, WarpSyncCut.phaseObject] at hcv
            rw [htr _, hcv, hold]
          ex0_no_write_early := fun hi i x k m hx hax => by
            have hne : ⟨0, by decide⟩ ≠ j := by intro h; subst h; simp [ph'] at hi
            simp only [ph', Function.update_of_ne hne] at hi
            by_cases hlt : i < s.history.length
            · rw [hget_lt _ _ _ hlt] at hx; exact inv.ex0_no_write_early hi i x k m hx hax
            · have hle : i = s.history.length := by
                have hlt' : i < (s.history ++ [occ]).length := List.getElem?_eq_some_iff.mp hx |>.1
                simp at hlt'; omega
              subst hle; rw [hget_eq] at hx; cases hx; exact absurd hax (hnoAcc _ _ _)
          ex0_write_unique := fun hi => by
            have hi' : inv.ph ⟨0, by decide⟩ ∈ [K27LanePhase.bumpWait, .waitSeg, .waitWait, .postWait, .done] := by
              by_cases h0 : ⟨0, by decide⟩ = j
              · subst h0; rw [hph]; decide
              · simp only [ph', Function.update_of_ne h0] at hi; exact hi
            obtain ⟨iw0, hiw0, hxw, huniq, hbmp⟩ := inv.ex0_write_unique hi'
            refine ⟨iw0, by simp; omega,
              by obtain ⟨x, hx, hp⟩ := hxw; exact ⟨x, by rw [hget_lt _ _ _ hiw0]; exact hx, hp⟩,
              fun iw xw kw mw hix hax hkw => ?_,
              fun hb => ?_⟩
            · by_cases hlt : iw < s.history.length
              · rw [hget_lt _ _ _ hlt] at hix; exact huniq iw xw kw mw hix hax hkw
              · have hle : iw = s.history.length := by
                  have hlt' : iw < (s.history ++ [occ]).length := List.getElem?_eq_some_iff.mp hix |>.1
                  simp at hlt'; omega
                subst hle; rw [hget_eq] at hix; cases hix; exact absurd hax (hnoAcc _ _ _)
            · by_cases h0 : j = ⟨0, by decide⟩
              · subst h0
                have hprev := inv.bump_count_lane ⟨0, by decide⟩
                simp only [hph, K27LanePhase.bumped, Bool.false_eq_true, ↓reduceIte] at hprev
                refine ⟨s.history.length, by simp, hiw0, ?_, ?_⟩
                · rw [hget_eq]
                · rw [List.take_of_length_le (by simp)]
                  rw [phaseArrivals_append_bump s.history 0 (.thread cta1 0 0)]
                  simp [hprev]
              · have hne0 : (⟨0, by decide⟩ : Fin 32) ≠ j := Ne.symm h0
                simp only [ph', Function.update_of_ne hne0] at hb
                obtain ⟨ib0, hib0, hlt, hev, harr⟩ := hbmp hb
                exact ⟨ib0, by simp; omega, hlt, by rw [hget_lt _ _ _ hib0]; exact hev,
                  by rw [htake_append _ _ _ (by omega)]; exact harr⟩
          wait_recorded := fun i hi => by
            have hne : i ≠ j := by intro h; subst h; simp [ph'] at hi
            simp only [ph', Function.update_of_ne hne] at hi
            obtain ⟨jw, hjw, hjwev, hall, iw0, ib0, hwb, hbw, hxw, huniq, hib0, harr0⟩ := inv.wait_recorded i hi
            refine ⟨jw, by simp; omega, by rw [hget_lt _ _ _ hjw]; exact hjwev,
              by rw [htake_append _ _ _ (Nat.le_of_lt hjw)]; exact hall,
              iw0, ib0, hwb, hbw, by obtain ⟨x, hx, hp⟩ := hxw; exact ⟨x, by rw [hget_lt _ _ _ (by omega)]; exact hx, hp⟩,
              fun iw xw kw mw hix hax hkw => ?_,
              by rw [hget_lt _ _ _ (by omega)]; exact hib0,
              by rw [htake_append _ _ _ (by omega)]; exact harr0⟩
            by_cases hlt : iw < s.history.length
            · rw [hget_lt _ _ _ hlt] at hix; exact huniq iw xw kw mw hix hax hkw
            · have hle : iw = s.history.length := by
                have hlt' : iw < (s.history ++ [occ]).length := List.getElem?_eq_some_iff.mp hix |>.1
                simp at hlt'; omega
              subst hle; rw [hget_eq] at hix; cases hix; exact absurd hax (hnoAcc _ _ _)
          access_ok := fun i x p k m hx hax => by
            by_cases hlt : i < s.history.length
            · rw [hget_lt _ _ _ hlt] at hx
              rcases inv.access_ok i x p k m hx hax with c1 | c2 | c3 | c4 |
                ⟨rfl, hkw, jl, hjl, hpx, iw0, ib0, jw, hwb, hbw, hwr, hxw, huniq, hib0, hjw, harr0, hall⟩
              · exact Or.inl c1
              · exact Or.inr (Or.inl c2)
              · exact Or.inr (Or.inr (Or.inl c3))
              · exact Or.inr (Or.inr (Or.inr (Or.inl c4)))
              · refine Or.inr (Or.inr (Or.inr (Or.inr ⟨rfl, hkw, jl, hjl, hpx, iw0, ib0, jw, hwb, hbw, hwr,
                  by obtain ⟨xw, hxw1, hpxw⟩ := hxw; exact ⟨xw, by rw [hget_lt _ _ _ (by omega)]; exact hxw1, hpxw⟩,
                  fun iw xw kw mw hix haw hkww => ?_,
                  by rw [hget_lt _ _ _ (by omega)]; exact hib0,
                  by rw [hget_lt _ _ _ (by omega)]; exact hjw,
                  by rw [htake_append _ _ _ (by omega)]; exact harr0,
                  by rw [htake_append _ _ _ (by omega)]; exact hall⟩)))
                by_cases hlt' : iw < s.history.length
                · rw [hget_lt _ _ _ hlt'] at hix; exact huniq iw xw kw mw hix haw hkww
                · have hle : iw = s.history.length := by
                    have hlt2 : iw < (s.history ++ [occ]).length := List.getElem?_eq_some_iff.mp hix |>.1
                    simp at hlt2; omega
                  subst hle; rw [hget_eq] at hix; cases hix; exact absurd haw (hnoAcc _ _ _)
            · have hle : i = s.history.length := by
                have hlt' : i < (s.history ++ [occ]).length := List.getElem?_eq_some_iff.mp hx |>.1
                simp at hlt'; omega
              subst hle; rw [hget_eq] at hx; cases hx; exact absurd hax (hnoAcc _ _ _) }

private theorem k27Inv_step_fire_waitWait {l : Dist.Launch (Except String Cursor)} {S : K27StepSpecs l}
    {s : Dist.Config (Except String Cursor)} (inv : K27InvData S s)
    {a : Agent} {h : Emission} {t : List Emission} {k : List (Option VeriTile.Triton.MemCell) → Except String Cursor}
    {final : Machine} {values : List (Option VeriTile.Triton.MemCell)}
    (atPC : s.pc a = some (.waiting h t k))
    (owned : ∀ e ∈ h :: t, e.actor.within a)
    (events : FireGroup l a s.toMachine (h :: t) final values)
    (j : Fin 32) (ha : a = .thread cta1 0 j.1) (hph : inv.ph j = .waitWait) :
    K27Inv S ⟨final, Function.update s.pc a (some (.ready (k values)))⟩ := by
  subst ha
  have htake_append : ∀ (L : List Occurrence) (o : Occurrence) (n : Nat),
      n ≤ L.length → (L ++ [o]).take n = L.take n := by
    intro L o n hn; rw [List.take_append_of_le_length hn]
  have hget_lt : ∀ (L : List Occurrence) (o : Occurrence) (i : Nat),
      i < L.length → (L ++ [o])[i]? = L[i]? := by
    intro L o i hi; exact List.getElem?_append_left hi
  have hget_eq : ∀ (L : List Occurrence) (o : Occurrence),
      (L ++ [o])[L.length]? = some o := by
    intro L o; simp [List.getElem?_append_right]
  have hpcj := inv.pc_match j
  rw [hph] at hpcj; rw [hpcj] at atPC
  obtain ⟨rfl, rfl, rfl⟩ : h = k27WaitEm j.1 ∧ t = [] ∧ k = (fun _ => .ok (S.postWaitCur j.1)) := by
    cases atPC; exact ⟨rfl, rfl, rfl⟩
  cases events with
  | cons _ _ _ hfire hrest =>
    cases hrest
    cases hfire with
    | wait _ _ _ _ _ old hread henab =>
      have hc := inv.count_eq; dsimp only [k27PhaseCounter] at hc; rw [hc] at hread
      have holdEq : old = (List.finRange 32).countP (fun i => (inv.ph i).bumped) := by
        cases hread; rfl
      have hge32 : 32 ≤ (List.finRange 32).countP (fun i => (inv.ph i).bumped) := by
        simpa [holdEq, Cmp.holds, WarpSyncCut.half, WarpSyncCut.width] using henab
      have hallBumped : ∀ i : Fin 32, (inv.ph i).bumped = Bool.true :=
        countP_finRange_eq_all (fun i => (inv.ph i).bumped) hge32
      have h0Bumped : (inv.ph ⟨0, by decide⟩).bumped = Bool.true := hallBumped ⟨0, by decide⟩
      have h0InPost : inv.ph ⟨0, by decide⟩ ∈ [K27LanePhase.bumpWait, .waitSeg, .waitWait, .postWait, .done] := by
        cases h0p : inv.ph ⟨0, by decide⟩ <;> (rw [h0p] at h0Bumped; simp [K27LanePhase.bumped] at h0Bumped ⊢)
      obtain ⟨iw0, hiw0, hxw, huniq, hbmp⟩ := inv.ex0_write_unique h0InPost
      obtain ⟨ib0, hib0, hwb, hib0Ev, harr0⟩ := hbmp h0Bumped
      let occ : Occurrence := .issued (.thread cta1 0 j.1) (k27WaitEm j.1)
      let ph' : Fin 32 → K27LanePhase := Function.update inv.ph j .postWait
      have hbumpedEq : ∀ i : Fin 32, (ph' i).bumped = (inv.ph i).bumped := by
        intro i; by_cases hi : i = j
        · subst hi; simp only [ph', Function.update_self, hph, K27LanePhase.bumped]
        · simp only [ph', Function.update_of_ne hi]
      have hnoAcc : ∀ p k m, ¬ occ.access p k m := by
        intro p k m hax
        simp [occ, k27WaitEm, k27WaitEv, WarpSyncCut.half, WarpSyncCut.phaseObject, k27PhaseCounter, Occurrence.access, Event.accesses] at hax
      refine Nonempty.intro
        { pending_nil := inv.pending_nil
          sendHead_val := inv.sendHead_val
          non_warp0_none := fun b hb => by
            have hne : b ≠ .thread cta1 0 j.1 := hb j.1 j.2
            simp [Function.update, hne, inv.non_warp0_none b hb]
          ph := ph'
          pc_match := fun i => by
            by_cases hi : i = j
            · subst hi; simp [ph', Function.update]
            · have hne : Agent.thread cta1 0 i.1 ≠ .thread cta1 0 j.1 := by
                intro h; apply hi; exact Fin.ext (by injection h)
              have hpi := inv.pc_match i
              simpa only [ph', Function.update_of_ne hi, Function.update_of_ne hne] using hpi
          occ_zero := fun i hi => by
            by_cases hij : i = j
            · subst hij; exact inv.occ_zero i (by rw [hph]; decide)
            · simp only [ph', Function.update_of_ne hij] at hi; exact inv.occ_zero i hi
          ch_val := fun i hi => by
            by_cases hij : i = j
            · subst hij; exact inv.ch_val i (by rw [hph]; decide)
            · simp only [ph', Function.update_of_ne hij] at hi; exact inv.ch_val i hi
          ex0_val := fun _ => inv.ex0_val h0InPost
          hist_prog := fun i x hx => by
            by_cases hlt : i < s.history.length
            · rw [hget_lt _ _ _ hlt] at hx; exact inv.hist_prog i x hx
            · have hle : i = s.history.length := by
                have hlt' : i < (s.history ++ [occ]).length := List.getElem?_eq_some_iff.mp hx |>.1
                simp at hlt'; omega
              subst hle; rw [hget_eq] at hx; cases hx
              exact ⟨j.1, j.2, rfl, rfl⟩
          no_initiate := fun x hx a t hev => by
            rcases List.mem_append.mp hx with hx1 | hx2
            · exact inv.no_initiate x hx1 a t hev
            · simp at hx2; subst hx2; simp [occ, k27WaitEm, k27WaitEv, WarpSyncCut.half, Occurrence.event?] at hev
          bumps_only_warp0 := fun x hx ae hae b hb => by
            rcases List.mem_append.mp hx with hx1 | hx2
            · exact inv.bumps_only_warp0 x hx1 ae hae b hb
            · simp at hx2; subst hx2
              simp [occ, k27WaitEm, k27WaitEv, WarpSyncCut.half, Occurrence.event?] at hae
              subst hae; simp [Event.bump?] at hb
          bump_count_lane := fun i => by
            rw [hbumpedEq i]
            rw [phaseArrivals_append_nonBump s.history occ _ (by
              intro ae hae; simp [occ, k27WaitEm, k27WaitEv, WarpSyncCut.half, Occurrence.event?] at hae
              subst hae; simp [Event.bump?])]
            exact inv.bump_count_lane i
          count_eq := by
            have hcp : (List.finRange 32).countP (fun i => (ph' i).bumped) =
                (List.finRange 32).countP (fun i => (inv.ph i).bumped) :=
              List.countP_congr (fun i _ => by rw [hbumpedEq i])
            rw [hcp]
            have htr : ({ mem := s.mem, history := s.history ++ [occ], pending := s.pending } : Machine).trace =
                s.toMachine.trace ++ [(.thread cta1 0 j.1, k27WaitEv)] := by
              simp [Machine.trace, List.filterMap_append, occ, k27WaitEm, Occurrence.event?]
            have hcv := counterValue_append_nonBump l.initialCount s.toMachine.trace
              (.thread cta1 0 j.1, k27WaitEv) (by intro b hb; simp [k27WaitEv, WarpSyncCut.half, Event.bump?] at hb)
            have hc := inv.count_eq; simp only [Machine.count?, k27PhaseCounter, WarpSyncCut.phaseObject] at hc ⊢; dsimp only [occ] at htr; dsimp only [k27PhaseCounter, WarpSyncCut.phaseObject] at hcv; rw [htr, hcv]; exact hc
          ex0_no_write_early := fun hi => by
            by_cases h0 : ⟨0, by decide⟩ = j
            · subst h0; simp [ph'] at hi
            · simp only [ph', Function.update_of_ne h0] at hi
              cases h0p : inv.ph ⟨0, by decide⟩ <;> (rw [h0p] at hi h0InPost; simp at hi h0InPost)
          ex0_write_unique := fun _ =>
            ⟨iw0, by simp; omega,
             by obtain ⟨x, hx, hp⟩ := hxw; exact ⟨x, by rw [hget_lt _ _ _ hiw0]; exact hx, hp⟩,
             fun iw xw kw mw hix hax hkw => by
               by_cases hlt : iw < s.history.length
               · rw [hget_lt _ _ _ hlt] at hix; exact huniq iw xw kw mw hix hax hkw
               · have hle : iw = s.history.length := by
                   have hlt' : iw < (s.history ++ [occ]).length := List.getElem?_eq_some_iff.mp hix |>.1
                   simp at hlt'; omega
                 subst hle; rw [hget_eq] at hix; cases hix; exact absurd hax (hnoAcc _ _ _),
             fun _ => ⟨ib0, by simp; omega, hwb, by rw [hget_lt _ _ _ hib0]; exact hib0Ev,
               by rw [htake_append _ _ _ (by omega)]; exact harr0⟩⟩
          wait_recorded := fun i hi => by
            by_cases hij : i = j
            · subst hij
              refine ⟨s.history.length, by simp, by rw [hget_eq], ?_,
                iw0, ib0, hwb, hib0,
                by obtain ⟨x, hx, hp⟩ := hxw; exact ⟨x, by rw [hget_lt _ _ _ hiw0]; exact hx, hp⟩,
                fun iw xw kw mw hix hax hkw => ?_,
                by rw [hget_lt _ _ _ hib0]; exact hib0Ev,
                by rw [htake_append _ _ _ (by omega)]; exact harr0⟩
              · rw [htake_append _ _ _ (Nat.le_refl _), List.take_length]
                intro who hwho
                obtain ⟨k, hk, rfl⟩ := List.mem_map.mp hwho
                have hk32 : k < 32 := List.mem_range.mp hk
                have hc := inv.bump_count_lane ⟨k, hk32⟩
                rw [hallBumped ⟨k, hk32⟩] at hc; simp [hc]
              · by_cases hlt : iw < s.history.length
                · rw [hget_lt _ _ _ hlt] at hix; exact huniq iw xw kw mw hix hax hkw
                · have hle : iw = s.history.length := by
                    have hlt' : iw < (s.history ++ [occ]).length := List.getElem?_eq_some_iff.mp hix |>.1
                    simp at hlt'; omega
                  subst hle; rw [hget_eq] at hix; cases hix; exact absurd hax (hnoAcc _ _ _)
            · simp only [ph', Function.update_of_ne hij] at hi
              obtain ⟨jw', hjw', hjwev', hall', iw0', ib0', hwb', hbw', hxw', huniq', hib0', harr0'⟩ :=
                inv.wait_recorded i hi
              refine ⟨jw', by simp; omega, by rw [hget_lt _ _ _ hjw']; exact hjwev',
                by rw [htake_append _ _ _ (Nat.le_of_lt hjw')]; exact hall',
                iw0', ib0', hwb', hbw',
                by obtain ⟨x, hx, hp⟩ := hxw'; exact ⟨x, by rw [hget_lt _ _ _ (by omega)]; exact hx, hp⟩,
                fun iw xw kw mw hix hax hkw => ?_,
                by rw [hget_lt _ _ _ (by omega)]; exact hib0',
                by rw [htake_append _ _ _ (by omega)]; exact harr0'⟩
              by_cases hlt : iw < s.history.length
              · rw [hget_lt _ _ _ hlt] at hix; exact huniq' iw xw kw mw hix hax hkw
              · have hle : iw = s.history.length := by
                  have hlt' : iw < (s.history ++ [occ]).length := List.getElem?_eq_some_iff.mp hix |>.1
                  simp at hlt'; omega
                subst hle; rw [hget_eq] at hix; cases hix; exact absurd hax (hnoAcc _ _ _)
          access_ok := fun i x p k m hx hax => by
            by_cases hlt : i < s.history.length
            · rw [hget_lt _ _ _ hlt] at hx
              rcases inv.access_ok i x p k m hx hax with c1 | c2 | c3 | c4 |
                ⟨rfl, hkw, jl, hjl, hpx, iw0', ib0', jw', hwb', hbw', hwr', hxw', huniq', hib0', hjw', harr0', hall'⟩
              · exact Or.inl c1
              · exact Or.inr (Or.inl c2)
              · exact Or.inr (Or.inr (Or.inl c3))
              · exact Or.inr (Or.inr (Or.inr (Or.inl c4)))
              · refine Or.inr (Or.inr (Or.inr (Or.inr ⟨rfl, hkw, jl, hjl, hpx, iw0', ib0', jw', hwb', hbw', hwr',
                  by obtain ⟨xw, hxw1, hpxw⟩ := hxw'; exact ⟨xw, by rw [hget_lt _ _ _ (by omega)]; exact hxw1, hpxw⟩,
                  fun iw xw kw mw hix haw hkww => ?_,
                  by rw [hget_lt _ _ _ (by omega)]; exact hib0',
                  by rw [hget_lt _ _ _ (by omega)]; exact hjw',
                  by rw [htake_append _ _ _ (by omega)]; exact harr0',
                  by rw [htake_append _ _ _ (by omega)]; exact hall'⟩)))
                by_cases hlt' : iw < s.history.length
                · rw [hget_lt _ _ _ hlt'] at hix; exact huniq' iw xw kw mw hix haw hkww
                · have hle : iw = s.history.length := by
                    have hlt2 : iw < (s.history ++ [occ]).length := List.getElem?_eq_some_iff.mp hix |>.1
                    simp at hlt2; omega
                  subst hle; rw [hget_eq] at hix; cases hix; exact absurd haw (hnoAcc _ _ _)
            · have hle : i = s.history.length := by
                have hlt' : i < (s.history ++ [occ]).length := List.getElem?_eq_some_iff.mp hx |>.1
                simp at hlt'; omega
              subst hle; rw [hget_eq] at hx; cases hx; exact absurd hax (hnoAcc _ _ _) }


/-- **`K27Inv` is preserved by EVERY `Dist.step l s c s'`!** -/
private theorem k27Inv_step {l : Dist.Launch (Except String Cursor)} {S : K27StepSpecs l}
    {s s' : Dist.Config (Except String Cursor)} {c : Choice}
    (hinv : K27Inv S s) (hst : Dist.step l s c s') :
    K27Inv S s' := by
  obtain ⟨inv⟩ := hinv
  cases hst with
  | deliver outstanding =>
    rw [inv.pending_nil] at outstanding
    simp at outstanding
  | @segment a pc seg mem atPC code owner access success =>
    have hexJ : ∃ j : Fin 32, a = .thread cta1 0 j.1 := by
      by_contra hnone; push Not at hnone
      rw [inv.non_warp0_none a (fun j hj => hnone ⟨j, hj⟩)] at atPC; cases atPC
    obtain ⟨j, rfl⟩ := hexJ
    have hpcj := inv.pc_match j
    cases hph : inv.ph j with
    | ldWait => rw [hph] at hpcj; obtain ⟨hj0, _, hpc0, _⟩ := hpcj; rw [hpc0] at atPC; cases atPC
    | bumpWait => rw [hph] at hpcj; rw [hpcj] at atPC; cases atPC
    | waitWait => rw [hph] at hpcj; rw [hpcj] at atPC; cases atPC
    | done => rw [hph] at hpcj; rw [hpcj] at atPC; cases atPC
    | init => exact k27Inv_step_seg_init inv atPC code owner access success j rfl hph
    | afterLd => exact k27Inv_step_seg_afterLd inv atPC code owner access success j rfl hph
    | waitSeg => exact k27Inv_step_seg_waitSeg inv atPC code owner access success j rfl hph
    | postWait => exact k27Inv_step_seg_postWait inv atPC code owner access success j rfl hph
  | @fire a h t k final values atPC owned events =>
    have hexJ : ∃ j : Fin 32, a = .thread cta1 0 j.1 := by
      by_contra hnone; push Not at hnone
      rw [inv.non_warp0_none a (fun j hj => hnone ⟨j, hj⟩)] at atPC; cases atPC
    obtain ⟨j, rfl⟩ := hexJ
    have hpcj := inv.pc_match j
    cases hph : inv.ph j with
    | init => rw [hph] at hpcj; rw [hpcj] at atPC; cases atPC
    | afterLd => rw [hph] at hpcj; obtain ⟨hj0, hpc0⟩ := hpcj; rw [hpc0] at atPC; cases atPC
    | waitSeg => rw [hph] at hpcj; rw [hpcj] at atPC; cases atPC
    | postWait => rw [hph] at hpcj; rw [hpcj] at atPC; cases atPC
    | done => rw [hph] at hpcj; rw [hpcj] at atPC; cases atPC
    | ldWait => exact k27Inv_step_fire_ldWait inv atPC owned events j rfl hph
    | bumpWait => exact k27Inv_step_fire_bumpWait inv atPC owned events j rfl hph
    | waitWait => exact k27Inv_step_fire_waitWait inv atPC owned events j rfl hph

/-- **Literal `Dist.DRF l σInit` over EVERY finite run from `l.initial σInit`!** -/
private theorem k27Inv_run {l : Dist.Launch (Except String Cursor)} {S : K27StepSpecs l}
    {s u : Dist.Config (Except String Cursor)} {cs : Dist.Schedule}
    (hrun : Dist.Run l s cs u) (hinv : K27Inv S s) : K27Inv S u := by
  induction hrun with
  | nil _ => exact hinv
  | cons hst _ ih => exact ih (k27Inv_step hinv hst)

private theorem k27_drf_from_steps {l : Dist.Launch (Except String Cursor)} (S : K27StepSpecs l)
    (σInit : DistState) (hSH : σInit.cell k27SendHeadAddr = VeriTile.Triton.MemCell.of .int 42) :
    Dist.DRF l σInit := fun _ _ hrun =>
  k27Inv_no_dataRace (k27Inv_run hrun (k27Inv_init S σInit hSH))

private theorem k27_runAppend {l : Dist.Launch (Except String Cursor)}
    {s1 s2 s3 : Dist.Config (Except String Cursor)} {c1 c2 : Dist.Schedule}
    (h1 : Dist.Run l s1 c1 s2) (h2 : Dist.Run l s2 c2 s3) : Dist.Run l s1 (c1 ++ c2) s3 := by
  induction h1 with
  | nil _ => exact h2
  | cons hst _ ih => exact .cons hst (ih h2)

/-- **Full 69-step prefix `Dist.Run` directly from `l.initial σInit`:**
lane 0 `init` + `T.ld` + `afterLd` (writes `42` to `k27ExAddr 0` at index 2),
lanes `1..31` `init` (indices 3..33),
all 32 warp-0 lanes `bump` (indices 34..65),
lane 1 `waitSeg` + `wait` + `postWait` (indices 66..68, delivering `42` into `last_head[0]` of lane 1),
with `Dist.HB l final.history (k27ExAddr 0) 2 68` and `¬ Dist.DataRace l final.history`. -/
private theorem k27_full_run_from_steps {l : Dist.Launch (Except String Cursor)} (S : K27StepSpecs l)
    (σInit : DistState) (hSH : σInit.cell k27SendHeadAddr = VeriTile.Triton.MemCell.of .int 42)
    (hEx0Read : ∀ σ,
      (σ.cell (k27ExAddr 0)).readAs .int = some 42 →
      (σ.cell ⟨.local cta1 1, ⟨"#warp_occurrence"⟩, 0⟩).readAs .int = some 0 →
      (σ.cell ⟨.local cta1 1, ⟨"current_head"⟩, 0⟩).readAs .int = some (-1) →
      k27ExAddr 0 ∈ ((l.program (.thread cta1 0 1)).segment (.ok (S.postWaitCur 1))).reads σ) :
    let sched : Dist.Schedule :=
      [.agent (.thread cta1 0 0), .agent (.thread cta1 0 0), .agent (.thread cta1 0 0)] ++
      ((List.range 31).map (fun k => Choice.agent (.thread cta1 0 (k + 1))) ++
       ((List.range 32).map (fun j => Choice.agent (.thread cta1 0 j)) ++
        [.agent (.thread cta1 0 1), .agent (.thread cta1 0 1), .agent (.thread cta1 0 1)]))
    ∃ final : Dist.Config (Except String Cursor),
      Dist.Run l (l.initial σInit) sched final ∧
      (final.mem.cell ⟨.local cta1 1, ⟨"last_head"⟩, 0⟩).readAs .int = some 42 ∧
      Dist.HB l final.history (k27ExAddr 0) 2 68 ∧
      ¬ Dist.DataRace l final.history := by
  intro sched
  have haccLocal : ∀ j p, p.space = .local cta1 j → AccessibleAt l.symm (.thread cta1 0 j) p := by
    intro j p hsp; simp [AccessibleAt, Accessible, hsp, Agent.cta?]
  have haccEx : ∀ j k, AccessibleAt l.symm (.thread cta1 0 j) (k27ExAddr k) := by
    intro j k; simp [AccessibleAt, Accessible, Agent.within, k27ExAddr, sharedExchangeAddr, Agent.cta?]
  have hnoInFlight : ∀ (s : Dist.Config (Except String Cursor)), K27Inv S s → ∀ p, ¬ InFlight s.toMachine.trace p := by
    intro s hinv p ⟨t, hpos, _⟩
    obtain ⟨inv⟩ := hinv
    have h0 : Transfer.pending t s.toMachine.trace = 0 := by
      have hinit0 : (s.toMachine.trace.countP (fun x => decide (x.2 = .initiate t))) = 0 := by
        rw [List.countP_eq_zero]
        intro x hx
        obtain ⟨occ, hoccMem, hoccEv⟩ := List.mem_filterMap.mp hx
        simp only [decide_eq_true_eq]
        intro heq
        have h2 : occ.event? = some (x.1, .initiate t) := by rw [hoccEv, ← heq]
        exact inv.no_initiate occ hoccMem x.1 t h2
      simp [Transfer.pending, hinit0]
    omega
  have hnoPF : ∀ (s : Dist.Config (Except String Cursor)), s.pending = [] → ∀ x, ¬ PendingFence s.toMachine x := by
    intro s hp x hpf
    rcases hpf with ⟨old, hold, _⟩ | ⟨_, old, hold, _⟩ <;> simp [hp] at hold
  let s0 : Dist.Config (Except String Cursor) := l.initial σInit
  have hinv0 : K27Inv S s0 := k27Inv_init S σInit hSH
  -- Step 1: lane 0 `init` segment
  obtain ⟨hag0, ⟨σ1, hrun1, _, hocc1, hfr1⟩, hr1, hw1, kLd, hnext1, hk42⟩ := S.hLane0Init σInit
  have hstep1 : Dist.step l s0 (.agent (.thread cta1 0 0))
      { s0 with
        mem := σ1
        history := s0.history ++ [.segment (.thread cta1 0 0) ((l.program (.thread cta1 0 0)).segment (.ok (S.initCur 0)) |>.reads σInit) ((l.program (.thread cta1 0 0)).segment (.ok (S.initCur 0)) |>.writes σInit)]
        pc := Function.update s0.pc (.thread cta1 0 0) (((l.program (.thread cta1 0 0)).next (.ok (S.initCur 0)) σInit).cursor) } :=
    Dist.step.segment (by simp [s0, Launch.initial, S.hStartWarp0 0 (by decide)]) rfl hag0
      (fun p hp => by
        dsimp only [s0, Launch.initial] at hp; rw [hr1, Set.empty_union] at hp
        exact ⟨haccLocal 0 p (hw1 p hp), hnoInFlight s0 hinv0 p⟩)
      hrun1
  set s1 : Dist.Config (Except String Cursor) := { s0 with
        mem := σ1
        history := s0.history ++ [.segment (.thread cta1 0 0) ((l.program (.thread cta1 0 0)).segment (.ok (S.initCur 0)) |>.reads σInit) ((l.program (.thread cta1 0 0)).segment (.ok (S.initCur 0)) |>.writes σInit)]
        pc := Function.update s0.pc (.thread cta1 0 0) (((l.program (.thread cta1 0 0)).next (.ok (S.initCur 0)) σInit).cursor) }
  have hinv1 : K27Inv S s1 := k27Inv_step hinv0 hstep1
  -- Step 2: lane 0 `ldWait` fire (`T.ld` reads `42`)
  have hpc1_0 : s1.pc (.thread cta1 0 0) = some (.waiting k27LdEm [] kLd) := by
    simp [s1, Function.update, hnext1, Next.cursor]
  have hfg2 : FireGroup l (.thread cta1 0 0) s1.toMachine [k27LdEm]
      ⟨s1.mem, s1.history ++ [.issued (.thread cta1 0 0) k27LdEm], s1.pending⟩
      [some (s1.mem.cell k27SendHeadAddr)] :=
    FireGroup.cons
      (by intro _ _ _ h; simp [k27LdEm, Event.accesses] at h; rcases h with ⟨rfl, rfl, rfl⟩; simp [k27LdEm, AccessibleAt, Accessible, k27SendHeadAddr, cta1, Agent.rankOf])
      (fun _ p _ _ => hnoInFlight s1 hinv1 p)
      (hnoPF s1 (by obtain ⟨inv1⟩ := hinv1; exact inv1.pending_nil) _)
      (Fire.load (.thread cta1 0 0) k27SendHeadAddr .plain)
      (FireGroup.nil _)
  have hstep2 : Dist.step l s1 (.agent (.thread cta1 0 0))
      ⟨⟨s1.mem, s1.history ++ [.issued (.thread cta1 0 0) k27LdEm], s1.pending⟩, Function.update s1.pc (.thread cta1 0 0) (some (.ready (kLd [some (s1.mem.cell k27SendHeadAddr)])))⟩ :=
    Dist.step.fire hpc1_0 (by intro x hx; simp at hx; subst hx; simp [k27LdEm, Agent.within]) hfg2
  set s2 : Dist.Config (Except String Cursor) := ⟨⟨s1.mem, s1.history ++ [.issued (.thread cta1 0 0) k27LdEm], s1.pending⟩, Function.update s1.pc (.thread cta1 0 0) (some (.ready (kLd [some (s1.mem.cell k27SendHeadAddr)])))⟩
  have hinv2 : K27Inv S s2 := k27Inv_step hinv1 hstep2
  -- Step 3: lane 0 `afterLd` segment (writes `42` to `k27ExAddr 0` at history index `2`!)
  have hpc2_0 : s2.pc (.thread cta1 0 0) = some (.ready (.ok S.afterLdCur)) := by
    have hv : s1.mem.cell k27SendHeadAddr = VeriTile.Triton.MemCell.of .int 42 := by obtain ⟨inv1⟩ := hinv1; exact inv1.sendHead_val
    simp [s2, Function.update, hv, hk42]
  have hocc2 : (s2.mem.cell ⟨.local cta1 0, ⟨"#warp_occurrence"⟩, 0⟩).readAs .int = some 0 := by
    simpa [s2, s1] using hocc1
  obtain ⟨hag0a, ⟨σ3, hrun3, _, _, _, hex3, hfr3⟩, hr3, hw3, hex3InW, hnext3⟩ := S.hLane0AfterLd s2.mem hocc2
  have hstep3 : Dist.step l s2 (.agent (.thread cta1 0 0))
      { s2 with
        mem := σ3
        history := s2.history ++ [.segment (.thread cta1 0 0) ((l.program (.thread cta1 0 0)).segment (.ok S.afterLdCur) |>.reads s2.mem) ((l.program (.thread cta1 0 0)).segment (.ok S.afterLdCur) |>.writes s2.mem)]
        pc := Function.update s2.pc (.thread cta1 0 0) (((l.program (.thread cta1 0 0)).next (.ok S.afterLdCur) s2.mem).cursor) } :=
    Dist.step.segment hpc2_0 rfl hag0a
      (fun p hp => by
        refine ⟨?_, hnoInFlight s2 hinv2 p⟩
        rcases hp with hrp | hwp
        · exact haccLocal 0 p (hr3 p hrp)
        · rcases hw3 p hwp with hsp | rfl
          · exact haccLocal 0 p hsp
          · exact haccEx 0 0)
      hrun3
  set s3 : Dist.Config (Except String Cursor) := { s2 with
        mem := σ3
        history := s2.history ++ [.segment (.thread cta1 0 0) ((l.program (.thread cta1 0 0)).segment (.ok S.afterLdCur) |>.reads s2.mem) ((l.program (.thread cta1 0 0)).segment (.ok S.afterLdCur) |>.writes s2.mem)]
        pc := Function.update s2.pc (.thread cta1 0 0) (((l.program (.thread cta1 0 0)).next (.ok S.afterLdCur) s2.mem).cursor) }
  have hinv3 : K27Inv S s3 := k27Inv_step hinv2 hstep3
  have hlen3 : s3.history.length = 3 := by simp [s3, s2, s1, s0, Launch.initial]
  have hwrAt2 : ∃ xw, s3.history[2]? = some xw ∧ xw.access (k27ExAddr 0) .store .plain := by
    refine ⟨.segment (.thread cta1 0 0) ((l.program (.thread cta1 0 0)).segment (.ok S.afterLdCur) |>.reads s2.mem) ((l.program (.thread cta1 0 0)).segment (.ok S.afterLdCur) |>.writes s2.mem), ?_, hex3InW⟩
    simp [s3, s2, s1, s0, Launch.initial]
  have hpc3_0 : s3.pc (.thread cta1 0 0) = some (.waiting (k27BumpEm 0) [] (fun _ => .ok (S.waitCur 0))) := by
    simp [s3, Function.update, hnext3, Next.cursor]
  have hpc3_ge1 : ∀ j, 1 ≤ j → j < 32 → s3.pc (.thread cta1 0 j) = some (.ready (.ok (S.initCur j))) := by
    intro j hj1 hj32
    have hne : Agent.thread cta1 0 j ≠ .thread cta1 0 0 := by intro h; cases h; omega
    simp [s3, s2, s1, s0, Launch.initial, Function.update, hne, S.hStartWarp0 j hj32]
  -- Steps 4..34: lanes `1..31` `init` segments (by induction on `m ≤ 31`)
  have hrunGe1 : ∀ m ≤ 31, ∃ sm : Dist.Config (Except String Cursor),
      Dist.Run l s3 ((List.range m).map (fun k => Choice.agent (.thread cta1 0 (k + 1)))) sm ∧
      K27Inv S sm ∧
      sm.history.length = 3 + m ∧
      (∃ xw, sm.history[2]? = some xw ∧ xw.access (k27ExAddr 0) .store .plain) ∧
      (∀ j ≤ m, sm.pc (.thread cta1 0 j) = some (.waiting (k27BumpEm j) [] (fun _ => .ok (S.waitCur j)))) ∧
      (∀ j, m < j → j < 32 → sm.pc (.thread cta1 0 j) = some (.ready (.ok (S.initCur j)))) := by
    intro m hm
    induction m with
    | zero =>
      refine ⟨s3, .nil s3, hinv3, hlen3, hwrAt2, fun j hj => ?_, fun j hj1 hj32 => hpc3_ge1 j (by omega) hj32⟩
      have : j = 0 := by omega
      subst this; exact hpc3_0
    | succ m ih =>
      obtain ⟨sm, hrm, hinvm, hlenm, hwr2m, hpcLe, hpcGt⟩ := ih (by omega)
      have hm1 : m + 1 < 32 := by omega
      have hm1ne0 : m + 1 ≠ 0 := by omega
      obtain ⟨hagM, ⟨σM, hrunM, _, _, _, _⟩, hrM, hwM, hnextM⟩ := S.hLaneGe1Init (m + 1) hm1 hm1ne0 sm.mem
      have hstM : Dist.step l sm (.agent (.thread cta1 0 (m + 1)))
          { sm with
            mem := σM
            history := sm.history ++ [.segment (.thread cta1 0 (m + 1)) ((l.program (.thread cta1 0 (m + 1))).segment (.ok (S.initCur (m + 1))) |>.reads sm.mem) ((l.program (.thread cta1 0 (m + 1))).segment (.ok (S.initCur (m + 1))) |>.writes sm.mem)]
            pc := Function.update sm.pc (.thread cta1 0 (m + 1)) (((l.program (.thread cta1 0 (m + 1))).next (.ok (S.initCur (m + 1))) sm.mem).cursor) } :=
        Dist.step.segment (hpcGt (m + 1) (by omega) hm1) rfl hagM
          (fun p hp => by
            refine ⟨?_, hnoInFlight sm hinvm p⟩
            rcases hp with hrp | hwp
            · exact haccLocal (m + 1) p (hrM p hrp)
            · rcases hwM p hwp with hsp | rfl
              · exact haccLocal (m + 1) p hsp
              · exact haccEx (m + 1) (m + 1))
          hrunM
      let sm' : Dist.Config (Except String Cursor) := { sm with
            mem := σM
            history := sm.history ++ [.segment (.thread cta1 0 (m + 1)) ((l.program (.thread cta1 0 (m + 1))).segment (.ok (S.initCur (m + 1))) |>.reads sm.mem) ((l.program (.thread cta1 0 (m + 1))).segment (.ok (S.initCur (m + 1))) |>.writes sm.mem)]
            pc := Function.update sm.pc (.thread cta1 0 (m + 1)) (((l.program (.thread cta1 0 (m + 1))).next (.ok (S.initCur (m + 1))) sm.mem).cursor) }
      refine ⟨sm', ?_, k27Inv_step hinvm hstM, by simp [sm', hlenm]; omega, ?_, fun j hj => ?_, fun j hj1 hj32 => ?_⟩
      · rw [List.range_succ, List.map_append, List.map_singleton]
        exact k27_runAppend hrm (.cons hstM (.nil sm'))
      · obtain ⟨xw, hxw, hax⟩ := hwr2m
        exact ⟨xw, by rw [List.getElem?_append_left (by omega)]; exact hxw, hax⟩
      · by_cases hjm : j = m + 1
        · subst hjm; simp [sm', Function.update, hnextM, Next.cursor]
        · have hne : Agent.thread cta1 0 j ≠ .thread cta1 0 (m + 1) := by intro h; cases h; omega
          simp [sm', Function.update, hne, hpcLe j (by omega)]
      · have hne : Agent.thread cta1 0 j ≠ .thread cta1 0 (m + 1) := by intro h; cases h; omega
        simp [sm', Function.update, hne, hpcGt j (by omega) hj32]
  obtain ⟨s34, hrun34, hinv34, hlen34, hwr2_34, hpc34, _⟩ := hrunGe1 31 (by omega)
  -- Steps 35..66: all 32 warp-0 lanes fire `bump` (by induction on `m ≤ 32`)
  have hrunBumps : ∀ m ≤ 32, ∃ sm : Dist.Config (Except String Cursor),
      Dist.Run l s34 ((List.range m).map (fun j => Choice.agent (.thread cta1 0 j))) sm ∧
      K27Inv S sm ∧
      sm.history.length = 34 + m ∧
      (∃ xw, sm.history[2]? = some xw ∧ xw.access (k27ExAddr 0) .store .plain) ∧
      (∀ j < m, sm.pc (.thread cta1 0 j) = some (.ready (.ok (S.waitCur j)))) ∧
      (∀ j, m ≤ j → j < 32 → sm.pc (.thread cta1 0 j) = some (.waiting (k27BumpEm j) [] (fun _ => .ok (S.waitCur j)))) ∧
      sm.toMachine.count? l.initialCount k27PhaseCounter = some m := by
    intro m hm
    induction m with
    | zero =>
      refine ⟨s34, .nil s34, hinv34, hlen34, hwr2_34, fun j hj => by omega,
        fun j _ hj32 => hpc34 j (by omega), ?_⟩
      -- `s34` has zero bumped lanes
      obtain ⟨inv34⟩ := hinv34
      have hcnt0 : (List.finRange 32).countP (fun i => (inv34.ph i).bumped) = 0 := by
        rw [List.countP_eq_zero]
        intro i _
        have hpcI := hpc34 i.1 (by omega)
        have hmI := inv34.pc_match i
        cases hp : inv34.ph i with
        | bumpWait => simp [K27LanePhase.bumped]
        | init | waitSeg | postWait | done => rw [hp] at hmI; rw [hmI] at hpcI; cases hpcI
        | ldWait => rw [hp] at hmI; obtain ⟨h0, k, hpc0, _⟩ := hmI; rw [hpc0] at hpcI; simp [k27LdEm, k27BumpEm, k27BumpEv, WarpSyncCut.half] at hpcI
        | afterLd => rw [hp] at hmI; obtain ⟨h0, hpc0⟩ := hmI; rw [hpc0] at hpcI; cases hpcI
        | waitWait => rw [hp] at hmI; rw [hmI] at hpcI; cases hpcI
      simpa [hcnt0] using inv34.count_eq
    | succ m ih =>
      obtain ⟨sm, hrm, hinvm, hlenm, hwr2m, hpcLt, hpcGe, hcntm⟩ := ih (by omega)
      have hm32 : m < 32 := by omega
      have hfgM : FireGroup l (.thread cta1 0 m) sm.toMachine [k27BumpEm m]
          ⟨sm.mem, sm.history ++ [.issued (.thread cta1 0 m) (k27BumpEm m)], sm.pending⟩ [none] :=
        FireGroup.cons
          (by simp [k27BumpEm, k27BumpEv, WarpSyncCut.half, WarpSyncCut.phaseObject, k27PhaseCounter, Event.AccessibleBy, Event.accesses, Bump.accesses])
          (fun _ p _ _ => hnoInFlight sm hinvm p)
          (hnoPF sm (by obtain ⟨invm⟩ := hinvm; exact invm.pending_nil) _)
          (Fire.bump (.thread cta1 0 m) ⟨k27PhaseCounter, .add, 1, .atomic .cta .release⟩ m (fun _ => hcntm))
          (FireGroup.nil _)
      have hstM : Dist.step l sm (.agent (.thread cta1 0 m))
          ⟨⟨sm.mem, sm.history ++ [.issued (.thread cta1 0 m) (k27BumpEm m)], sm.pending⟩, Function.update sm.pc (.thread cta1 0 m) (some (.ready (.ok (S.waitCur m))))⟩ :=
        Dist.step.fire (hpcGe m (by omega) hm32) (by intro x hx; simp at hx; subst hx; simp [k27BumpEm, Agent.within]) hfgM
      let sm' : Dist.Config (Except String Cursor) :=
        ⟨⟨sm.mem, sm.history ++ [.issued (.thread cta1 0 m) (k27BumpEm m)], sm.pending⟩, Function.update sm.pc (.thread cta1 0 m) (some (.ready (.ok (S.waitCur m))))⟩
      refine ⟨sm', ?_, k27Inv_step hinvm hstM, by simp [sm', hlenm]; omega, ?_, fun j hj => ?_, fun j hj1 hj32 => ?_, ?_⟩
      · rw [List.range_succ, List.map_append, List.map_singleton]
        exact k27_runAppend hrm (.cons hstM (.nil sm'))
      · obtain ⟨xw, hxw, hax⟩ := hwr2m
        exact ⟨xw, by rw [List.getElem?_append_left (by omega)]; exact hxw, hax⟩
      · by_cases hjm : j = m
        · subst hjm; simp [sm', Function.update]
        · have hne : Agent.thread cta1 0 j ≠ .thread cta1 0 m := by intro h; cases h; omega
          simp [sm', Function.update, hne, hpcLt j (by omega)]
      · have hne : Agent.thread cta1 0 j ≠ .thread cta1 0 m := by intro h; cases h; omega
        simp [sm', Function.update, hne, hpcGe j (by omega) hj32]
      · have htr : sm'.toMachine.trace = sm.toMachine.trace ++ [(.thread cta1 0 m, k27BumpEv)] := by
          simp [sm', Machine.trace, List.filterMap_append, k27BumpEm, Occurrence.event?]
        have hcv := counterValue_append_bump l.initialCount sm.toMachine.trace m
        simp only [Machine.count?, k27PhaseCounter, WarpSyncCut.phaseObject, Option.some.injEq] at hcntm ⊢
        dsimp only [k27PhaseCounter, WarpSyncCut.phaseObject] at hcv
        rw [htr, hcv, hcntm]
  obtain ⟨s66, hrun66, hinv66, hlen66, hwr2_66, hpc66, _, hcnt66⟩ := hrunBumps 32 (by omega)
  -- Step 67: lane 1 `waitSeg` segment
  obtain ⟨hag1w, hrun67, hr67, hw67, hnext67⟩ := S.hLaneWait 1 (by decide) s66.mem
  have hstep67 : Dist.step l s66 (.agent (.thread cta1 0 1))
      { s66 with
        mem := s66.mem
        history := s66.history ++ [.segment (.thread cta1 0 1) ((l.program (.thread cta1 0 1)).segment (.ok (S.waitCur 1)) |>.reads s66.mem) ((l.program (.thread cta1 0 1)).segment (.ok (S.waitCur 1)) |>.writes s66.mem)]
        pc := Function.update s66.pc (.thread cta1 0 1) (((l.program (.thread cta1 0 1)).next (.ok (S.waitCur 1)) s66.mem).cursor) } :=
    Dist.step.segment (hpc66 1 (by decide)) rfl hag1w
      (fun p hp => by rw [hr67, hw67, Set.empty_union] at hp; exact False.elim hp) hrun67
  set s67 : Dist.Config (Except String Cursor) := { s66 with
        mem := s66.mem
        history := s66.history ++ [.segment (.thread cta1 0 1) ((l.program (.thread cta1 0 1)).segment (.ok (S.waitCur 1)) |>.reads s66.mem) ((l.program (.thread cta1 0 1)).segment (.ok (S.waitCur 1)) |>.writes s66.mem)]
        pc := Function.update s66.pc (.thread cta1 0 1) (((l.program (.thread cta1 0 1)).next (.ok (S.waitCur 1)) s66.mem).cursor) }
  have hinv67 : K27Inv S s67 := k27Inv_step hinv66 hstep67
  -- Step 68: lane 1 `waitWait` fire (`32 ≥ 32` enabled!)
  have hpc67_1 : s67.pc (.thread cta1 0 1) = some (.waiting (k27WaitEm 1) [] (fun _ => .ok (S.postWaitCur 1))) := by
    simp [s67, Function.update, hnext67, Next.cursor]
  have hcnt67 : s67.toMachine.count? l.initialCount k27PhaseCounter = some 32 := by
    have htr : s67.toMachine.trace = s66.toMachine.trace := by
      simp [s67, Machine.trace, List.filterMap_append, Occurrence.event?]
    simpa [Machine.count?, k27PhaseCounter, WarpSyncCut.phaseObject, htr] using hcnt66
  have hfg68 : FireGroup l (.thread cta1 0 1) s67.toMachine [k27WaitEm 1]
      ⟨s67.mem, s67.history ++ [.issued (.thread cta1 0 1) (k27WaitEm 1)], s67.pending⟩ [none] :=
    FireGroup.cons
      (by simp [k27WaitEm, k27WaitEv, WarpSyncCut.half, WarpSyncCut.phaseObject, k27PhaseCounter, Event.AccessibleBy, Event.accesses])
      (fun _ p _ _ => hnoInFlight s67 hinv67 p)
      (hnoPF s67 (by obtain ⟨inv67⟩ := hinv67; exact inv67.pending_nil) _)
      (Fire.wait (.thread cta1 0 1) k27PhaseCounter .ge 32 (.atomic .cta .acquire) 32 hcnt67 (show 32 ≥ 32 from Nat.le_refl 32))
      (FireGroup.nil _)
  have hstep68 : Dist.step l s67 (.agent (.thread cta1 0 1))
      ⟨⟨s67.mem, s67.history ++ [.issued (.thread cta1 0 1) (k27WaitEm 1)], s67.pending⟩, Function.update s67.pc (.thread cta1 0 1) (some (.ready (.ok (S.postWaitCur 1))))⟩ :=
    Dist.step.fire hpc67_1 (by intro x hx; simp at hx; subst hx; simp [k27WaitEm, Agent.within]) hfg68
  set s68 : Dist.Config (Except String Cursor) :=
      ⟨⟨s67.mem, s67.history ++ [.issued (.thread cta1 0 1) (k27WaitEm 1)], s67.pending⟩, Function.update s67.pc (.thread cta1 0 1) (some (.ready (.ok (S.postWaitCur 1))))⟩
  have hinv68 : K27Inv S s68 := k27Inv_step hinv67 hstep68
  -- Step 69: lane 1 `postWait` segment (reads `k27ExAddr 0 = 42`, writes `last_head[0] = 42`, index `68`!)
  have hpc68_1 : s68.pc (.thread cta1 0 1) = some (.ready (.ok (S.postWaitCur 1))) := by
    simp [s68, Function.update]
  have hhex68 : (s68.mem.cell (k27ExAddr 0)).readAs .int = some 42 ∧
      (s68.mem.cell ⟨.local cta1 1, ⟨"#warp_occurrence"⟩, 0⟩).readAs .int = some 0 ∧
      (s68.mem.cell ⟨.local cta1 1, ⟨"current_head"⟩, 0⟩).readAs .int = some (-1) := by
    obtain ⟨inv68⟩ := hinv68
    have hph68_1 : inv68.ph ⟨1, by decide⟩ = .postWait := by
      have hm := inv68.pc_match ⟨1, by decide⟩
      have hne := S.hCurNe 1 (by decide)
      cases hp : inv68.ph ⟨1, by decide⟩ with
      | init => rw [hp] at hm; rw [hm] at hpc68_1; simp only [Option.some.injEq, Dist.Cursor.ready.injEq, Except.ok.injEq] at hpc68_1; exact absurd hpc68_1 hne.1
      | ldWait => rw [hp] at hm; exact absurd hm.1 (by decide)
      | afterLd => rw [hp] at hm; exact absurd hm.1 (by decide)
      | bumpWait => rw [hp] at hm; rw [hm] at hpc68_1; cases hpc68_1
      | waitSeg => rw [hp] at hm; rw [hm] at hpc68_1; simp only [Option.some.injEq, Dist.Cursor.ready.injEq, Except.ok.injEq] at hpc68_1; exact absurd hpc68_1 hne.2.1
      | waitWait => rw [hp] at hm; rw [hm] at hpc68_1; cases hpc68_1
      | postWait => rfl
      | done => rw [hp] at hm; rw [hm] at hpc68_1; cases hpc68_1
    obtain ⟨_, _, _, _, _, ib0_68, _, _, _, _, hib0_68, _⟩ := inv68.wait_recorded ⟨1, by decide⟩ (by rw [hph68_1]; decide)
    have h0Bumped68 : (inv68.ph ⟨0, by decide⟩).bumped = Bool.true := by
      have h0c := inv68.bump_count_lane ⟨0, by decide⟩
      have h0pos : 0 < phaseArrivals s68.history (.thread cta1 0 0) := by
        unfold phaseArrivals
        apply List.countP_pos_iff.mpr
        refine ⟨(.thread cta1 0 0, k27BumpEv), List.mem_filterMap.mpr ⟨.issued (.thread cta1 0 0) (k27BumpEm 0), List.mem_of_getElem? hib0_68, rfl⟩, ?_⟩
        simp [k27BumpEv, WarpSyncCut.half, Event.bump?, k27PhaseCounter]
      revert h0c; cases (inv68.ph ⟨0, by decide⟩).bumped <;> intro h0c
      · simp at h0c; omega
      · rfl
    have h0InPost68 : inv68.ph ⟨0, by decide⟩ ∈ [K27LanePhase.bumpWait, .waitSeg, .waitWait, .postWait, .done] := by
      cases h0p : inv68.ph ⟨0, by decide⟩ <;> (rw [h0p] at h0Bumped68; simp [K27LanePhase.bumped] at h0Bumped68 ⊢)
    exact ⟨inv68.ex0_val h0InPost68, inv68.occ_zero ⟨1, by decide⟩ (by rw [hph68_1]; decide),
      by simpa using inv68.ch_val ⟨1, by decide⟩ (by rw [hph68_1]; decide)⟩
  obtain ⟨hex68, hocc68, hch68⟩ := hhex68
  obtain ⟨hag1p, ⟨σ69, hrun69, hlast69, _⟩, hr69, hw69, hnext69⟩ := S.hLanePostWait 1 (by decide) s68.mem hex68 hocc68 hch68
  have hstep69 : Dist.step l s68 (.agent (.thread cta1 0 1))
      { s68 with
        mem := σ69
        history := s68.history ++ [.segment (.thread cta1 0 1) ((l.program (.thread cta1 0 1)).segment (.ok (S.postWaitCur 1)) |>.reads s68.mem) ((l.program (.thread cta1 0 1)).segment (.ok (S.postWaitCur 1)) |>.writes s68.mem)]
        pc := Function.update s68.pc (.thread cta1 0 1) (((l.program (.thread cta1 0 1)).next (.ok (S.postWaitCur 1)) s68.mem).cursor) } :=
    Dist.step.segment hpc68_1 rfl hag1p
      (fun p hp => by
        refine ⟨?_, hnoInFlight s68 hinv68 p⟩
        rcases hp with hrp | hwp
        · rcases hr69 p hrp with hsp | rfl
          · exact haccLocal 1 p hsp
          · exact haccEx 1 0
        · exact haccLocal 1 p (hw69 p hwp))
      hrun69
  set final : Dist.Config (Except String Cursor) := { s68 with
        mem := σ69
        history := s68.history ++ [.segment (.thread cta1 0 1) ((l.program (.thread cta1 0 1)).segment (.ok (S.postWaitCur 1)) |>.reads s68.mem) ((l.program (.thread cta1 0 1)).segment (.ok (S.postWaitCur 1)) |>.writes s68.mem)]
        pc := Function.update s68.pc (.thread cta1 0 1) (((l.program (.thread cta1 0 1)).next (.ok (S.postWaitCur 1)) s68.mem).cursor) }
  have hinvFinal : K27Inv S final := k27Inv_step hinv68 hstep69
  have hrunAll : Dist.Run l s0 sched final := by
    have htail : Dist.Run l s66 [.agent (.thread cta1 0 1), .agent (.thread cta1 0 1), .agent (.thread cta1 0 1)] final :=
      .cons hstep67 (.cons hstep68 (.cons hstep69 (.nil final)))
    have hmid : Dist.Run l s34 ((List.range 32).map (fun j => Choice.agent (.thread cta1 0 j)) ++
        [.agent (.thread cta1 0 1), .agent (.thread cta1 0 1), .agent (.thread cta1 0 1)]) final :=
      k27_runAppend hrun66 htail
    have hpre : Dist.Run l s3 ((List.range 31).map (fun k => Choice.agent (.thread cta1 0 (k + 1))) ++
        ((List.range 32).map (fun j => Choice.agent (.thread cta1 0 j)) ++
         [.agent (.thread cta1 0 1), .agent (.thread cta1 0 1), .agent (.thread cta1 0 1)])) final :=
      k27_runAppend hrun34 hmid
    exact .cons hstep1 (.cons hstep2 (.cons hstep3 hpre))
  have hlen68 : s68.history.length = 68 := by simp [s68, s67, hlen66]
  have hwrAt2_final : ∃ xw, final.history[2]? = some xw ∧ xw.access (k27ExAddr 0) .store .plain := by
    obtain ⟨xw, hxw, hax⟩ := hwr2_66
    refine ⟨xw, ?_, hax⟩
    have h1 : s67.history[2]? = some xw := by simp [s67]; rw [List.getElem?_append_left (by omega)]; exact hxw
    have h2 : s68.history[2]? = some xw := by simp [s68]; rw [List.getElem?_append_left (by simp [s67, hlen66])]; exact h1
    simp [final]; rw [List.getElem?_append_left (by omega)]; exact h2
  have hrdAt68_final : final.history[68]? = some (.segment (.thread cta1 0 1)
      ((l.program (.thread cta1 0 1)).segment (.ok (S.postWaitCur 1)) |>.reads s68.mem)
      ((l.program (.thread cta1 0 1)).segment (.ok (S.postWaitCur 1)) |>.writes s68.mem)) := by
    simp [final, ← hlen68]
  have hHB : Dist.HB l final.history (k27ExAddr 0) 2 68 := by
    obtain ⟨invFinal⟩ := hinvFinal
    have hax68 : (Occurrence.segment (.thread cta1 0 1)
        ((l.program (.thread cta1 0 1)).segment (.ok (S.postWaitCur 1)) |>.reads s68.mem)
        ((l.program (.thread cta1 0 1)).segment (.ok (S.postWaitCur 1)) |>.writes s68.mem)).access
        (k27ExAddr 0) .load .plain :=
      hEx0Read s68.mem hex68 hocc68 hch68
    rcases invFinal.access_ok 68 _ (k27ExAddr 0) .load .plain hrdAt68_final hax68 with
      ⟨_, _, hsp, _⟩ | ⟨hEq, _⟩ | ⟨jl, _, hjl0, hEq, _⟩ | ⟨_, hkw, _⟩ |
      ⟨_, _, jl, hjl, hpx68, iw0, ib0, jw, hwb, hbw, hwr, ⟨xw0, hxw0, hpxw0⟩, huniq, hib0, hjw, harr0, hall⟩
    · exact absurd hsp (k27ExAddr_space_ne_local 0 _)
    · exact absurd hEq (k27ExAddr_ne_sendHead 0)
    · exact absurd hEq (k27ExAddr_ne_ex0 hjl0).symm
    · cases hkw
    · obtain ⟨xw2, hxw2, hax2⟩ := hwrAt2_final
      have hiw2 : 2 = iw0 := huniq 2 xw2 .store .plain hxw2 hax2 rfl
      subst hiw2
      have hnodup : k27Warp0Members.Nodup :=
        List.Nodup.map (fun a b h => by cases h; rfl) List.nodup_range
      have hlen : k27Warp0Members.length = WarpSyncCut.width := by
        simp [k27Warp0Members, WarpSyncCut.width]
      have h0mem : .thread cta1 0 0 ∈ k27Warp0Members :=
        List.mem_map.mpr ⟨0, List.mem_range.mpr (by omega), rfl⟩
      have hjmem : .thread cta1 0 jl ∈ k27Warp0Members :=
        List.mem_map.mpr ⟨jl, List.mem_range.mpr hjl, rfl⟩
      have honly : ∀ z ∈ final.history.take jw, ∀ ae ∈ z.event?, ∀ b ∈ ae.2.bump?,
          b.counter = WarpSyncCut.phaseObject [] cta1 0 →
            ae.1 ∈ k27Warp0Members ∧
              ae.2 = .bump ⟨WarpSyncCut.phaseObject [] cta1 0, .add, 1, .atomic .cta .release⟩ :=
        fun z hz ae hae b hb hc =>
          invFinal.bumps_only_warp0 z (List.mem_of_mem_take hz) ae hae b hb hc
      exact sharedExchange_write_read_hb (r := 0) S.hRoster hnodup hlen h0mem hjmem S.hInitCnt
        hwb hbw hwr hxw0 hpxw0 hib0 hjw hrdAt68_final hpx68 honly harr0 hall
  exact ⟨final, hrunAll, hlast69, hHB, k27Inv_no_dataRace hinvFinal⟩



end K27FullDrf

/-- Concrete K27 launch environment supplying the real 32-lane warp roster on `cta1` (warps `0..3`
of the 128-thread block) and `0` initial phase counter. Named on the environment (`ThreadLaunch`
inherits `env.roster` rather than deriving it). -/
private def k27CellWrites : CellWrites where
  put := DistState.putCell
  read_same := DistState.cell_putCell
  read_other := fun s _ _ v h => s.cell_putCell_ne h v
  local_frame := by intro s p v a; cases a <;> rfl
  commute := fun s _ _ u v h => s.putCell_commute h u v

private def k27RealRosterEnv : Dist.Launch Unit where
  program a := ⟨fun _ => ⟨a, fun _ => none, fun _ => ∅, fun _ => ∅⟩, fun _ _ => .finish⟩
  start _ := none
  symm _ := Bool.false
  reach := .global
  gridRank := fun _ => 0
  abstractInitial := fun _ => 0
  roster := fun
    | .phase c b =>
      if c = cta1 then
        let w := b - Primitive.warpPhaseId [] 0
        if b = Primitive.warpPhaseId [] w ∧ w < 4 then
          some ((List.range 32).map (fun l => Agent.thread cta1 w l))
        else none
      else none
    | _ => none
  cells := k27CellWrites

-- Executable roster probe on `k27RealRosterEnv`: warps 0..3 carry their 32-lane lists, warp 4 is `none`.
#guard (List.range 4).all fun w =>
  k27RealRosterEnv.roster (WarpSyncCut.phaseObject [] cta1 w) ==
    some ((List.range 32).map (fun l => Agent.thread cta1 w l))
#guard k27RealRosterEnv.roster (WarpSyncCut.phaseObject [] cta1 4) == none

private abbrev k27Allocs : Option (List Allocation) := K27FullStart.k27Allocs
private abbrev k27Code : List Statement := K27FullStart.k27Code

-- Executable `#guard` pinning the `hb` premise used by the K27 generated-start theorems below.
#guard match UnifiedLaunch.launchBody (outerOf k27P') (bodyOf k27P') with
  | .ok (a, c) => a == k27Allocs && c == k27Code
  | .error _ => Bool.false

private theorem k27_lane0_fullInit_step (σ : DistState)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (fuel : Nat) (lib : Ops.Library) :
    let pr := programWithPhase {} (K27FullA.k27Worker 0) layout fuel lib
    let σ1 : DistState := K27FullA.k27PreMem 0 σ
    (pr.segment (.ok (K27FullStart.k27InitCursor 0))).agent = .thread cta1 0 0 ∧
    (pr.segment (.ok (K27FullStart.k27InitCursor 0))).run σ = some σ1 ∧
    (pr.segment (.ok (K27FullStart.k27InitCursor 0))).reads σ = ∅ ∧
    (∀ q ∈ (pr.segment (.ok (K27FullStart.k27InitCursor 0))).writes σ, q.space = .local cta1 0) ∧
    (∃ k, pr.next (.ok (K27FullStart.k27InitCursor 0)) σ =
        .emitGroup K27FullDrf.k27LdEm [] k ∧
      k [some (VeriTile.Triton.MemCell.of .int 42)] = .ok K27FullD.k27Lane0AfterLdCursor) := by
  intro pr σ1
  let p := K27FullStart.k27InitCursor 0
  have hpA : p = K27FullA.k27InitCursor 0 := rfl
  let chk := checkWithPhase {} (K27FullA.k27Worker 0) layout p
  have hpre := K27FullA.k27_prefix_walk 0 (by decide) σ chk lib fuel (.leaf (chk []) [])
  have hout := K27FullD.k27_lane0_init_outer σ layout fuel lib p rfl rfl (.leaf (chk []) [])
  have hwalkRun : (walkWithPhase {} (K27FullA.k27Worker 0) layout fuel p lib).run (p.frame σ) =
      .ok (K27FullD.k27PreFrame 0 σ, K27FullD.k27Lane0LdTodo) := by
    have hwb : LocalWord.writeback (K27FullA.k27Worker 0) p.pending = Fx.ok := rfl
    have htodo : p.todo = K27FullA.k27InitTodo 0 := rfl
    have hsig : p.signals = [] := rfl
    simp only [walkWithPhase, hwb, htodo, hsig, Walk.seq, Fx.ok, bind, Except.bind]
    exact hpre.1.trans hout.1
  have hwalkReads : (walkWithPhase {} (K27FullA.k27Worker 0) layout fuel p lib).reads (p.frame σ) = ∅ := by
    have hwb : LocalWord.writeback (K27FullA.k27Worker 0) p.pending = Fx.ok := rfl
    have htodo : p.todo = K27FullA.k27InitTodo 0 := rfl
    have hsig : p.signals = [] := rfl
    simp only [walkWithPhase, hwb, htodo, hsig, Walk.seq, Walk.fx, Fx.seq, Fx.ok, Set.empty_union]
    exact hpre.2.1.trans hout.2.1
  have hwalkWrites : (walkWithPhase {} (K27FullA.k27Worker 0) layout fuel p lib).writes (p.frame σ) =
      {⟨.local cta1 0, ⟨"#warp_occurrence"⟩, 0⟩, ⟨.local cta1 0, ⟨"last_head"⟩, 0⟩} := by
    have hwb : LocalWord.writeback (K27FullA.k27Worker 0) p.pending = Fx.ok := rfl
    have htodo : p.todo = K27FullA.k27InitTodo 0 := rfl
    have hsig : p.signals = [] := rfl
    simp only [walkWithPhase, hwb, htodo, hsig, Walk.seq, Walk.fx, Fx.seq, Fx.ok, Set.empty_union]
    change (CursorWhile.walkL (K27FullA.k27Worker 0) [] chk lib fuel none none (K27FullA.k27InitTodo 0) [] (.leaf (chk []) [])).writes ((K27FullA.k27InitCursor 0).frame σ) = _
    rw [hpre.2.2]
    have houtW : (CursorWhile.walkL (K27FullA.k27Worker 0) [] chk lib fuel none none [K27FullA.k27OuterLoopWith (K27FullA.k27ForJBodyRew 0)] [] (.leaf (chk []) [])).writes (K27FullA.k27PreFrame 0 σ) = ∅ := hout.2.2
    rw [houtW, Set.union_empty]
  obtain ⟨k, hcut, hk42⟩ := K27FullD.k27_cut_ld_eq σ1 layout p rfl rfl
  refine ⟨K27FullC.k27Worker_agent 0 (by decide),
    K27FullC.programWithPhase_segment_run_of_walk hwalkRun rfl, ?_, ?_, k, ?_, hk42⟩
  · simpa [pr, programWithPhase, Fx.segment, Walk.fx, Cursor.frame] using hwalkReads
  · intro q hq
    change q ∈ (walkWithPhase {} (K27FullA.k27Worker 0) layout fuel p lib).writes (p.frame σ) at hq
    rw [hwalkWrites] at hq
    rcases hq with rfl | rfl <;> rfl
  · exact K27FullC.programWithPhase_next_of_walk hwalkRun hcut

private theorem k27_laneGe1_fullInit_step (l : Nat) (hl : l < 32) (hl0 : l ≠ 0) (σ : DistState)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (fuel : Nat) (lib : Ops.Library) :
    let pr := programWithPhase {} (K27FullA.k27Worker l) layout fuel lib
    let σ1 : DistState := K27FullC.k27LaneGe1AfterInitMem l σ
    (pr.segment (.ok (K27FullStart.k27InitCursor l))).agent = .thread cta1 0 l ∧
    (pr.segment (.ok (K27FullStart.k27InitCursor l))).run σ = some σ1 ∧
    (∀ q ∈ (pr.segment (.ok (K27FullStart.k27InitCursor l))).reads σ, q.space = .local cta1 l) ∧
    (∀ q ∈ (pr.segment (.ok (K27FullStart.k27InitCursor l))).writes σ,
      q.space = .local cta1 l ∨ q = K27FullDrf.k27ExAddr l) ∧
    pr.next (.ok (K27FullStart.k27InitCursor l)) σ =
      .emitGroup (K27FullDrf.k27BumpEm l) [] (fun _ => .ok (K27FullB.k27WaitCursor l)) := by
  intro pr σ1
  let p := K27FullStart.k27InitCursor l
  let chk := checkWithPhase {} (K27FullA.k27Worker l) layout p
  have hpre := K27FullA.k27_prefix_walk l hl σ chk lib fuel (.leaf (chk []) [])
  have hout := K27FullC.k27_lane_ge1_init_outer l hl hl0 σ layout fuel lib p rfl rfl (.leaf (chk []) [])
  have hwalkRun : (walkWithPhase {} (K27FullA.k27Worker l) layout fuel p lib).run (p.frame σ) =
      .ok (⟨σ1, K27FullC.k27PreNames l, K27FullC.k27PreFixed l, none⟩, K27FullC.k27WaitTodo l) := by
    have hwb : LocalWord.writeback (K27FullA.k27Worker l) p.pending = Fx.ok := rfl
    have htodo : p.todo = K27FullA.k27InitTodo l := rfl
    have hsig : p.signals = [] := rfl
    simp only [walkWithPhase, hwb, htodo, hsig, Walk.seq, Fx.ok, bind, Except.bind]
    exact hpre.1.trans hout.1
  have hcut := K27FullC.k27_cut_bump_eq l hl σ1 layout p rfl rfl
  refine ⟨K27FullC.k27Worker_agent l hl,
    K27FullC.programWithPhase_segment_run_of_walk hwalkRun rfl, ?_, ?_,
    K27FullC.programWithPhase_next_of_walk hwalkRun hcut⟩
  · intro q hq
    change q ∈ (walkWithPhase {} (K27FullA.k27Worker l) layout fuel p lib).reads (p.frame σ) at hq
    have hwb : LocalWord.writeback (K27FullA.k27Worker l) p.pending = Fx.ok := rfl
    have htodo : p.todo = K27FullA.k27InitTodo l := rfl
    have hsig : p.signals = [] := rfl
    simp only [walkWithPhase, hwb, htodo, hsig, Walk.seq, Walk.fx, Fx.seq, Fx.ok, Set.empty_union] at hq
    change q ∈ (CursorWhile.walkL (K27FullA.k27Worker l) [] chk lib fuel none none (K27FullA.k27InitTodo l) [] (.leaf (chk []) [])).reads ((K27FullA.k27InitCursor l).frame σ) at hq
    rw [hpre.2.1] at hq
    exact hout.2.1 q hq
  · intro q hq
    change q ∈ (walkWithPhase {} (K27FullA.k27Worker l) layout fuel p lib).writes (p.frame σ) at hq
    have hwb : LocalWord.writeback (K27FullA.k27Worker l) p.pending = Fx.ok := rfl
    have htodo : p.todo = K27FullA.k27InitTodo l := rfl
    have hsig : p.signals = [] := rfl
    simp only [walkWithPhase, hwb, htodo, hsig, Walk.seq, Walk.fx, Fx.seq, Fx.ok, Set.empty_union] at hq
    change q ∈ (CursorWhile.walkL (K27FullA.k27Worker l) [] chk lib fuel none none (K27FullA.k27InitTodo l) [] (.leaf (chk []) [])).writes ((K27FullA.k27InitCursor l).frame σ) at hq
    rw [hpre.2.2] at hq
    rcases hq with (rfl | rfl) | hrest
    · exact Or.inl rfl
    · exact Or.inl rfl
    · exact hout.2.2 q hrest

private theorem k27StepSpecs_prog (fuel : Nat) (plan : Ops.FillPlan) (env : Dist.Launch Unit)
    (hb : UnifiedLaunch.launchBody (outerOf k27P') (bodyOf k27P') = .ok (k27Allocs, k27Code))
    (j : Nat) (hj : j < 32) :
    (bindLaunch k27GenThreads
      (sharedExchangeRewrittenLaunchAt 0 fuel plan env (σZero 42) k27GenThreads
        (outerOf k27P') (bodyOf k27P') [] none {})).program (.thread cta1 0 j) =
      programWithPhase {} (K27FullA.k27Worker j) (k27GenArgs j).signalRegion fuel
        (Ops.threadLibraryAt (k27GenArgs j).worker.mode (k27GenArgs j).worker.support
          (k27GenArgs j).worker.rounding plan) := by
  have hth : k27GenThreads (k27GenArgs j).threadAgent = some (k27GenArgs j) := k27GenThreads_eq j hj
  have h1 := sharedExchangeRewrittenLaunchAt_program (ℓ := 0) (fuel := fuel) (plan := plan)
    (env := env) (σ := σZero 42) (signals := []) (floats := none) (slot := {}) hb hth
  rw [k27GenArgs_threadAgent j hj] at h1
  rw [bindLaunch_program]
  exact h1

private theorem k27StepSpecs_curNe (j : Nat) (_hj : j < 32) :
    K27FullStart.k27InitCursor j ≠ K27FullB.k27PostWaitCursor j ∧
    K27FullB.k27WaitCursor j ≠ K27FullB.k27PostWaitCursor j ∧
    K27FullStart.k27InitCursor j ≠ K27FullB.k27WaitCursor j := by
  refine ⟨?_, ?_, ?_⟩
  · intro h
    have h1 := congrArg (fun c : Cursor => c.names.head?.map Prod.fst) h
    simp [K27FullStart.k27InitCursor, sharedBindings,
      K27FullB.k27PostWaitCursor, WarpShuffle.exchangeName, WarpSyncCut.phaseName] at h1
  · intro h
    have h1 := congrArg (fun c : Cursor => c.names.head?.map Prod.snd) h
    simp [K27FullB.k27WaitCursor, K27FullB.k27PostWaitCursor] at h1
  · intro h
    have h1 := congrArg (fun c : Cursor => c.names.head?.map Prod.fst) h
    simp [K27FullStart.k27InitCursor, sharedBindings,
      K27FullB.k27WaitCursor, WarpShuffle.exchangeName, WarpSyncCut.phaseName] at h1

private theorem k27StepSpecs_roster (fuel : Nat) (plan : Ops.FillPlan) (env : Dist.Launch Unit)
    (hb : UnifiedLaunch.launchBody (outerOf k27P') (bodyOf k27P') = .ok (k27Allocs, k27Code))
    (hrost : env.roster (WarpSyncCut.phaseObject [] cta1 0) = some k27Warp0Members) :
    (bindLaunch k27GenThreads
      (sharedExchangeRewrittenLaunchAt 0 fuel plan env (σZero 42) k27GenThreads
        (outerOf k27P') (bodyOf k27P') [] none {})).roster K27FullDrf.k27PhaseCounter =
      some K27FullDrf.k27Warp0Members := by
  simpa [bindLaunch, K27FullDrf.k27PhaseCounter, K27FullDrf.k27Warp0Members, k27Warp0Members,
    sharedExchangeRewrittenLaunchAt_roster hb] using hrost

private theorem k27StepSpecs_initCnt (fuel : Nat) (plan : Ops.FillPlan) (env : Dist.Launch Unit)
    (hb : UnifiedLaunch.launchBody (outerOf k27P') (bodyOf k27P') = .ok (k27Allocs, k27Code))
    (hinit : env.initialCount (WarpSyncCut.phaseObject [] cta1 0) = 0) :
    (bindLaunch k27GenThreads
      (sharedExchangeRewrittenLaunchAt 0 fuel plan env (σZero 42) k27GenThreads
        (outerOf k27P') (bodyOf k27P') [] none {})).initialCount K27FullDrf.k27PhaseCounter = 0 := by
  have h1 := congrFun (sharedExchangeRewrittenLaunchAt_initialCount (ℓ := 0) (fuel := fuel)
    (plan := plan) (env := env) (σ := σZero 42) (threads := k27GenThreads)
    (signals := []) (floats := none) (slot := {}) hb) K27FullDrf.k27PhaseCounter
  exact h1.trans hinit

private theorem k27StepSpecs_startWarp0 (fuel : Nat) (plan : Ops.FillPlan) (env : Dist.Launch Unit)
    (hb : UnifiedLaunch.launchBody (outerOf k27P') (bodyOf k27P') = .ok (k27Allocs, k27Code))
    (j : Nat) (hj : j < 32) :
    (bindLaunch k27GenThreads
      (sharedExchangeRewrittenLaunchAt 0 fuel plan env (σZero 42) k27GenThreads
        (outerOf k27P') (bodyOf k27P') [] none {})).start (.thread cta1 0 j) =
      some (.ok (K27FullStart.k27InitCursor j)) := by
  have hth : k27GenThreads (.thread cta1 0 j) = some (k27GenArgs j) := by
    rw [← k27GenArgs_threadAgent j hj]; exact k27GenThreads_eq j hj
  rw [bindLaunch_start k27GenThreads _ hth]
  have hwa : Nested.withAllocs k27Allocs k27GenThreads (.thread cta1 0 j) =
      some (Nested.entry k27Allocs (k27GenArgs j)) := by
    rw [← k27GenArgs_threadAgent j hj]
    exact Nested.withAllocs_entry (k27GenThreads_eq j hj)
  have hst : (sharedExchangeRewrittenLaunchAt 0 fuel plan env (σZero 42) k27GenThreads
      (outerOf k27P') (bodyOf k27P') [] none {}).start (.thread cta1 0 j) =
      some (sharedExchangeStartAt 0 (Nested.entry k27Allocs (k27GenArgs j)) (σZero 42) k27Code [] none) := by
    have hec : UnifiedLaunch.elimContinueL k27Code = .ok k27Code := rfl
    have huc : ThreadReturn.uniformCheck k27Code = .ok () := K27FullStart.k27Code_threadReturn_uniform
    have hag : Agent.thread cta1 0 j = (Nested.entry k27Allocs (k27GenArgs j)).threadAgent := by
      rw [Nested.entry_agent, k27GenArgs_threadAgent j hj]
    simp only [sharedExchangeRewrittenLaunchAt, hb, sharedExchangeLaunchAt,
      CursorWhile.threadLaunchAt, Nested.threadLaunchAt, Unroll.threadLaunchLib,
      Nested.threadLaunch, Scale.threadLaunch, hec, huc, hwa, Option.map_some]
    rw [if_pos hag]
  rw [hst, Option.map_some]
  exact congrArg some (K27FullStart.k27_sharedExchangeStartAt_eq j hj (σZero 42) rfl)

private theorem k27StepSpecs_startOther (fuel : Nat) (plan : Ops.FillPlan) (env : Dist.Launch Unit)
    (hb : UnifiedLaunch.launchBody (outerOf k27P') (bodyOf k27P') = .ok (k27Allocs, k27Code))
    (a : Agent) (ha : ∀ j < 32, a ≠ .thread cta1 0 j) :
    (bindLaunch k27GenThreads
      (sharedExchangeRewrittenLaunchAt 0 fuel plan env (σZero 42) k27GenThreads
        (outerOf k27P') (bodyOf k27P') [] none {})).start a = none := by
  have hnone : k27GenThreads a = none := by
    cases a with
    | thread c w t =>
      cases w with
      | zero =>
        simp only [k27GenThreads]
        split
        · rename_i hc
          exact absurd (by rw [hc.1]) (ha t hc.2)
        · rfl
      | succ _ => rfl
    | _ => rfl
  have hwa : Nested.withAllocs k27Allocs k27GenThreads a = none := by
    cases k27Allocs <;> simp [Nested.withAllocs, hnone]
  have hec : UnifiedLaunch.elimContinueL k27Code = .ok k27Code := rfl
  have huc : ThreadReturn.uniformCheck k27Code = .ok () := K27FullStart.k27Code_threadReturn_uniform
  simp only [bindLaunch, sharedExchangeRewrittenLaunchAt, hb, sharedExchangeLaunchAt,
    CursorWhile.threadLaunchAt, Nested.threadLaunchAt, Unroll.threadLaunchLib,
    Nested.threadLaunch, Scale.threadLaunch, hec, huc, hwa, Option.map_none]

private noncomputable def k27StepSpecs_of_fields (fuel : Nat) (plan : Ops.FillPlan)
    (l : Dist.Launch (Except String Cursor))
    (hprog : ∀ j (hj : j < 32), l.program (.thread cta1 0 j) =
      programWithPhase {} (K27FullA.k27Worker j) (k27GenArgs j).signalRegion fuel
        (Ops.threadLibraryAt (k27GenArgs j).worker.mode (k27GenArgs j).worker.support
          (k27GenArgs j).worker.rounding plan))
    (hRoster : l.roster K27FullDrf.k27PhaseCounter = some K27FullDrf.k27Warp0Members)
    (hInitCnt : l.initialCount K27FullDrf.k27PhaseCounter = 0)
    (hStartWarp0 : ∀ j < 32, l.start (.thread cta1 0 j) = some (.ok (K27FullStart.k27InitCursor j)))
    (hStartOther : ∀ a, (∀ j < 32, a ≠ .thread cta1 0 j) → l.start a = none) :
    K27FullDrf.K27StepSpecs l := by
  refine
    { initCur := K27FullStart.k27InitCursor
      afterLdCur := K27FullD.k27Lane0AfterLdCursor
      waitCur := K27FullB.k27WaitCursor
      postWaitCur := K27FullB.k27PostWaitCursor
      hCurNe := k27StepSpecs_curNe
      hRoster := hRoster
      hInitCnt := hInitCnt
      hStartWarp0 := hStartWarp0
      hStartOther := hStartOther
      hLane0Init := fun σ => by
        rw [hprog 0 (by decide)]
        obtain ⟨hag, hrun, hr, hw, k, hnext, hk42⟩ :=
          k27_lane0_fullInit_step σ (k27GenArgs 0).signalRegion fuel
            (Ops.threadLibraryAt (k27GenArgs 0).worker.mode (k27GenArgs 0).worker.support
              (k27GenArgs 0).worker.rounding plan)
        refine ⟨hag, ⟨K27FullA.k27PreMem 0 σ, hrun, ?_, ?_, ?_⟩, hr, hw, k, hnext, hk42⟩
        · have hne1 : K27FullDrf.k27SendHeadAddr ≠ ⟨.local cta1 0, ⟨"last_head"⟩, 0⟩ := by
            intro h; have := congrArg Addr.space h; simp [K27FullDrf.k27SendHeadAddr] at this
          have hne2 : K27FullDrf.k27SendHeadAddr ≠ ⟨.local cta1 0, ⟨"#warp_occurrence"⟩, 0⟩ := by
            intro h; have := congrArg Addr.space h; simp [K27FullDrf.k27SendHeadAddr] at this
          simp [K27FullA.k27PreMem, DistState.putCell, Function.update, hne1, hne2]
        · have hne : (⟨.local cta1 0, ⟨"#warp_occurrence"⟩, 0⟩ : Addr) ≠ ⟨.local cta1 0, ⟨"last_head"⟩, 0⟩ := by
            intro h; have := congrArg (fun a => a.region.name) h; simp at this
          simp [K27FullA.k27PreMem, DistState.putCell, Function.update, hne]
        · intro p hp
          have hne1 : p ≠ ⟨.local cta1 0, ⟨"last_head"⟩, 0⟩ := fun h => hp (by rw [h])
          have hne2 : p ≠ ⟨.local cta1 0, ⟨"#warp_occurrence"⟩, 0⟩ := fun h => hp (by rw [h])
          simp [K27FullA.k27PreMem, DistState.putCell, Function.update, hne1, hne2]
      hLane0AfterLd := fun σ hocc => by
        rw [hprog 0 (by decide)]
        obtain ⟨hrun, hr, hw, hexW, hnext⟩ :=
          K27FullC.k27_lane0_afterLd_step σ (k27GenArgs 0).signalRegion fuel
            (Ops.threadLibraryAt (k27GenArgs 0).worker.mode (k27GenArgs 0).worker.support
              (k27GenArgs 0).worker.rounding plan) hocc
        refine ⟨K27FullC.k27Worker_agent 0 (by decide),
          ⟨K27FullC.k27Lane0AfterLdMem σ, hrun, ?_, ?_, ?_, ?_, ?_⟩, hr, hw, hexW, hnext⟩
        · have hne1 : K27FullDrf.k27SendHeadAddr ≠ K27FullC.k27ExAddr 0 :=
            (K27FullDrf.k27ExAddr_ne_sendHead 0).symm
          have hne2 : K27FullDrf.k27SendHeadAddr ≠ ⟨.local cta1 0, ⟨"expected_head"⟩, 0⟩ := by
            intro h; have := congrArg Addr.space h; simp [K27FullDrf.k27SendHeadAddr] at this
          have hne3 : K27FullDrf.k27SendHeadAddr ≠ ⟨.local cta1 0, ⟨"current_head"⟩, 0⟩ := by
            intro h; have := congrArg Addr.space h; simp [K27FullDrf.k27SendHeadAddr] at this
          simp [K27FullC.k27Lane0AfterLdMem, DistState.putCell, Function.update, hne1, hne2, hne3]
        · have hne1 : (⟨.local cta1 0, ⟨"#warp_occurrence"⟩, 0⟩ : Addr) ≠ K27FullC.k27ExAddr 0 := by
            intro h; exact K27FullDrf.k27ExAddr_space_ne_local 0 0 (congrArg Addr.space h).symm
          have hne2 : (⟨.local cta1 0, ⟨"#warp_occurrence"⟩, 0⟩ : Addr) ≠ ⟨.local cta1 0, ⟨"expected_head"⟩, 0⟩ := by
            intro h; have := congrArg (fun a => a.region.name) h; simp at this
          have hne3 : (⟨.local cta1 0, ⟨"#warp_occurrence"⟩, 0⟩ : Addr) ≠ ⟨.local cta1 0, ⟨"current_head"⟩, 0⟩ := by
            intro h; have := congrArg (fun a => a.region.name) h; simp at this
          simpa [K27FullC.k27Lane0AfterLdMem, DistState.putCell, Function.update, hne1, hne2, hne3] using hocc
        · have hne1 : (⟨.local cta1 0, ⟨"current_head"⟩, 0⟩ : Addr) ≠ K27FullC.k27ExAddr 0 := by
            intro h; exact K27FullDrf.k27ExAddr_space_ne_local 0 0 (congrArg Addr.space h).symm
          have hne2 : (⟨.local cta1 0, ⟨"current_head"⟩, 0⟩ : Addr) ≠ ⟨.local cta1 0, ⟨"expected_head"⟩, 0⟩ := by
            intro h; have := congrArg (fun a => a.region.name) h; simp at this
          simp [K27FullC.k27Lane0AfterLdMem, DistState.putCell, Function.update, hne1, hne2]
        · simp [K27FullC.k27Lane0AfterLdMem, K27FullDrf.k27ExAddr, K27FullC.k27ExAddr,
            DistState.putCell, Function.update]
        · intro p hp hex
          have hne1 : p ≠ K27FullC.k27ExAddr 0 := hex
          have hne2 : p ≠ ⟨.local cta1 0, ⟨"expected_head"⟩, 0⟩ := fun h => hp (by rw [h])
          have hne3 : p ≠ ⟨.local cta1 0, ⟨"current_head"⟩, 0⟩ := fun h => hp (by rw [h])
          simp [K27FullC.k27Lane0AfterLdMem, DistState.putCell, Function.update, hne1, hne2, hne3]
      hLaneGe1Init := fun j hj hj0 σ => by
        rw [hprog j hj]
        obtain ⟨hag, hrun, hr, hw, hnext⟩ :=
          k27_laneGe1_fullInit_step j hj hj0 σ (k27GenArgs j).signalRegion fuel
            (Ops.threadLibraryAt (k27GenArgs j).worker.mode (k27GenArgs j).worker.support
              (k27GenArgs j).worker.rounding plan)
        refine ⟨hag, ⟨K27FullC.k27LaneGe1AfterInitMem j σ, hrun, ?_, ?_, ?_, ?_⟩, hr, hw, hnext⟩
        · have hne1 : K27FullDrf.k27SendHeadAddr ≠ K27FullC.k27ExAddr j :=
            (K27FullDrf.k27ExAddr_ne_sendHead j).symm
          have hne2 : K27FullDrf.k27SendHeadAddr ≠ ⟨.local cta1 j, ⟨"expected_head"⟩, 0⟩ := by
            intro h; have := congrArg Addr.space h; simp [K27FullDrf.k27SendHeadAddr] at this
          have hne3 : K27FullDrf.k27SendHeadAddr ≠ ⟨.local cta1 j, ⟨"current_head"⟩, 0⟩ := by
            intro h; have := congrArg Addr.space h; simp [K27FullDrf.k27SendHeadAddr] at this
          have hne4 : K27FullDrf.k27SendHeadAddr ≠ ⟨.local cta1 j, ⟨"last_head"⟩, 0⟩ := by
            intro h; have := congrArg Addr.space h; simp [K27FullDrf.k27SendHeadAddr] at this
          have hne5 : K27FullDrf.k27SendHeadAddr ≠ ⟨.local cta1 j, ⟨"#warp_occurrence"⟩, 0⟩ := by
            intro h; have := congrArg Addr.space h; simp [K27FullDrf.k27SendHeadAddr] at this
          simp [K27FullC.k27LaneGe1AfterInitMem, K27FullC.k27PreMem, DistState.putCell, Function.update,
            hne1, hne2, hne3, hne4, hne5]
        · have hne1 : (⟨.local cta1 j, ⟨"#warp_occurrence"⟩, 0⟩ : Addr) ≠ K27FullC.k27ExAddr j := by
            intro h; exact K27FullDrf.k27ExAddr_space_ne_local j j (congrArg Addr.space h).symm
          have hne2 : (⟨.local cta1 j, ⟨"#warp_occurrence"⟩, 0⟩ : Addr) ≠ ⟨.local cta1 j, ⟨"expected_head"⟩, 0⟩ := by
            intro h; have := congrArg (fun a => a.region.name) h; simp at this
          have hne3 : (⟨.local cta1 j, ⟨"#warp_occurrence"⟩, 0⟩ : Addr) ≠ ⟨.local cta1 j, ⟨"current_head"⟩, 0⟩ := by
            intro h; have := congrArg (fun a => a.region.name) h; simp at this
          have hne4 : (⟨.local cta1 j, ⟨"#warp_occurrence"⟩, 0⟩ : Addr) ≠ ⟨.local cta1 j, ⟨"last_head"⟩, 0⟩ := by
            intro h; have := congrArg (fun a => a.region.name) h; simp at this
          simp [K27FullC.k27LaneGe1AfterInitMem, K27FullC.k27PreMem, DistState.putCell, Function.update,
            hne1, hne2, hne3, hne4]
        · have hne1 : (⟨.local cta1 j, ⟨"current_head"⟩, 0⟩ : Addr) ≠ K27FullC.k27ExAddr j := by
            intro h; exact K27FullDrf.k27ExAddr_space_ne_local j j (congrArg Addr.space h).symm
          have hne2 : (⟨.local cta1 j, ⟨"current_head"⟩, 0⟩ : Addr) ≠ ⟨.local cta1 j, ⟨"expected_head"⟩, 0⟩ := by
            intro h; have := congrArg (fun a => a.region.name) h; simp at this
          simp [K27FullC.k27LaneGe1AfterInitMem, DistState.putCell, Function.update, hne1, hne2]
        · intro p hp hex
          have hne1 : p ≠ K27FullC.k27ExAddr j := hex
          have hne2 : p ≠ ⟨.local cta1 j, ⟨"expected_head"⟩, 0⟩ := fun h => hp (by rw [h])
          have hne3 : p ≠ ⟨.local cta1 j, ⟨"current_head"⟩, 0⟩ := fun h => hp (by rw [h])
          have hne4 : p ≠ ⟨.local cta1 j, ⟨"last_head"⟩, 0⟩ := fun h => hp (by rw [h])
          have hne5 : p ≠ ⟨.local cta1 j, ⟨"#warp_occurrence"⟩, 0⟩ := fun h => hp (by rw [h])
          simp [K27FullC.k27LaneGe1AfterInitMem, K27FullC.k27PreMem, DistState.putCell, Function.update,
            hne1, hne2, hne3, hne4, hne5]
      hLaneWait := fun j hj σ => by
        rw [hprog j hj]
        obtain ⟨hrun, hr, hw, hnext⟩ :=
          K27FullB.k27_lane_wait_step j hj σ (k27GenArgs j).signalRegion fuel
            (Ops.threadLibraryAt (k27GenArgs j).worker.mode (k27GenArgs j).worker.support
              (k27GenArgs j).worker.rounding plan)
        exact ⟨K27FullC.k27Worker_agent j hj, hrun, hr, hw, hnext⟩
      hLanePostWait := fun j hj σ hex hocc hch => by
        rw [hprog j hj]
        obtain ⟨hrun, hr, _, hw, hnext⟩ :=
          K27FullB.k27_lane_postWait_step j hj σ (k27GenArgs j).signalRegion fuel
            (Ops.threadLibraryAt (k27GenArgs j).worker.mode (k27GenArgs j).worker.support
              (k27GenArgs j).worker.rounding plan) hex hocc hch
        refine ⟨K27FullC.k27Worker_agent j hj, ⟨_, hrun, ?_, ?_⟩, hr, hw, hnext⟩
        · simp [DistState.putCell, Function.update]
        · intro p hp
          have hne1 : p ≠ ⟨.local cta1 j, ⟨"last_head"⟩, 0⟩ := fun h => hp (by rw [h])
          have hne2 : p ≠ ⟨.local cta1 j, ⟨"#warp_occurrence"⟩, 0⟩ := fun h => hp (by rw [h])
          simp [DistState.putCell, Function.update, hne1, hne2] }

private noncomputable def k27StepSpecs (fuel : Nat) (plan : Ops.FillPlan) (env : Dist.Launch Unit)
    (hb : UnifiedLaunch.launchBody (outerOf k27P') (bodyOf k27P') = .ok (k27Allocs, k27Code))
    (hrost : env.roster (WarpSyncCut.phaseObject [] cta1 0) = some k27Warp0Members)
    (hinit : env.initialCount (WarpSyncCut.phaseObject [] cta1 0) = 0) :
    let σInit : DistState := σZero 42
    let l := bindLaunch k27GenThreads
      (sharedExchangeRewrittenLaunchAt 0 fuel plan env σInit k27GenThreads
        (outerOf k27P') (bodyOf k27P') [] none {})
    K27FullDrf.K27StepSpecs l :=
  k27StepSpecs_of_fields fuel plan _
    (k27StepSpecs_prog fuel plan env hb)
    (k27StepSpecs_roster fuel plan env hb hrost)
    (k27StepSpecs_initCnt fuel plan env hb hinit)
    (k27StepSpecs_startWarp0 fuel plan env hb)
    (k27StepSpecs_startOther fuel plan env hb)

/-- **Full generated-start 69-step `Dist.Run l (l.initial σInit)` + `Dist.HB` + literal
`¬ Dist.DataRace` on `bindLaunch k27GenThreads (sharedExchangeRewrittenLaunchAt ...)`:**
Starts directly from `l.initial (σZero 42)` (no hand-built `s₀`, no `mkBWalkCursorAt`) under the
`#guard`-checked `hb : UnifiedLaunch.launchBody (outerOf k27P') (bodyOf k27P') = .ok (k27Allocs, k27Code)`
premise (per `DL-160` item (3)) and the warp-0 roster / initial-count premises on `env`:
1. Steps 1–3: lane 0 runs from its generated kernel-top start cursor through `T.ld` on `send_head[0, 0] = 42`
   and writes `42` to `sharedExchangeAddr cta1 1 occurrenceBound 0 0 0 0` at history index `2`.
2. Steps 4–34: lanes `1..31` run from their generated kernel-top start cursors to `T.sync_warp()`.
3. Steps 35–66: all 32 warp-0 lanes fire `WarpSyncCut.half [] cta1 0 0` (`bump`).
4. Steps 67–69: lane 1 reaches `T.sync_warp()` (`waitSeg`), fires `Dist.Fire.wait` (`32 ≥ 32`), and
   executes the post-barrier read at history index `68`, delivering `42` into lane 1's `last_head[0]`
   and finishing. -/
theorem k27_m1_generatedLaunch_distRun_hb_and_no_dataRace (fuel : Nat) (plan : Ops.FillPlan)
    (env : Dist.Launch Unit)
    (hb : UnifiedLaunch.launchBody (outerOf k27P') (bodyOf k27P') = .ok (k27Allocs, k27Code))
    (hrost : env.roster (WarpSyncCut.phaseObject [] cta1 0) = some k27Warp0Members)
    (hinit : env.initialCount (WarpSyncCut.phaseObject [] cta1 0) = 0) :
    let σInit : DistState := σZero 42
    let l := bindLaunch k27GenThreads
      (sharedExchangeRewrittenLaunchAt 0 fuel plan env σInit k27GenThreads
        (outerOf k27P') (bodyOf k27P') [] none {})
    let sched : Dist.Schedule :=
      [.agent (.thread cta1 0 0), .agent (.thread cta1 0 0), .agent (.thread cta1 0 0)] ++
      ((List.range 31).map (fun k => Choice.agent (.thread cta1 0 (k + 1))) ++
       ((List.range 32).map (fun j => Choice.agent (.thread cta1 0 j)) ++
        [.agent (.thread cta1 0 1), .agent (.thread cta1 0 1), .agent (.thread cta1 0 1)]))
    ∃ final : Dist.Config (Except String Cursor),
      Dist.Run l (l.initial σInit) sched final ∧
      (final.mem.cell ⟨.local cta1 1, ⟨"last_head"⟩, 0⟩).readAs .int = some 42 ∧
      Dist.HB l final.history (sharedExchangeAddr cta1 1 WarpShuffle.occurrenceBound 0 0 0 0) 2 68 ∧
      ¬ Dist.DataRace l final.history := by
  intro σInit l sched
  let hS := k27StepSpecs fuel plan env hb hrost hinit
  have hEx0Read : ∀ σ,
      (σ.cell (K27FullDrf.k27ExAddr 0)).readAs .int = some 42 →
      (σ.cell ⟨.local cta1 1, ⟨"#warp_occurrence"⟩, 0⟩).readAs .int = some 0 →
      (σ.cell ⟨.local cta1 1, ⟨"current_head"⟩, 0⟩).readAs .int = some (-1) →
      K27FullDrf.k27ExAddr 0 ∈ ((l.program (.thread cta1 0 1)).segment (.ok (hS.postWaitCur 1))).reads σ := by
    intro σ hex hocc hch
    have hth : k27GenThreads (k27GenArgs 1).threadAgent = some (k27GenArgs 1) := k27GenThreads_eq 1 (by decide)
    have hp1 := sharedExchangeRewrittenLaunchAt_program (ℓ := 0) (fuel := fuel) (plan := plan)
      (env := env) (σ := σInit) (signals := []) (floats := none) (slot := {}) hb hth
    rw [k27GenArgs_threadAgent 1 (by decide)] at hp1
    have hprog1 : l.program (.thread cta1 0 1) =
        programWithPhase {} (K27FullB.k27Worker 1) (k27GenArgs 1).signalRegion fuel
          (Ops.threadLibraryAt (k27GenArgs 1).worker.mode (k27GenArgs 1).worker.support
            (k27GenArgs 1).worker.rounding plan) := by
      simpa [l, bindLaunch_program] using hp1
    rw [hprog1]
    exact (K27FullB.k27_lane_postWait_step 1 (by decide) σ (k27GenArgs 1).signalRegion fuel
      (Ops.threadLibraryAt (k27GenArgs 1).worker.mode (k27GenArgs 1).worker.support
        (k27GenArgs 1).worker.rounding plan) hex hocc hch).2.2.1
  exact K27FullDrf.k27_full_run_from_steps hS σInit (by simp [σInit, σZero, K27FullDrf.k27SendHeadAddr]) hEx0Read

/-- **Literal `Dist.DRF l (σZero 42)` over EVERY finite run from `l.initial (σZero 42)`** on
`l := bindLaunch k27GenThreads (sharedExchangeRewrittenLaunchAt ...)` under the `#guard`-checked
`hb` premise (per `DL-160` item (3)) and the warp-0 roster / initial-count premises on `env`. -/
theorem k27_m1_generatedLaunch_drf (fuel : Nat) (plan : Ops.FillPlan)
    (env : Dist.Launch Unit)
    (hb : UnifiedLaunch.launchBody (outerOf k27P') (bodyOf k27P') = .ok (k27Allocs, k27Code))
    (hrost : env.roster (WarpSyncCut.phaseObject [] cta1 0) = some k27Warp0Members)
    (hinit : env.initialCount (WarpSyncCut.phaseObject [] cta1 0) = 0) :
    let σInit : DistState := σZero 42
    let l := bindLaunch k27GenThreads
      (sharedExchangeRewrittenLaunchAt 0 fuel plan env σInit k27GenThreads
        (outerOf k27P') (bodyOf k27P') [] none {})
    Dist.DRF l σInit :=
  K27FullDrf.k27_drf_from_steps (k27StepSpecs fuel plan env hb hrost hinit) (σZero 42) (by simp [σZero, K27FullDrf.k27SendHeadAddr])

/-- **Concrete K27 `k27RealRosterEnv` launch corollary (full 69-step `l.initial` run):**
instantiates `k27_m1_generatedLaunch_distRun_hb_and_no_dataRace` on `k27RealRosterEnv` (no assumed
roster or initial-count hypothesis; retains the `#guard`-checked `hb` launch-body premise per
`DL-160` item (3)). -/
theorem k27_m1_realRosterLaunch_distRun_hb_and_no_dataRace (fuel : Nat) (plan : Ops.FillPlan)
    (hb : UnifiedLaunch.launchBody (outerOf k27P') (bodyOf k27P') = .ok (k27Allocs, k27Code)) :
    let σInit : DistState := σZero 42
    let l := bindLaunch k27GenThreads
      (sharedExchangeRewrittenLaunchAt 0 fuel plan k27RealRosterEnv σInit k27GenThreads
        (outerOf k27P') (bodyOf k27P') [] none {})
    let sched : Dist.Schedule :=
      [.agent (.thread cta1 0 0), .agent (.thread cta1 0 0), .agent (.thread cta1 0 0)] ++
      ((List.range 31).map (fun k => Choice.agent (.thread cta1 0 (k + 1))) ++
       ((List.range 32).map (fun j => Choice.agent (.thread cta1 0 j)) ++
        [.agent (.thread cta1 0 1), .agent (.thread cta1 0 1), .agent (.thread cta1 0 1)]))
    ∃ final : Dist.Config (Except String Cursor),
      Dist.Run l (l.initial σInit) sched final ∧
      (final.mem.cell ⟨.local cta1 1, ⟨"last_head"⟩, 0⟩).readAs .int = some 42 ∧
      Dist.HB l final.history (sharedExchangeAddr cta1 1 WarpShuffle.occurrenceBound 0 0 0 0) 2 68 ∧
      ¬ Dist.DataRace l final.history :=
  k27_m1_generatedLaunch_distRun_hb_and_no_dataRace fuel plan k27RealRosterEnv hb
    (by simp [k27RealRosterEnv, WarpSyncCut.phaseObject, Primitive.warpPhaseId, k27Warp0Members]) rfl

/-- **Concrete K27 `k27RealRosterEnv` launch corollary (literal `Dist.DRF`):**
instantiates `k27_m1_generatedLaunch_drf` on `k27RealRosterEnv` (no assumed roster or initial-count
hypothesis; retains the `#guard`-checked `hb` launch-body premise per `DL-160` item (3)). -/
theorem k27_m1_realRosterLaunch_drf (fuel : Nat) (plan : Ops.FillPlan)
    (hb : UnifiedLaunch.launchBody (outerOf k27P') (bodyOf k27P') = .ok (k27Allocs, k27Code)) :
    let σInit : DistState := σZero 42
    let l := bindLaunch k27GenThreads
      (sharedExchangeRewrittenLaunchAt 0 fuel plan k27RealRosterEnv σInit k27GenThreads
        (outerOf k27P') (bodyOf k27P') [] none {})
    Dist.DRF l σInit :=
  k27_m1_generatedLaunch_drf fuel plan k27RealRosterEnv hb
    (by simp [k27RealRosterEnv, WarpSyncCut.phaseObject, Primitive.warpPhaseId, k27Warp0Members]) rfl

/-- **Real K28 `DC:285` `while T.warp_any(...)` `rewriteS` `programWithPhase` walk:**
Extracts the actual `DC:285` `while T.warp_any(condvar <= expected_head and expected_head >= 0)`
loop from `CombinePatched.programP1`, runs `WarpShuffleShared.rewriteS 0 0` on it (producing
`while true` with the exact K28 condition, `T.sync_warp()`, exit branch, and loop body), and walks
one round under `programWithPhase` with `condvar = 0, expected_head = 1`.
Removing `syncWarpStmt` from the `while T.warp_any` lowering in `WarpShuffleShared.rewriteS`
(`WarpShuffleShared.lean:362`, Mutation B) turns this theorem **RED**. -/
private def k28Dc285RealLoop : Statement :=
  match collectStmtsS (fun | .whileLoop (.call `T.warp_any _) _ => Bool.true | _ => Bool.false)
      (bodyOf k28P) with
  | s :: _ => s
  | [] => .whileLoop (.boolean Bool.false) []

private def k28Dc285RealCond : Value :=
  .binary .and (.binary .le (.ident `condvar) (.ident `expected_head))
    (.binary .ge (.ident `expected_head) (.integer 0))

private def k28Dc285RealBody : List Statement :=
  match k28Dc285RealLoop with
  | .whileLoop _ body => body
  | _ => []

private def k28Dc285GeneratedStmts : List Statement :=
  ((rewriteS 0 0 k28Dc285RealLoop).run 0).1

-- Pin that `k28Dc285RealLoop` is the unique `while T.warp_any(...)` loop in `CombinePatched.programP1`
-- and carries K28's real `DC:285` condition `condvar <= expected_head and expected_head >= 0`.
#guard (collectStmtsS (fun | .whileLoop (.call `T.warp_any _) _ => Bool.true | _ => Bool.false)
    (bodyOf k28P)).length == 1
#guard match k28Dc285RealLoop with
  | .whileLoop (.call `T.warp_any [.pos c]) (_ :: _) => c == k28Dc285RealCond
  | _ => Bool.false

theorem k28_dc285_rewriteS_programWithPhase :
    let w := mkPhaseWorker 768 0 0
    let p0 := mkBWalkCursor 768 2 0 [(`condvar, .integer 0), (`expected_head, .integer 1)]
      k28Dc285GeneratedStmts
    let σ0 := (σZero 0).putCell ⟨.local cta0 0, ⟨"#warp_occurrence"⟩, 0⟩ (VeriTile.Triton.MemCell.of .int 0)
    let f1 : Expr.Frame := { p0.frame σ0 with
      memory := σ0.putCell (sharedExchangeAddr cta0 2 WarpShuffle.occurrenceBound 0 0 0 0)
        (VeriTile.Triton.MemCell.of .int (Int32.ofInt 1).toInt) }
    match k28Dc285GeneratedStmts with
    | [loopStmt@(.whileLoop (.boolean Bool.true) (_ :: _ :: tailRound))] =>
      (walkWithPhase {} w emptyLayout 1 p0).run (p0.frame σ0) =
        .ok (f1, syncWarpStmt :: (tailRound ++ [loopStmt])) ∧
      (programWithPhase {} w emptyLayout 1).next (.ok p0) σ0 =
        .emitGroup ⟨.thread cta0 0 0, WarpSyncCut.half [] cta0 0 0, .noValue⟩ []
          (fun _ => .ok ((Cursor.start f1 (tailRound ++ [loopStmt]) []).warpBarrierNext syncWarpStmt 0))
    | _ => False := by
  intro w p0 σ0 f1
  have hgen : k28Dc285GeneratedStmts =
      [.whileLoop (.boolean Bool.true)
        (.assign (cellPlace 0 0 0) (.conditional (.integer 1) k28Dc285RealCond (.integer 0)) ::
         syncWarpStmt ::
         ([.branch (.not (anyCells 0 0)) [WarpShuffle.advance 0, .breakLoop] [],
           WarpShuffle.advance 0] ++ ((rewriteL 0 0 k28Dc285RealBody).run 1).1))] := rfl
  rw [hgen]
  dsimp only
  have hag : w.agent = .thread cta0 0 0 := mkPhaseWorker_agent 768 0 (by decide)
  have hocc : VeriTile.TileLang.Expr.eval (p0.frame σ0) (WarpShuffle.occurrence 0) = .ok (.integer 0) :=
    eval_occurrence_zero_bwalk 768 2 0 [(`condvar, .integer 0), (`expected_head, .integer 1)] _ σ0 (by decide)
      (by simp [σ0, DistState.putCell, Function.update])
  have hluCondvar : (p0.frame σ0).names.lookup `condvar = some (.integer 0) := by
    have h1 : (`condvar == SyncCut.threadsName) = Bool.false := by decide
    have h2 : (`condvar == WarpShuffle.exchangeName) = Bool.false := by decide
    have h3 : (`condvar == WarpShuffle.occurrenceName) = Bool.false := by decide
    simp [p0, mkBWalkCursor, Cursor.start, Cursor.frame, sharedBindings, List.lookup, h1, h2, h3]
  have hluExpHead : (p0.frame σ0).names.lookup `expected_head = some (.integer 1) := by
    have h1 : (`expected_head == SyncCut.threadsName) = Bool.false := by decide
    have h2 : (`expected_head == WarpShuffle.exchangeName) = Bool.false := by decide
    have h3 : (`expected_head == WarpShuffle.occurrenceName) = Bool.false := by decide
    have h4 : (`expected_head == `condvar) = Bool.false := by decide
    simp [p0, mkBWalkCursor, Cursor.start, Cursor.frame, sharedBindings, List.lookup, h1, h2, h3, h4]
  have hrealCond : VeriTile.TileLang.Expr.eval (p0.frame σ0) k28Dc285RealCond = .ok (.boolean Bool.true) := by
    have hc : Expr.eval (p0.frame σ0) (.ident `condvar) = .ok (.integer 0) := by
      rw [Expr.eval]; simp [hluCondvar, Pure.pure, Except.pure]
    have he : Expr.eval (p0.frame σ0) (.ident `expected_head) = .ok (.integer 1) := by
      rw [Expr.eval]; simp [hluExpHead, Pure.pure, Except.pure]
    have h0 := eval_nat_lit_bwalk (p0.frame σ0) 0 (by decide)
    have hle : Expr.eval (p0.frame σ0) (.binary .le (.ident `condvar) (.ident `expected_head)) = .ok (.boolean Bool.true) := by
      rw [Expr.eval]; simp only [hc, he, Bind.bind, Except.bind]
      · decide
      · intro h; cases h
      · intro h; cases h
    have hge : Expr.eval (p0.frame σ0) (.binary .ge (.ident `expected_head) (.integer 0)) = .ok (.boolean Bool.true) := by
      rw [Expr.eval]; simp only [he, h0, Bind.bind, Except.bind]
      · decide
      · intro h; cases h
      · intro h; cases h
    rw [k28Dc285RealCond, Expr.eval]
    simp only [hle, hge, Bind.bind, Except.bind]
    unfold_private VeriTile.TileLang.DSL.Expr VeriTile.TileLang.Expr.boolean
    simp [Pure.pure, Except.pure]
  have hcond : VeriTile.TileLang.Expr.eval (p0.frame σ0)
      (.conditional (.integer 1) k28Dc285RealCond (.integer 0)) =
      .ok (.integer 1) := by
    have h1 := eval_nat_lit_bwalk (p0.frame σ0) 1 (by decide)
    rw [VeriTile.TileLang.Expr.eval]
    simp only [hrealCond, h1, Bind.bind, Except.bind]
    unfold_private VeriTile.TileLang.DSL.Expr VeriTile.TileLang.Expr.boolean
    simp [↓reduceIte]
  have hstep : (stmtFx w (.assign (cellPlace 0 0 0)
      (.conditional (.integer 1) k28Dc285RealCond (.integer 0)))
      (Ops.libraryAt w.mode w.support w.rounding)).run (p0.frame σ0) = .ok f1 := by
    have h1 := cellPlace_step_eq (f := p0.frame σ0) (c := cta0) (numWarps := 768 / 32)
      (sites := 2) (bound := WarpShuffle.occurrenceBound) (w := 0) (i := 0) (occ := 0) (l := 0)
      (rhs := .conditional (.integer 1) k28Dc285RealCond (.integer 0))
      (z := 1)
      (lookup_exchange_bwalk 768 2 0 _) hocc hcond
      (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)
    simpa [stmtFx] using h1
  let tailRound : List Statement :=
    [.branch (.not (anyCells 0 0)) [WarpShuffle.advance 0, .breakLoop] [],
     WarpShuffle.advance 0] ++ ((rewriteL 0 0 k28Dc285RealBody).run 1).1
  let loopStmt := Statement.whileLoop (.boolean Bool.true)
    (.assign (cellPlace 0 0 0) (.conditional (.integer 1) k28Dc285RealCond (.integer 0)) ::
      syncWarpStmt :: tailRound)
  have hres : (Cursor.start f1 (tailRound ++ [loopStmt] ++ []) p0.signals).resolveWarpBarrier
      [] syncWarpStmt w.agent =
      .ok (.emitGroup ⟨.thread cta0 0 0, WarpSyncCut.half [] cta0 0 0, .noValue⟩ []
        (fun _ => .ok ((Cursor.start f1 (tailRound ++ [loopStmt] ++ []) []).warpBarrierNext syncWarpStmt 0))) := by
    rw [hag]
    exact Cursor.resolveWarpBarrier_spec []
      (Cursor.start f1 (tailRound ++ [loopStmt] ++ []) []) syncWarpStmt (c := cta0) (w := 0) (t := 0)
      (threads := 768) (k := 0)
      (by simp [f1, p0, mkBWalkCursor, Cursor.start, Cursor.frame, WarpSyncCut.threadsOf])
      (by simp [f1, p0, mkBWalkCursor, Cursor.start, Cursor.frame, WarpSyncCut.phaseOf, sharedBindings, List.lookup]; decide)
      (by decide) (by decide)
  have hmain := programWithPhase_walk_while_true_assign_sync_warp (slot := {}) (ctx := w)
    (layout := emptyLayout) (fuel := 0) (lib := Ops.libraryAt w.mode w.support w.rounding)
    (p := p0) (dst := cellPlace 0 0 0)
    (val := .conditional (.integer 1) k28Dc285RealCond (.integer 0))
    (S := tailRound) (ss := []) (σ := σ0) (f₁ := f1) rfl rfl
    (by simpa [p0, mkBWalkCursor, Cursor.start, tailRound] using hgen)
    (by simp [p0, mkBWalkCursor, Cursor.start, Unroll.stop, Cursor.site, Unroll.unitHead?])
    (by simp [p0, mkBWalkCursor, Cursor.start, CursorWhile.hasStopOrCtrl, Macro.anyNestedList,
      Macro.anyNested, Unroll.stop, Cursor.site, Unroll.unitHead?, CursorWhile.isLoopCtrl])
    hstep hres
  simpa [List.append_nil, tailRound, loopStmt] using hmain

/-! ## 4. Axiom audit -/

#axiomsClean WarpShuffleShared.sharedExchangeAddr_inj
#axiomsClean WarpShuffleShared.sharedExchangeRegion_select
#axiomsClean WarpShuffleShared.cellPlace_subscripts
#axiomsClean WarpShuffleShared.cellPlace_step_eq
#axiomsClean WarpShuffleShared.cell_eval_eq
#axiomsClean WarpShuffleShared.cellPlace_step_frame
#axiomsClean WarpShuffleShared.sharedExchange_write_write_race_free
#axiomsClean WarpShuffleShared.sharedExchange_write_commute
#axiomsClean WarpShuffleShared.sharedExchange_occurrence_disjoint
#axiomsClean WarpShuffleShared.sharedBindings_scoped
#axiomsClean WarpShuffleShared.bindThreadsIfMissing_scoped
#axiomsClean WarpShuffleShared.generatedStart_none
#axiomsClean WarpShuffleShared.exitAtWithPhase_regionsIn
#axiomsClean WarpShuffleShared.cutInWithPhase_memory
#axiomsClean WarpShuffleShared.walkWithPhase_sound
#axiomsClean WarpShuffleShared.programWithPhase_sound
#axiomsClean WarpShuffleShared.programWithPhase_next_determine
#axiomsClean WarpShuffleShared.sharedExchangeLaunchAt_program
#axiomsClean WarpShuffleShared.sharedExchangeLaunchAt_footprints
#axiomsClean WarpShuffleShared.sharedExchangeRewrittenLaunchAt_program
#axiomsClean WarpShuffleShared.sharedExchangeRewrittenLaunchAt_roster
#axiomsClean WarpShuffleShared.sharedExchangeRewrittenLaunchAt_initialCount
#axiomsClean WarpShuffleShared.sharedExchangeRewrittenLaunchAt_symm
#axiomsClean WarpShuffleShared.programWithPhase_segment_run_of_walk
#axiomsClean WarpShuffleShared.programWithPhase_segment_sync_warp_empty
#axiomsClean WarpShuffleShared.programWithPhase_segment_assign_sync_warp_footprints
#axiomsClean WarpShuffleShared.sharedExchangeRewrittenLaunchAt_footprints
#axiomsClean WarpShuffleShared.programWithPhase_next_sync_warp
#axiomsClean WarpShuffleShared.programWithPhase_walk_assign_sync_warp
#axiomsClean WarpShuffleShared.programWithPhase_next_unit_sync_warp
#axiomsClean WarpShuffleShared.programWithPhase_next_nested_unit_sync_warp
#axiomsClean WarpShuffleShared.programWithPhase_walk_while_true_assign_sync_warp
#axiomsClean WarpShuffleShared.programWithPhase_next_finish_of_walk
#axiomsClean WarpShuffleShared.sharedExchange_modePairs
#axiomsClean WarpShuffleShared.sharedExchange_write_read_hb
#axiomsClean WarpShuffleShared.sharedExchange_write_read_not_dataRace_witness
#axiomsClean WarpShuffleShared.sharedExchange_single_round_no_dataRace
#axiomsClean WarpShuffleShared.sharedExchange_barrier_blocks_before_quorum
#axiomsClean VeriTile.Tests.TileScaleWarpShuffleShared.exitAtWithPhase_propagates_warpPhase
#axiomsClean VeriTile.Tests.TileScaleWarpShuffleShared.k27_sharedExchange_footprints
#axiomsClean VeriTile.Tests.TileScaleWarpShuffleShared.k27_dc62_programWithPhase_nested_bump_and_wait
#axiomsClean VeriTile.Tests.TileScaleWarpShuffleShared.k27_dc62_programWithPhase_lane0_write_and_bump
#axiomsClean VeriTile.Tests.TileScaleWarpShuffleShared.k27_dc62_programWithPhase_lane1_read_and_finish
#axiomsClean VeriTile.Tests.TileScaleWarpShuffleShared.k23_dd106_programWithPhase_unit_bump_and_wait
#axiomsClean VeriTile.Tests.TileScaleWarpShuffleShared.k25_k26_programWithPhase_write_bump_wait
#axiomsClean VeriTile.Tests.TileScaleWarpShuffleShared.k28_dc285_programWithPhase_while_write_bump
#axiomsClean VeriTile.Tests.TileScaleWarpShuffleShared.k28_dc297_programWithPhase_nested_bump_and_wait
#axiomsClean VeriTile.Tests.TileScaleWarpShuffleShared.k27_sharedExchange_write_write_race_free
#axiomsClean VeriTile.Tests.TileScaleWarpShuffleShared.k27_m1_warpSync_blocks_before_quorum
#axiomsClean VeriTile.Tests.TileScaleWarpShuffleShared.k27_m1_write_read_hb_on_warp_history
#axiomsClean VeriTile.Tests.TileScaleWarpShuffleShared.k27_m1_warp0_bumps_dist_run
#axiomsClean VeriTile.Tests.TileScaleWarpShuffleShared.k27_dc62_rewriteSite_programWithPhase
#axiomsClean VeriTile.Tests.TileScaleWarpShuffleShared.k27_m1_generatedLaunch_distRun_hb_and_no_dataRace
#axiomsClean VeriTile.Tests.TileScaleWarpShuffleShared.k27_m1_realRosterLaunch_distRun_hb_and_no_dataRace
#axiomsClean VeriTile.Tests.TileScaleWarpShuffleShared.k27_m1_generatedLaunch_drf
#axiomsClean VeriTile.Tests.TileScaleWarpShuffleShared.k27_m1_realRosterLaunch_drf
#axiomsClean VeriTile.Tests.TileScaleWarpShuffleShared.k28_dc285_rewriteS_programWithPhase

end VeriTile.Tests.TileScaleWarpShuffleShared
