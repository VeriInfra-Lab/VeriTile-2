import VeriTile.TileLang.Scale.WarpShuffleShared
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

/-- **Generated K27 `sharedExchangeRewrittenLaunchAt` 36-step `Dist.Run` + `Dist.HB` + literal
`¬ Dist.DataRace`:**
Instantiates `l := sharedExchangeRewrittenLaunchAt 0 fuel plan env σInit k27GenThreads (outerOf k27P')
(bodyOf k27P') [] none {}` directly on `k27P'` with the warp-0 roster and initial-count premises named
explicitly on `env`:
1. Step 1 (`Dist.step.segment` on `l.program (.thread cta1 0 0)`): lane 0 runs its generated K27
   `DC:62` pre-barrier write (`#warp_exchange[0,0,#warp_occurrence[0],0] = current_head[0]`),
   depositing `42` into `sharedExchangeAddr cta1 1 occurrenceBound 0 0 0 0`.
2. Steps 2–33 (`Dist.step.fire` × 32 on `l`): all 32 warp-0 lanes fire `WarpSyncCut.half [] cta1 0 0`.
3. Step 34 (`Dist.step.segment` on `l.program (.thread cta1 0 1)`): lane 1 reaches `T.sync_warp()`
   (`phase = 1`, empty segment) and awaits `WarpSyncCut.half [] cta1 0 1` (`wait .ge 32`).
4. Step 35 (`Dist.step.fire` with `Dist.Fire.wait` on `l`): quorum `32 ≥ 32` enables lane 1's wait.
5. Step 36 (`Dist.step.segment` on `l.program (.thread cta1 0 1)`): lane 1 executes the full post-barrier
   `for j` body (`head = #warp_exchange[0,0,#warp_occurrence[0],j%32]; #warp_occurrence[0] += 1;
   if head < 0 ... else last_head[0] = head`), delivering `42` into lane 1's `last_head[0]` in
   `final.mem` and finishing.
Concludes: (a) `Dist.Run l s₀ sched final`, (b) `final.mem` holds `42` in lane 1's `last_head[0]`,
(c) `Dist.HB l final.history (sharedExchangeAddr cta1 1 occurrenceBound 0 0 0 0) 0 35`, and
(d) literal **`¬ Dist.DataRace l final.history`**. -/
theorem k27_m1_generatedLaunch_distRun_hb_and_no_dataRace (fuel : Nat) (plan : Ops.FillPlan)
    (env : Dist.Launch Unit) {allocs : Option (List Allocation)} {code : List Statement}
    (hb : UnifiedLaunch.launchBody (outerOf k27P') (bodyOf k27P') = .ok (allocs, code))
    (hrost : env.roster (WarpSyncCut.phaseObject [] cta1 0) = some k27Warp0Members)
    (hinit : env.initialCount (WarpSyncCut.phaseObject [] cta1 0) = 0) :
    let σInit : DistState :=
      (((σZero 0).putCell ⟨.local cta1 0, ⟨"current_head"⟩, 0⟩ (VeriTile.Triton.MemCell.of .int 42)).putCell
        ⟨.local cta1 0, ⟨"#warp_occurrence"⟩, 0⟩ (VeriTile.Triton.MemCell.of .int 0)).putCell
        ⟨.local cta1 1, ⟨"#warp_occurrence"⟩, 0⟩ (VeriTile.Triton.MemCell.of .int 0)
    let l := sharedExchangeRewrittenLaunchAt 0 fuel plan env σInit k27GenThreads
      (outerOf k27P') (bodyOf k27P') [] none {}
    let chReg0 : Expr.Region := ⟨⟨.local cta1 0, ⟨"current_head"⟩, 0⟩, Expr.denseAxes [1], .int, Bool.false⟩
    let lhReg1 : Expr.Region := ⟨⟨.local cta1 1, ⟨"last_head"⟩, 0⟩, Expr.denseAxes [1], .int, Bool.false⟩
    let p0 := mkBWalkCursorAt cta1 128 1 0 [(`current_head, .region chReg0), (`j, .integer 0)] (k27Dc62ForJBody 0)
    let p1PostStmts := (k27Dc62ForJBody 1).drop 2
    let p1Base := mkBWalkCursorAt cta1 128 1 1 [(`last_head, .region lhReg1), (`j, .integer 0)]
      (syncWarpStmt :: p1PostStmts)
    let p1AtWait : Cursor := { p1Base with names := (WarpSyncCut.phaseName, .integer 1) :: p1Base.names }
    let sched : Dist.Schedule :=
      .agent (.thread cta1 0 0) ::
      ((List.range 32).map (fun j => Choice.agent (.thread cta1 0 j)) ++
       [.agent (.thread cta1 0 1), .agent (.thread cta1 0 1), .agent (.thread cta1 0 1)])
    ∃ (s₀ final : Dist.Config (Except String Cursor)),
      s₀.mem = σInit ∧
      s₀.history = [] ∧
      s₀.pc (.thread cta1 0 0) = some (.ready (.ok p0)) ∧
      Dist.Run l s₀ sched final ∧
      (final.mem.cell ⟨.local cta1 1, ⟨"last_head"⟩, 0⟩).readAs .int = some 42 ∧
      Dist.HB l final.history (sharedExchangeAddr cta1 1 WarpShuffle.occurrenceBound 0 0 0 0) 0 35 ∧
      ¬ Dist.DataRace l final.history := by
  intro σInit l chReg0 lhReg1 p0 p1PostStmts p1Base p1AtWait sched
  let exAddr := sharedExchangeAddr cta1 1 WarpShuffle.occurrenceBound 0 0 0 0
  let w0 := (Nested.entry allocs (k27GenArgs 0)).worker
  let w1 := (Nested.entry allocs (k27GenArgs 1)).worker
  let lay0 := (k27GenArgs 0).signalRegion
  let lay1 := (k27GenArgs 1).signalRegion
  let lib0 := Ops.threadLibraryAt (k27GenArgs 0).worker.mode (k27GenArgs 0).worker.support
    (k27GenArgs 0).worker.rounding plan
  let lib1 := Ops.threadLibraryAt (k27GenArgs 1).worker.mode (k27GenArgs 1).worker.support
    (k27GenArgs 1).worker.rounding plan
  have hprog0 : l.program (.thread cta1 0 0) = programWithPhase {} w0 lay0 fuel lib0 := by
    have h := sharedExchangeRewrittenLaunchAt_program (ℓ := 0) (fuel := fuel) (plan := plan)
      (env := env) (σ := σInit) (threads := k27GenThreads) (outer := outerOf k27P')
      (body := bodyOf k27P') (signals := []) (floats := none) (slot := {})
      hb (k27GenThreads_eq 0 (by decide))
    simpa [l, w0, lay0, lib0, k27GenArgs_threadAgent 0 (by decide)] using h
  have hprog1 : l.program (.thread cta1 0 1) = programWithPhase {} w1 lay1 fuel lib1 := by
    have h := sharedExchangeRewrittenLaunchAt_program (ℓ := 0) (fuel := fuel) (plan := plan)
      (env := env) (σ := σInit) (threads := k27GenThreads) (outer := outerOf k27P')
      (body := bodyOf k27P') (signals := []) (floats := none) (slot := {})
      hb (k27GenThreads_eq 1 (by decide))
    simpa [l, w1, lay1, lib1, k27GenArgs_threadAgent 1 (by decide)] using h
  have hag0 : w0.agent = .thread cta1 0 0 := k27GenEntry_worker_agent allocs 0 (by decide)
  have hag1 : w1.agent = .thread cta1 0 1 := k27GenEntry_worker_agent allocs 1 (by decide)
  have hrostL : l.roster (WarpSyncCut.phaseObject [] cta1 0) = some k27Warp0Members := by
    rw [sharedExchangeRewrittenLaunchAt_roster hb]; exact hrost
  have hinitL : l.initialCount (WarpSyncCut.phaseObject [] cta1 0) = 0 := by
    rw [sharedExchangeRewrittenLaunchAt_initialCount hb]; exact hinit
  -- Step 1: lane 0 writes `42` into `exAddr` and emits bump `k = 0`.
  let σ1 : DistState := σInit.putCell exAddr (VeriTile.Triton.MemCell.of .int (Int32.ofInt 42).toInt)
  let f01 : Expr.Frame := { p0.frame σInit with memory := σ1 }
  let rest0 := (k27Dc62ForJBody 0).drop 2
  have hgen0 : k27Dc62ForJBody 0 =
      Statement.assign (cellPlace 0 0 0) (.index `current_head [.atIndex (.integer 0)]) ::
        syncWarpStmt :: rest0 := rfl
  have hocc0 : VeriTile.TileLang.Expr.eval (p0.frame σInit) (WarpShuffle.occurrence 0) = .ok (.integer 0) :=
    eval_occurrence_zero_bwalkAt cta1 128 1 0 [(`current_head, .region chReg0), (`j, .integer 0)] _ σInit
      (by decide) (by
        have hne : (⟨.local cta1 0, ⟨"#warp_occurrence"⟩, 0⟩ : Addr) ≠ ⟨.local cta1 1, ⟨"#warp_occurrence"⟩, 0⟩ := by decide
        simp [σInit, DistState.putCell, Function.update, hne])
  have hrhs0 : VeriTile.TileLang.Expr.eval (p0.frame σInit)
      (.index `current_head [.atIndex (.integer 0)]) = .ok (.integer 42) := by
    have hlu : (p0.frame σInit).names.lookup `current_head = some (.region chReg0) := by
      have h1 : (`current_head == SyncCut.threadsName) = Bool.false := by decide
      have h2 : (`current_head == WarpShuffle.exchangeName) = Bool.false := by decide
      have h3 : (`current_head == WarpShuffle.occurrenceName) = Bool.false := by decide
      simp [p0, mkBWalkCursorAt, Cursor.start, Cursor.frame, sharedBindings, List.lookup, h1, h2, h3]
    have hcell : (σInit.cell ⟨.local cta1 0, ⟨"current_head"⟩, 0⟩).readAs .int = some 42 := by
      have hne1 : (⟨.local cta1 0, ⟨"current_head"⟩, 0⟩ : Addr) ≠ ⟨.local cta1 1, ⟨"#warp_occurrence"⟩, 0⟩ := by decide
      have hne2 : (⟨.local cta1 0, ⟨"current_head"⟩, 0⟩ : Addr) ≠ ⟨.local cta1 0, ⟨"#warp_occurrence"⟩, 0⟩ := by decide
      simp [σInit, DistState.putCell, Function.update, hne1, hne2]
    simpa using eval_region1_zero (p0.frame σInit) `current_head ⟨.local cta1 0, ⟨"current_head"⟩, 0⟩ 1 42
      (by decide) hlu hcell
  have hstep0 : (stmtFx w0 (.assign (cellPlace 0 0 0) (.index `current_head [.atIndex (.integer 0)])) lib0).run
      (p0.frame σInit) = .ok f01 := by
    have h1 := cellPlace_step_eq (f := p0.frame σInit) (c := cta1) (numWarps := 128 / 32)
      (sites := 1) (bound := WarpShuffle.occurrenceBound) (w := 0) (i := 0) (occ := 0) (l := 0)
      (rhs := .index `current_head [.atIndex (.integer 0)]) (z := 42)
      (lookup_exchange_bwalkAt cta1 128 1 0 _) hocc0 hrhs0
      (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)
    simpa [stmtFx, f01, σ1, exAddr] using h1
  let k0Cont : List (Option VeriTile.Triton.MemCell) → Except String Cursor :=
    fun _ => .ok ((Cursor.start f01 rest0 []).warpBarrierNext syncWarpStmt 0)
  have hres0 : (Cursor.start f01 rest0 p0.signals).resolveWarpBarrier [] syncWarpStmt w0.agent =
      .ok (.emitGroup ⟨.thread cta1 0 0, WarpSyncCut.half [] cta1 0 0, .noValue⟩ [] k0Cont) := by
    rw [hag0]
    exact Cursor.resolveWarpBarrier_spec [] _ syncWarpStmt (c := cta1) (w := 0) (t := 0)
      (threads := 128) (k := 0)
      (by simp [f01, p0, mkBWalkCursorAt, Cursor.start, Cursor.frame, WarpSyncCut.threadsOf])
      (by simp [f01, p0, mkBWalkCursorAt, Cursor.start, Cursor.frame, WarpSyncCut.phaseOf, sharedBindings, List.lookup]; decide)
      (by decide) (by decide)
  have hstop0 : Unroll.stop p0.signals (.assign (cellPlace 0 0 0) (.index `current_head [.atIndex (.integer 0)])) = Bool.false := by
    simp [p0, mkBWalkCursorAt, Cursor.start, Unroll.stop, Cursor.site, Unroll.unitHead?]
  have hctrl0 : CursorWhile.hasStopOrCtrl p0.signals [.assign (cellPlace 0 0 0) (.index `current_head [.atIndex (.integer 0)])] = Bool.false := by
    simp [p0, mkBWalkCursorAt, Cursor.start, CursorWhile.hasStopOrCtrl, Macro.anyNestedList,
      Macro.anyNested, Unroll.stop, Cursor.site, Unroll.unitHead?, CursorWhile.isLoopCtrl]
  have ⟨hwalk0, hnext0⟩ := programWithPhase_walk_assign_sync_warp (slot := {}) (ctx := w0)
    (layout := lay0) (fuel := fuel) (lib := lib0) (p := p0)
    (dst := cellPlace 0 0 0) (val := .index `current_head [.atIndex (.integer 0)])
    (ss := rest0) (σ := σInit) (f₁ := f01) rfl rfl
    (by simpa [p0, mkBWalkCursorAt, Cursor.start] using hgen0) hstop0 hctrl0 hstep0 hres0
  have ⟨hreads0Eq, hwrites0Eq⟩ := programWithPhase_segment_assign_sync_warp_footprints (slot := {})
    (ctx := w0) (layout := lay0) (fuel := fuel) (lib := lib0) (p := p0)
    (dst := cellPlace 0 0 0) (val := .index `current_head [.atIndex (.integer 0)])
    (ss := rest0) (σ := σInit) (f₁ := f01) rfl
    (by simpa [p0, mkBWalkCursorAt, Cursor.start] using hgen0) hstop0 hctrl0 hstep0
  have hacc0 : ∀ p ∈ ((programWithPhase {} w0 lay0 fuel lib0).segment (.ok p0)).reads σInit ∪
      ((programWithPhase {} w0 lay0 fuel lib0).segment (.ok p0)).writes σInit,
      p.space = .local cta1 0 ∨ p = exAddr := by
    intro p hp
    rw [hreads0Eq, hwrites0Eq] at hp
    simp only [stmtFx, stepFx, Expr.stepReads, Expr.stepWrites, Set.mem_union] at hp
    have hchCell : Expr.indexCell (p0.frame σInit) `current_head [.atIndex (.integer 0)] =
        {⟨.local cta1 0, ⟨"current_head"⟩, 0⟩} := by
      have hlu : (p0.frame σInit).names.lookup `current_head = some (.region chReg0) := by
        have h1 : (`current_head == SyncCut.threadsName) = Bool.false := by decide
        have h2 : (`current_head == WarpShuffle.exchangeName) = Bool.false := by decide
        have h3 : (`current_head == WarpShuffle.occurrenceName) = Bool.false := by decide
        simp [p0, mkBWalkCursorAt, Cursor.start, Cursor.frame, sharedBindings, List.lookup, h1, h2, h3]
      have hsub : Expr.subscripts (p0.frame σInit) [.atIndex (.integer 0)] = .ok [.point 0] := by
        have h0 := eval_nat_lit_bwalk (p0.frame σInit) 0 (by decide)
        simp only [Expr.subscripts, h0, Bind.bind, Except.bind, Pure.pure, Except.pure]; rfl
      exact indexCell_subset_singleton hlu hsub (region1_select_zero _ 1 (by decide))
    have hoccCell : Expr.indexCell (p0.frame σInit) WarpShuffle.occurrenceName [.atIndex (.integer 0)] =
        {⟨.local cta1 0, ⟨"#warp_occurrence"⟩, 0⟩} := by
      have hsub : Expr.subscripts (p0.frame σInit) [.atIndex (.integer 0)] = .ok [.point 0] := by
        have h0 := eval_nat_lit_bwalk (p0.frame σInit) 0 (by decide)
        simp only [Expr.subscripts, h0, Bind.bind, Except.bind, Pure.pure, Except.pure]; rfl
      exact indexCell_subset_singleton (lookup_occurrence_bwalkAt cta1 128 1 0 _) hsub
        (region1_select_zero _ 1 (by decide))
    have hexCell : Expr.indexCell (p0.frame σInit) WarpShuffle.exchangeName
        [.atIndex (.integer 0), .atIndex (.integer 0), .atIndex (WarpShuffle.occurrence 0), .atIndex (.integer 0)] =
        {exAddr} := by
      have hsub := cellPlace_subscripts (f := p0.frame σInit) (w := 0) (i := 0) (occ := 0) (l := 0)
        (by decide) (by decide) (by decide) hocc0
      have hsel := sharedExchangeRegion_select cta1 (128 / 32) 1 WarpShuffle.occurrenceBound 0 0 0 0
        (by decide) (by decide) (by decide) (by decide)
      exact indexCell_subset_singleton (lookup_exchange_bwalkAt cta1 128 1 0 _) hsub hsel
    rcases hp with hr | hw
    · simp only [cellPlace, WarpShuffle.occurrence, Expr.evalReads, Expr.indexReads, hchCell, hoccCell,
        Set.empty_union, Set.union_empty, Set.mem_union, Set.mem_singleton_iff] at hr
      rcases hr with rfl | rfl <;> exact Or.inl rfl
    · simp only [cellPlace, hexCell, Set.mem_singleton_iff] at hw
      exact Or.inr hw
  -- Construct initial config `s₀`: lane 0 ready at `p0`, lanes 1..31 waiting at bump `k = 0`
  -- (with lane 1's bump continuation `fun _ => .ok p1AtWait`).
  let kBump : Nat → List (Option VeriTile.Triton.MemCell) → Except String Cursor :=
    fun j => if j = 0 then k0Cont else fun _ => .ok p1AtWait
  let pc0 : Agent → Option (Dist.Cursor (Except String Cursor)) := fun a =>
    match a with
    | .thread c 0 j =>
      if c = cta1 then
        if j = 0 then some (.ready (.ok p0))
        else if j < 32 then some (.waiting ⟨.thread cta1 0 j, WarpSyncCut.half [] cta1 0 0, .noValue⟩ [] (kBump j))
        else none
      else none
    | _ => none
  let s₀ : Dist.Config (Except String Cursor) := ⟨⟨σInit, [], []⟩, pc0⟩
  let r0 := ((programWithPhase {} w0 lay0 fuel lib0).segment (.ok p0)).reads σInit
  let w0Set := ((programWithPhase {} w0 lay0 fuel lib0).segment (.ok p0)).writes σInit
  let xw : Occurrence := .segment (.thread cta1 0 0) r0 w0Set
  have hstep1 : Dist.step l s₀ (.agent (.thread cta1 0 0))
      { s₀ with
        mem := σ1
        history := [xw]
        pc := Function.update pc0 (.thread cta1 0 0)
          (some (.waiting ⟨.thread cta1 0 0, WarpSyncCut.half [] cta1 0 0, .noValue⟩ [] k0Cont)) } := by
    have hst := Dist.step.segment (l := l) (s := s₀) (a := .thread cta1 0 0) (pc := .ok p0)
      (seg := (programWithPhase {} w0 lay0 fuel lib0).segment (.ok p0)) (mem := σ1)
      (by simp [s₀, pc0])
      (by rw [hprog0])
      (by simp [programWithPhase, Fx.segment, hag0])
      (fun p hp => ⟨accessibleAt_local_or_shared l.symm cta1 0 p
        ((hacc0 p hp).imp id (fun hEq => by simp [hEq, exAddr, sharedExchangeAddr])),
        by
          rintro ⟨t, hlt, _⟩
          have h0 : t.pending s₀.trace = 0 := pending_eq_zero_of_no_initiate t _ (by simp [s₀, Machine.trace])
          omega⟩)
      (programWithPhase_segment_run_of_walk hwalk0)
    simpa [s₀, hprog0, hnext0, Next.cursor, xw, r0, w0Set] using hst
  let s1 : Dist.Config (Except String Cursor) :=
    { s₀ with
      mem := σ1
      history := [xw]
      pc := Function.update pc0 (.thread cta1 0 0)
        (some (.waiting ⟨.thread cta1 0 0, WarpSyncCut.half [] cta1 0 0, .noValue⟩ [] k0Cont)) }
  -- Steps 2..33: all 32 warp-0 lanes fire their `WarpSyncCut` release bumps on `l`.
  have hpcBumps : ∀ j ∈ List.range 32,
      s1.pc (.thread cta1 0 j) =
        some (.waiting ⟨.thread cta1 0 j, WarpSyncCut.half [] cta1 0 0, .noValue⟩ [] (kBump j)) := by
    intro j hj
    have hj32 : j < 32 := List.mem_range.mp hj
    by_cases hj0 : j = 0
    · subst hj0; simp [s1, Function.update, kBump]
    · have hne : Agent.thread cta1 0 j ≠ .thread cta1 0 0 := by intro h; injection h; omega
      simp [s1, Function.update, hne, pc0, hj0, hj32]
  obtain ⟨pc33, hrunBumps, _, hdoneBumps⟩ :=
    k27_m1_warp0_bumps_dist_run l kBump (List.range 32) s1 List.nodup_range rfl hpcBumps
  let s33 : Dist.Config (Except String Cursor) :=
    { s1 with history := [xw] ++ (List.range 32).map k27Warp0Bump, pc := pc33 }
  -- Step 34: lane 1 runs empty pre-wait segment at `p1AtWait` (`phase = 1`) and awaits `wait .ge 32`.
  let p1PostWait : Cursor := (Cursor.start (p1AtWait.frame σ1) p1PostStmts []).warpBarrierNext syncWarpStmt 1
  have hres1 : (Cursor.start (p1AtWait.frame σ1) p1PostStmts p1AtWait.signals).resolveWarpBarrier
      [] syncWarpStmt w1.agent =
      .ok (.emitGroup ⟨.thread cta1 0 1, WarpSyncCut.half [] cta1 0 1, .noValue⟩ []
        (fun _ => .ok p1PostWait)) := by
    rw [hag1]
    exact Cursor.resolveWarpBarrier_spec [] _ syncWarpStmt (c := cta1) (w := 0) (t := 1)
      (threads := 128) (k := 1)
      (by
        have hnep : (SyncCut.threadsName == WarpSyncCut.phaseName) = Bool.false := by decide
        simp [p1AtWait, p1Base, mkBWalkCursorAt, Cursor.start, Cursor.frame, WarpSyncCut.threadsOf,
          List.lookup, hnep])
      (by simp [p1AtWait, p1Base, mkBWalkCursorAt, Cursor.start, Cursor.frame, WarpSyncCut.phaseOf])
      (by decide) (by decide)
  have ⟨hrunPre, hreadsPre, hwritesPre⟩ := programWithPhase_segment_sync_warp_empty
    (slot := {}) (ctx := w1) (layout := lay1) (fuel := fuel) (lib := lib1)
    (p := p1AtWait) (ss := p1PostStmts) (σ := σ1) rfl rfl rfl hres1
  have hnextPre := programWithPhase_next_sync_warp (slot := {}) (ctx := w1) (layout := lay1)
    (fuel := fuel) (lib := lib1) (p := p1AtWait) (ss := p1PostStmts) (σ := σ1) rfl rfl rfl hres1
  let xpre : Occurrence := .segment (.thread cta1 0 1) ∅ ∅
  have hpc33_1 : s33.pc (.thread cta1 0 1) = some (.ready (.ok p1AtWait)) := by
    simpa [s33, kBump] using hdoneBumps 1 (List.mem_range.mpr (by decide))
  have hstep34 : Dist.step l s33 (.agent (.thread cta1 0 1))
      { s33 with
        history := s33.history ++ [xpre]
        pc := Function.update pc33 (.thread cta1 0 1)
          (some (.waiting ⟨.thread cta1 0 1, WarpSyncCut.half [] cta1 0 1, .noValue⟩ [] (fun _ => .ok p1PostWait))) } := by
    have hst := Dist.step.segment (l := l) (s := s33) (a := .thread cta1 0 1) (pc := .ok p1AtWait)
      (seg := (programWithPhase {} w1 lay1 fuel lib1).segment (.ok p1AtWait)) (mem := σ1)
      hpc33_1 (by rw [hprog1]) (by simp [programWithPhase, Fx.segment, hag1])
      (fun p hp => by simp [s33, s1, hreadsPre, hwritesPre] at hp)
      hrunPre
    simpa [s33, s1, hprog1, hnextPre, Next.cursor, hreadsPre, hwritesPre, xpre] using hst
  let s34 : Dist.Config (Except String Cursor) :=
    { s33 with
      history := s33.history ++ [xpre]
      pc := Function.update pc33 (.thread cta1 0 1)
        (some (.waiting ⟨.thread cta1 0 1, WarpSyncCut.half [] cta1 0 1, .noValue⟩ [] (fun _ => .ok p1PostWait))) }
  -- Step 35: `Dist.Fire.wait` fires on lane 1 because `Counter.value = 32 ≥ 32`!
  have hcount34 : Counter.value l.initialCount s34.trace (WarpSyncCut.phaseObject [] cta1 0) = 32 := by
    have htr : s34.trace = ([xw] ++ (List.range 32).map k27Warp0Bump ++ [xpre]).filterMap Occurrence.event? := rfl
    have hev : (([xw] ++ (List.range 32).map k27Warp0Bump ++ [xpre]).filterMap Occurrence.event?) =
        (List.range 32).map (fun j => (.thread cta1 0 j, WarpSyncCut.half [] cta1 0 0)) := by
      simp [List.filterMap_append, List.filterMap_map, xw, xpre, k27Warp0Bump, Occurrence.event?]
    rw [htr, hev]
    simp only [Counter.value, hinitL]
    decide
  have hfireWait : Dist.FireGroup l (.thread cta1 0 1) s34.toMachine
      [⟨.thread cta1 0 1, WarpSyncCut.half [] cta1 0 1, .noValue⟩]
      ⟨σ1, s34.history ++ [k27Warp0Wait 1], []⟩ [none] := by
    refine Dist.FireGroup.cons ?_ ?_ ?_ ?_ (Dist.FireGroup.nil _)
    · intro _ _ _ hm; simp [WarpSyncCut.half, Event.accesses, WarpSyncCut.phaseObject] at hm
    · intro _ _ _ hm; simp [WarpSyncCut.half, Event.accesses, WarpSyncCut.phaseObject] at hm
    · intro hpf
      rcases hpf with ⟨old, hold, _⟩ | ⟨⟨_, _, hEq⟩, _⟩
      · cases hold
      · simp [WarpSyncCut.half, WarpSyncCut.phaseObject] at hEq
    · have hread : s34.toMachine.count? l.initialCount (WarpSyncCut.phaseObject [] cta1 0) = some 32 := by
        simp [Machine.count?, WarpSyncCut.phaseObject, ← hcount34]
      have hfw := Dist.Fire.wait (l := l) (s := s34.toMachine) (.thread cta1 0 1)
        (WarpSyncCut.phaseObject [] cta1 0) .ge 32 (.atomic .cta .acquire) 32 hread (Nat.le_refl 32)
      simpa [WarpSyncCut.half, WarpSyncCut.phaseObject, WarpSyncCut.width] using hfw
  have hstep35 : Dist.step l s34 (.agent (.thread cta1 0 1))
      { s34 with
        history := s34.history ++ [k27Warp0Wait 1]
        pc := Function.update s34.pc (.thread cta1 0 1) (some (.ready (.ok p1PostWait))) } := by
    have hst := Dist.step.fire (l := l) (s := s34) (a := .thread cta1 0 1)
      (k := fun _ => .ok p1PostWait)
      (by simp [s34, Function.update])
      (fun x hx => by simp only [List.mem_singleton] at hx; subst hx; rfl)
      hfireWait
    simpa [s34] using hst
  let s35 : Dist.Config (Except String Cursor) :=
    { s34 with
      history := s34.history ++ [k27Warp0Wait 1]
      pc := Function.update s34.pc (.thread cta1 0 1) (some (.ready (.ok p1PostWait))) }
  -- Step 36: lane 1 reads `42` from `exAddr` into `head`, increments `#warp_occurrence[0]`, takes the
  -- `else` arm of `if head < 0`, writes `42` into `last_head[0]`, and finishes!
  let sHead : Statement := .assign (.variable `head) (cell 0 0 (.binary .mod (.ident `j) (.integer 32)))
  let sAdv : Statement := WarpShuffle.advance 0
  have htodoPost : p1PostWait.todo = [sHead, sAdv, k27Dc62PostIf] := rfl
  let f1a : Expr.Frame := { p1PostWait.frame σ1 with names := (`head, .integer 42) :: (p1PostWait.frame σ1).names }
  let σAfterOcc : DistState := σ1.putCell ⟨.local cta1 1, ⟨"#warp_occurrence"⟩, 0⟩
    (VeriTile.Triton.MemCell.of .int (Int32.ofInt 1).toInt)
  let f1b : Expr.Frame := { f1a with memory := σAfterOcc }
  let σFinal : DistState := σAfterOcc.putCell ⟨.local cta1 1, ⟨"last_head"⟩, 0⟩
    (VeriTile.Triton.MemCell.of .int (Int32.ofInt 42).toInt)
  let f1Final : Expr.Frame := { f1b with memory := σFinal }
  have hluEx1 : (p1PostWait.frame σ1).names.lookup WarpShuffle.exchangeName =
      some (.region (sharedExchangeRegion cta1 (128 / 32) 1 WarpShuffle.occurrenceBound)) := by
    have hnep : (WarpShuffle.exchangeName == WarpSyncCut.phaseName) = Bool.false := by decide
    have hnet : (WarpShuffle.exchangeName == SyncCut.threadsName) = Bool.false := by decide
    simp [p1PostWait, Cursor.warpBarrierNext, Cursor.start, Cursor.frame, p1AtWait, p1Base,
      mkBWalkCursorAt, sharedBindings, List.lookup, hnep, hnet]
  have hluOcc1 : (p1PostWait.frame σ1).names.lookup WarpShuffle.occurrenceName =
      some (.region ⟨⟨.local cta1 1, ⟨"#warp_occurrence"⟩, 0⟩, Expr.denseAxes [1], .int, Bool.false⟩) := by
    have hnep : (WarpShuffle.occurrenceName == WarpSyncCut.phaseName) = Bool.false := by decide
    have hnet : (WarpShuffle.occurrenceName == SyncCut.threadsName) = Bool.false := by decide
    have hnex : (WarpShuffle.occurrenceName == WarpShuffle.exchangeName) = Bool.false := by decide
    simp [p1PostWait, Cursor.warpBarrierNext, Cursor.start, Cursor.frame, p1AtWait, p1Base,
      mkBWalkCursorAt, sharedBindings, List.lookup, hnep, hnet, hnex]
  have hluLH1 : (p1PostWait.frame σ1).names.lookup `last_head = some (.region lhReg1) := by
    have h1 : (`last_head == WarpSyncCut.phaseName) = Bool.false := by decide
    have h2 : (`last_head == SyncCut.threadsName) = Bool.false := by decide
    have h3 : (`last_head == WarpShuffle.exchangeName) = Bool.false := by decide
    have h4 : (`last_head == WarpShuffle.occurrenceName) = Bool.false := by decide
    simp [p1PostWait, Cursor.warpBarrierNext, Cursor.start, Cursor.frame, p1AtWait, p1Base,
      mkBWalkCursorAt, sharedBindings, List.lookup, h1, h2, h3, h4]
  have hluJ1 : (p1PostWait.frame σ1).names.lookup `j = some (.integer 0) := by
    have h1 : (`j == WarpSyncCut.phaseName) = Bool.false := by decide
    have h2 : (`j == SyncCut.threadsName) = Bool.false := by decide
    have h3 : (`j == WarpShuffle.exchangeName) = Bool.false := by decide
    have h4 : (`j == WarpShuffle.occurrenceName) = Bool.false := by decide
    have h5 : (`j == `last_head) = Bool.false := by decide
    simp [p1PostWait, Cursor.warpBarrierNext, Cursor.start, Cursor.frame, p1AtWait, p1Base,
      mkBWalkCursorAt, sharedBindings, List.lookup, h1, h2, h3, h4, h5]
  have hocc1 : VeriTile.TileLang.Expr.eval (p1PostWait.frame σ1) (WarpShuffle.occurrence 0) = .ok (.integer 0) := by
    have hcell : (σ1.cell ⟨.local cta1 1, ⟨"#warp_occurrence"⟩, 0⟩).readAs .int = some 0 := by
      have hne : (⟨.local cta1 1, ⟨"#warp_occurrence"⟩, 0⟩ : Addr) ≠ exAddr := by decide
      simp [σ1, σInit, DistState.putCell, Function.update, hne]
    simpa [WarpShuffle.occurrence] using
      eval_region1_zero (p1PostWait.frame σ1) WarpShuffle.occurrenceName
        ⟨.local cta1 1, ⟨"#warp_occurrence"⟩, 0⟩ 1 0 (by decide) hluOcc1 hcell
  have hjMod : VeriTile.TileLang.Expr.eval (p1PostWait.frame σ1) (.binary .mod (.ident `j) (.integer 32)) =
      .ok (.integer 0) := by
    have hj : VeriTile.TileLang.Expr.eval (p1PostWait.frame σ1) (.ident `j) = .ok (.integer 0) := by
      rw [VeriTile.TileLang.Expr.eval]; simp [hluJ1, Pure.pure, Except.pure]
    have h32 := eval_nat_lit_bwalk (p1PostWait.frame σ1) 32 (by decide)
    rw [VeriTile.TileLang.Expr.eval]
    simp only [hj, h32, Bind.bind, Except.bind]
    · decide
    · intro h; cases h
    · intro h; cases h
  have hcellEx1 : VeriTile.TileLang.Expr.eval (p1PostWait.frame σ1)
      (cell 0 0 (.binary .mod (.ident `j) (.integer 32))) = .ok (.integer 42) := by
    have h := cell_eval_eq (f := p1PostWait.frame σ1) (c := cta1) (numWarps := 128 / 32)
      (sites := 1) (bound := WarpShuffle.occurrenceBound) (w := 0) (i := 0) (occ := 0) (l := 0)
      (laneExpr := .binary .mod (.ident `j) (.integer 32)) (z := 42)
      hluEx1 hocc1 hjMod (by simp [Cursor.frame, σ1, DistState.putCell, Function.update, exAddr])
      (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)
    simpa using h
  have hstep36a : (stmtFx w1 sHead lib1).run (p1PostWait.frame σ1) = .ok f1a := by
    have hnotMem : `head ∉ (p1PostWait.frame σ1).fixed := by
      simp [p1PostWait, Cursor.warpBarrierNext, Cursor.start, Cursor.frame, p1AtWait, p1Base,
        mkBWalkCursorAt, sharedBindings]; decide
    have hluHead : (p1PostWait.frame σ1).names.lookup `head = none := by
      have h1 : (`head == WarpSyncCut.phaseName) = Bool.false := by decide
      have h2 : (`head == SyncCut.threadsName) = Bool.false := by decide
      have h3 : (`head == WarpShuffle.exchangeName) = Bool.false := by decide
      have h4 : (`head == WarpShuffle.occurrenceName) = Bool.false := by decide
      have h5 : (`head == `last_head) = Bool.false := by decide
      have h6 : (`head == `j) = Bool.false := by decide
      simp [p1PostWait, Cursor.warpBarrierNext, Cursor.start, Cursor.frame, p1AtWait, p1Base,
        mkBWalkCursorAt, sharedBindings, List.lookup, h1, h2, h3, h4, h5, h6]
    have hcellEx1' : VeriTile.TileLang.Expr.eval (p1PostWait.frame σ1)
        (.index WarpShuffle.exchangeName
          [.atIndex (.integer 0), .atIndex (.integer 0), .atIndex (WarpShuffle.occurrence 0),
           .atIndex (.binary .mod (.ident `j) (.integer 32))]) = .ok (.integer 42) := hcellEx1
    change Expr.step (p1PostWait.frame σ1) sHead = .ok f1a
    simp only [sHead, cell, Expr.step, hcellEx1', Bind.bind, Except.bind]
    unfold_private VeriTile.TileLang.DSL.Expr VeriTile.TileLang.Expr.assign
    simp [hnotMem, hluHead, Pure.pure, Except.pure, Bind.bind, Except.bind, f1a]
  have hstep36b : (stmtFx w1 sAdv lib1).run f1a = .ok f1b := by
    have hneHead : (WarpShuffle.occurrenceName == `head) = Bool.false := by decide
    have hluOccA : f1a.names.lookup WarpShuffle.occurrenceName =
        some (.region ⟨⟨.local cta1 1, ⟨"#warp_occurrence"⟩, 0⟩, Expr.denseAxes [1], .int, Bool.false⟩) := by
      simp [f1a, List.lookup, hneHead, hluOcc1]
    have hoccA : Expr.eval f1a (WarpShuffle.occurrence 0) = .ok (.integer 0) := by
      have hcell : (σ1.cell ⟨.local cta1 1, ⟨"#warp_occurrence"⟩, 0⟩).readAs .int = some 0 := by
        have hne : (⟨.local cta1 1, ⟨"#warp_occurrence"⟩, 0⟩ : Addr) ≠ exAddr := by decide
        simp [σ1, σInit, DistState.putCell, Function.update, hne]
      simpa [WarpShuffle.occurrence] using
        eval_region1_zero f1a WarpShuffle.occurrenceName
          ⟨.local cta1 1, ⟨"#warp_occurrence"⟩, 0⟩ 1 0 (by decide) hluOccA hcell
    have hadd : Expr.eval f1a (.binary .add (WarpShuffle.occurrence 0) (.integer 1)) = .ok (.integer 1) := by
      have h1 := eval_nat_lit_bwalk f1a 1 (by decide)
      rw [Expr.eval]; simp only [hoccA, h1, Bind.bind, Except.bind]
      · decide
      · intro h; cases h
      · intro h; cases h
    have hst := step_region1_zero f1a WarpShuffle.occurrenceName ⟨.local cta1 1, ⟨"#warp_occurrence"⟩, 0⟩
      1 (.binary .add (WarpShuffle.occurrence 0) (.integer 1)) 1 (by decide) hluOccA hadd
    simpa [stmtFx, sAdv, WarpShuffle.advance, stepFx, f1b, σAfterOcc] using hst
  have hcond36c : Expr.eval f1b (.binary .lt (.ident `head) (.integer 0)) = .ok (.boolean Bool.false) := by
    have hhd : Expr.eval f1b (.ident `head) = .ok (.integer 42) := by
      rw [Expr.eval]; simp [f1b, f1a, List.lookup, Pure.pure, Except.pure]
    have h0 := eval_nat_lit_bwalk f1b 0 (by decide)
    rw [Expr.eval]; simp only [hhd, h0, Bind.bind, Except.bind]
    · decide
    · intro h; cases h
    · intro h; cases h
  have hstep36c : (stmtFx w1 k27Dc62PostIf lib1).run f1b = .ok f1Final := by
    have hneHead : (`last_head == `head) = Bool.false := by decide
    have hluLHB : f1b.names.lookup `last_head = some (.region lhReg1) := by
      simp [f1b, f1a, List.lookup, hneHead, hluLH1]
    have hhd : Expr.eval f1b (.ident `head) = .ok (.integer 42) := by
      rw [Expr.eval]; simp [f1b, f1a, List.lookup, Pure.pure, Except.pure]
    have hst := step_region1_zero f1b `last_head ⟨.local cta1 1, ⟨"last_head"⟩, 0⟩ 1 (.ident `head) 42
      (by decide) hluLHB hhd
    simp only [stmtFx, k27Dc62PostIf, Fx.cond, hcond36c, Bind.bind, Except.bind,
      Bool.false_eq_true, ↓reduceIte, stmtsFx, Fx.seq, Fx.ok, stepFx]
    rw [hst]
  have hcutEmpty1 : cutInWithPhase {} w1 lay1 (Nested.resume p1PostWait []) f1Final = .ok .finish := by
    rw [cutInWithPhase]
    simp [Nested.resume, UnifiedLaunch.cutAfterWith, Cursor.rest, p1PostWait, Cursor.warpBarrierNext, Cursor.start]
  have hchkEmpty1 : checkWithPhase {} w1 lay1 p1PostWait [] f1Final = .ok () := by
    simp [checkWithPhase, hcutEmpty1]
  have hs36_1 : Unroll.stop p1PostWait.signals sHead = Bool.false := by
    simp [p1PostWait, Cursor.warpBarrierNext, Cursor.start, sHead, cell, Unroll.stop, Cursor.site, Unroll.unitHead?]
  have hc36_1 : CursorWhile.hasStopOrCtrl p1PostWait.signals [sHead] = Bool.false := by
    simp [p1PostWait, Cursor.warpBarrierNext, Cursor.start, sHead, cell, CursorWhile.hasStopOrCtrl,
      Macro.anyNestedList, Macro.anyNested, Unroll.stop, Cursor.site, Unroll.unitHead?, CursorWhile.isLoopCtrl]
  have hs36_2 : Unroll.stop p1PostWait.signals sAdv = Bool.false := by
    simp [p1PostWait, Cursor.warpBarrierNext, Cursor.start, sAdv, WarpShuffle.advance, Unroll.stop, Cursor.site, Unroll.unitHead?]
  have hc36_2 : CursorWhile.hasStopOrCtrl p1PostWait.signals [sAdv] = Bool.false := by
    simp [p1PostWait, Cursor.warpBarrierNext, Cursor.start, sAdv, WarpShuffle.advance,
      CursorWhile.hasStopOrCtrl, Macro.anyNestedList, Macro.anyNested, Unroll.stop, Cursor.site,
      Unroll.unitHead?, CursorWhile.isLoopCtrl]
  have hs36_3 : Unroll.stop p1PostWait.signals k27Dc62PostIf = Bool.false := by
    simp [p1PostWait, Cursor.warpBarrierNext, Cursor.start, k27Dc62PostIf, Unroll.stop, Cursor.site, Unroll.unitHead?]
  have hc36_3 : CursorWhile.hasStopOrCtrl p1PostWait.signals [k27Dc62PostIf] = Bool.false := by
    simp [p1PostWait, Cursor.warpBarrierNext, Cursor.start, k27Dc62PostIf,
      CursorWhile.hasStopOrCtrl, Macro.anyNestedList, Macro.anyNested, Unroll.stop, Cursor.site,
      Unroll.unitHead?, CursorWhile.isLoopCtrl]
  have hwalk36 : (walkWithPhase {} w1 lay1 fuel p1PostWait lib1).run (p1PostWait.frame σ1) = .ok (f1Final, []) := by
    have hpend : p1PostWait.pending = none := rfl
    have htodo3 : p1PostWait.todo =
        [Statement.assign (.variable `head) (cell 0 0 (.binary .mod (.ident `j) (.integer 32))),
         Statement.assign (.index WarpShuffle.occurrenceName [.atIndex (.integer 0)])
           (.binary .add (WarpShuffle.occurrence 0) (.integer 1)),
         Statement.branch (.binary .lt (.ident `head) (.integer 0))
           [.branch (.binary .eq (.ident `lane_id) (.ident `j))
             [.assign (.index `expected_head [.atIndex (.integer 0)])
               (.binary .sub (.neg (.index `last_head [.atIndex (.integer 0)])) (.integer 1))]
             []]
           [.assign (.index `last_head [.atIndex (.integer 0)]) (.ident `head)]] := rfl
    have hs1' : Unroll.stop p1PostWait.signals
        (Statement.assign (.variable `head) (cell 0 0 (.binary .mod (.ident `j) (.integer 32)))) = Bool.false := hs36_1
    have hc1' : CursorWhile.hasStopOrCtrl p1PostWait.signals
        [Statement.assign (.variable `head) (cell 0 0 (.binary .mod (.ident `j) (.integer 32)))] = Bool.false := hc36_1
    have hs2' : Unroll.stop p1PostWait.signals
        (Statement.assign (.index WarpShuffle.occurrenceName [.atIndex (.integer 0)])
          (.binary .add (WarpShuffle.occurrence 0) (.integer 1))) = Bool.false := hs36_2
    have hc2' : CursorWhile.hasStopOrCtrl p1PostWait.signals
        [Statement.assign (.index WarpShuffle.occurrenceName [.atIndex (.integer 0)])
          (.binary .add (WarpShuffle.occurrence 0) (.integer 1))] = Bool.false := hc36_2
    have hs3' : Unroll.stop p1PostWait.signals
        (Statement.branch (.binary .lt (.ident `head) (.integer 0))
          [.branch (.binary .eq (.ident `lane_id) (.ident `j))
            [.assign (.index `expected_head [.atIndex (.integer 0)])
              (.binary .sub (.neg (.index `last_head [.atIndex (.integer 0)])) (.integer 1))]
            []]
          [.assign (.index `last_head [.atIndex (.integer 0)]) (.ident `head)]) = Bool.false := hs36_3
    have hc3' : CursorWhile.hasStopOrCtrl p1PostWait.signals
        [Statement.branch (.binary .lt (.ident `head) (.integer 0))
          [.branch (.binary .eq (.ident `lane_id) (.ident `j))
            [.assign (.index `expected_head [.atIndex (.integer 0)])
              (.binary .sub (.neg (.index `last_head [.atIndex (.integer 0)])) (.integer 1))]
            []]
          [.assign (.index `last_head [.atIndex (.integer 0)]) (.ident `head)]] = Bool.false := hc36_3
    have hc3y : CursorWhile.hasStopOrCtrl p1PostWait.signals
        [Statement.branch (.binary .eq (.ident `lane_id) (.ident `j))
          [.assign (.index `expected_head [.atIndex (.integer 0)])
            (.binary .sub (.neg (.index `last_head [.atIndex (.integer 0)])) (.integer 1))]
          []] = Bool.false := by
      simp [p1PostWait, Cursor.warpBarrierNext, Cursor.start, CursorWhile.hasStopOrCtrl,
        Macro.anyNestedList, Macro.anyNested, Unroll.stop, Cursor.site, Unroll.unitHead?, CursorWhile.isLoopCtrl]
    have hc3n : CursorWhile.hasStopOrCtrl p1PostWait.signals
        [Statement.assign (.index `last_head [.atIndex (.integer 0)]) (.ident `head)] = Bool.false := by
      simp [p1PostWait, Cursor.warpBarrierNext, Cursor.start, CursorWhile.hasStopOrCtrl,
        Macro.anyNestedList, Macro.anyNested, Unroll.stop, Cursor.site, Unroll.unitHead?, CursorWhile.isLoopCtrl]
    have hst1' : (stmtFx w1 (Statement.assign (.variable `head) (cell 0 0 (.binary .mod (.ident `j) (.integer 32)))) lib1).run
        (p1PostWait.frame σ1) = .ok f1a := hstep36a
    have hst2' : (stmtFx w1 (Statement.assign (.index WarpShuffle.occurrenceName [.atIndex (.integer 0)])
        (.binary .add (WarpShuffle.occurrence 0) (.integer 1))) lib1).run f1a = .ok f1b := hstep36b
    have hst3' : (stmtFx w1 (Statement.branch (.binary .lt (.ident `head) (.integer 0))
        [.branch (.binary .eq (.ident `lane_id) (.ident `j))
          [.assign (.index `expected_head [.atIndex (.integer 0)])
            (.binary .sub (.neg (.index `last_head [.atIndex (.integer 0)])) (.integer 1))]
          []]
        [.assign (.index `last_head [.atIndex (.integer 0)]) (.ident `head)]) lib1).run f1b = .ok f1Final := hstep36c
    simp only [walkWithPhase, hpend, htodo3, LocalWord.writeback, Walk.seq, Fx.ok,
      CursorWhile.walkL, CursorWhile.walkLWith, CursorWhile.walkSWith,
      hs1', hc1', hs2', hc2', hs3', hc3', hc3y, hc3n, Bool.or_self, Bool.false_eq_true, ↓reduceIte,
      bind, Except.bind, hst1', hst2', hst3', Walk.leaf, hchkEmpty1, Functor.map, Except.map]
  have hnext36 := programWithPhase_next_finish_of_walk (slot := {}) (ctx := w1) (layout := lay1)
    (fuel := fuel) (lib := lib1) (p := p1PostWait) (σ := σ1) (f₁ := f1Final) rfl hwalk36
  let r1 := ((programWithPhase {} w1 lay1 fuel lib1).segment (.ok p1PostWait)).reads σ1
  let w1Set := ((programWithPhase {} w1 lay1 fuel lib1).segment (.ok p1PostWait)).writes σ1
  have hacc1 : ∀ p ∈ r1 ∪ w1Set, p.space = .local cta1 1 ∨ p = exAddr := by
    have hpend : p1PostWait.pending = none := rfl
    have hoccCell1 : Expr.indexCell (p1PostWait.frame σ1) WarpShuffle.occurrenceName [.atIndex (.integer 0)] =
        {⟨.local cta1 1, ⟨"#warp_occurrence"⟩, 0⟩} := by
      have hsub : Expr.subscripts (p1PostWait.frame σ1) [.atIndex (.integer 0)] = .ok [.point 0] := by
        have h0 := eval_nat_lit_bwalk (p1PostWait.frame σ1) 0 (by decide)
        simp only [Expr.subscripts, h0, Bind.bind, Except.bind, Pure.pure, Except.pure]; rfl
      exact indexCell_subset_singleton hluOcc1 hsub (region1_select_zero _ 1 (by decide))
    have hoccCellA : Expr.indexCell f1a WarpShuffle.occurrenceName [.atIndex (.integer 0)] =
        {⟨.local cta1 1, ⟨"#warp_occurrence"⟩, 0⟩} := by
      have hneHead : (WarpShuffle.occurrenceName == `head) = Bool.false := by decide
      have hlu : f1a.names.lookup WarpShuffle.occurrenceName =
          some (.region ⟨⟨.local cta1 1, ⟨"#warp_occurrence"⟩, 0⟩, Expr.denseAxes [1], .int, Bool.false⟩) := by
        simp [f1a, List.lookup, hneHead, hluOcc1]
      have hsub : Expr.subscripts f1a [.atIndex (.integer 0)] = .ok [.point 0] := by
        have h0 := eval_nat_lit_bwalk f1a 0 (by decide)
        simp only [Expr.subscripts, h0, Bind.bind, Except.bind, Pure.pure, Except.pure]; rfl
      exact indexCell_subset_singleton hlu hsub (region1_select_zero _ 1 (by decide))
    have hexCell1 : Expr.indexCell (p1PostWait.frame σ1) WarpShuffle.exchangeName
        [.atIndex (.integer 0), .atIndex (.integer 0), .atIndex (WarpShuffle.occurrence 0),
         .atIndex (.binary .mod (.ident `j) (.integer 32))] = {exAddr} := by
      have hsub : Expr.subscripts (p1PostWait.frame σ1)
          [.atIndex (.integer 0), .atIndex (.integer 0), .atIndex (WarpShuffle.occurrence 0),
           .atIndex (.binary .mod (.ident `j) (.integer 32))] =
          .ok [.point 0, .point 0, .point 0, .point 0] := by
        have h0 := eval_nat_lit_bwalk (p1PostWait.frame σ1) 0 (by decide)
        simp only [Expr.subscripts, h0, hocc1, hjMod, Bind.bind, Except.bind, Pure.pure, Except.pure]; rfl
      have hsel := sharedExchangeRegion_select cta1 (128 / 32) 1 WarpShuffle.occurrenceBound 0 0 0 0
        (by decide) (by decide) (by decide) (by decide)
      exact indexCell_subset_singleton hluEx1 hsub hsel
    have hlhCellB : Expr.indexCell f1b `last_head [.atIndex (.integer 0)] =
        {⟨.local cta1 1, ⟨"last_head"⟩, 0⟩} := by
      have hneHead : (`last_head == `head) = Bool.false := by decide
      have hlu : f1b.names.lookup `last_head = some (.region lhReg1) := by
        simp [f1b, f1a, List.lookup, hneHead, hluLH1]
      have hsub : Expr.subscripts f1b [.atIndex (.integer 0)] = .ok [.point 0] := by
        have h0 := eval_nat_lit_bwalk f1b 0 (by decide)
        simp only [Expr.subscripts, h0, Bind.bind, Except.bind, Pure.pure, Except.pure]; rfl
      exact indexCell_subset_singleton hlu hsub (region1_select_zero _ 1 (by decide))
    have htodo3 : p1PostWait.todo =
        [Statement.assign (.variable `head) (cell 0 0 (.binary .mod (.ident `j) (.integer 32))),
         Statement.assign (.index WarpShuffle.occurrenceName [.atIndex (.integer 0)])
           (.binary .add (WarpShuffle.occurrence 0) (.integer 1)),
         Statement.branch (.binary .lt (.ident `head) (.integer 0))
           [.branch (.binary .eq (.ident `lane_id) (.ident `j))
             [.assign (.index `expected_head [.atIndex (.integer 0)])
               (.binary .sub (.neg (.index `last_head [.atIndex (.integer 0)])) (.integer 1))]
             []]
           [.assign (.index `last_head [.atIndex (.integer 0)]) (.ident `head)]] := rfl
    have hs1' : Unroll.stop p1PostWait.signals
        (Statement.assign (.variable `head) (cell 0 0 (.binary .mod (.ident `j) (.integer 32)))) = Bool.false := hs36_1
    have hc1' : CursorWhile.hasStopOrCtrl p1PostWait.signals
        [Statement.assign (.variable `head) (cell 0 0 (.binary .mod (.ident `j) (.integer 32)))] = Bool.false := hc36_1
    have hs2' : Unroll.stop p1PostWait.signals
        (Statement.assign (.index WarpShuffle.occurrenceName [.atIndex (.integer 0)])
          (.binary .add (WarpShuffle.occurrence 0) (.integer 1))) = Bool.false := hs36_2
    have hc2' : CursorWhile.hasStopOrCtrl p1PostWait.signals
        [Statement.assign (.index WarpShuffle.occurrenceName [.atIndex (.integer 0)])
          (.binary .add (WarpShuffle.occurrence 0) (.integer 1))] = Bool.false := hc36_2
    have hs3' : Unroll.stop p1PostWait.signals
        (Statement.branch (.binary .lt (.ident `head) (.integer 0))
          [.branch (.binary .eq (.ident `lane_id) (.ident `j))
            [.assign (.index `expected_head [.atIndex (.integer 0)])
              (.binary .sub (.neg (.index `last_head [.atIndex (.integer 0)])) (.integer 1))]
            []]
          [.assign (.index `last_head [.atIndex (.integer 0)]) (.ident `head)]) = Bool.false := hs36_3
    have hc3' : CursorWhile.hasStopOrCtrl p1PostWait.signals
        [Statement.branch (.binary .lt (.ident `head) (.integer 0))
          [.branch (.binary .eq (.ident `lane_id) (.ident `j))
            [.assign (.index `expected_head [.atIndex (.integer 0)])
              (.binary .sub (.neg (.index `last_head [.atIndex (.integer 0)])) (.integer 1))]
            []]
          [.assign (.index `last_head [.atIndex (.integer 0)]) (.ident `head)]] = Bool.false := hc36_3
    have hc3y : CursorWhile.hasStopOrCtrl p1PostWait.signals
        [Statement.branch (.binary .eq (.ident `lane_id) (.ident `j))
          [.assign (.index `expected_head [.atIndex (.integer 0)])
            (.binary .sub (.neg (.index `last_head [.atIndex (.integer 0)])) (.integer 1))]
          []] = Bool.false := by
      simp [p1PostWait, Cursor.warpBarrierNext, Cursor.start, CursorWhile.hasStopOrCtrl,
        Macro.anyNestedList, Macro.anyNested, Unroll.stop, Cursor.site, Unroll.unitHead?, CursorWhile.isLoopCtrl]
    have hc3n : CursorWhile.hasStopOrCtrl p1PostWait.signals
        [Statement.assign (.index `last_head [.atIndex (.integer 0)]) (.ident `head)] = Bool.false := by
      simp [p1PostWait, Cursor.warpBarrierNext, Cursor.start, CursorWhile.hasStopOrCtrl,
        Macro.anyNestedList, Macro.anyNested, Unroll.stop, Cursor.site, Unroll.unitHead?, CursorWhile.isLoopCtrl]
    have hexCell1' : Expr.indexCell (p1PostWait.frame σ1) WarpShuffle.exchangeName
        [.atIndex (.integer 0), .atIndex (.integer 0),
         .atIndex (.index WarpShuffle.occurrenceName [.atIndex (.integer 0)]),
         .atIndex (.binary .mod (.ident `j) (.integer 32))] = {exAddr} := hexCell1
    have hst1' : (stmtFx w1 (Statement.assign (.variable `head) (cell 0 0 (.binary .mod (.ident `j) (.integer 32)))) lib1).run
        (p1PostWait.frame σ1) = .ok f1a := hstep36a
    have hst2' : (stmtFx w1 (Statement.assign (.index WarpShuffle.occurrenceName [.atIndex (.integer 0)])
        (.binary .add (WarpShuffle.occurrence 0) (.integer 1))) lib1).run f1a = .ok f1b := hstep36b
    have hst3' : (stmtFx w1 (Statement.branch (.binary .lt (.ident `head) (.integer 0))
        [.branch (.binary .eq (.ident `lane_id) (.ident `j))
          [.assign (.index `expected_head [.atIndex (.integer 0)])
            (.binary .sub (.neg (.index `last_head [.atIndex (.integer 0)])) (.integer 1))]
          []]
        [.assign (.index `last_head [.atIndex (.integer 0)]) (.ident `head)]) lib1).run f1b = .ok f1Final := hstep36c
    intro p hp
    rcases hp with hr | hw
    · change p ∈ (walkWithPhase {} w1 lay1 fuel p1PostWait lib1).reads (p1PostWait.frame σ1) at hr
      simp only [walkWithPhase, hpend, htodo3, LocalWord.writeback, Walk.seq, Walk.fx, Fx.seq,
        Fx.ok, Fx.cond, CursorWhile.walkL, CursorWhile.walkLWith, CursorWhile.walkSWith,
        hs1', hc1', hs2', hc2', hs3', hc3', hc3y, hc3n, Bool.or_self, Bool.false_eq_true, ↓reduceIte,
        hst1', hst2', hst3', Walk.leaf, hchkEmpty1, Set.empty_union, Set.union_empty] at hr
      simp only [cell, stmtFx, stepFx, Fx.cond, hcond36c, Bool.false_eq_true, ↓reduceIte,
        stmtsFx, Fx.seq, Fx.ok, Expr.stepReads, Expr.evalReads, Expr.indexReads,
        WarpShuffle.occurrence, hexCell1', hoccCell1, hoccCellA,
        Set.empty_union, Set.union_empty, Set.mem_union, Set.mem_singleton_iff] at hr
      rcases hr with (rfl | rfl) | (rfl | hr')
      · exact Or.inl rfl
      · exact Or.inr rfl
      · exact Or.inl rfl
      · split at hr' <;> cases hr'
    · change p ∈ (walkWithPhase {} w1 lay1 fuel p1PostWait lib1).writes (p1PostWait.frame σ1) at hw
      simp only [walkWithPhase, hpend, htodo3, LocalWord.writeback, Walk.seq, Walk.fx, Fx.seq,
        Fx.ok, Fx.cond, CursorWhile.walkL, CursorWhile.walkLWith, CursorWhile.walkSWith,
        hs1', hc1', hs2', hc2', hs3', hc3', hc3y, hc3n, Bool.or_self, Bool.false_eq_true, ↓reduceIte,
        hst1', hst2', hst3', Walk.leaf, hchkEmpty1, Set.empty_union, Set.union_empty] at hw
      simp only [cell, stmtFx, stepFx, Fx.cond, hcond36c, Bool.false_eq_true, ↓reduceIte,
        stmtsFx, Fx.seq, Fx.ok, Expr.stepWrites, hoccCellA, hlhCellB,
        Set.empty_union, Set.union_empty, Set.mem_union, Set.mem_singleton_iff] at hw
      rcases hw with rfl | (rfl | hw')
      · exact Or.inl rfl
      · exact Or.inl rfl
      · split at hw' <;> cases hw'
  let xr : Occurrence := .segment (.thread cta1 0 1) r1 w1Set
  have hstep36 : Dist.step l s35 (.agent (.thread cta1 0 1))
      { s35 with
        mem := σFinal
        history := s35.history ++ [xr]
        pc := Function.update s35.pc (.thread cta1 0 1) none } := by
    have hst := Dist.step.segment (l := l) (s := s35) (a := .thread cta1 0 1) (pc := .ok p1PostWait)
      (seg := (programWithPhase {} w1 lay1 fuel lib1).segment (.ok p1PostWait)) (mem := σFinal)
      (by simp [s35, Function.update])
      (by rw [hprog1])
      (by simp [programWithPhase, Fx.segment, hag1])
      (fun p hp => ⟨accessibleAt_local_or_shared l.symm cta1 1 p
        ((hacc1 p (by simpa [s35, s34, s33, s1] using hp)).imp id
          (fun hEq => by simp [hEq, exAddr, sharedExchangeAddr])),
        by
          rintro ⟨t, hlt, _⟩
          have hnoInit : ∀ ae ∈ s35.trace, ∀ t', ae.2 ≠ .initiate t' := by
            intro ae hae t'
            have htr : s35.trace = ([xw] ++ (List.range 32).map k27Warp0Bump ++ [xpre, k27Warp0Wait 1]).filterMap
                Occurrence.event? := by simp [s35, s34, s33, Machine.trace, List.append_assoc]
            rw [htr] at hae
            simp only [List.filterMap_append, List.filterMap_cons, List.filterMap_nil, xw, xpre,
              k27Warp0Wait, Occurrence.event?, List.append_nil, List.nil_append, List.mem_append,
              List.mem_singleton] at hae
            rcases hae with hB | rfl
            · obtain ⟨x, hx, hxe⟩ := List.mem_filterMap.mp hB
              obtain ⟨j, _, rfl⟩ := List.mem_map.mp hx
              simp only [k27Warp0Bump, Occurrence.event?, Option.some.injEq] at hxe
              subst hxe; simp [WarpSyncCut.half]
            · simp [WarpSyncCut.half]
          have h0 := pending_eq_zero_of_no_initiate t s35.trace hnoInit
          omega⟩)
      (by simpa [s35, s34, s33, s1] using programWithPhase_segment_run_of_walk hwalk36)
    simpa [s35, s34, s33, s1, hprog1, hnext36, Next.cursor, xr, r1, w1Set] using hst
  let final : Dist.Config (Except String Cursor) :=
    { s35 with
      mem := σFinal
      history := s35.history ++ [xr]
      pc := Function.update s35.pc (.thread cta1 0 1) none }
  have hrunTail : Dist.Run l s33
      [.agent (.thread cta1 0 1), .agent (.thread cta1 0 1), .agent (.thread cta1 0 1)] final :=
    Dist.Run.cons hstep34 (Dist.Run.cons hstep35 (Dist.Run.cons hstep36 (Dist.Run.nil final)))
  have hrunAll : Dist.Run l s₀ sched final := by
    have hrun33 : Dist.Run l s1
        ((List.range 32).map (fun j => Choice.agent (.thread cta1 0 j)) ++
          [.agent (.thread cta1 0 1), .agent (.thread cta1 0 1), .agent (.thread cta1 0 1)]) final :=
      runAppend hrunBumps hrunTail
    exact Dist.Run.cons hstep1 hrun33
  have hhistEq : final.history = xw :: ((List.range 32).map k27Warp0Bump ++ [xpre, k27Warp0Wait 1, xr]) := by
    simp [final, s35, s34, s33, List.append_assoc]
  have hval42 : (final.mem.cell ⟨.local cta1 1, ⟨"last_head"⟩, 0⟩).readAs .int = some 42 := by
    simp [final, σFinal, DistState.putCell, Function.update]
  have hnoRace : ¬ Dist.DataRace l final.history := by
    rw [hhistEq]
    exact sharedExchange_single_round_no_dataRace (l := l) (named := []) (c := cta1)
      (sites := 1) (bound := WarpShuffle.occurrenceBound) (w := 0) (i := 0) (occ := 0)
      (l₀ := 0) (l₁ := 1) (r0 := r0) (w0 := w0Set) (r1 := r1) (w1 := w1Set)
      (by decide) (by decide) (by decide) hrostL hinitL hacc0 hacc1
  have hHB : Dist.HB l final.history exAddr 0 35 := by
    rw [hhistEq]
    have hnodup : k27Warp0Members.Nodup := by decide
    have hlen : k27Warp0Members.length = WarpSyncCut.width := by decide
    have h0 : .thread cta1 0 0 ∈ k27Warp0Members := by decide
    have h1 : .thread cta1 0 1 ∈ k27Warp0Members := by decide
    have htake34 : (xw :: ((List.range 32).map k27Warp0Bump ++ [xpre, k27Warp0Wait 1, xr])).take 34 =
        xw :: ((List.range 32).map k27Warp0Bump ++ [xpre]) := by
      have hlenB : ((List.range 32).map k27Warp0Bump).length = 32 := by simp
      simp [List.take_succ_cons, List.take_append, hlenB]
    have honly : ∀ z ∈ (xw :: ((List.range 32).map k27Warp0Bump ++ [xpre, k27Warp0Wait 1, xr])).take 34,
        ∀ ae ∈ z.event?, ∀ b ∈ ae.2.bump?, b.counter = WarpSyncCut.phaseObject [] cta1 0 →
          ae.1 ∈ k27Warp0Members ∧
            ae.2 = .bump ⟨WarpSyncCut.phaseObject [] cta1 0, .add, 1, .atomic .cta .release⟩ := by
      rw [htake34]
      intro z hz ae hae b _ _
      rcases List.mem_cons.mp hz with rfl | hz'
      · simp [xw, Occurrence.event?] at hae
      · rcases List.mem_append.mp hz' with hzB | hzP
        · obtain ⟨j, hj, rfl⟩ := List.mem_map.mp hzB
          simp only [k27Warp0Bump, Occurrence.event?, Option.mem_def, Option.some.injEq] at hae
          subst hae
          exact ⟨List.mem_map.mpr ⟨j, hj, rfl⟩, rfl⟩
        · simp only [List.mem_singleton] at hzP; subst hzP
          simp [xpre, Occurrence.event?] at hae
    have harr_a : (((xw :: ((List.range 32).map k27Warp0Bump ++ [xpre, k27Warp0Wait 1, xr])).take 2).filterMap
        Occurrence.event?).countP
        (fun ae => decide (ae.1 = .thread cta1 0 0 ∧
          ae.2.bump? = some ⟨WarpSyncCut.phaseObject [] cta1 0, .add, 1, .atomic .cta .release⟩)) = 1 := by
      have htake2 : (xw :: ((List.range 32).map k27Warp0Bump ++ [xpre, k27Warp0Wait 1, xr])).take 2 =
          [xw, k27Warp0Bump 0] := rfl
      rw [htake2]
      simp [xw, k27Warp0Bump, Occurrence.event?, WarpSyncCut.half, Event.bump?, WarpSyncCut.phaseObject]
    have harr_all : ∀ who ∈ k27Warp0Members,
        1 ≤ (((xw :: ((List.range 32).map k27Warp0Bump ++ [xpre, k27Warp0Wait 1, xr])).take 34).filterMap
          Occurrence.event?).countP
          (fun ae => decide (ae.1 = who ∧
            ae.2.bump? = some ⟨WarpSyncCut.phaseObject [] cta1 0, .add, 1, .atomic .cta .release⟩)) := by
      rw [htake34]
      intro who hwho
      obtain ⟨j, hj, rfl⟩ := List.mem_map.mp hwho
      have hmem : (.thread cta1 0 j, WarpSyncCut.half [] cta1 0 0) ∈
          ((xw :: ((List.range 32).map k27Warp0Bump ++ [xpre])).filterMap Occurrence.event?) := by
        simp only [List.filterMap_cons, xw, Occurrence.event?]
        exact List.mem_filterMap.mpr
          ⟨k27Warp0Bump j, List.mem_append_left _ (List.mem_map.mpr ⟨j, hj, rfl⟩), rfl⟩
      exact List.countP_pos_iff.mpr ⟨_, hmem, by simp [WarpSyncCut.half, Event.bump?]⟩
    exact sharedExchange_write_read_hb (r := 0) hrostL hnodup hlen h0 h1 hinitL
      (by decide) (by decide) (by decide) rfl rfl rfl rfl rfl rfl honly harr_a harr_all
  exact ⟨s₀, final, rfl, rfl, by simp [s₀, pc0], hrunAll, hval42, hHB, hnoRace⟩

/-- Concrete K27 launch environment supplying the real 32-lane warp roster on `cta1` (warps `0..3`
of the 128-thread block) and `0` initial phase counter — zero assumed roster hypothesis. -/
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
  reach := ShmemReach.global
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

/-- **Zero-assumption concrete K27 launch corollary:** instantiates
`k27_m1_generatedLaunch_distRun_hb_and_no_dataRace` on `k27RealRosterEnv` (no assumed roster or
initial-count hypothesis). -/
theorem k27_m1_realRosterLaunch_distRun_hb_and_no_dataRace (fuel : Nat) (plan : Ops.FillPlan)
    {allocs : Option (List Allocation)} {code : List Statement}
    (hb : UnifiedLaunch.launchBody (outerOf k27P') (bodyOf k27P') = .ok (allocs, code)) :
    let σInit : DistState :=
      (((σZero 0).putCell ⟨.local cta1 0, ⟨"current_head"⟩, 0⟩ (VeriTile.Triton.MemCell.of .int 42)).putCell
        ⟨.local cta1 0, ⟨"#warp_occurrence"⟩, 0⟩ (VeriTile.Triton.MemCell.of .int 0)).putCell
        ⟨.local cta1 1, ⟨"#warp_occurrence"⟩, 0⟩ (VeriTile.Triton.MemCell.of .int 0)
    let l := sharedExchangeRewrittenLaunchAt 0 fuel plan k27RealRosterEnv σInit k27GenThreads
      (outerOf k27P') (bodyOf k27P') [] none {}
    let chReg0 : Expr.Region := ⟨⟨.local cta1 0, ⟨"current_head"⟩, 0⟩, Expr.denseAxes [1], .int, Bool.false⟩
    let p0 := mkBWalkCursorAt cta1 128 1 0 [(`current_head, .region chReg0), (`j, .integer 0)] (k27Dc62ForJBody 0)
    let sched : Dist.Schedule :=
      .agent (.thread cta1 0 0) ::
      ((List.range 32).map (fun j => Choice.agent (.thread cta1 0 j)) ++
       [.agent (.thread cta1 0 1), .agent (.thread cta1 0 1), .agent (.thread cta1 0 1)])
    ∃ (s₀ final : Dist.Config (Except String Cursor)),
      s₀.mem = σInit ∧
      s₀.history = [] ∧
      s₀.pc (.thread cta1 0 0) = some (.ready (.ok p0)) ∧
      Dist.Run l s₀ sched final ∧
      (final.mem.cell ⟨.local cta1 1, ⟨"last_head"⟩, 0⟩).readAs .int = some 42 ∧
      Dist.HB l final.history (sharedExchangeAddr cta1 1 WarpShuffle.occurrenceBound 0 0 0 0) 0 35 ∧
      ¬ Dist.DataRace l final.history :=
  k27_m1_generatedLaunch_distRun_hb_and_no_dataRace fuel plan k27RealRosterEnv hb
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
#axiomsClean VeriTile.Tests.TileScaleWarpShuffleShared.k28_dc285_rewriteS_programWithPhase

end VeriTile.Tests.TileScaleWarpShuffleShared
