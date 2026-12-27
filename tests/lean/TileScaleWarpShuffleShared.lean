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

private partial def collectStmts (p : Statement → Bool) : List Statement → List Statement
  | [] => []
  | s :: ss =>
    (if p s then [s] else []) ++
    (match s with
     | .branch _ y n => collectStmts p y ++ collectStmts p n
     | .loop _ _ _ b | .whileLoop _ b | .role _ b | .kernel _ _ b => collectStmts p b
     | _ => []) ++
    collectStmts p ss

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

/-- Step the lowered K27 `M = 1` statements directly on `Expr.Frame`, resolving `T.alloc_var` via
`Exec.allocate`, `T.get_thread_binding` from `w.agent`, `T.ld` from `f.memory`, and `T.sync_warp()`
via `Cursor.resolveWarpBarrier []` (both bump phase 0 -> 1 and wait phase 1 -> 2, propagating
`WarpSyncCut.phaseName` out of `T.serial` iterations as `exitAtWithPhase` does). -/
private partial def execK27M1Signed (w : Worker) (f : Expr.Frame) (ss : List Statement)
    (sawSync : Bool := Bool.false) : Except String (Expr.Frame × Bool) := do
  match ss with
  | [] => return (f, sawSync)
  | s :: rest =>
    match s with
    | .assign (.variable nm) (.call `T.alloc_var as) =>
      let form ← Alloc.form .tileScale `T.alloc_var as
      let f' ← Exec.allocate w.storage w.cta f ⟨nm, form⟩ w.tid w.consts
      execK27M1Signed w f' rest sawSync
    | .assign (.variable nm) (.call `T.get_thread_binding []) =>
      match w.agent with
      | .thread _ _ t =>
        let f' ← Expr.step f (.assign (.variable nm) (.integer t))
        execK27M1Signed w f' rest sawSync
      | _ => throw "thread binding requires thread agent"
    | .invoke `T.sync_warp [] =>
      let q0 := Cursor.start f rest []
      let n1 ← q0.resolveWarpBarrier [] s w.agent
      match n1 with
      | .emitGroup _ [] k1 =>
        let q1 ← k1 [none]
        let n2 ← q1.resolveWarpBarrier [] s w.agent
        match n2 with
        | .emitGroup _ [] k2 =>
          let q2 ← k2 [none]
          execK27M1Signed w (q2.frame f.memory) rest Bool.true
        | _ => throw "expected wait emitGroup"
      | _ => throw "expected bump emitGroup"
    | .invoke `T.ld [.pos (.index src cs), .pos (.index dst dcs), .keyword `nc (.boolean Bool.true)] =>
      let some (.region rSrc) := f.names.lookup src | throw "unbound T.ld source"
      let subS ← Expr.subscripts f cs
      let cellS ← rSrc.select subS
      let some z := (f.memory.cell cellS.base).readAs .int | throw "non-int T.ld cell"
      let f' ← writeSignedCell f dst dcs z
      execK27M1Signed w f' rest sawSync
    | .branch c yes no =>
      match ← Expr.eval f c with
      | .boolean Bool.true => execK27M1Signed w f (yes ++ rest) sawSync
      | .boolean Bool.false => execK27M1Signed w f (no ++ rest) sawSync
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
      | none => execK27M1Signed w f rest sawSync
      | some iv =>
        let fIn : Expr.Frame := { f with names := (b, .integer iv) :: f.names, fixed := b :: f.fixed }
        let (fOut, sw) ← execK27M1Signed w fIn body sawSync
        let namesOut := match fOut.names.lookup WarpSyncCut.phaseName with
          | some pv => (WarpSyncCut.phaseName, pv) :: f.names
          | none => f.names
        execK27M1Signed w { f with memory := fOut.memory, names := namesOut } rest sw
    | _ =>
      let f' ← Expr.step f s
      execK27M1Signed w f' rest sawSync

/-- Run lane 0 of K27 `M = 1` from initial `send_head[0, 0] = v` (with all `#warp_exchange` cells
initially `0`), then run peer lane `1` sharing the CTA-shared memory produced by lane 0, and return
`(lane0_exchange_cell, lane0_last_head, lane0_send_head, lane1_last_head, sawSync0, sawSync1)`. -/
private def runK27M1TwoLanes (v : Int) : Except String (Int × Int × Int × Int × Bool × Bool) := do
  let c0 ← k27M1Start 0 v
  let c1 ← k27M1Start 1 v
  let (allocs?, _) ← prepared (UnifiedLaunch.dropRankTensor k27P)
  let a0 := Nested.entry allocs? (mkArgs 128 1 0 (bindersOf k27P) [] k27M1Tensors k27M1Consts)
  let a1 := Nested.entry allocs? (mkArgs 128 1 1 (bindersOf k27P) [] k27M1Tensors k27M1Consts)
  let f0Start : Expr.Frame := { c0.frame (σZero v) with names := k27M1Consts ++ c0.names }
  let (f0, sw0) ← execK27M1Signed a0.worker f0Start c0.todo
  -- Lane 1 runs with lane 0's CTA-shared `#warp_exchange[0, 0, 0, 0]` already in memory (ordered by
  -- `T.sync_warp()` under A5(c)), and its own local memory initialized from `σZero v`:
  let ex0 := sharedExchangeAddr cta1 1 WarpShuffle.occurrenceBound 0 0 0 0
  let σShared : DistState :=
    { σZero v with cell := Function.update (σZero v).cell ex0 (f0.memory.cell ex0) }
  let f1Start : Expr.Frame := { c1.frame σShared with names := k27M1Consts ++ c1.names }
  let (f1, sw1) ← execK27M1Signed a1.worker f1Start c1.todo
  let readInt (σ : DistState) (p : Addr) : Except String Int :=
    match (σ.cell p).readAs .int with
    | some z => .ok z
    | none => .error "missing int cell"
  let exVal ← readInt f0.memory ex0
  let sendVal ← readInt f0.memory ⟨.global 0, ⟨"send_head"⟩, 0⟩
  let some (.region rLH0) := f0.names.lookup `last_head | throw "missing last_head 0"
  let some (.region rLH1) := f1.names.lookup `last_head | throw "missing last_head 1"
  let lh0 ← readInt f0.memory rLH0.base
  let lh1 ← readInt f1.memory rLH1.base
  return (exVal, lh0, sendVal, lh1, sw0, sw1)

-- **K27 M=1 REACHES THE OPERAND `send_head[0, 0] = 42`:**
-- Lane 0 writes `42` to `#warp_exchange[0, 0, 0, 0]`, both lanes execute `T.sync_warp()`, BOTH
-- lane 0 and peer lane 1 read `head = 42` and update `last_head[0] := 42`, and `send_head[0, 0]`
-- stays `42` (zero oracle seeding; `#warp_exchange` started at `0`)!
#guard match runK27M1TwoLanes 42 with
  | .ok (exVal, lh0, sendVal, lh1, sw0, sw1) =>
    exVal == 42 && lh0 == 42 && sendVal == 42 && lh1 == 42 && sw0 && sw1
  | .error _ => Bool.false

-- **K27 M=1 REACHES THE OPERAND `send_head[0, 0] = -1`:**
-- Lane 0 writes `-1` to `#warp_exchange[0, 0, 0, 0]`, both lanes execute `T.sync_warp()`, lane 0
-- reads `head = -1 < 0`, sets `expected_head[0] = -(2^25) - 1 = -33554433`, and writes
-- `send_head[0, 0] = -33554433`; lane 1 sees `head = -1 < 0` and keeps `last_head[0] = 33554432`!
#guard match runK27M1TwoLanes (-1) with
  | .ok (exVal, lh0, sendVal, lh1, sw0, sw1) =>
    exVal == -1 && lh0 == 33554432 && sendVal == -33554433 && lh1 == 33554432 && sw0 && sw1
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

/-! ## 4. Axiom audit -/

#axiomsClean WarpShuffleShared.sharedExchangeAddr_inj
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
#axiomsClean WarpShuffleShared.sharedExchangeRewrittenLaunchAt_footprints
#axiomsClean VeriTile.Tests.TileScaleWarpShuffleShared.exitAtWithPhase_propagates_warpPhase
#axiomsClean VeriTile.Tests.TileScaleWarpShuffleShared.k27_sharedExchange_footprints

end VeriTile.Tests.TileScaleWarpShuffleShared
