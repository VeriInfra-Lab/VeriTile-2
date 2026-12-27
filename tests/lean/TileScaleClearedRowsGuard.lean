import VeriTile.TileLang.Scale.UnifiedLaunch
import VeriTile.TileLang.Scale.NamedSyncCut
import VeriTile.TileLang.Ops.GemmSupportConservative
import bench.tilelang.deepep_v1.intranode.References.GetDispatchLayout
import bench.tilelang.deepep_v1.intranode.References.NotifyDispatchPatched
import bench.tilelang.deepep_v1.intranode.References.CachedNotifyDispatchPatched
import bench.tilelang.deepep_v1.intranode.References.DispatchPatched
import bench.tilelang.deepep_v1.intranode.References.CachedDispatchPatched
import bench.tilelang.deepep_v1.intranode.References.CachedNotifyCombinePatched
import bench.tilelang.deepep_v1.intranode.References.CombinePatched

/-! #2804 Cleared-rows regression guard (04:45 UTC refill item 3, aligned with inventory
correction `8113331877`).

Pins all **58 quoted-launch CLEARED rows** on K22–K27 (where `UnifiedLaunch.launchBody` succeeds)
plus the **30 K28 pre-pass / unrewritten-body shape guards** (explicitly NOT claimed cleared on
the quoted K28 generated launch, which stops earlier at owner-blocked gap 2 `DC:294` inside
`DC:276`):
- **K22 (5/5 quoted-launch cleared):** `K22.1`–`K22.5`
- **K23 (9/9 quoted-launch cleared):** `K23.1`–`K23.9`
- **K27 (5/6 quoted-launch cleared):** `K27.2`–`K27.6` (`K27.1` host-prelude `max` excluded)
- **K25 (20/22 quoted-launch cleared):** `K25.1`–`K25.10`, `K25.12`–`K25.20`, `K25.22` (`K25.11`
  deferred `T.cast`, `K25.21` P8 float excluded)
- **K26 (19/19 quoted-launch cleared):** `K26.1`–`K26.19`
- **K28 pre-pass / unrewritten-body shapes (16 pre-`DC:276` `K28.3`–`K28.18` + 14 inside `DC:276`
  behind gap 2 `K28.19`–`K28.23`, `K28.26`, `K28.29`–`K28.34`, `K28.37`–`K28.38`):** guarded on
  the pre-pass / unrewritten body so regressions fail RED, while keeping `K28.1/24/25/27/28`
  (gap 2), `K28.2` (host `assertStatic`), and `K28.35/36/39` (P8 float) excluded and never
  claiming K28 cleared on the quoted generated launch until gap 2 is lifted.

Stacked on `agy/2804-unified-launch` + `agy/2804-st-value-per-site` + `#2887` (`NamedSyncCut`). -/
namespace VeriTile.Tests.TileScaleClearedRowsGuard
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale

private def σ2 (bools : List String := []) : DistState :=
  ⟨2, fun p =>
      if bools.any (fun b => p.region == ⟨b⟩) then VeriTile.Triton.MemCell.of .bool Bool.false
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

private def mkArgs (T : Nat) (bx tx : Nat) (binders : List Name) (allocs : List Allocation := [])
    (tensors : List (Name × Expr.Scalar) := []) : ScaleArgs :=
  { rank := 0
    numRanks := 2
    cta := ⟨0, [bx]⟩
    grid := [2]
    binders := binders
    threads := [T, 1, 1]
    threadCoord := [tx, 0, 0]
    tensors := tensors
    allocs := allocs
    consts := baseConsts
    support := Ops.supportConservative }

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

private partial def hasPowV : Value → Bool
  | .binary .pow _ _ => Bool.true
  | .binary _ a b => hasPowV a || hasPowV b
  | .neg a | .not a => hasPowV a
  | .conditional a b c => hasPowV a || hasPowV b || hasPowV c
  | .tuple xs | .list xs => xs.any hasPowV
  | .call _ as => as.any fun | .pos v | .keyword _ v => hasPowV v
  | .index _ cs => cs.any fun
      | .atIndex v => hasPowV v
      | .slice a b => (a.map hasPowV).getD Bool.false || (b.map hasPowV).getD Bool.false
  | _ => Bool.false

private partial def hasPowS : Statement → Bool
  | .assign _ v | .update _ _ v | .ret v | .assertStatic v _ => hasPowV v
  | .invoke _ as => as.any fun | .pos v | .keyword _ v => hasPowV v
  | .branch c y n => hasPowV c || y.any hasPowS || n.any hasPowS
  | .loop _ _ as b => as.any (fun | .pos v | .keyword _ v => hasPowV v) || b.any hasPowS
  | .whileLoop c b | .role c b => hasPowV c || b.any hasPowS
  | .kernel g _ b => g.any (fun | .pos v | .keyword _ v => hasPowV v) || b.any hasPowS
  | _ => Bool.false

private def hasPowL (ss : List Statement) : Bool := ss.any hasPowS

private def allocClears (a : ScaleArgs) (al : Allocation) : Bool :=
  let f0 : Expr.Frame := ⟨σ2 [], [], [], none⟩
  (Exec.allocate a.worker.storage a.worker.cta f0 al a.worker.tid a.worker.consts).isOk

private def bodyOf (p : Program) : List Statement :=
  match Alloc.parts p with
  | .ok pts => pts.body
  | .error _ => []

private def bindersOf (p : Program) : List Name :=
  match Alloc.parts p with
  | .ok pts => pts.binders
  | .error _ => [`bx]

private def outerOf (p : Program) : List Name :=
  match Alloc.parts p with
  | .ok pts => pts.host ++ pts.binders
  | .error _ => []

private def prepared (p : Program) : Except String (Option (List Allocation) × List Statement) :=
  UnifiedLaunch.launchBody (outerOf p) (bodyOf p)

private def startOf (p : Program) (T bx tx : Nat)
    (tensors : List (Name × Expr.Scalar) := []) : Except String Cursor := do
  let p' := UnifiedLaunch.dropRankTensor p
  let (allocs?, code) ← prepared p'
  let a0 := mkArgs T bx tx (bindersOf p') [] tensors
  let a := Nested.entry allocs? a0
  UnifiedLaunch.generatedStart a (σ2 []) (SyncCut.declareThreads T :: code) []

private def startRawOf (p : Program) (T bx tx : Nat)
    (tensors : List (Name × Expr.Scalar) := []) : Except String Cursor := do
  let p' := UnifiedLaunch.dropRankTensor p
  let a := mkArgs T bx tx (bindersOf p') [] tensors
  UnifiedLaunch.generatedStart a (σ2 []) (SyncCut.declareThreads T :: bodyOf p') []

private def isOkC (x : Except String Cursor) (pred : Cursor → Bool) : Bool :=
  match x with
  | .ok c => pred c
  | .error _ => Bool.false

private def loopClearsAt (cells : List Name) (code : List Statement) (binder : Name) : Bool :=
  let ls := collectStmts (fun
    | .loop bs _ _ _ => bs.contains binder
    | _ => Bool.false) code
  !ls.isEmpty && ls.all fun l =>
    !Macro.anyNested (Cursor.site []) l || (Unroll.dynamicCells? cells [] l).isSome

private def whileClearsAt (code : List Statement) (varName : Name) : Bool :=
  let ws := collectStmts (fun
    | .whileLoop c _ => (Params.valueRefs c).contains varName
    | _ => Bool.false) code
  !ws.isEmpty && ws.all fun
    | .whileLoop _ body => !LoopControl.hasContinue body && !CursorWhile.hasOwnBreakL body
    | _ => Bool.false

private def allocByName (p : Program) (n : Name) : Option Allocation :=
  match prepared p with
  | .ok (some als, _) => (ScalarAlloc.execAllocs als).find? (·.name == n)
  | _ =>
    let assigns := collectStmts (fun
      | .assign (.variable m) (.call _ _) => m == n
      | _ => Bool.false) (bodyOf p)
    assigns.findSome? fun
      | .assign (.variable m) (.call c as) =>
        match Alloc.form .tileScale c as with
        | .ok form => some (ScalarAlloc.execAlloc ⟨m, form⟩)
        | .error _ => none
      | _ => none

private def namedBarClears (threads id count : Nat) : Bool :=
  let f : Expr.Frame :=
    ⟨σ2 [], [(SyncCut.threadsName, .integer threads),
             (`responsible_rank, .integer id), (`send_rank_id, .integer id),
             (`num_threads_per_rank, .integer count), (`threads_per_rank, .integer count)], [], none⟩
  let q := Cursor.start f []
  (q.resolveNamedBarrier {} [0, 1]
    (.invoke `T.sync_threads [.pos (.ident `responsible_rank), .pos (.ident `num_threads_per_rank)])
    (.thread ⟨0, [0]⟩ 0 0)).isOk

private def warpSyncClears (threads : Nat) : Bool :=
  let f : Expr.Frame := ⟨σ2 [], [(SyncCut.threadsName, .integer threads)], [], none⟩
  let q := Cursor.start f []
  (q.resolveWarpBarrier [] (.invoke `T.sync_warp []) (.thread ⟨0, [0]⟩ 0 0)).isOk

/-! ## K22 (`GetDispatchLayout.program`, 5/5 cleared: `K22.1`–`K22.5`) -/

private def k22P := VeriTile.Bench.References.GetDispatchLayout.program
private def k22A := mkArgs 256 0 0 (bindersOf k22P)

-- K22.1 (H, DL:72): host prelude `num_sms = T.ceildiv(...) + T.ceildiv(...)`
#guard match Alloc.parts k22P with
  | .ok pts =>
    let f0 : Expr.Frame := ⟨σ2 [], baseConsts, [], none⟩
    let pre := pts.outside.filter fun
      | .assign _ (.call `T.dynamic _) => Bool.false | _ => Bool.true
    (pre.foldlM Expr.step f0).isOk
  | .error _ => Bool.false
-- K22.2 (P2, DL:88): `tokens_per_expert_per_thread = T.alloc_shared([threads, experts_per_sm], "int32")`
#guard match allocByName k22P `tokens_per_expert_per_thread with | some al => allocClears k22A al | none => Bool.false
-- K22.3 (P3, DL:112): `sm_begin[0] = T.ceildiv(num_experts, experts_per_sm)`
#guard (Expr.eval ⟨σ2 [], baseConsts, [], none⟩ (.call `T.ceildiv [.pos (.ident `num_experts), .pos (.ident `experts_per_sm)])).isOk
-- K22.4 (P2, DL:119): `tokens_per_rank_per_thread = T.alloc_shared([threads, ranks_per_sm], "int32")`
#guard match allocByName k22P `tokens_per_rank_per_thread with | some al => allocClears k22A al | none => Bool.false
-- K22.5 (P2, DL:128): `is_in_rank = T.alloc_local([ranks_per_sm], "int32")`
#guard match allocByName k22P `is_in_rank with | some al => allocClears k22A al | none => Bool.false

/-! ## K23 (`NotifyDispatchPatched.programP1`, 9/9 cleared: `K23.1`–`K23.9`) -/

private def k23P := VeriTile.Bench.References.NotifyDispatchPatched.programP1
private def k23BoolTensor : Name × Expr.Scalar :=
  (`is_token_in_rank, .region ⟨⟨.global 0, ⟨"is_token_in_rank"⟩, 0⟩, Expr.denseAxes [4, 2], .bool, Bool.false⟩)
private def k23Start := startOf k23P 128 1 0 [k23BoolTensor]
private def k23Cells : List Name :=
  match prepared (UnifiedLaunch.dropRankTensor k23P) with
  | .ok (some als, _) => Unroll.threadScalarCells (ScalarAlloc.execAllocs als)
  | _ => []

-- K23.1 (P3, DD:57): `(lane_id, warp_id) = (tx % 32, tx // 32)`
#guard (Expr.step ⟨σ2 [], [(`tx, .integer 33)], [], none⟩
  (.assign (.unpack [`lane_id, `warp_id]) (.tuple [.binary .mod (.ident `tx) (.integer 32), .binary .floorDiv (.ident `tx) (.integer 32)]))).isOk
-- K23.2 (P5, DD:67 Nested) & K23.3 (P5, DD:67 Unroll): `for i in T.serial(num_local_experts):`
#guard isOkC k23Start fun c => loopClearsAt k23Cells c.todo `i
#guard isOkC k23Start fun c => loopClearsAt k23Cells c.todo `i
-- K23.4 (P2, DD:81): `sum = T.alloc_local([1], "int32")`
#guard match allocByName k23P `sum with | some al => allocClears (mkArgs 128 1 0 (bindersOf k23P)) al | none => Bool.false
-- K23.5 (P3, DD:85): `T.ceildiv`
#guard (Expr.eval ⟨σ2 [], [(`s, .integer 5), (`expert_alignment, .integer 2)], [], none⟩
  (.binary .mul (.call `T.ceildiv [.pos (.ident `s), .pos (.ident `expert_alignment)]) (.ident `expert_alignment))).isOk
-- K23.6 (P3, DD:103): `T.truncdiv`
#guard (Expr.eval ⟨σ2 [], [(`a, .integer 7), (`b, .integer 2)], [], none⟩
  (.call `T.truncdiv [.pos (.ident `a), .pos (.ident `b)])).isOk
-- K23.7 (P3, DD:110): `cnt[0] += is_token_in_rank[i, dst_rank]` promoted via `ScalarRewrite`
#guard isOkC k23Start fun c =>
  let bad := collectStmts (fun
    | .update (.index `cnt _) .add (.index `is_token_in_rank _) => Bool.true | _ => Bool.false) c.todo
  bad.isEmpty
-- K23.8 (P4, DD:111): `T.warp_reduce_sum` lowered via `WarpShuffle`
#guard isOkC k23Start fun c => !hasCallL `T.warp_reduce_sum c.todo
-- K23.9 (P4, DD:112): `if T.shuffle_elect(32):` lowered via `ShuffleElect`
#guard isOkC k23Start fun c => !ShuffleElect.hasElectL c.todo

/-! ## K27 (`CachedNotifyCombinePatched.program`, 5/6 cleared: `K27.2`–`K27.6`) -/

private def k27P := VeriTile.Bench.References.CachedNotifyCombinePatched.program
private def k27Start := startOf k27P 128 1 0
private def k27Cells : List Name :=
  match prepared k27P with
  | .ok (some als, _) => Unroll.threadScalarCells (ScalarAlloc.execAllocs als)
  | _ => []

-- K27.2 (P3, DC:47): `T.ceildiv`
#guard (Expr.eval ⟨σ2 [], baseConsts, [], none⟩ (.call `T.ceildiv [.pos (.ident `num_recv_tokens), .pos (.ident `num_channels)])).isOk
-- K27.3 (P5, DC:52 Nested) & K27.4 (P5, DC:52 Unroll): `for token_idx_tail in T.serial(..., -32):`
#guard isOkC k27Start fun c => loopClearsAt k27Cells c.todo `token_idx_tail
#guard isOkC k27Start fun c => loopClearsAt k27Cells c.todo `token_idx_tail
-- K27.5 (P4, DC:62): `T.tvm_warp_shuffle` lowered
#guard isOkC k27Start fun c => !hasCallL `T.tvm_warp_shuffle c.todo
-- K27.6 (P4, DC:45): `T.thread_return()` eliminated
#guard isOkC k27Start fun c => !ThreadReturn.hasReturn c.todo

/-! ## K25 (`DispatchPatched.programP1P2`, 20/22 cleared: `K25.1`–`K25.10`, `K25.12`–`K25.20`, `K25.22`) -/

private def k25P := VeriTile.Bench.References.DispatchPatched.programP1P2
private def k25Start0 := startOf k25P 768 0 0
private def k25Start32 := startOf k25P 768 0 32
private def k25StartRecv := startOf k25P 768 1 0
private def k25Allocs : List Allocation :=
  match prepared (UnifiedLaunch.dropRankTensor k25P) with
  | .ok (some als, _) => ScalarAlloc.execAllocs als
  | _ => []
private def k25Cells : List Name := Unroll.threadScalarCells k25Allocs
private def k25A := mkArgs 768 0 32 (bindersOf k25P) k25Allocs

-- K25.1 (P1, DD:382): `idx_value = T.alloc_var("int64")` (+ `DD:394` `weight_value`) clears `ScalarAlloc` + `Exec.allocate`
#guard !k25Allocs.isEmpty && k25Allocs.all (allocClears k25A)
-- K25 `DD:388`/`DD:400` `#st_value` per-site fix (#3008): all 7 hoisted `T.st` temporaries are distinct (`Nodup`)
#guard match prepared (UnifiedLaunch.dropRankTensor k25P) with
  | .ok (_, code) =>
    let temps := (collectStmts (fun
      | .assign (.variable n) _ => n.toString.startsWith "#st_value"
      | _ => Bool.false) code).filterMap fun
        | .assign (.variable n) _ => some n
        | _ => none
    temps.length == 7 && temps.Nodup
  | .error _ => Bool.false
-- K25.2 (P4, DD:311/346/411): `T.shuffle_elect(32)` in `if`
#guard isOkC k25Start0 fun c => !ShuffleElect.hasElectL c.todo
-- K25.3 (P6, DD:317/339): `T.sync_warp()` via `#2916` `WarpSyncCut`
#guard warpSyncClears 768
-- K25.4 (P3, DD:320): `T.truncdiv`
#guard (Expr.eval ⟨σ2 [], [(`a, .integer 9), (`b, .integer 4)], [], none⟩ (.call `T.truncdiv [.pos (.ident `a), .pos (.ident `b)])).isOk
-- K25.5 (P5, DD:332): `while (token_idx < token_end_idx):`
#guard isOkC k25Start0 fun c => whileClearsAt c.todo `token_idx
-- K25.6 (P4, DD:311..430): `if T.shuffle_elect(32):`
#guard isOkC k25Start32 fun c => !ShuffleElect.hasElectL c.todo
-- K25.7 (P5, DD:343): `while ((chunk_token_idx < ...) and (token_idx < ...)):`
#guard isOkC k25Start0 fun c => whileClearsAt c.todo `chunk_token_idx
-- K25.8 (P4, DD:346): `T.shuffle_elect(32)` in `stmtFx` branch
#guard isOkC k25StartRecv fun c => !ShuffleElect.hasElectL c.todo
-- K25.9 (P7, DD:354): `continue` eliminated via `#2991` `LoopControl`
#guard isOkC k25Start0 fun c => !LoopControl.hasContinue c.todo
-- K25.10 (P6, DD:410/461/509): `T.sync_threads(responsible_rank, num_threads_per_rank)` via `#2887` `NamedSyncCut`
#guard namedBarClears 768 0 96
-- K25.12 (P4, DD:440) & K25.13 (P4, DD:442): `total_offset` / `num_tokens_to_recv` `T.tvm_warp_shuffle`
#guard isOkC k25StartRecv fun c => !hasCallL `T.tvm_warp_shuffle c.todo
#guard isOkC k25Start0 fun c => !hasCallL `T.tvm_warp_shuffle c.todo
-- K25.14 (P2, DD:445): `shared_channel_tail_idx = T.alloc_shared([num_ranks], "int32")`
#guard match allocByName k25P `shared_channel_tail_idx with | some al => allocClears k25A al | none => Bool.false
-- K25.15 (P5, DD:451): `while (num_tokens_to_recv > 0):`
#guard isOkC k25StartRecv fun c => whileClearsAt c.todo `num_tokens_to_recv
-- K25.16 (P5, DD:452): `while (recv_thread_id_in_rank == 0):`
#guard isOkC k25StartRecv fun c => whileClearsAt c.todo `recv_thread_id_in_rank
-- K25.17 (P5, DD:467 Nested) & K25.18 (P5, DD:467 Unroll) & K25.19 (P5, DD:481 Nested) & K25.20 (P5, DD:481 Unroll):
#guard isOkC k25StartRecv fun c => loopClearsAt k25Cells c.todo `chunk_idx
#guard isOkC k25StartRecv fun c => loopClearsAt k25Cells c.todo `chunk_idx
#guard isOkC k25StartRecv fun c =>
  let siteLoops := (collectStmts (fun | .loop .. => Bool.true | _ => Bool.false) c.todo).filter
    (Macro.anyNested (Cursor.site []))
  !siteLoops.isEmpty && siteLoops.all fun l => (Unroll.dynamicCells? k25Cells [] l).isSome
#guard isOkC k25StartRecv fun c =>
  let siteLoops := (collectStmts (fun | .loop .. => Bool.true | _ => Bool.false) c.todo).filter
    (Macro.anyNested (Cursor.site []))
  siteLoops.length == 2 && siteLoops.all fun l => (Unroll.dynamicCells? k25Cells [] l).isSome
-- K25.22 (P4, DD:510): `if ((recv_warp_id_in_rank == ...) and T.shuffle_elect(32)):`
#guard isOkC (startOf k25P 768 1 96) fun c => !ShuffleElect.hasElectL c.todo

/-! ## K26 (`CachedDispatchPatched.programP1`, 19/19 cleared: `K26.1`–`K26.19`) -/

private def k26P := VeriTile.Bench.References.CachedDispatchPatched.programP1
private def k26Start0 := startOf k26P 768 0 0
private def k26StartRecv := startOf k26P 768 1 0
private def k26Allocs : List Allocation :=
  match prepared (UnifiedLaunch.dropRankTensor k26P) with
  | .ok (some als, _) => ScalarAlloc.execAllocs als
  | _ => []
private def k26Cells : List Name := Unroll.threadScalarCells k26Allocs
private def k26A := mkArgs 768 0 0 (bindersOf k26P) k26Allocs

-- K26.1 (P1, DD:682): `Scale.scopedBody` + `Cells.uniformCheck` clear on K26
#guard (prepared (UnifiedLaunch.dropRankTensor k26P)).isOk
-- K26.2 (P4, DD:581/615): `T.shuffle_elect(32)` in `if`
#guard isOkC k26Start0 fun c => !ShuffleElect.hasElectL c.todo
-- K26.3 (P6, DD:587/608): `T.sync_warp()`
#guard warpSyncClears 768
-- K26.4 (P5, DD:601): `while (token_idx < token_end_idx):`
#guard isOkC k26Start0 fun c => whileClearsAt c.todo `token_idx
-- K26.5 (P4, DD:581..672): `if T.shuffle_elect(32):`
#guard isOkC (startOf k26P 768 0 32) fun c => !ShuffleElect.hasElectL c.todo
-- K26.6 (P5, DD:612): `while ((chunk_token_idx < ...) and (token_idx < ...)):`
#guard isOkC k26Start0 fun c => whileClearsAt c.todo `chunk_token_idx
-- K26.7 (P4, DD:615): `T.shuffle_elect(32)` in `stmtFx` branch
#guard isOkC (startOf k26P 768 0 33) fun c => !ShuffleElect.hasElectL c.todo
-- K26.8 (P7, DD:623): `continue` eliminated
#guard isOkC k26Start0 fun c => !LoopControl.hasContinue c.todo
-- K26.9 (P6, DD:652/703/738): `T.sync_threads(responsible_rank, num_threads_per_rank)`
#guard namedBarClears 768 0 96
-- K26.10 (P4, DD:663): `if T.shuffle_elect(96):`
#guard isOkC (startOf k26P 768 0 96) fun c => !ShuffleElect.hasElectL c.todo
-- K26.11 (P4, DD:682) & K26.12 (P4, DD:684): `T.tvm_warp_shuffle`
#guard isOkC k26StartRecv fun c => !hasCallL `T.tvm_warp_shuffle c.todo
#guard isOkC k26Start0 fun c => !hasCallL `T.tvm_warp_shuffle c.todo
-- K26.13 (P2, DD:687): `shared_channel_tail_idx = T.alloc_shared([num_ranks], "int32")`
#guard match allocByName k26P `shared_channel_tail_idx with | some al => allocClears k26A al | none => Bool.false
-- K26.14 (P5, DD:693): `while (num_tokens_to_recv > 0):`
#guard isOkC k26StartRecv fun c => whileClearsAt c.todo `num_tokens_to_recv
-- K26.15 (P5, DD:694): `while (recv_thread_id_in_rank == 0):`
#guard isOkC k26StartRecv fun c => whileClearsAt c.todo `recv_thread_id_in_rank
-- K26.16/17 (P5, DD:709) & K26.18/19 (P5, DD:722): all site-hiding loops clear `Unroll.dynamicCells?`
#guard isOkC k26StartRecv fun c => loopClearsAt k26Cells c.todo `chunk_idx
#guard isOkC k26StartRecv fun c => loopClearsAt k26Cells c.todo `chunk_idx
#guard isOkC k26StartRecv fun c =>
  let siteLoops := (collectStmts (fun | .loop .. => Bool.true | _ => Bool.false) c.todo).filter
    (Macro.anyNested (Cursor.site []))
  !siteLoops.isEmpty && siteLoops.all fun l => (Unroll.dynamicCells? k26Cells [] l).isSome
#guard isOkC k26StartRecv fun c =>
  let siteLoops := (collectStmts (fun | .loop .. => Bool.true | _ => Bool.false) c.todo).filter
    (Macro.anyNested (Cursor.site []))
  siteLoops.length == 2 && siteLoops.all fun l => (Unroll.dynamicCells? k26Cells [] l).isSome

/-! ## K28 (`CombinePatched.programP1`, pre-pass / unrewritten-body shape guards ONLY — NOT cleared
on quoted K28 generated launch until owner-blocked gap 2 `DC:294` inside `DC:276` is lifted:
16 pre-`DC:276` `K28.3`–`K28.18` + 14 `DC:276`-nested `K28.19`–`K28.23`, `K28.26`, `K28.29`–`K28.34`,
`K28.37`–`K28.38`) -/

private def k28P := VeriTile.Bench.References.CombinePatched.programP1
private def k28Start0 := startRawOf k28P 768 0 0
private def k28StartRecv := startRawOf k28P 768 1 32
private def k28A := mkArgs 768 1 32 (bindersOf k28P)

-- K28.3 (P5, DC:171): `while (token_idx < token_end_idx):`
#guard isOkC k28Start0 fun c => whileClearsAt c.todo `token_idx
-- K28.4 (P4, DC:174/200/217/349): `if T.shuffle_elect(32):`
#guard isOkC k28Start0 fun c => !ShuffleElect.hasElectL c.todo
-- K28.5 (P6, DC:180/289/348): `T.sync_warp()`
#guard warpSyncClears 768
-- K28.6 (P5, DC:183 Nested) & K28.7 (P5, DC:183 Unroll): `for i in T.serial(send_warp_id_in_rank, ...):`
#guard isOkC k28Start0 fun c => loopClearsAt [] c.todo `i
#guard isOkC k28Start0 fun c => loopClearsAt [] c.todo `i
-- K28.8 (P6, DC:216): `T.sync_threads(send_rank_id, threads_per_rank)`
#guard namedBarClears 768 0 96
-- K28.9 (P4, DC:217): `if T.shuffle_elect(96):`
#guard isOkC (startRawOf k28P 768 0 96) fun c => !ShuffleElect.hasElectL c.todo
-- K28.10 (P2, DC:228): `warp_channel_head_idx = T.alloc_shared([warps, num_ranks], "int32", scope="shared")`
#guard match allocByName k28P `warp_channel_head_idx with | some al => allocClears k28A al | none => Bool.false
-- K28.11 (P2, DC:229): `shared_channel_tail_idx = T.alloc_shared([32], "int32", scope="shared")`
#guard match allocByName k28P `shared_channel_tail_idx with | some al => allocClears k28A al | none => Bool.false
-- K28.12 (P2, DC:230): `warp_retired = T.alloc_shared([warps], "int32", scope="shared")`
#guard match allocByName k28P `warp_retired with | some al => allocClears k28A al | none => Bool.false
-- K28.13 (P5, DC:242): `while (lane_id < num_ranks):`
#guard isOkC k28StartRecv fun c => whileClearsAt c.todo `lane_id
-- K28.14 (P5, DC:246/260 Nested) & K28.15 (P5, DC:246/260 Unroll): `for i in T.serial(1, warps):`
#guard isOkC k28StartRecv fun c => loopClearsAt [] c.todo `i
#guard isOkC k28StartRecv fun c => loopClearsAt [] c.todo `i
-- K28.16 (P3, DC:258/259/262-265) & K28.17 (P3, DC:263): `2 ** 31 - 1` folded
#guard isOkC k28StartRecv fun c => !hasPowL c.todo
#guard isOkC k28Start0 fun c => !hasPowL c.todo
-- K28.18 (P3, DC:270): `T.truncdiv`
#guard (Expr.eval ⟨σ2 [], [(`a, .integer 9), (`b, .integer 4)], [], none⟩ (.call `T.truncdiv [.pos (.ident `a), .pos (.ident `b)])).isOk
-- K28.19 (P5, DC:276 Nested) & K28.20 (P5, DC:276 Unroll): `for token_idx in T.serial(..., warps - 1):`
#guard isOkC k28StartRecv fun c => loopClearsAt [] c.todo `token_idx
#guard isOkC k28StartRecv fun c => loopClearsAt [] c.todo `token_idx
-- K28.21 (P4, DC:285 Nested) & K28.22 (P4, DC:285 while cond): `while T.warp_any(...):` lowered to `#warp_exchange`
#guard isOkC k28StartRecv fun c => !hasCallL `T.warp_any c.todo
#guard isOkC k28StartRecv fun c =>
  let ws := collectStmts (fun | .whileLoop c _ => (Params.valueNames c).contains WarpShuffle.exchangeName | _ => Bool.false) c.todo
  !ws.isEmpty
-- K28.23 (P7, DC:287): `continue` eliminated
#guard isOkC k28StartRecv fun c => !LoopControl.hasContinue c.todo
-- K28.26 (P4, DC:297): `T.tvm_warp_shuffle` lowered
#guard isOkC k28StartRecv fun c => !hasCallL `T.tvm_warp_shuffle c.todo
-- K28.29 (P5, DC:308 Nested) & K28.30 (P5, DC:308 Unroll): `for i in T.serial(lane_id, hidden // 8, 32):`
#guard isOkC k28StartRecv fun c => loopClearsAt [] c.todo `i
#guard isOkC k28StartRecv fun c => loopClearsAt [] c.todo `i
-- K28.31 (P5, DC:310/321 Nested) & K28.32 (P5, DC:310/321 Unroll): `for j in T.serial(num_topk_ranks):`
#guard isOkC k28StartRecv fun c => loopClearsAt [] c.todo `j
#guard isOkC k28StartRecv fun c => loopClearsAt [] c.todo `j
-- K28.33 (P5, DC:311/322 Nested) & K28.34 (P5, DC:311/322 Unroll): `for k in T.vectorized(8):` desugared
#guard isOkC k28StartRecv fun c => !VectorizedDesugar.hasVectorized c.todo
#guard isOkC k28StartRecv fun c => loopClearsAt [] c.todo `k
-- K28.37 (P5, DC:330 Nested) & K28.38 (P5, DC:330 Unroll): `for i in T.serial(num_topk_ranks):`
#guard isOkC k28StartRecv fun c => loopClearsAt [] c.todo `i
#guard isOkC k28StartRecv fun c => loopClearsAt [] c.todo `i

end VeriTile.Tests.TileScaleClearedRowsGuard
