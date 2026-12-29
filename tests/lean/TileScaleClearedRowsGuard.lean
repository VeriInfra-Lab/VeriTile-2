import VeriTile.Dist.Judgment
import VeriTile.TileLang.Scale.UnifiedLaunch
import VeriTile.TileLang.Scale.BoundConsts
import VeriTile.TileLang.Scale.WarpShuffleShared
import VeriTile.TileLang.Scale.NamedSyncCut
import VeriTile.TileLang.Ops.GemmSupportConservative
import VeriTile.Meta.StatementAudit
import bench.tilelang.deepep_v1.intranode.References.GetDispatchLayout
import bench.tilelang.deepep_v1.intranode.References.NotifyDispatchPatched
import bench.tilelang.deepep_v1.intranode.References.CachedNotifyDispatchPatched
import bench.tilelang.deepep_v1.intranode.References.DispatchPatched
import bench.tilelang.deepep_v1.intranode.References.CachedDispatchPatched
import bench.tilelang.deepep_v1.intranode.References.CachedNotifyCombinePatched
import bench.tilelang.deepep_v1.intranode.References.CombinePatched

/-! #2804 Cleared-rows regression guard (aligned with inventory correction `8113331877` and
review `8116412510`).

Pins **58 quoted-launch CLEARED rows** on K22–K27 (where `UnifiedLaunch.launchBody` succeeds) plus
**16 pre-`DC:276` K28 pass-level rows** (`K28.3`–`K28.18`, explicitly NOT claimed cleared on the
quoted K28 generated launch) and an **explicit refusal guard** for K28 gap 2 (`DC:294` non-scalar
`T.alloc_local` inside `DC:276`, which leaves `K28.1/24/25/27/28` and the 14 rows inside `DC:276`
NOT CLEARED on the quoted K28 launch):
- **K22 (5/5 quoted-launch cleared):** `K22.1`–`K22.5`
- **K23 (9/9 quoted-launch cleared):** `K23.1`–`K23.9`
- **K27 (5/6 quoted-launch cleared):** `K27.2`–`K27.6` (`K27.1` host-prelude `max` excluded)
- **K25 (20/22 quoted-launch cleared):** `K25.1`–`K25.10`, `K25.12`–`K25.20`, `K25.22` (`K25.11`
  deferred `T.cast`, `K25.21` P8 float excluded), plus the `#3008` K25 `#st_value` 7-site `Nodup` guard
- **K26 (19/19 quoted-launch cleared):** `K26.1`–`K26.19`
- **K28 pre-`DC:276` pass-level (16 rows, NOT cleared on quoted K28 launch):** `K28.3`–`K28.18`
- **K28 gap-2 refusal guard:** pins `UnifiedLaunch.launchBody` refusal
  `"only scalar allocations inside serial loops"` at `DC:294`; none of the 14 rows inside `DC:276`
  (`K28.19`–`K28.23`, `K28.26`, `K28.29`–`K28.34`, `K28.37`–`K28.38`) is guarded as passing.

**Scope of the guards (non-blocking notes from review `8116412510`):**
- Allocation guards read allocations through `Nested.withAllocs` / `Nested.entry` (never calling
  `ScalarAlloc.execAllocs` directly), so dropping `ScalarAlloc.execAllocs` from `Nested.entry`
  fails `K25.1` RED.
- Operator guards (`K22.3`, `K23.1`, `K23.5`, `K23.6`, `K25.4`, `K27.2`, `K28.18`) extract the
  actual statement from the quoted kernel's launch cursor `c.todo` and step it with `Expr.step`.
- Barrier guards (`K25.3`, `K25.10`, `K26.3`, `K26.9`) extract the actual barrier statement from
  the quoted kernel's launch cursor `c.todo` and prove via `(UnifiedLaunch.rewrittenLaunchAt ...
  slot).program a.threadAgent` (`programWith`) that the launch's own cut emits the warp/named
  barrier event (with `#2887` `Cursor.resolveNamedBarrier` plugged into `UnifiedLaunch.CutSlot`
  and proved `CutSlot.Sound` for `0 ∉ named`, plus owner decision (c) checked at `id = 0`).
- `loopClearsAt` and `whileClearsAt` are start-cursor admission/syntax proxies (`Unroll.dynamicCells?`
  on each binder's site-hiding loops; no `continue` and no own `break` left), not a full multi-step
  walk of the launch program; Nested/Unroll row pairs (`K23.2/3`, `K27.3/4`, `K25.17/18`,
  `K26.16/17`, `K28.6/7`, `K28.14/15`) check the same admission predicate on the start cursor.
- On K25 classes such as `(0, 32)`, a full walk from entry still stops at the `int64` `T.ld`/`T.st`
  sites (`DD:383`/`DD:388`, `#2804` probe `8114509268`), so rows after that site are verified on the
  launch's start cursor and cut resolver rather than reached by a full walk from entry.

Stacked on `#3009` (`UnifiedLaunch`), `#3008` (`MemCut` per-site `#st_value`), and `#2887` (`NamedSyncCut`). -/
namespace VeriTile.Tests.TileScaleClearedRowsGuard
open Lean VeriTile.Dist VeriTile.Dist.Primitive VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale

private def cta0 : Cta := ⟨0, [0]⟩
private def emptyLayout : Addr → Option Frontend.SignalRegion.Reading := fun _ => none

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

/-- Flat (non-recursive) predicate matching a leaf `.assign`/`.update` statement whose RHS calls `fn`. -/
private def hasDirectCallS (fn : Name) : Statement → Bool
  | .assign _ v | .update _ _ v => hasCallV fn v
  | _ => Bool.false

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

/-- Launch-path `ScaleArgs` obtained via `Nested.withAllocs` / `Nested.entry` (never calling
`ScalarAlloc.execAllocs` directly in the test). -/
private def launchArgsOf (p : Program) (T bx tx : Nat)
    (tensors : List (Name × Expr.Scalar) := []) : Except String ScaleArgs := do
  let p' := UnifiedLaunch.dropRankTensor p
  let (allocs?, _) ← prepared p'
  let a0 := mkArgs T bx tx (bindersOf p') [] tensors
  let th := Nested.withAllocs allocs? fun act => if act == a0.threadAgent then some a0 else none
  match th a0.threadAgent with
  | some a => .ok a
  | none => .error "missing thread in Nested.withAllocs"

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

private def isErrEq {α : Type} (x : Except String α) (msg : String) : Bool :=
  match x with
  | .error e => e == msg
  | .ok _ => Bool.false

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

/-- Allocation lookup for bodies without `T.alloc_var` (K22 `T.alloc_shared`/`T.alloc_local`) and
unrewritten pass-level bodies (K28 `T.alloc_shared`), using `Alloc.form` directly without calling
`ScalarAlloc.execAlloc`. -/
private def rawAllocByName (p : Program) (n : Name) : Option Allocation :=
  let assigns := collectStmts (fun
    | .assign (.variable m) (.call _ _) => m == n
    | _ => Bool.false) (bodyOf p)
  assigns.findSome? fun
    | .assign (.variable m) (.call c as) =>
      match Alloc.form .tileScale c as with
      | .ok form => some ⟨m, form⟩
      | .error _ => none
    | _ => none

/-- Allocation lookup strictly from the launch's `Nested.withAllocs` / `Nested.entry` `ScaleArgs`
(for bodies with `T.alloc_var`: K23, K25, K26). -/
private def launchAllocClears (p : Program) (T bx tx : Nat) (n : Name) : Bool :=
  match launchArgsOf p T bx tx with
  | .ok a =>
    match a.allocs.find? (·.name == n) with
    | some al => allocClears a al
    | none => Bool.false
  | .error _ => Bool.false

/-- Extract every statement in `c.todo` matching `pred`, require at least one match, and verify
every match steps cleanly with `Expr.step` from `c.frame (σ2 [])` augmented with `extraNames` and
optional allocations `allocs` (allocated via `Exec.allocate`). -/
private def extractedStmtsStep (c : Cursor) (pred : Statement → Bool)
    (extraNames : List (Name × Expr.Scalar) := baseConsts)
    (allocArgs? : Option (ScaleArgs × List Name) := none) : Bool :=
  let stmts := collectStmts pred c.todo
  let fBase : Expr.Frame := { c.frame (σ2 []) with names := extraNames ++ c.names }
  let fReady : Except String Expr.Frame :=
    match allocArgs? with
    | none => .ok fBase
    | some (a, names) =>
      names.foldlM (fun f n =>
        match a.allocs.find? (·.name == n) with
        | some al => Exec.allocate a.worker.storage a.worker.cta f al a.worker.tid a.worker.consts
        | none => .error "missing launch allocation") fBase
  match fReady with
  | .error _ => Bool.false
  | .ok f => !stmts.isEmpty && stmts.all fun s => (Expr.step f s).isOk

/-! ## `#2887` `NamedSyncCut` plugged into `UnifiedLaunch.CutSlot` + launch-program cut helper -/

/-- Plugs `#2887` `Cursor.resolveNamedBarrier r named` into `UnifiedLaunch.CutSlot`. -/
def namedBarrierSlot (r : TileLangNamedBarrier.NamedBarrierReading) (named : List Nat) :
    UnifiedLaunch.CutSlot :=
  { named := named
    resolveNamed := some fun q s a => Cursor.resolveNamedBarrier r named q s a }

/-- Under `0 ∉ named` (so every declared barrier id `id ∈ named` uses `.phase c id` rather than
owner decision (c)'s shared `blockPhaseId`), `namedBarrierSlot r named` satisfies
`UnifiedLaunch.CutSlot.Sound`. -/
theorem namedBarrierSlot_sound (r : TileLangNamedBarrier.NamedBarrierReading)
    {named : List Nat} (h0 : 0 ∉ named) : (namedBarrierSlot r named).Sound := by
  intro q s a n h
  obtain ⟨c, g, t, idExpr, countExpr, id, count, threads, k, rfl, _, _, _, _, _, hmem, _, _, _, _, hn⟩ :=
    Cursor.resolveNamedBarrier_spec h
  subst hn
  have hne0 : id ≠ 0 := fun heq => h0 (heq ▸ hmem)
  have hobj : NamedSyncCut.phaseObject named c threads id = .phase c id := by
    simp [NamedSyncCut.phaseObject, TileLangNamedBarrier.namedPhaseObject, hne0]
  refine ⟨rfl, rfl, rfl, ⟨c, id, hmem, ?_⟩, ?_⟩
  · by_cases hev : k % 2 = 0
    · left
      exact ⟨.add, 1, .atomic .cta .release, by simp [NamedSyncCut.half, hev, hobj]⟩
    · right
      exact ⟨.ge, (k / 2 + 1) * count, .atomic .cta .acquire, by simp [NamedSyncCut.half, hev, hobj]⟩
  · intro rs p' hsc hp'
    cases hp'
    intro nm reg hmem'
    simp only [Cursor.namedBarrierNext, List.mem_cons, Prod.mk.injEq] at hmem'
    rcases hmem' with ⟨_, hreg⟩ | htail
    · cases hreg
    · exact hsc nm reg htail

/-- General launch-program cut lemma for any communication `.invoke` site `s`: at a clean cursor
headed by `s`, `(UnifiedLaunch.programWith slot ctx layout fuel lib).next (.ok p) σ` evaluates
directly via `UnifiedLaunch.resolveCut slot`. -/
theorem programWith_next_invoke {slot : UnifiedLaunch.CutSlot} {ctx : Worker}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {fuel : Nat} {lib : Ops.Library}
    {p : Cursor} {fn : Name} {args : List Argument} {ss : List Statement} {σ : DistState}
    {ev : Next (Except String Cursor)}
    (hpend : p.pending = none) (hterm : p.terminal = none)
    (htodo : p.todo = .invoke fn args :: ss)
    (hsite : Cursor.site p.signals (.invoke fn args) = Bool.true)
    (hres : UnifiedLaunch.resolveCut slot (Cursor.start (p.frame σ) ss p.signals) (.invoke fn args)
        ctx.agent layout = .ok ev) :
    (UnifiedLaunch.programWith slot ctx layout fuel lib).next (.ok p) σ = ev := by
  have hstop : Unroll.stop p.signals (.invoke fn args) = Bool.true := by simp [Unroll.stop, hsite]
  have hunit : Unroll.unitHead? p.signals (.invoke fn args) = none := Unroll.unitHead_site hsite
  have hcut : UnifiedLaunch.cutInWith slot ctx layout (Nested.resume p (.invoke fn args :: ss))
      (p.frame σ) = .ok ev := by
    cases p with
    | mk names fixed floats todo signals pending terminal =>
      dsimp only at hterm htodo hsite hunit hres
      subst hterm htodo
      have hrest : (Cursor.mk names fixed floats (.invoke fn args :: ss) signals none none).rest =
          .invoke fn args :: ss := by
        simp [Cursor.rest, hsite]
      simp only [Nested.resume]
      rw [UnifiedLaunch.cutInWith]
      dsimp only
      split
      · rename_i _ _ _ _ _ hu
        rw [hunit] at hu
        cases hu
      · simp only [UnifiedLaunch.cutAfterWith, hrest]
        exact hres
  have hchk : UnifiedLaunch.checkWith slot ctx layout p (.invoke fn args :: ss) (p.frame σ) =
      .ok () := by
    simp [UnifiedLaunch.checkWith, hcut]
  have hwalk : (UnifiedLaunch.walkWith slot ctx layout fuel p lib).run (p.frame σ) =
      .ok (p.frame σ, .invoke fn args :: ss) := by
    simp [UnifiedLaunch.walkWith, hpend, htodo, LocalWord.writeback, Walk.seq, Fx.ok,
      CursorWhile.walkL, CursorWhile.walkLWith, CursorWhile.walkSWith, hstop, Walk.leaf, hchk,
      bind, Except.bind]
  show ((UnifiedLaunch.walkWith slot ctx layout fuel p lib).run (p.frame σ) >>= fun fr =>
      UnifiedLaunch.cutInWith slot ctx layout (Nested.resume p fr.2) fr.1).toOption.getD .finish = ev
  rw [hwalk]
  simp [hcut, bind, Except.bind, Except.toOption]

private def k2526NamedStmt : Statement :=
  .invoke `T.sync_threads [.pos (.ident `responsible_rank), .pos (.ident `num_threads_per_rank)]

private def k28NamedStmt : Statement :=
  .invoke `T.sync_threads [.pos (.ident `send_rank_id), .pos (.ident `threads_per_rank)]

private def warpSyncStmt : Statement :=
  .invoke `T.sync_warp []

private def syncWarpCursor (threads : Nat) : Cursor :=
  Cursor.start ⟨σ2 [], [(SyncCut.threadsName, .integer threads)], [], none⟩ [warpSyncStmt]

private def namedSyncCursor (threads id count : Nat) (s : Statement) : Cursor :=
  Cursor.start ⟨σ2 [], [(SyncCut.threadsName, .integer threads),
    (`responsible_rank, .integer id), (`send_rank_id, .integer id),
    (`num_threads_per_rank, .integer count), (`threads_per_rank, .integer count)], [], none⟩ [s]

private def singleThread (a : ScaleArgs) : Agent → Option ScaleArgs :=
  fun act => if act = a.threadAgent then some a else none

private theorem phaseName_ne_plain (id : Nat) (nm : String) (h : nm.toList[0]? ≠ some '#') :
    NamedSyncCut.phaseName id ≠ .str .anonymous nm := by
  intro heq
  have hs : ("#named_barrier_phase_" ++ toString id).toList = nm.toList :=
    congrArg String.toList (Name.str.inj heq).2
  rw [String.toList_append] at hs
  have h0 := congrArg (·[0]?) hs
  exact h (by simpa using h0.symm)

private theorem namedSyncCursor_phaseOf (threads id count : Nat) (s : Statement) :
    NamedSyncCut.phaseOf id (Cursor.start ((namedSyncCursor threads id count s).frame (σ2 [])) [] []).names =
      .ok 0 := by
  have h1 : (NamedSyncCut.phaseName id == SyncCut.threadsName) = Bool.false :=
    beq_false_of_ne (NamedSyncCut.phaseName_ne_threadsName id)
  have h2 : (NamedSyncCut.phaseName id == `responsible_rank) = Bool.false :=
    beq_false_of_ne (phaseName_ne_plain id "responsible_rank" (by decide))
  have h3 : (NamedSyncCut.phaseName id == `send_rank_id) = Bool.false :=
    beq_false_of_ne (phaseName_ne_plain id "send_rank_id" (by decide))
  have h4 : (NamedSyncCut.phaseName id == `num_threads_per_rank) = Bool.false :=
    beq_false_of_ne (phaseName_ne_plain id "num_threads_per_rank" (by decide))
  have h5 : (NamedSyncCut.phaseName id == `threads_per_rank) = Bool.false :=
    beq_false_of_ne (phaseName_ne_plain id "threads_per_rank" (by decide))
  simp [namedSyncCursor, Cursor.start, Cursor.frame, NamedSyncCut.phaseOf, List.lookup,
    h1, h2, h3, h4, h5]

private theorem namedSyncCursor_threadsOf (id count : Nat) (s : Statement) :
    SyncCut.threadsOf (Cursor.start ((namedSyncCursor 768 id count s).frame (σ2 [])) [] []).names =
      .ok 768 := by
  simp [namedSyncCursor, Cursor.start, Cursor.frame, SyncCut.threadsOf, SyncCut.threadsName]

/-! ## K22 (`GetDispatchLayout.program`, 5/5 quoted-launch cleared: `K22.1`–`K22.5`) -/

private def k22P := VeriTile.Bench.References.GetDispatchLayout.program
private def k22A := mkArgs 256 0 0 (bindersOf k22P)
-- K22 has `is_in_rank = T.alloc_local([ranks_per_sm], "int32")` inside a serial loop and stays on
-- `UnifiedLaunch.threadLaunchAt` (`Nested.threadLaunchAt`, without the Scoped rewrite; see
-- `LaunchRewrite.lean` module doc).
private def k22Start := startRawOf k22P 256 0 0

-- K22.1 (H, DL:72): host prelude `num_sms = T.ceildiv(...) + T.ceildiv(...)`
#guard match Alloc.parts k22P with
  | .ok pts =>
    let f0 : Expr.Frame := ⟨σ2 [], baseConsts, [], none⟩
    let pre := pts.outside.filter fun
      | .assign _ (.call `T.dynamic _) => Bool.false | _ => Bool.true
    (pre.foldlM Expr.step f0).isOk
  | .error _ => Bool.false
-- K22.2 (P2, DL:88): `tokens_per_expert_per_thread = T.alloc_shared([threads, experts_per_sm], "int32")`
#guard match rawAllocByName k22P `tokens_per_expert_per_thread with | some al => allocClears k22A al | none => Bool.false
-- K22.3 (P3, DL:112): extracted `sm_begin = T.ceildiv(num_experts, experts_per_sm)` stepped on `k22Start`
#guard isOkC k22Start fun c => extractedStmtsStep c (hasDirectCallS `T.ceildiv)
-- K22.4 (P2, DL:119): `tokens_per_rank_per_thread = T.alloc_shared([threads, ranks_per_sm], "int32")`
#guard match rawAllocByName k22P `tokens_per_rank_per_thread with | some al => allocClears k22A al | none => Bool.false
-- K22.5 (P2, DL:128): `is_in_rank = T.alloc_local([ranks_per_sm], "int32")`
#guard match rawAllocByName k22P `is_in_rank with | some al => allocClears k22A al | none => Bool.false

/-! ## K23 (`NotifyDispatchPatched.programP1`, 9/9 quoted-launch cleared: `K23.1`–`K23.9`) -/

private def k23P := VeriTile.Bench.References.NotifyDispatchPatched.programP1
private def k23BoolTensor : Name × Expr.Scalar :=
  (`is_token_in_rank, .region ⟨⟨.global 0, ⟨"is_token_in_rank"⟩, 0⟩, Expr.denseAxes [4, 2], .bool, Bool.false⟩)
private def k23Start := startOf k23P 128 1 0 [k23BoolTensor]
private def k23Cells : List Name :=
  match launchArgsOf k23P 128 1 0 with
  | .ok a => Unroll.threadScalarCells a.allocs
  | .error _ => []

-- K23.1 (P3, DD:57): extracted `(lane_id, warp_id) = (tx % 32, tx // 32)` stepped on `k23Start`
#guard isOkC k23Start fun c =>
  extractedStmtsStep c (fun
    | .assign (.unpack [`lane_id, `warp_id]) _ => Bool.true
    | _ => Bool.false) ((`tx, .integer 33) :: baseConsts)
-- K23.2 (P5, DD:67 Nested) & K23.3 (P5, DD:67 Unroll): `for i in T.serial(num_local_experts):`
#guard isOkC k23Start fun c => loopClearsAt k23Cells c.todo `i
#guard isOkC k23Start fun c => loopClearsAt k23Cells c.todo `i
-- K23.4 (P2, DD:81): `sum = T.alloc_local([1], "int32")` through `Nested.withAllocs`
#guard launchAllocClears k23P 128 1 0 `sum
-- K23.5 (P3, DD:85): extracted `sum[0] = T.ceildiv(sum[0], expert_alignment) * expert_alignment` stepped on `k23Start`
#guard match k23Start, launchArgsOf k23P 128 1 0 with
  | .ok c, .ok a => extractedStmtsStep c (hasDirectCallS `T.ceildiv) baseConsts (some (a, [`sum]))
  | _, _ => Bool.false
-- K23.6 (P3, DD:103): extracted `num_tokens_per_channel = T.truncdiv(...)` stepped on `k23Start`
#guard isOkC k23Start fun c => extractedStmtsStep c (hasDirectCallS `T.truncdiv)
-- K23.7 (P3, DD:110): `cnt[0] += is_token_in_rank[i, dst_rank]` promoted via `ScalarRewrite`
#guard isOkC k23Start fun c =>
  let bad := collectStmts (fun
    | .update (.index `cnt _) .add (.index `is_token_in_rank _) => Bool.true | _ => Bool.false) c.todo
  bad.isEmpty
-- K23.8 (P4, DD:111): `T.warp_reduce_sum` lowered via `WarpShuffle`
#guard isOkC k23Start fun c => !hasCallL `T.warp_reduce_sum c.todo
-- K23.9 (P4, DD:112): `if T.shuffle_elect(32):` lowered via `ShuffleElect`
#guard isOkC k23Start fun c => !ShuffleElect.hasElectL c.todo

/-! ## K27 (`CachedNotifyCombinePatched.program`, 5/6 quoted-launch cleared: `K27.2`–`K27.6`) -/

private def k27P := VeriTile.Bench.References.CachedNotifyCombinePatched.program
private def k27Start := startOf k27P 128 1 0
private def k27Cells : List Name :=
  match launchArgsOf k27P 128 1 0 with
  | .ok a => Unroll.threadScalarCells a.allocs
  | .error _ => []

-- K27.2 (P3, DC:47): extracted `tokens_per_channel = T.ceildiv(num_recv_tokens, num_channels)` stepped on `k27Start`
#guard isOkC k27Start fun c => extractedStmtsStep c (hasDirectCallS `T.ceildiv)
-- K27.3 (P5, DC:52 Nested) & K27.4 (P5, DC:52 Unroll): `for token_idx_tail in T.serial(..., -32):`
#guard isOkC k27Start fun c => loopClearsAt k27Cells c.todo `token_idx_tail
#guard isOkC k27Start fun c => loopClearsAt k27Cells c.todo `token_idx_tail
-- K27.5 (P4, DC:62): `T.tvm_warp_shuffle` lowered
#guard isOkC k27Start fun c => !hasCallL `T.tvm_warp_shuffle c.todo
-- K27.6 (P4, DC:45): `T.thread_return()` eliminated
#guard isOkC k27Start fun c => !ThreadReturn.hasReturn c.todo

/-! ## K25 (`DispatchPatched.programP1P2`, 20/22 quoted-launch cleared: `K25.1`–`K25.10`, `K25.12`–`K25.20`, `K25.22`) -/

private def k25P := VeriTile.Bench.References.DispatchPatched.programP1P2
private def k25Norm := UnifiedLaunch.dropRankTensor k25P
private def k25Start0 := startOf k25P 768 0 0
private def k25Start32 := startOf k25P 768 0 32
private def k25StartRecv := startOf k25P 768 1 0
private def k25A0 := mkArgs 768 0 0 (bindersOf k25Norm)
private def k25Cells : List Name :=
  match launchArgsOf k25P 768 0 32 with
  | .ok a => Unroll.threadScalarCells a.allocs
  | .error _ => []

-- K25.1 (P1, DD:382 `idx_value` int64 & DD:394 `weight_value` float32): allocations strictly from
-- `Nested.withAllocs` / `Nested.entry` clear `Exec.allocate` (removing `ScalarAlloc.execAllocs`
-- from `Nested.entry`/`withAllocs` turns this guard RED).
#guard match launchArgsOf k25P 768 0 32 with
  | .ok a =>
    !a.allocs.isEmpty &&
    (a.allocs.find? (·.name == `idx_value)).isSome &&
    (a.allocs.find? (·.name == `weight_value)).isSome &&
    a.allocs.all (allocClears a)
  | .error _ => Bool.false
-- K25 `DD:388`/`DD:400` `#st_value` per-site fix (#3008): all 7 hoisted `T.st` temporaries are distinct (`Nodup`)
#guard match prepared k25Norm with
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
-- K25.3 (P6, DD:317/339): `T.sync_warp()` extracted from `k25Start0.todo` AND resolved through
-- `UnifiedLaunch.rewrittenLaunchAt`'s own `.program` (`programWith {}`, `CutSlot.Sound.default`).
#guard isOkC k25Start0 fun c =>
  (collectStmts (fun s => s == warpSyncStmt) c.todo).length ≥ 2
theorem k25_3_syncWarp_on_launch (fuel : Nat) (plan : Ops.FillPlan) (env : Dist.Launch Unit)
    {allocs : Option (List Allocation)} {code : List Statement}
    (hb : UnifiedLaunch.launchBody (outerOf k25Norm) (bodyOf k25Norm) = .ok (allocs, code)) :
    ((UnifiedLaunch.rewrittenLaunchAt 0 fuel plan env (σ2 []) (singleThread k25A0)
        (outerOf k25Norm) (bodyOf k25Norm) [] none {}).program k25A0.threadAgent).next
      (.ok (syncWarpCursor 768)) (σ2 []) =
    .emitGroup ⟨.thread cta0 0 0, WarpSyncCut.half [] cta0 0 0, .noValue⟩ []
      (fun _ => .ok ((Cursor.start ⟨σ2 [], [(SyncCut.threadsName, .integer 768)], [], none⟩ []).warpBarrierNext
        warpSyncStmt 0)) := by
  rw [UnifiedLaunch.rewrittenLaunchAt_program hb (by simp [singleThread])]
  have hag : (Nested.entry allocs k25A0).worker.agent = .thread cta0 0 0 := by
    cases allocs <;>
      simp [Nested.entry, k25A0, mkArgs, ScaleArgs.worker, ScaleArgs.execContext,
        Worker.agent, ScaleArgs.warpIdx, ScaleArgs.linearThreadIdx, cta0]
  have hw : (Cursor.start ((syncWarpCursor 768).frame (σ2 [])) [] []).resolveWarpBarrier []
      warpSyncStmt (Nested.entry allocs k25A0).worker.agent =
      .ok (.emitGroup ⟨.thread cta0 0 0, WarpSyncCut.half [] cta0 0 0, .noValue⟩ []
        fun _ => .ok ((Cursor.start ⟨σ2 [], [(SyncCut.threadsName, .integer 768)], [], none⟩ []).warpBarrierNext
          warpSyncStmt 0)) := by
    rw [hag]
    exact Cursor.resolveWarpBarrier_spec []
      (Cursor.start ⟨σ2 [], [(SyncCut.threadsName, .integer 768)], [], none⟩ []) warpSyncStmt
      (c := cta0) (w := 0) (t := 0) (threads := 768) (k := 0)
      (by decide) (by decide) (by decide) (by decide)
  exact UnifiedLaunch.programWith_next_sync_warp rfl rfl rfl hw
-- K25.4 (P3, DD:320): extracted `num_tokens_per_channel = T.truncdiv(...)` stepped on `k25Start0`
#guard isOkC k25Start0 fun c => extractedStmtsStep c (hasDirectCallS `T.truncdiv)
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
-- K25.10 (P6, DD:410/461/509): `T.sync_threads(responsible_rank, num_threads_per_rank)` extracted
-- from `k25Start0.todo` (all 3 sites) AND resolved through `UnifiedLaunch.rewrittenLaunchAt`'s own
-- `.program` with `#2887` `namedBarrierSlot` (proved `CutSlot.Sound` for `named := [1]` + owner
-- decision (c) checked at `id = 0` with `named := [0, 1]`).
#guard isOkC k25Start0 fun c =>
  (collectStmts (fun s => s == k2526NamedStmt) c.todo).length == 3
theorem k25_10_namedBarrier_on_launch (r : TileLangNamedBarrier.NamedBarrierReading)
    (fuel : Nat) (plan : Ops.FillPlan) (env : Dist.Launch Unit)
    {allocs : Option (List Allocation)} {code : List Statement}
    (hb : UnifiedLaunch.launchBody (outerOf k25Norm) (bodyOf k25Norm) = .ok (allocs, code))
    (named : List Nat) (id : Nat) (hmem : id ∈ named) :
    ((UnifiedLaunch.rewrittenLaunchAt 0 fuel plan env (σ2 []) (singleThread k25A0)
        (outerOf k25Norm) (bodyOf k25Norm) [] none (namedBarrierSlot r named)).program
        k25A0.threadAgent).next
      (.ok (namedSyncCursor 768 id 96 k2526NamedStmt)) (σ2 []) =
    .emitGroup ⟨.thread cta0 0 0, NamedSyncCut.half named cta0 768 id 96 0, .noValue⟩ []
      (fun _ => .ok ((Cursor.start ((namedSyncCursor 768 id 96 k2526NamedStmt).frame (σ2 [])) [] []).namedBarrierNext
        k2526NamedStmt id 0)) := by
  rw [UnifiedLaunch.rewrittenLaunchAt_program hb (by simp [singleThread])]
  have hag : (Nested.entry allocs k25A0).worker.agent = .thread cta0 0 0 := by
    cases allocs <;>
      simp [Nested.entry, k25A0, mkArgs, ScaleArgs.worker, ScaleArgs.execContext,
        Worker.agent, ScaleArgs.warpIdx, ScaleArgs.linearThreadIdx, cta0]
  refine programWith_next_invoke rfl rfl rfl (by simp [namedSyncCursor, Cursor.start]; decide) ?_
  dsimp only [k2526NamedStmt]
  rw [UnifiedLaunch.resolveCut_named_slot _ rfl, hag]
  exact Cursor.resolveNamedBarrier_thread
    (idExpr := .ident `responsible_rank) (countExpr := .ident `num_threads_per_rank)
    (id := id) (count := 96) (threads := 768) (k := 0)
    rfl (by decide) (by decide)
    (by simp [namedSyncCursor, Cursor.start, Cursor.frame, Expr.eval, List.lookup, SyncCut.threadsName]; rfl)
    (by simp [namedSyncCursor, Cursor.start, Cursor.frame, Expr.eval, List.lookup, SyncCut.threadsName]; rfl)
    hmem (by decide) (by decide)
    (namedSyncCursor_threadsOf id 96 k2526NamedStmt)
    (namedSyncCursor_phaseOf 768 id 96 k2526NamedStmt)
-- Footprint soundness of the K25 unified launch with `#2887` `namedBarrierSlot r [1]`:
theorem k25_10_launch_footprints (r : TileLangNamedBarrier.NamedBarrierReading)
    (fuel : Nat) (plan : Ops.FillPlan) (env : Dist.Launch Unit)
    {allocs : Option (List Allocation)} {code : List Statement}
    (hb : UnifiedLaunch.launchBody (outerOf k25Norm) (bodyOf k25Norm) = .ok (allocs, code))
    (actor : Agent) (pc : Except String Cursor)
    (hs : ∀ a p, singleThread k25A0 actor = some a → pc = .ok p → Expr.Scoped a.threadAgent p.names) :
    (((UnifiedLaunch.rewrittenLaunchAt 0 fuel plan env (σ2 []) (singleThread k25A0)
        (outerOf k25Norm) (bodyOf k25Norm) [] none (namedBarrierSlot r [1])).program actor).segment
      pc).FootprintSound :=
  UnifiedLaunch.rewrittenLaunchAt_footprints hb actor pc hs
-- K25.12 (P4, DD:440) & K25.13 (P4, DD:442): `total_offset` / `num_tokens_to_recv` `T.tvm_warp_shuffle`
#guard isOkC k25StartRecv fun c => !hasCallL `T.tvm_warp_shuffle c.todo
#guard isOkC k25Start0 fun c => !hasCallL `T.tvm_warp_shuffle c.todo
-- K25.14 (P2, DD:445): `shared_channel_tail_idx = T.alloc_shared([num_ranks], "int32")` through `Nested.withAllocs`
#guard launchAllocClears k25P 768 0 32 `shared_channel_tail_idx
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

/-! ## K26 (`CachedDispatchPatched.programP1`, 19/19 quoted-launch cleared: `K26.1`–`K26.19`) -/

private def k26P := VeriTile.Bench.References.CachedDispatchPatched.programP1
private def k26Norm := UnifiedLaunch.dropRankTensor k26P
private def k26Start0 := startOf k26P 768 0 0
private def k26StartRecv := startOf k26P 768 1 0
private def k26A0 := mkArgs 768 0 0 (bindersOf k26Norm)
private def k26Cells : List Name :=
  match launchArgsOf k26P 768 0 0 with
  | .ok a => Unroll.threadScalarCells a.allocs
  | .error _ => []

-- K26.1 (P1, DD:682): `UnifiedLaunch.launchBody` + `Nested.withAllocs` clear on K26
#guard (prepared k26Norm).isOk
-- K26.2 (P4, DD:581/615): `T.shuffle_elect(32)` in `if`
#guard isOkC k26Start0 fun c => !ShuffleElect.hasElectL c.todo
-- K26.3 (P6, DD:587/608): `T.sync_warp()` extracted from `k26Start0.todo` AND resolved through
-- `UnifiedLaunch.rewrittenLaunchAt`'s own `.program` (`programWith {}`, `CutSlot.Sound.default`).
#guard isOkC k26Start0 fun c =>
  (collectStmts (fun s => s == warpSyncStmt) c.todo).length ≥ 2
theorem k26_3_syncWarp_on_launch (fuel : Nat) (plan : Ops.FillPlan) (env : Dist.Launch Unit)
    {allocs : Option (List Allocation)} {code : List Statement}
    (hb : UnifiedLaunch.launchBody (outerOf k26Norm) (bodyOf k26Norm) = .ok (allocs, code)) :
    ((UnifiedLaunch.rewrittenLaunchAt 0 fuel plan env (σ2 []) (singleThread k26A0)
        (outerOf k26Norm) (bodyOf k26Norm) [] none {}).program k26A0.threadAgent).next
      (.ok (syncWarpCursor 768)) (σ2 []) =
    .emitGroup ⟨.thread cta0 0 0, WarpSyncCut.half [] cta0 0 0, .noValue⟩ []
      (fun _ => .ok ((Cursor.start ⟨σ2 [], [(SyncCut.threadsName, .integer 768)], [], none⟩ []).warpBarrierNext
        warpSyncStmt 0)) := by
  rw [UnifiedLaunch.rewrittenLaunchAt_program hb (by simp [singleThread])]
  have hag : (Nested.entry allocs k26A0).worker.agent = .thread cta0 0 0 := by
    cases allocs <;>
      simp [Nested.entry, k26A0, mkArgs, ScaleArgs.worker, ScaleArgs.execContext,
        Worker.agent, ScaleArgs.warpIdx, ScaleArgs.linearThreadIdx, cta0]
  have hw : (Cursor.start ((syncWarpCursor 768).frame (σ2 [])) [] []).resolveWarpBarrier []
      warpSyncStmt (Nested.entry allocs k26A0).worker.agent =
      .ok (.emitGroup ⟨.thread cta0 0 0, WarpSyncCut.half [] cta0 0 0, .noValue⟩ []
        fun _ => .ok ((Cursor.start ⟨σ2 [], [(SyncCut.threadsName, .integer 768)], [], none⟩ []).warpBarrierNext
          warpSyncStmt 0)) := by
    rw [hag]
    exact Cursor.resolveWarpBarrier_spec []
      (Cursor.start ⟨σ2 [], [(SyncCut.threadsName, .integer 768)], [], none⟩ []) warpSyncStmt
      (c := cta0) (w := 0) (t := 0) (threads := 768) (k := 0)
      (by decide) (by decide) (by decide) (by decide)
  exact UnifiedLaunch.programWith_next_sync_warp rfl rfl rfl hw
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
-- K26.9 (P6, DD:652/703/738): `T.sync_threads(responsible_rank, num_threads_per_rank)` extracted
-- from `k26Start0.todo` (all 3 sites) AND resolved through `UnifiedLaunch.rewrittenLaunchAt`'s own
-- `.program` with `#2887` `namedBarrierSlot` (proved `CutSlot.Sound` for `named := [1]` + owner
-- decision (c) checked at `id = 0` with `named := [0, 1]`).
#guard isOkC k26Start0 fun c =>
  (collectStmts (fun s => s == k2526NamedStmt) c.todo).length == 3
theorem k26_9_namedBarrier_on_launch (r : TileLangNamedBarrier.NamedBarrierReading)
    (fuel : Nat) (plan : Ops.FillPlan) (env : Dist.Launch Unit)
    {allocs : Option (List Allocation)} {code : List Statement}
    (hb : UnifiedLaunch.launchBody (outerOf k26Norm) (bodyOf k26Norm) = .ok (allocs, code))
    (named : List Nat) (id : Nat) (hmem : id ∈ named) :
    ((UnifiedLaunch.rewrittenLaunchAt 0 fuel plan env (σ2 []) (singleThread k26A0)
        (outerOf k26Norm) (bodyOf k26Norm) [] none (namedBarrierSlot r named)).program
        k26A0.threadAgent).next
      (.ok (namedSyncCursor 768 id 96 k2526NamedStmt)) (σ2 []) =
    .emitGroup ⟨.thread cta0 0 0, NamedSyncCut.half named cta0 768 id 96 0, .noValue⟩ []
      (fun _ => .ok ((Cursor.start ((namedSyncCursor 768 id 96 k2526NamedStmt).frame (σ2 [])) [] []).namedBarrierNext
        k2526NamedStmt id 0)) := by
  rw [UnifiedLaunch.rewrittenLaunchAt_program hb (by simp [singleThread])]
  have hag : (Nested.entry allocs k26A0).worker.agent = .thread cta0 0 0 := by
    cases allocs <;>
      simp [Nested.entry, k26A0, mkArgs, ScaleArgs.worker, ScaleArgs.execContext,
        Worker.agent, ScaleArgs.warpIdx, ScaleArgs.linearThreadIdx, cta0]
  refine programWith_next_invoke rfl rfl rfl (by simp [namedSyncCursor, Cursor.start]; decide) ?_
  dsimp only [k2526NamedStmt]
  rw [UnifiedLaunch.resolveCut_named_slot _ rfl, hag]
  exact Cursor.resolveNamedBarrier_thread
    (idExpr := .ident `responsible_rank) (countExpr := .ident `num_threads_per_rank)
    (id := id) (count := 96) (threads := 768) (k := 0)
    rfl (by decide) (by decide)
    (by simp [namedSyncCursor, Cursor.start, Cursor.frame, Expr.eval, List.lookup, SyncCut.threadsName]; rfl)
    (by simp [namedSyncCursor, Cursor.start, Cursor.frame, Expr.eval, List.lookup, SyncCut.threadsName]; rfl)
    hmem (by decide) (by decide)
    (namedSyncCursor_threadsOf id 96 k2526NamedStmt)
    (namedSyncCursor_phaseOf 768 id 96 k2526NamedStmt)
theorem k26_9_launch_footprints (r : TileLangNamedBarrier.NamedBarrierReading)
    (fuel : Nat) (plan : Ops.FillPlan) (env : Dist.Launch Unit)
    {allocs : Option (List Allocation)} {code : List Statement}
    (hb : UnifiedLaunch.launchBody (outerOf k26Norm) (bodyOf k26Norm) = .ok (allocs, code))
    (actor : Agent) (pc : Except String Cursor)
    (hs : ∀ a p, singleThread k26A0 actor = some a → pc = .ok p → Expr.Scoped a.threadAgent p.names) :
    (((UnifiedLaunch.rewrittenLaunchAt 0 fuel plan env (σ2 []) (singleThread k26A0)
        (outerOf k26Norm) (bodyOf k26Norm) [] none (namedBarrierSlot r [1])).program actor).segment
      pc).FootprintSound :=
  UnifiedLaunch.rewrittenLaunchAt_footprints hb actor pc hs
-- K26.10 (P4, DD:663): `if T.shuffle_elect(96):`
#guard isOkC (startOf k26P 768 0 96) fun c => !ShuffleElect.hasElectL c.todo
-- K26.11 (P4, DD:682) & K26.12 (P4, DD:684): `T.tvm_warp_shuffle`
#guard isOkC k26StartRecv fun c => !hasCallL `T.tvm_warp_shuffle c.todo
#guard isOkC k26Start0 fun c => !hasCallL `T.tvm_warp_shuffle c.todo
-- K26.13 (P2, DD:687): `shared_channel_tail_idx = T.alloc_shared([num_ranks], "int32")` through `Nested.withAllocs`
#guard launchAllocClears k26P 768 0 0 `shared_channel_tail_idx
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

/-! ## K28 (`CombinePatched.programP1`): 16 pre-`DC:276` pass-level rows (`K28.3`–`K28.18`)
(NOT claimed cleared on the quoted K28 generated launch until owner-blocked gap 2 `DC:294` is lifted) -/

private def k28P := VeriTile.Bench.References.CombinePatched.programP1
private def k28Norm := UnifiedLaunch.dropRankTensor k28P
private def k28Start0 := startRawOf k28P 768 0 0
private def k28StartRecv := startRawOf k28P 768 1 32
private def k28A := mkArgs 768 1 32 (bindersOf k28Norm)
private def k28A0 := mkArgs 768 0 0 (bindersOf k28Norm)

-- K28.3 (P5, DC:171): `while (token_idx < token_end_idx):`
#guard isOkC k28Start0 fun c => whileClearsAt c.todo `token_idx
-- K28.4 (P4, DC:174/200/217/349): `if T.shuffle_elect(32):`
#guard isOkC k28Start0 fun c => !ShuffleElect.hasElectL c.todo
-- K28.5 (P6, DC:180): `T.sync_warp()` extracted from `k28Start0.todo` + resolved via `programWith {}`
#guard isOkC k28Start0 fun c =>
  (collectStmts (fun s => s == warpSyncStmt) c.todo).length ≥ 1
theorem k28_5_syncWarp_passLevel (fuel : Nat) :
    (UnifiedLaunch.programWith {} k28A0.worker emptyLayout fuel).next
      (.ok (syncWarpCursor 768)) (σ2 []) =
    .emitGroup ⟨.thread cta0 0 0, WarpSyncCut.half [] cta0 0 0, .noValue⟩ []
      (fun _ => .ok ((Cursor.start ⟨σ2 [], [(SyncCut.threadsName, .integer 768)], [], none⟩ []).warpBarrierNext
        warpSyncStmt 0)) := by
  have hag : k28A0.worker.agent = .thread cta0 0 0 := by
    simp [k28A0, mkArgs, ScaleArgs.worker, ScaleArgs.execContext, Worker.agent,
      ScaleArgs.warpIdx, ScaleArgs.linearThreadIdx, cta0]
  have hw : (Cursor.start ((syncWarpCursor 768).frame (σ2 [])) [] []).resolveWarpBarrier []
      warpSyncStmt k28A0.worker.agent =
      .ok (.emitGroup ⟨.thread cta0 0 0, WarpSyncCut.half [] cta0 0 0, .noValue⟩ []
        fun _ => .ok ((Cursor.start ⟨σ2 [], [(SyncCut.threadsName, .integer 768)], [], none⟩ []).warpBarrierNext
          warpSyncStmt 0)) := by
    rw [hag]
    exact Cursor.resolveWarpBarrier_spec []
      (Cursor.start ⟨σ2 [], [(SyncCut.threadsName, .integer 768)], [], none⟩ []) warpSyncStmt
      (c := cta0) (w := 0) (t := 0) (threads := 768) (k := 0)
      (by decide) (by decide) (by decide) (by decide)
  exact UnifiedLaunch.programWith_next_sync_warp rfl rfl rfl hw
-- K28.6 (P5, DC:183 Nested) & K28.7 (P5, DC:183 Unroll): `for i in T.serial(send_warp_id_in_rank, ...):`
#guard isOkC k28Start0 fun c => loopClearsAt [] c.todo `i
#guard isOkC k28Start0 fun c => loopClearsAt [] c.todo `i
-- K28.8 (P6, DC:216): `T.sync_threads(send_rank_id, threads_per_rank)` extracted from `k28Start0.todo`
-- + resolved via `programWith (namedBarrierSlot r named)` (pass-level).
#guard isOkC k28Start0 fun c =>
  (collectStmts (fun s => s == k28NamedStmt) c.todo).length == 1
theorem k28_8_namedBarrier_passLevel (r : TileLangNamedBarrier.NamedBarrierReading)
    (fuel : Nat) (named : List Nat) (id : Nat) (hmem : id ∈ named) :
    (UnifiedLaunch.programWith (namedBarrierSlot r named) k28A0.worker emptyLayout fuel).next
      (.ok (namedSyncCursor 768 id 96 k28NamedStmt)) (σ2 []) =
    .emitGroup ⟨.thread cta0 0 0, NamedSyncCut.half named cta0 768 id 96 0, .noValue⟩ []
      (fun _ => .ok ((Cursor.start ((namedSyncCursor 768 id 96 k28NamedStmt).frame (σ2 [])) [] []).namedBarrierNext
        k28NamedStmt id 0)) := by
  refine programWith_next_invoke rfl rfl rfl (by simp [namedSyncCursor, Cursor.start]; decide) ?_
  dsimp only [k28NamedStmt]
  rw [UnifiedLaunch.resolveCut_named_slot _ rfl]
  have hag : k28A0.worker.agent = .thread cta0 0 0 := by
    simp [k28A0, mkArgs, ScaleArgs.worker, ScaleArgs.execContext, Worker.agent,
      ScaleArgs.warpIdx, ScaleArgs.linearThreadIdx, cta0]
  rw [hag]
  exact Cursor.resolveNamedBarrier_thread
    (idExpr := .ident `send_rank_id) (countExpr := .ident `threads_per_rank)
    (id := id) (count := 96) (threads := 768) (k := 0)
    rfl (by decide) (by decide)
    (by simp [namedSyncCursor, Cursor.start, Cursor.frame, Expr.eval, List.lookup, SyncCut.threadsName]; rfl)
    (by simp [namedSyncCursor, Cursor.start, Cursor.frame, Expr.eval, List.lookup, SyncCut.threadsName]; rfl)
    hmem (by decide) (by decide)
    (namedSyncCursor_threadsOf id 96 k28NamedStmt)
    (namedSyncCursor_phaseOf 768 id 96 k28NamedStmt)
-- K28.9 (P4, DC:217): `if T.shuffle_elect(96):`
#guard isOkC (startRawOf k28P 768 0 96) fun c => !ShuffleElect.hasElectL c.todo
-- K28.10 (P2, DC:228): `warp_channel_head_idx = T.alloc_shared([warps, num_ranks], "int32", scope="shared")`
#guard match rawAllocByName k28P `warp_channel_head_idx with | some al => allocClears k28A al | none => Bool.false
-- K28.11 (P2, DC:229): `shared_channel_tail_idx = T.alloc_shared([32], "int32", scope="shared")`
#guard match rawAllocByName k28P `shared_channel_tail_idx with | some al => allocClears k28A al | none => Bool.false
-- K28.12 (P2, DC:230): `warp_retired = T.alloc_shared([warps], "int32", scope="shared")`
#guard match rawAllocByName k28P `warp_retired with | some al => allocClears k28A al | none => Bool.false
-- K28.13 (P5, DC:242): `while (lane_id < num_ranks):`
#guard isOkC k28StartRecv fun c => whileClearsAt c.todo `lane_id
-- K28.14 (P5, DC:246/260 Nested) & K28.15 (P5, DC:246/260 Unroll): `for i in T.serial(1, warps):`
#guard isOkC k28StartRecv fun c => loopClearsAt [] c.todo `i
#guard isOkC k28StartRecv fun c => loopClearsAt [] c.todo `i
-- K28.16 (P3, DC:258/259/262-265) & K28.17 (P3, DC:263): `2 ** 31 - 1` folded
#guard isOkC k28StartRecv fun c => !hasPowL c.todo
#guard isOkC k28Start0 fun c => !hasPowL c.todo
-- K28.18 (P3, DC:270): extracted `num_tokens_per_channel = T.truncdiv(...)` stepped on `k28StartRecv`
#guard isOkC k28StartRecv fun c => extractedStmtsStep c (hasDirectCallS `T.truncdiv)

/-! ## K28 Gap-2 Refusal Guard (`DC:294` inside `DC:276` — `K28.1/24/25/27/28` and the 14 rows behind `DC:276` remain NOT CLEARED) -/

#guard isErrEq (prepared k28Norm) "only scalar allocations inside serial loops"

/-! ## #2804. K25.3/K26.3 and K25.10/K26.9 on the shared-exchange candidate

Check the sites on the generated starts and the two barrier cuts on the candidate launch's
own program at clean barrier PCs. No reachability or exchange-value claim. -/

private def exchangeSites (p : Program) : Bool :=
  match prepared p with
  | .error _ => Bool.false
  | .ok (allocs, code) =>
    let a := Nested.entry allocs (mkArgs 768 0 0 (bindersOf p))
    isOkC (WarpShuffleShared.sharedExchangeStart a (σ2 []) code []) fun c =>
      (collectStmts (fun s => s == warpSyncStmt) c.todo).length == 4 &&
      (collectStmts (fun s => s == k2526NamedStmt) c.todo).length == 3 &&
      !hasCallL `T.tvm_warp_shuffle c.todo

#guard exchangeSites k25Norm
#guard exchangeSites k26Norm

private theorem exchange_next_invoke {slot : UnifiedLaunch.CutSlot} {ctx : Worker}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {fuel : Nat} {lib : Ops.Library}
    {p : Cursor} {fn : Name} {args : List Argument} {ss : List Statement} {σ : DistState}
    {ev : Next (Except String Cursor)}
    (hpend : p.pending = none) (hterm : p.terminal = none)
    (htodo : p.todo = .invoke fn args :: ss)
    (hsite : Cursor.site p.signals (.invoke fn args) = Bool.true)
    (hres : UnifiedLaunch.resolveCut slot (Cursor.start (p.frame σ) ss p.signals) (.invoke fn args)
        ctx.agent layout = .ok ev) :
    (WarpShuffleShared.programWithPhase slot ctx layout fuel lib).next (.ok p) σ = ev := by
  have hstop : Unroll.stop p.signals (.invoke fn args) = Bool.true := by simp [Unroll.stop, hsite]
  have hunit : Unroll.unitHead? p.signals (.invoke fn args) = none := Unroll.unitHead_site hsite
  have hcut : WarpShuffleShared.cutInWithPhase slot ctx layout (Nested.resume p (.invoke fn args :: ss))
      (p.frame σ) = .ok ev := by
    cases p with
    | mk names fixed floats todo signals pending terminal =>
      dsimp only at hterm htodo hsite hunit hres
      subst hterm htodo
      have hrest : (Cursor.mk names fixed floats (.invoke fn args :: ss) signals none none).rest =
          .invoke fn args :: ss := by
        simp [Cursor.rest, hsite]
      simp only [Nested.resume]
      rw [WarpShuffleShared.cutInWithPhase]
      dsimp only
      split
      · rename_i _ _ _ _ _ hu
        rw [hunit] at hu
        cases hu
      · simp only [UnifiedLaunch.cutAfterWith, hrest]
        exact hres
  have hchk : WarpShuffleShared.checkWithPhase slot ctx layout p (.invoke fn args :: ss) (p.frame σ) =
      .ok () := by
    simp [WarpShuffleShared.checkWithPhase, hcut]
  have hwalk : (WarpShuffleShared.walkWithPhase slot ctx layout fuel p lib).run (p.frame σ) =
      .ok (p.frame σ, .invoke fn args :: ss) := by
    simp [WarpShuffleShared.walkWithPhase, hpend, htodo, LocalWord.writeback, Walk.seq, Fx.ok,
      CursorWhile.walkL, CursorWhile.walkLWith, CursorWhile.walkSWith, hstop, Walk.leaf, hchk,
      bind, Except.bind]
  show ((WarpShuffleShared.walkWithPhase slot ctx layout fuel p lib).run (p.frame σ) >>= fun fr =>
      WarpShuffleShared.cutInWithPhase slot ctx layout (Nested.resume p fr.2) fr.1).toOption.getD .finish = ev
  rw [hwalk]
  simp [hcut, bind, Except.bind, Except.toOption]

-- Take the cursor returned by the named arrival at id 1. The return, unlike the
-- arrival, distinguishes an incorrect number of participants.
private def exchangeReturnPC : Cursor :=
  (Cursor.start ((namedSyncCursor 768 1 96 k2526NamedStmt).frame (σ2 [])) [] []).namedBarrierNext
    k2526NamedStmt 1 0

private def ExchangeBarrierSteps (p : Program) : Prop :=
  ∀ (fuel : Nat) (plan : Ops.FillPlan) (env : Dist.Launch Unit)
    {allocs : Option (List Allocation)} {code : List Statement},
    UnifiedLaunch.launchBody (outerOf p) (bodyOf p) = .ok (allocs, code) →
    let a := mkArgs 768 0 0 (bindersOf p)
    (∀ (slot : UnifiedLaunch.CutSlot) (actor : Agent) (pc : Except String Cursor),
      (∀ b q, singleThread a actor = some b → pc = .ok q → Expr.Scoped b.threadAgent q.names) →
      (((WarpShuffleShared.sharedExchangeRewrittenLaunchAt 0 fuel plan env (σ2 []) (singleThread a)
        (outerOf p) (bodyOf p) [] none slot).program actor).segment pc).FootprintSound) ∧
    ((WarpShuffleShared.sharedExchangeRewrittenLaunchAt 0 fuel plan env (σ2 []) (singleThread a)
        (outerOf p) (bodyOf p) [] none {}).program a.threadAgent).next
      (.ok (syncWarpCursor 768)) (σ2 []) =
    .emitGroup ⟨.thread cta0 0 0, WarpSyncCut.half [] cta0 0 0, .noValue⟩ []
      (fun _ => .ok ((Cursor.start ⟨σ2 [], [(SyncCut.threadsName, .integer 768)], [], none⟩ []).warpBarrierNext
        warpSyncStmt 0)) ∧
    (∀ r : TileLangNamedBarrier.NamedBarrierReading,
      ((WarpShuffleShared.sharedExchangeRewrittenLaunchAt 0 fuel plan env (σ2 []) (singleThread a)
        (outerOf p) (bodyOf p) [] none (namedBarrierSlot r [1])).program a.threadAgent).next
        (.ok exchangeReturnPC) (σ2 []) =
      .emitGroup ⟨.thread cta0 0 0,
        .wait (NamedSyncCut.phaseObject [1] cta0 768 1) .ge 96 (.atomic .cta .acquire), .noValue⟩ []
        (fun _ => .ok ((Cursor.start (exchangeReturnPC.frame (σ2 [])) [] []).namedBarrierNext
          k2526NamedStmt 1 1))) ∧
    ∀ (r : TileLangNamedBarrier.NamedBarrierReading) (named : List Nat) (id : Nat), id ∈ named →
    ((WarpShuffleShared.sharedExchangeRewrittenLaunchAt 0 fuel plan env (σ2 []) (singleThread a)
        (outerOf p) (bodyOf p) [] none (namedBarrierSlot r named)).program
        a.threadAgent).next
      (.ok (namedSyncCursor 768 id 96 k2526NamedStmt)) (σ2 []) =
    .emitGroup ⟨.thread cta0 0 0, NamedSyncCut.half named cta0 768 id 96 0, .noValue⟩ []
      (fun _ => .ok ((Cursor.start ((namedSyncCursor 768 id 96 k2526NamedStmt).frame (σ2 [])) [] []).namedBarrierNext
        k2526NamedStmt id 0))

private theorem exchangeBarrierSteps (p : Program) : ExchangeBarrierSteps p := by
  intro fuel plan env allocs code hb
  dsimp only
  have hag : (Nested.entry allocs (mkArgs 768 0 0 (bindersOf p))).worker.agent =
      .thread cta0 0 0 := by
    cases allocs <;>
      simp [Nested.entry, mkArgs, ScaleArgs.worker, ScaleArgs.execContext,
        Worker.agent, ScaleArgs.warpIdx, ScaleArgs.linearThreadIdx, cta0]
  refine ⟨fun _ actor pc hs => WarpShuffleShared.sharedExchangeRewrittenLaunchAt_footprints
    hb actor pc hs, ?_, ?_, ?_⟩
  · rw [WarpShuffleShared.sharedExchangeRewrittenLaunchAt_program hb (by simp [singleThread])]
    have hw : (Cursor.start ((syncWarpCursor 768).frame (σ2 [])) [] []).resolveWarpBarrier []
        warpSyncStmt (Nested.entry allocs (mkArgs 768 0 0 (bindersOf p))).worker.agent =
        .ok (.emitGroup ⟨.thread cta0 0 0, WarpSyncCut.half [] cta0 0 0, .noValue⟩ []
          fun _ => .ok ((Cursor.start ⟨σ2 [], [(SyncCut.threadsName, .integer 768)], [], none⟩ []).warpBarrierNext
            warpSyncStmt 0)) := by
      rw [hag]
      exact Cursor.resolveWarpBarrier_spec []
        (Cursor.start ⟨σ2 [], [(SyncCut.threadsName, .integer 768)], [], none⟩ []) warpSyncStmt
        (c := cta0) (w := 0) (t := 0) (threads := 768) (k := 0)
        (by decide) (by decide) (by decide) (by decide)
    exact WarpShuffleShared.programWithPhase_next_sync_warp rfl rfl rfl hw
  · intro r
    rw [WarpShuffleShared.sharedExchangeRewrittenLaunchAt_program hb (by simp [singleThread])]
    refine exchange_next_invoke rfl rfl rfl (by decide) ?_
    dsimp only [k2526NamedStmt]
    rw [UnifiedLaunch.resolveCut_named_slot _ rfl, hag]
    exact Cursor.resolveNamedBarrier_thread
      (idExpr := .ident `responsible_rank) (countExpr := .ident `num_threads_per_rank)
      (id := 1) (count := 96) (threads := 768) (k := 1)
      rfl (by decide) (by decide)
      (by simp [Expr.eval, exchangeReturnPC, namedSyncCursor, Cursor.start, Cursor.frame,
        Cursor.namedBarrierNext, NamedSyncCut.phaseName, List.lookup, SyncCut.threadsName]; rfl)
      (by simp [Expr.eval, exchangeReturnPC, namedSyncCursor, Cursor.start, Cursor.frame,
        Cursor.namedBarrierNext, NamedSyncCut.phaseName, List.lookup, SyncCut.threadsName]; rfl)
      (by decide) (by decide) (by decide) (by decide) (by decide)
  · intro r named id hmem
    rw [WarpShuffleShared.sharedExchangeRewrittenLaunchAt_program hb (by simp [singleThread])]
    refine exchange_next_invoke rfl rfl rfl (by simp [namedSyncCursor, Cursor.start]; decide) ?_
    dsimp only [k2526NamedStmt]
    rw [UnifiedLaunch.resolveCut_named_slot _ rfl, hag]
    exact Cursor.resolveNamedBarrier_thread
      (idExpr := .ident `responsible_rank) (countExpr := .ident `num_threads_per_rank)
      (id := id) (count := 96) (threads := 768) (k := 0)
      rfl (by decide) (by decide)
      (by simp [namedSyncCursor, Cursor.start, Cursor.frame, Expr.eval, List.lookup, SyncCut.threadsName]; rfl)
      (by simp [namedSyncCursor, Cursor.start, Cursor.frame, Expr.eval, List.lookup, SyncCut.threadsName]; rfl)
      hmem (by decide) (by decide)
      (namedSyncCursor_threadsOf id 96 k2526NamedStmt)
      (namedSyncCursor_phaseOf 768 id 96 k2526NamedStmt)

theorem k25_3_10_exchange : ExchangeBarrierSteps k25Norm := exchangeBarrierSteps _
theorem k26_3_9_exchange : ExchangeBarrierSteps k26Norm := exchangeBarrierSteps _

/-! ## #2804. The first segment of the exchange fixtures

The clean cut checks above do not imply reachability. On the existing two-rank
fixtures, the common prefix stops before the sender/receiver split. Check the
actual generated cursor, including the occurrence writes, without supplying
a PC, a continuation, or a host binding. -/
section
open WarpShuffleShared

private def scalarPrefix : Statement → Bool
  | .assign _ (.integer _) | .assign _ (.binary ..) => Bool.true
  | _ => Bool.false

private def unboundThreads (f : Expr.Frame) : List Statement → Bool
  | [] => Bool.false
  | s :: ss =>
    if scalarPrefix s && !Unroll.stop [] s && !CursorWhile.hasStopOrCtrl [] [s] then
      match Expr.step f s with
      | .error e => e == "unbound name num_threads_per_rank"
      | .ok g => unboundThreads g ss
    else Bool.false

private theorem prefixFails (ctx : Worker) (lib : Ops.Library)
    (chk : List Statement → Expr.Frame → Except String Unit) (fuel : Nat) (k : Walk)
    (ss : List Statement) (f : Expr.Frame) (h : unboundThreads f ss = Bool.true) :
    (CursorWhile.walkL ctx [] chk lib fuel none none ss [] k).run f =
      .error "unbound name num_threads_per_rank" := by
  induction ss generalizing f with
  | nil => simp [unboundThreads] at h
  | cons s ss ih =>
    rw [unboundThreads] at h
    split at h
    · rename_i he
      simp only [Bool.and_eq_true, Bool.not_eq_true'] at he
      obtain ⟨⟨hs, hn⟩, hc⟩ := he
      have head (rest : Walk) :
          (CursorWhile.walkS ctx [] chk lib fuel none none s ss rest).run f =
            Expr.step f s >>= rest.run := by
        cases s <;> simp only [scalarPrefix, Bool.false_eq_true] at hs
        case assign d v =>
          cases v <;> simp only [Bool.false_eq_true] at hs
          all_goals
            simp only [CursorWhile.walkS, CursorWhile.walkSWith, hn, hc, Bool.false_eq_true,
              ↓reduceIte, Walk.seq]
            cases d <;> rfl
      unfold CursorWhile.walkL
      rw [CursorWhile.walkLWith, List.append_nil]
      unfold CursorWhile.walkS at head
      rw [head]
      cases heval : Expr.step f s with
      | error e =>
        rw [heval] at h
        simp at h
        subst e
        rfl
      | ok g =>
        rw [heval] at h
        exact ih g h
    · cases h

private def entryArgs (p : Program) (tx : Nat) := mkArgs 768 0 tx (bindersOf p)

private def entryRefusal (p : Program) (tx : Nat) : Bool :=
  match prepared p with
  | .error _ => Bool.false
  | .ok (allocs, code) =>
    match UnifiedLaunch.elimContinueL code with
    | .error _ => Bool.false
    | .ok body =>
      match ThreadReturn.uniformCheck body with
      | .error _ => Bool.false
      | .ok _ =>
        match sharedExchangeStartAt 0 (Nested.entry allocs (entryArgs p tx)) (σ2 []) code [] none with
        | .error _ => Bool.false
        | .ok q => q.pending.isNone && q.signals.isEmpty && unboundThreads (q.frame (σ2 [])) q.todo

-- Include the original CTA 0 thread 0 and a sender outside warp 0.
#guard entryRefusal k25Norm 0 && entryRefusal k25Norm 32
#guard entryRefusal k26Norm 0 && entryRefusal k26Norm 32

/-- UNSIGNED. A checked scalar-prefix diagnostic on the generated start implies an
actual fault at the initial scheduler state. The premise is evaluated above on
each quoted program. This concerns the unbound fixture, not a host-bound kernel. -/
theorem exchange_entry_fault (p : Program) (tx : Nat) (h : entryRefusal p tx = Bool.true)
    (fuel : Nat) (plan : Ops.FillPlan) (env : Launch Unit) (slot : UnifiedLaunch.CutSlot) :
    let l := sharedExchangeRewrittenLaunchAt 0 fuel plan env (σ2 []) (singleThread (entryArgs p tx))
      (outerOf p) (bodyOf p) [] none slot
    Run l (l.initial (σ2 [])) [] (l.initial (σ2 [])) ∧ Fault l (l.initial (σ2 [])) := by
  intro l
  refine ⟨.nil _, ?_⟩
  unfold entryRefusal prepared at h
  split at h
  · cases h
  rename_i allocs code hb
  split at h
  · cases h
  rename_i body he
  split at h
  · cases h
  rename_i u hu
  split at h
  · cases h
  rename_i pc hp
  simp only [Bool.and_eq_true, Option.isNone_iff_eq_none, List.isEmpty_iff] at h
  obtain ⟨⟨hn, hs⟩, hfail⟩ := h
  let a := entryArgs p tx
  have self : singleThread a a.threadAgent = some a := by simp [singleThread]
  have init : (l.initial (σ2 [])).pc a.threadAgent = some (.ready (.ok pc)) := by
    unfold l
    simp only [Launch.initial, sharedExchangeRewrittenLaunchAt, hb, sharedExchangeLaunchAt, he, hu]
    rw [← Nested.entry_agent allocs a, Nested.withAllocs_entry self]
    simp only [Option.map_some, ↓reduceIte]
    exact congrArg (fun x => some (Dist.Cursor.ready x)) hp
  have dead : ((l.program a.threadAgent).segment (.ok pc)).run (l.initial (σ2 [])).mem = none := by
    unfold l
    rw [sharedExchangeRewrittenLaunchAt_program hb self]
    simp only [programWithPhase, Fx.segment, Walk.fx, walkWithPhase, Walk.seq, hn, hs,
      LocalWord.writeback, Fx.ok, Launch.initial, Cursor.frame, bind, Except.bind]
    rw [prefixFails]
    · rfl
    · exact hfail
  refine .inl ⟨_, _, init, ?_, trivial⟩
  rintro ⟨_, st⟩
  cases st with
  | segment hat hcode _ _ hrun =>
    rw [init] at hat
    cases hat
    rw [hcode, dead] at hrun
    cases hrun
  | fire hat => rw [init] at hat; cases hat

end

/-! ## Start-bound sender check (#2804, #3050)

Use the same launch, with the factory constants bound by P9. The checker
follows the selected branches only up to the first warp cut. It accepts
local scalar calculations and writes to the actor's own storage. -/
section
open WarpShuffleShared
open private lookupView from VeriTile.TileLang.DSL.Expr

private def pureValue : Value → Bool
  | .ident _ | .integer _ | .boolean _ => Bool.true
  | .binary _ x y => pureValue x && pureValue y
  | _ => Bool.false

private def localStore (f : Expr.Frame) (n : Name) (i : Nat) : Except String Expr.Region := do
  let v ← lookupView f n
  v.select (← Expr.subscripts f [.atIndex (.integer i)])

private def plain (a : Agent) (f : Expr.Frame) : Statement → Bool
  | .assign (.variable _) v => pureValue v
  | .assign (.index n [.atIndex (.integer i)]) (.integer j) =>
    match localStore f n i with
    | .ok v => match v.base.space with
      | .local c t => decide (Accessible a (.local c t)) && decide (v.dtype = .int) && decide (j = 0)
      | _ => Bool.false
    | _ => Bool.false
  | _ => Bool.false

private def classify (a : Agent) (f : Expr.Frame) (s : Statement) (ss after : List Statement)
    (go : Expr.Frame → List Statement → List Statement → Option (Expr.Frame × List Statement)) :
    Option (Expr.Frame × List Statement) :=
    if Unroll.stop [] s then
      match s with
      | .invoke fn [] => if fn = `T.sync_warp then some (f, ss ++ after) else none
      | _ => none
    else if CursorWhile.hasStopOrCtrl [] [s] then
      match s with
      | .branch c y z =>
        if pureValue c then
          match Expr.eval f c with
          | .ok (.boolean b) =>
            let arm := if b then y else z
            if arm.isEmpty then go f ss after else go f arm (ss ++ after)
          | _ => none
        else none
      | _ => none
    else if plain a f s then
      (Expr.step f s).toOption.bind fun g => go g ss after
    else none

private def toWarp (a : Agent) :
    Nat → Expr.Frame → List Statement → List Statement → Option (Expr.Frame × List Statement)
  | 0, _, _, _ | _, _, [], _ => none
  | n + 1, f, s :: ss, after =>
    classify a f s ss after (toWarp a n)

private def senderCheck (p : Program) (tx : Nat) : Bool :=
  let a := entryArgs p tx
  match prepared p with
  | .error _ => Bool.false
  | .ok (allocs, code) =>
    match UnifiedLaunch.elimContinueL code with
    | .error _ => Bool.false
    | .ok body =>
      match ThreadReturn.uniformCheck body with
      | .error _ => Bool.false
      | .ok _ =>
        match sharedExchangeStartAt 0 (Nested.entry allocs a) (σ2 []) code [] none with
        | .error _ => Bool.false
        | .ok q =>
          let pc := q.bindConsts a.boundConsts
          match toWarp a.threadAgent 16 (pc.frame (σ2 [])) pc.todo [] with
          | none => Bool.false
          | some (g, _) =>
            pc.pending.isNone && pc.signals.isEmpty && pc.terminal.isNone &&
            (match WarpSyncCut.threadsOf g.names, WarpSyncCut.phaseOf g.names with
             | .ok 768, .ok 0 => Bool.true
             | _, _ => Bool.false)



private theorem pure_reads (f : Expr.Frame) (v : Value) (h : pureValue v = Bool.true) :
    Expr.evalReads f v = ∅ := by
  cases v <;> simp only [pureValue, Bool.false_eq_true, Bool.and_eq_true] at h
  case binary x y =>
    rw [Expr.evalReads, pure_reads f x h.1, pure_reads f y h.2, Set.empty_union]
  all_goals rfl
termination_by sizeOf v

private theorem plain_spec {a : Agent} {f : Expr.Frame} {s : Statement}
    (ctx : Worker) (lib : Ops.Library) (symm : VeriTile.Triton.RegionName → Bool)
    (h : plain a f s = Bool.true) :
    (stmtFx ctx s lib).run f = Expr.step f s ∧
    (stmtFx ctx s lib).reads f = ∅ ∧
    ∀ p ∈ (stmtFx ctx s lib).writes f, AccessibleAt symm a p := by
  unfold plain at h
  split at h
  · rename_i n v
    have hv := pure_reads f v h
    cases v <;> simp only [pureValue, Bool.false_eq_true] at h
    all_goals
      refine ⟨rfl, ?_, ?_⟩
      · exact hv
      · intro p hp; cases hp
  · rename_i n i j
    split at h
    · rename_i v hv
      split at h
      · rename_i c t hs
        refine ⟨rfl, ?_, ?_⟩
        · change Expr.evalReads f (.integer j) ∪ Expr.indexReads f [.atIndex (.integer i)] = ∅
          simp [Expr.evalReads, Expr.indexReads]
        · intro p hp
          change p ∈ Expr.indexCell f n [.atIndex (.integer i)] at hp
          unfold Expr.indexCell at hp
          unfold localStore at hv
          rw [hv] at hp
          change p = v.base at hp
          subst p
          unfold AccessibleAt
          rw [hs]
          simp only [Bool.and_eq_true, decide_eq_true_eq] at h
          exact ⟨h.1.1, trivial⟩
      · cases h
    · cases h
  · cases h

private def Follows (a : Agent) (symm : VeriTile.Triton.RegionName → Bool)
    (w : Walk) (f g : Expr.Frame) (ss : List Statement) : Prop :=
  w.run f = .ok (g, syncWarpStmt :: ss) ∧ w.reads f = ∅ ∧
  ∀ p ∈ w.writes f, AccessibleAt symm a p

open private assign narrow from VeriTile.TileLang.DSL.Expr
open private assign_variable_shape from VeriTile.TileLang.Exec.Footprint

private theorem keeps_zero {a : Agent} {f g : Expr.Frame} {s : Statement}
    (h : plain a f s = Bool.true) (hm : f.memory = σ2 []) (hr : Expr.step f s = .ok g) :
    g.memory = σ2 [] := by
  unfold plain at h
  split at h
  · rename_i n v
    cases hv : Expr.eval f v with
    | error e => simp [Expr.step, hv, bind, Except.bind] at hr
    | ok x =>
      simp only [Expr.step, hv, bind, Except.bind] at hr
      exact (assign_variable_shape f n x g hr).1.trans hm
  · rename_i n i j
    split at h
    · rename_i v hv
      split at h
      · simp only [Bool.and_eq_true, decide_eq_true_eq] at h
        obtain ⟨⟨_, hd⟩, rfl⟩ := h
        unfold localStore at hv
        have he : Expr.eval f (.integer 0) = .ok (.integer 0) := by
          rw [Expr.eval]; rfl
        simp only [Expr.step, he, bind, Except.bind] at hr
        unfold assign at hr
        cases hl : lookupView f n <;>
          simp only [hl, bind, Except.bind] at hv hr
        · cases hv
        cases hi : Expr.subscripts f [.atIndex (.integer i)] <;>
          simp only [hi] at hv hr
        · cases hv
        simp only [hv, hd] at hr
        split at hr
        · cases hr
          dsimp only
          rw [hm]
          simp only [show (if v.int64 then (0 : Int) else narrow 0) = 0 from by split <;> rfl]
          change (σ2 []).putCell v.base ((σ2 []).cell v.base) = _
          simp [DistState.putCell]
        · cases hr
      · cases h
    · cases h
  · cases h


private theorem follows_seq {a : Agent} {symm : VeriTile.Triton.RegionName → Bool}
    {w : Walk} {f g u : Expr.Frame} {ss : List Statement} {x : Fx}
    (hx : x.run f = .ok u) (hr : x.reads f = ∅)
    (hw : ∀ p ∈ x.writes f, AccessibleAt symm a p)
    (h : Follows a symm w u g ss) :
    Follows a symm (Walk.seq x w) f g ss := by
  obtain ⟨run, rd, wr⟩ := h
  simp only [Follows, Walk.seq, Fx.seq, Walk.fx, hx, bind, Except.bind, run, hr, rd,
    Set.empty_union, Set.mem_union, true_and]
  exact fun p h => h.elim (hw p) (wr p)

private theorem follows_cond {a : Agent} {symm : VeriTile.Triton.RegionName → Bool}
    {w : Expr.Scalar → Walk} {f g : Expr.Frame} {ss : List Statement}
    {c : Value} {b : Bool} (hc : pureValue c = Bool.true)
    (he : Expr.eval f c = .ok (.boolean b)) (h : Follows a symm (w (.boolean b)) f g ss) :
    Follows a symm (Walk.cond (Expr.eval · c) (Expr.evalReads · c) w) f g ss := by
  simpa only [Follows, Walk.cond, Fx.cond, Walk.fx, he, bind, Except.bind,
    pure_reads f c hc, Set.empty_union] using h

private theorem follow_prefix (a : Agent) (symm : VeriTile.Triton.RegionName → Bool)
    (ctx : Worker) (lib : Ops.Library) (chk : List Statement → Expr.Frame → Except String Unit)
    (onWhile : CursorWhile.WhileHandler) (n : Nat) (f : Expr.Frame) (ss after : List Statement)
    (K : Walk) {g : Expr.Frame} {tail : List Statement}
    (h : toWarp a n f ss after = some (g, tail))
    (ok : chk (syncWarpStmt :: tail) g = .ok ()) (hm : f.memory = σ2 []) :
    g.memory = σ2 [] ∧
    Follows a symm (CursorWhile.walkLWith ctx [] chk lib onWhile none none ss after K) f g tail := by
  induction n generalizing f ss after K with
  | zero => simp [toWarp] at h
  | succ n ih =>
    cases ss with
    | nil => simp [toWarp] at h
    | cons s ss =>
      rw [toWarp] at h
      unfold classify at h
      rw [CursorWhile.walkLWith]
      split at h
      · split at h
        · split at h
          · rename_i he
            rw [he]
            simp only [Option.some.injEq, Prod.mk.injEq] at h
            obtain ⟨rfl, rfl⟩ := h
            refine ⟨hm, ?_⟩
            unfold syncWarpStmt at ok
            simp [CursorWhile.walkSWith, ok, Unroll.stop, Cursor.site, Walk.leaf, Fx.cond, Fx.ok, Follows,
              syncWarpStmt]
          · cases h
        · cases h
      · rename_i hn
        simp only [Bool.not_eq_true] at hn
        split at h
        · rename_i hc
          split at h
          · rename_i c y z
            have arms : (CursorWhile.hasStopOrCtrl [] y || CursorWhile.hasStopOrCtrl [] z) =
                Bool.true := by
              simp only [CursorWhile.hasStopOrCtrl, Macro.anyNestedList, Macro.anyNested,
                CursorWhile.isLoopCtrl, hn, Bool.false_or, Bool.or_false] at hc ⊢
              exact hc
            simp only [CursorWhile.walkSWith, hn, arms, Bool.false_eq_true, ↓reduceIte]
            by_cases hp : pureValue c = Bool.true
            · cases he : Expr.eval f c with
              | error e => simp [he, hp] at h
              | ok v =>
                cases v <;> simp [he, hp] at h
                rename_i b
                refine And.imp_right (follows_cond hp he) ?_
                cases b <;> simp at h ⊢
                · cases z with
                  | nil => rw [CursorWhile.walkLWith]; exact ih _ _ _ _ h hm
                  | cons => exact ih _ _ _ _ (by simpa using h) hm
                · cases y with
                  | nil => rw [CursorWhile.walkLWith]; exact ih _ _ _ _ h hm
                  | cons => exact ih _ _ _ _ (by simpa using h) hm
            · simp [hp] at h
          · cases h
        · rename_i hc
          simp only [Bool.not_eq_true] at hc
          split at h
          · rename_i hp
            have hs (rest : Walk) :
                CursorWhile.walkSWith ctx [] chk lib onWhile none none s (ss ++ after) rest =
                  Walk.seq (stmtFx ctx s lib) rest := by
              cases s <;> try contradiction
              simp [CursorWhile.walkSWith, hn, hc]
            rw [hs]
            obtain ⟨run, rd, wr⟩ := plain_spec ctx lib symm hp
            cases hu : Expr.step f s with
            | error e => simp [hu, Except.toOption] at h
            | ok u =>
              simp [hu, Except.toOption] at h
              exact And.imp_right (follows_seq (run.trans hu) rd wr) (ih _ _ _ _ h (keeps_zero hp hm hu))
          · cases h


open private cutInWithPhase_sync_warp from VeriTile.TileLang.Scale.WarpShuffleShared

private theorem reaches_warp (ctx : Worker) (slot : UnifiedLaunch.CutSlot)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (fuel : Nat) (lib : Ops.Library)
    (symm : VeriTile.Triton.RegionName → Bool) (pc : Scale.Cursor)
    (g : Expr.Frame) (tail : List Statement)
    {tx : Nat} (ha : ctx.agent = .thread cta0 1 tx)
    (hn : pc.pending = none) (hs : pc.signals = []) (ht : pc.terminal = none)
    (hw : WarpSyncCut.threadsOf g.names = .ok 768) (hk : WarpSyncCut.phaseOf g.names = .ok 0)
    (h : toWarp ctx.agent 16 (pc.frame (σ2 [])) pc.todo [] = some (g, tail)) :
    g.memory = σ2 [] ∧ Follows ctx.agent symm (walkWithPhase slot ctx layout fuel pc lib)
       (pc.frame (σ2 [])) g tail ∧
    (programWithPhase slot ctx layout fuel lib).next (.ok pc) (σ2 []) =
      .emitGroup ⟨.thread cta0 1 tx, WarpSyncCut.half slot.named cta0 1 0, .noValue⟩ []
        (fun _ => .ok ((Cursor.start g tail []).warpBarrierNext syncWarpStmt 0)) := by
  have cut : cutInWithPhase slot ctx layout (Nested.resume pc (syncWarpStmt :: tail)) g =
      .ok (.emitGroup ⟨.thread cta0 1 tx, WarpSyncCut.half slot.named cta0 1 0, .noValue⟩ []
        (fun _ => .ok ((Cursor.start g tail []).warpBarrierNext syncWarpStmt 0))) := by
    rw [cutInWithPhase_sync_warp slot ctx layout _ _ (ss := tail)
      (by simp [Nested.resume, ht]) (by simp [Nested.resume]), ha]
    simp only [Nested.resume, hs]
    exact Cursor.resolveWarpBarrier_spec _ _ _ (threads := 768) hw hk (by decide) (by decide)
  have ok : checkWithPhase slot ctx layout pc (syncWarpStmt :: tail) g = .ok () := by
    simp [checkWithPhase, cut]
  have hf : g.memory = σ2 [] ∧ Follows ctx.agent symm (walkWithPhase slot ctx layout fuel pc lib)
      (pc.frame (σ2 [])) g tail := by
    simp only [walkWithPhase, hn, hs, LocalWord.writeback, CursorWhile.walkL]
    refine And.imp_right (follows_seq (u := pc.frame (σ2 [])) rfl rfl (fun _ h => by cases h)) ?_
    exact follow_prefix _ _ _ _ _ _ _ _ _ _ _ h ok rfl
  refine ⟨hf.1, hf.2, ?_⟩
  simp [programWithPhase, bind, Except.bind, hf.2.1, cut, Except.toOption]


private def sender (i : Nat) : Agent := .thread cta0 1 (32 + i)

private theorem arrival_run {P : Type} (l : Launch P) (s₀ : Config P) (a : Agent)
    (free : ∀ p, ¬ InFlight s₀.trace p) (empty : s₀.pending = []) (named : List Nat)
    (pc : P) (k : List (Option VeriTile.Triton.MemCell) → P)
    (init : s₀.pc a = some (.ready pc))
    (owner : ((l.program a).segment pc).agent = a)
    (access : ∀ p ∈ ((l.program a).segment pc).reads s₀.mem ∪
        ((l.program a).segment pc).writes s₀.mem, AccessibleAt l.symm a p)
    (success : ((l.program a).segment pc).run s₀.mem = some s₀.mem)
    (next : (l.program a).next pc s₀.mem =
      .emitGroup ⟨a, WarpSyncCut.half named cta0 1 0, .noValue⟩ [] k) :
    ∃ s, Run l s₀ [.agent a, .agent a] s ∧
      s.mem = s₀.mem ∧ s.pending = [] ∧ s.trace = s₀.trace ++ [(a, WarpSyncCut.half named cta0 1 0)] ∧
      s.pc a = some (.ready (k [none])) ∧ (∀ b, b ≠ a → s.pc b = s₀.pc b) := by
  let seg := (l.program a).segment pc
  have st := step.segment (l := l) (s := s₀) init rfl owner
    (fun p hp => ⟨access p hp, free p⟩) success
  let evt : Emission := ⟨a, WarpSyncCut.half named cta0 1 0, .noValue⟩
  let hist : List Occurrence := s₀.history ++ [.segment a (seg.reads s₀.mem) (seg.writes s₀.mem)]
  let t : Config P := ⟨⟨s₀.mem, hist, []⟩,
    Function.update s₀.pc a (((l.program a).next pc s₀.mem).cursor)⟩
  have hpc : t.pc a = some (.waiting evt [] k) := by
    simp only [t, Function.update_self, next]
    rfl
  have fire : FireGroup l a t.toMachine [evt]
      ⟨s₀.mem, hist ++ [.issued a evt], []⟩ [none] := by
    refine FireGroup.cons ?_ ?_ ?_ ?_ (FireGroup.nil _)
    · intro _ _ _ hm; simp [evt, WarpSyncCut.half, Event.accesses, Bump.accesses, WarpSyncCut.phaseObject] at hm
    · intro _ _ _ hm; simp [evt, WarpSyncCut.half, Event.accesses, Bump.accesses, WarpSyncCut.phaseObject] at hm
    · rintro (⟨old, hold, _⟩ | ⟨⟨_, _, he⟩, _⟩)
      · cases hold
      · simp [evt, WarpSyncCut.half, WarpSyncCut.phaseObject] at he
    · exact Fire.bump (l := l) (s := t.toMachine) a
        ⟨WarpSyncCut.phaseObject named cta0 1, .add, 1, .atomic .cta .release⟩
        (Counter.value l.initialCount t.trace (WarpSyncCut.phaseObject named cta0 1)) (fun _ => rfl)
  have st' := step.fire (l := l) (s := t) hpc
    (fun x hx => by simp only [List.mem_singleton] at hx; subst x; change a.within a; cases a <;> simp [Agent.within, Agent.rankOf, Agent.cta?]) fire
  have st₀ : step l s₀ (.agent a) t := by simpa only [empty] using st
  refine ⟨_, .cons st₀ (.cons st' (.nil _)), rfl, rfl, ?_, ?_, ?_⟩
  · simp [Machine.trace, hist, Occurrence.event?, evt]
  · simp
  · intro b hb; simp [t, hb]

private theorem join {P : Type} {l : Launch P} {u v w : Config P} {xs ys : Schedule}
    (h : Run l u xs v) (k : Run l v ys w) : Run l u (xs ++ ys) w := by
  induction h with
  | nil => exact k
  | cons a _ ih => exact .cons a (ih k)


private abbrev SenderPC := Except String Scale.Cursor

private noncomputable def exchange (p : Program) (fuel : Nat) (plan : Ops.FillPlan)
    (env : Launch Unit) (slot : UnifiedLaunch.CutSlot) (threads : Agent → Option ScaleArgs) :=
  bindLaunch threads (sharedExchangeRewrittenLaunchAt 0 fuel plan env (σ2 []) threads
    (outerOf p) (bodyOf p) [] none slot)

private def AtAcquire (named : List Nat) (s : Config SenderPC) (i : Nat) : Prop :=
  ∃ k, s.pc (sender i) =
    some (.waiting ⟨sender i, WarpSyncCut.half named cta0 1 1, .noValue⟩ [] k)

private theorem sender_turn (p : Program) (i : Nat) (hi : i < 32)
    (h : senderCheck p (32 + i) = Bool.true) (fuel : Nat) (plan : Ops.FillPlan)
    (env : Launch Unit) (slot : UnifiedLaunch.CutSlot) (threads : Agent → Option ScaleArgs)
    (mem : threads (sender i) = some (entryArgs p (32 + i))) (s₀ : Config SenderPC) :
    let l := exchange p fuel plan env slot threads
    s₀.pc (sender i) = (l.initial (σ2 [])).pc (sender i) → s₀.mem = σ2 [] →
    s₀.pending = [] → (∀ b, ¬ InFlight s₀.trace b) →
    ∃ s, Run l s₀ [.agent (sender i), .agent (sender i), .agent (sender i)] s ∧
      s.mem = σ2 [] ∧ s.pending = [] ∧
      s.trace = s₀.trace ++ [(sender i, WarpSyncCut.half slot.named cta0 1 0)] ∧
      AtAcquire slot.named s i ∧ (∀ b, b ≠ sender i → s.pc b = s₀.pc b) := by
  intro l same hmem hemp free
  unfold senderCheck prepared at h
  dsimp only at h
  split at h
  · cases h
  rename_i allocs code hb
  split at h
  · cases h
  rename_i body he
  split at h
  · cases h
  rename_i u hu
  split at h
  · cases h
  rename_i q hp
  split at h
  · cases h
  rename_i g tail hpref
  simp only [Bool.and_eq_true, Option.isNone_iff_eq_none, List.isEmpty_iff] at h
  obtain ⟨⟨⟨hn, hs⟩, ht⟩, hc⟩ := h
  split at hc
  case h_2 => cases hc
  rename_i hw hk
  let a := entryArgs p (32 + i)
  let pc := q.bindConsts a.boundConsts
  let ctx := (Nested.entry allocs a).worker
  let lib := Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding plan
  have ident : a.threadAgent = (sender i) := by
    simp [a, entryArgs, mkArgs, ScaleArgs.threadAgent, ScaleArgs.warpIdx, ScaleArgs.linearThreadIdx,
      Scale.warpSize, sender, cta0]
    omega
  have self : threads a.threadAgent = some a := by rw [ident]; exact mem
  have init : (l.initial (σ2 [])).pc (sender i) = some (.ready (.ok pc)) := by
    rw [← ident]
    simp only [Launch.initial, l, exchange, bindLaunch_start threads _ self,
      sharedExchangeRewrittenLaunchAt, hb, sharedExchangeLaunchAt, he, hu]
    rw [← Nested.entry_agent allocs a, Nested.withAllocs_entry self]
    simp only [Option.map_some, ↓reduceIte]
    exact congrArg (fun x => some (Dist.Cursor.ready (Except.map (Cursor.bindConsts a.boundConsts) x))) hp
  have prog : l.program (sender i) = programWithPhase slot ctx a.signalRegion fuel lib := by
    unfold l exchange
    rw [bindLaunch_program, ← ident, sharedExchangeRewrittenLaunchAt_program hb self]
  have ha : ctx.agent = (sender i) := by
    cases allocs <;> simp [ctx, Nested.entry, a, entryArgs, mkArgs, ScaleArgs.worker,
      ScaleArgs.execContext, Worker.agent, ScaleArgs.warpIdx, ScaleArgs.linearThreadIdx,
      Scale.warpSize, sender, cta0] <;> omega
  obtain ⟨hz, ⟨run, rd, wr⟩, nxt⟩ := reaches_warp ctx slot a.signalRegion fuel lib l.symm pc
    g tail ha hn hs ht hw hk (by rw [ha, ← ident]; exact hpref)
  have access : ∀ b ∈ ((l.program (sender i)).segment (.ok pc)).reads (σ2 []) ∪
      ((l.program (sender i)).segment (.ok pc)).writes (σ2 []), AccessibleAt l.symm (sender i) b := by
    rw [prog, ← ha]
    intro b hmem
    change b ∈ (walkWithPhase slot ctx a.signalRegion fuel pc lib).reads (pc.frame (σ2 [])) ∪
      (walkWithPhase slot ctx a.signalRegion fuel pc lib).writes (pc.frame (σ2 [])) at hmem
    rw [rd, Set.empty_union] at hmem
    exact wr b hmem
  have succ : ((l.program (sender i)).segment (.ok pc)).run (σ2 []) = some g.memory := by
    rw [prog]
    change ((Prod.fst <$> (walkWithPhase slot ctx a.signalRegion fuel pc lib).run
      (pc.frame (σ2 []))).toOption.map (·.memory)) = _
    rw [run]; rfl
  obtain ⟨s, hr, hsm, hsp, tr, hc, other⟩ := arrival_run l s₀ (sender i) free hemp slot.named (.ok pc)
    (fun _ => .ok ((Cursor.start g tail []).warpBarrierNext syncWarpStmt 0))
    (same.trans init) (by rw [prog]; exact ha) (by rw [hmem]; exact access)
    (by rw [hmem, succ, hz]) (by rw [hmem, prog]; exact nxt)
  let q' := (Cursor.start g tail []).warpBarrierNext syncWarpStmt 0
  have res : (Cursor.start (q'.frame s.mem) tail []).resolveWarpBarrier slot.named
      syncWarpStmt ctx.agent =
      .ok (.emitGroup ⟨(sender i), WarpSyncCut.half slot.named cta0 1 1, .noValue⟩ []
        fun _ => .ok ((Cursor.start (q'.frame s.mem) tail []).warpBarrierNext syncWarpStmt 1)) := by
    rw [ha]
    exact Cursor.resolveWarpBarrier_spec _ _ _ (threads := 768) hw (by rfl) (by decide) (by decide)
  have nxt' : (l.program (sender i)).next (.ok q') s.mem =
      .emitGroup ⟨(sender i), WarpSyncCut.half slot.named cta0 1 1, .noValue⟩ []
        (fun _ => .ok ((Cursor.start (q'.frame s.mem) tail []).warpBarrierNext syncWarpStmt 1)) := by
    rw [prog]
    exact programWithPhase_next_sync_warp (ss := tail) rfl rfl rfl res
  let seg := (l.program (sender i)).segment (.ok q')
  have empty : seg.run s.mem = some s.mem ∧ seg.reads s.mem = ∅ ∧ seg.writes s.mem = ∅ := by
    unfold seg
    rw [prog]
    exact programWithPhase_segment_sync_warp_empty (ss := tail) rfl rfl rfl res
  have st := step.segment (l := l) (s := s) (a := (sender i)) (pc := .ok q') (seg := seg)
    hc rfl (by unfold seg; rw [prog]; exact ha)
    (fun b hb => by simp [empty.2.1, empty.2.2] at hb) empty.1
  refine ⟨_, join hr (.cons st (.nil _)), hsm.trans hmem, hsp, ?_, ?_, ?_⟩
  · simpa [Machine.trace, Occurrence.event?] using tr
  · simp [AtAcquire, nxt', Next.cursor]
  · intro b hb; simp [hb, other b hb]


private def senderWarp (p : Program) : Agent → Option ScaleArgs
  | .thread c 1 t =>
    if c = cta0 ∧ 32 ≤ t ∧ t < 64 then some (entryArgs p t) else none
  | _ => none

private def warpCheck (p : Program) : Bool :=
  (List.range 32).all fun i => senderCheck p (32 + i)

#guard warpCheck k25Norm
#guard warpCheck k26Norm

private def turns : Nat → Schedule
  | 0 => []
  | n+1 => turns n ++ [.agent (sender n), .agent (sender n), .agent (sender n)]

private def arrivals (named : List Nat) : Nat → Trace
  | 0 => []
  | n+1 => arrivals named n ++ [(sender n, WarpSyncCut.half named cta0 1 0)]

private theorem no_pending (named : List Nat) (n : Nat) (p : Addr) :
    ¬ InFlight (arrivals named n) p := by
  rintro ⟨t, ht, _⟩
  have h : t.pending (arrivals named n) = 0 := by
    clear ht
    induction n with
    | zero => simp [Transfer.pending, arrivals]
    | succ n ih =>
      simpa [arrivals, Transfer.pending, WarpSyncCut.half] using ih
  omega

private theorem phase_count {P : Type} (l : Launch P) (named : List Nat)
    (hi : l.initialCount (WarpSyncCut.phaseObject named cta0 1) = 0) (n : Nat) :
    Counter.value l.initialCount (arrivals named n) (WarpSyncCut.phaseObject named cta0 1) = n := by
  induction n with
  | zero => exact hi
  | succ n ih =>
    rw [arrivals, Counter.value, List.foldl_append]
    unfold Counter.value at ih
    rw [ih]
    simp [WarpSyncCut.half, Event.bump?, SignalOp.apply]

private theorem run_senders (p : Program) (h : warpCheck p = Bool.true)
    (fuel : Nat) (plan : Ops.FillPlan) (env : Launch Unit) (slot : UnifiedLaunch.CutSlot)
    (n : Nat) (hn : n ≤ 32) :
    let l := exchange p fuel plan env slot (senderWarp p)
    ∃ s, Run l (l.initial (σ2 [])) (turns n) s ∧ s.mem = σ2 [] ∧ s.pending = [] ∧
      s.trace = arrivals slot.named n ∧ (∀ i, i < n → AtAcquire slot.named s i) ∧
      (∀ i, n ≤ i → s.pc (sender i) = (l.initial (σ2 [])).pc (sender i)) := by
  intro l
  induction n with
  | zero => exact ⟨_, .nil _, rfl, rfl, rfl, fun _ hi => by omega, fun _ _ => rfl⟩
  | succ n ih =>
    obtain ⟨s, run, mem, pending, tr, waits, same⟩ := ih (by omega)
    have cert : senderCheck p (32 + n) = Bool.true :=
      List.all_eq_true.mp h n (List.mem_range.mpr (by omega))
    obtain ⟨t, stepN, mem', pending', tr', waited, others⟩ :=
      sender_turn p n (by omega) cert fuel plan env slot (senderWarp p)
        (by simp [senderWarp, sender]; omega)
        s (same n le_rfl) mem pending (by rw [tr]; exact no_pending _ _)
    refine ⟨t, join run stepN, mem', pending', ?_, ?_, ?_⟩
    · rw [tr', tr, arrivals]
    · intro i hi
      by_cases e : i = n
      · subst i; exact waited
      · unfold AtAcquire
        rw [others _ (by simp [sender, e])]
        exact waits i (by omega)
    · intro i hi
      rw [others _ (by simp [sender]; omega)]
      exact same i (by omega)


private theorem return_first (l : Launch SenderPC) (named : List Nat) (s : Config SenderPC)
    (empty : s.pending = []) (waits : AtAcquire named s 0)
    (count : Counter.value l.initialCount s.trace (WarpSyncCut.phaseObject named cta0 1) = 32) :
    ∃ t, step l s (.agent (sender 0)) t ∧
      t.trace = s.trace ++ [(sender 0, WarpSyncCut.half named cta0 1 1)] := by
  obtain ⟨k, pc⟩ := waits
  let e : Emission := ⟨sender 0, WarpSyncCut.half named cta0 1 1, .noValue⟩
  have ret : FireGroup l (sender 0) s.toMachine [e]
      { s.toMachine with history := s.history ++ [.issued (sender 0) e] } [none] := by
    refine FireGroup.cons ?_ ?_ ?_ ?_ (FireGroup.nil _)
    · intro _ _ _ hm; simp [e, WarpSyncCut.half, Event.accesses, WarpSyncCut.phaseObject] at hm
    · intro _ _ _ hm; simp [e, WarpSyncCut.half, Event.accesses, WarpSyncCut.phaseObject] at hm
    · rintro (⟨old, hold, _⟩ | ⟨⟨_, _, he⟩, _⟩)
      · rw [empty] at hold; cases hold
      · simp [e, WarpSyncCut.half, WarpSyncCut.phaseObject] at he
    · exact Fire.wait (l := l) (s := s.toMachine) (sender 0)
        (WarpSyncCut.phaseObject named cta0 1) .ge 32 (.atomic .cta .acquire) 32
        (congrArg some count) (Nat.le_refl 32)
  refine ⟨_, step.fire pc (fun x hx => by simp only [List.mem_singleton] at hx; subst x; rfl)
    ret, ?_⟩
  simp [Machine.trace, Occurrence.event?, e]

/-- UNSIGNED. The K25 and K26 bound sender fixtures (guards above) start at
the generated cursor. On CTA 0, threads 32 through 63 run their own prefixes
and each fires a release before waiting. At 31 arrivals thread 32 cannot
return. The 32nd arrival enables its actual acquire. Only the first warp
barrier of warp 1 is covered. The executable guards check the prefix premise.
Binding does not check allocation against fixed names or establish equality
to syntax substitution. -/
theorem exchange_sender_arrives (p : Program) (h : warpCheck p = Bool.true)
    (fuel : Nat) (plan : Ops.FillPlan) (env : Launch Unit) (slot : UnifiedLaunch.CutSlot) :
    let l := exchange p fuel plan env slot (senderWarp p)
    l.initialCount (WarpSyncCut.phaseObject slot.named cta0 1) = 0 →
    ∃ s t u, Run l (l.initial (σ2 [])) (turns 31) s ∧
      s.trace = arrivals slot.named 31 ∧ AtAcquire slot.named s 0 ∧
      (¬ ∃ v, step l s (.agent (sender 0)) v) ∧
      Run l s [.agent (sender 31), .agent (sender 31), .agent (sender 31)] t ∧
      t.trace = arrivals slot.named 32 ∧ step l t (.agent (sender 0)) u ∧
      Run l (l.initial (σ2 [])) (turns 32 ++ [.agent (sender 0)]) u ∧
      u.trace = arrivals slot.named 32 ++ [(sender 0, WarpSyncCut.half slot.named cta0 1 1)] := by
  intro l zero
  obtain ⟨s, run, mem, empty, tr, waits, same⟩ :=
    run_senders p h fuel plan env slot 31 (by decide)
  have w := waits 0 (by decide)
  have blocked : ¬ ∃ v, step l s (.agent (sender 0)) v := by
    obtain ⟨k, pc⟩ := w
    exact sharedExchange_barrier_blocks_before_quorum (l := l) (r := 0) (w := 1)
      (c := cta0) (lane := 32) (named := slot.named) pc
      (by rw [tr, phase_count _ _ zero]; decide)
  have cert : senderCheck p (32 + 31) = Bool.true :=
    List.all_eq_true.mp h 31 (List.mem_range.mpr (by decide))
  obtain ⟨t, last, _, hemp, tr', _, other⟩ :=
    sender_turn p 31 (by decide) cert fuel plan env slot (senderWarp p) (by simp [senderWarp, sender])
      s (same 31 le_rfl) mem empty (by rw [tr]; exact no_pending _ _)
  have tr32 : t.trace = arrivals slot.named 32 := by rw [tr', tr]; rfl
  have wt : AtAcquire slot.named t 0 := by
    unfold AtAcquire
    rw [other _ (by simp [sender])]
    exact w
  obtain ⟨u, fire, final⟩ := return_first l slot.named t hemp wt (by rw [tr32, phase_count _ _ zero])
  exact ⟨s, t, u, run, tr, w, blocked, last, tr32, fire, join (join run last)
    (.cons fire (.nil _)), by rw [final, tr32]⟩

end

/-! ## Axiom audit -/

#axiomsClean VeriTile.Tests.TileScaleClearedRowsGuard.exchange_sender_arrives
#axiomsClean VeriTile.Tests.TileScaleClearedRowsGuard.exchange_entry_fault

#axiomsClean VeriTile.Tests.TileScaleClearedRowsGuard.k25_3_10_exchange
#axiomsClean VeriTile.Tests.TileScaleClearedRowsGuard.k26_3_9_exchange

#axiomsClean VeriTile.Tests.TileScaleClearedRowsGuard.namedBarrierSlot_sound
#axiomsClean VeriTile.Tests.TileScaleClearedRowsGuard.programWith_next_invoke
#axiomsClean VeriTile.Tests.TileScaleClearedRowsGuard.k25_3_syncWarp_on_launch
#axiomsClean VeriTile.Tests.TileScaleClearedRowsGuard.k25_10_namedBarrier_on_launch
#axiomsClean VeriTile.Tests.TileScaleClearedRowsGuard.k25_10_launch_footprints
#axiomsClean VeriTile.Tests.TileScaleClearedRowsGuard.k26_3_syncWarp_on_launch
#axiomsClean VeriTile.Tests.TileScaleClearedRowsGuard.k26_9_namedBarrier_on_launch
#axiomsClean VeriTile.Tests.TileScaleClearedRowsGuard.k26_9_launch_footprints
#axiomsClean VeriTile.Tests.TileScaleClearedRowsGuard.k28_5_syncWarp_passLevel
#axiomsClean VeriTile.Tests.TileScaleClearedRowsGuard.k28_8_namedBarrier_passLevel

end VeriTile.Tests.TileScaleClearedRowsGuard
