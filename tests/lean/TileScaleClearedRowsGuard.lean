import VeriTile.Dist.Judgment
import VeriTile.Dist.Protocol.Basic
import VeriTile.TileLang.Scale.UnifiedLaunch
import VeriTile.TileLang.Scale.BoundConsts
import VeriTile.TileLang.Scale.BoundRanks
import VeriTile.TileLang.Scale.WalkFootprint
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

**Scope of the guards (non-blocking notes from reviews `8116412510`, `8119590712`, and `8123032110`):**
- Allocation guards for bodies with `T.alloc_var` (`K23.4`, `K25.1`, `K25.14`, `K26.13`) read
  allocations through `Nested.withAllocs` / `Nested.entry` (never calling `ScalarAlloc.execAllocs`
  directly), so dropping `ScalarAlloc.execAllocs` from `Nested.entry` fails `K25.1` RED. For
  `K22.2`/`K22.4`/`K22.5` (K22 has no `T.alloc_var` and uses `startRawOf`, not `launchBody` /
  `Nested.withAllocs`) and pass-level `K28.10`–`K28.12` (unrewritten body behind gap 2),
  `rawAllocByName` extracts the `T.alloc_shared`/`T.alloc_local` statement from `bodyOf` via
  `Alloc.form` and checks `Exec.allocate` on `mkArgs`.
- Operator guards (`K22.3`, `K23.1`, `K23.5`, `K23.6`, `K25.4`, `K27.2`, `K28.18`) extract the
  actual statement from the quoted kernel's launch cursor `c.todo` and step it with `Expr.step`;
  `extractedStmtsStep` augments the start frame with the hand-chosen scalar bindings `baseConsts`
  (plus `tx = 33` for `K23.1`) so each extracted statement can be stepped in isolation.
- Barrier guards (`K25.3`, `K25.10`, `K26.3`, `K26.9`, and pass-level `K28.5`, `K28.8`) extract the
  actual barrier statement from `c.todo` and run `(UnifiedLaunch.rewrittenLaunchAt ... slot).program
  a.threadAgent` (`programWith`) on a hand-built cursor (`syncWarpCursor 768` / `namedSyncCursor 768
  id 96 s`, holding only `#threads`, the id/count names, and that statement — not a cursor reached
  by walking from entry past `DD:383`), proving that the launch's own cut resolves that exact
  statement. For named barriers (`#2887` `namedBarrierSlot r named`), the event theorems
  (`k25_10_namedBarrier_on_launch`, `k26_9_namedBarrier_on_launch`, `k28_8_namedBarrier_passLevel`)
  are quantified over every `named` and `id ∈ named` (so they cover `id = 0`, owner decision (c));
  the footprint theorems (`k25_10_launch_footprints`, `k26_9_launch_footprints`) hold for every
  `CutSlot` (no `CutSlot.Sound` premise); and `namedBarrierSlot_sound` (`0 ∉ named`) is consumed by
  `k2526_named_cut_sound` via `UnifiedLaunch.resolveCut_named_sound` to show that when `0 ∉ named`
  the `K25.10`/`K26.9` named cut emits a declared `.phase c id` barrier disjoint from every warp
  barrier counter and preserves `Expr.Scoped`.
- `loopClearsAt` and `whileClearsAt` are start-cursor admission/syntax proxies (`Unroll.dynamicCells?`
  on each binder's site-hiding loops; no `continue` and no own `break` left), not a full multi-step
  walk of the launch program; Nested/Unroll row pairs (`K23.2/3`, `K27.3/4`, `K25.17/18`,
  `K26.16/17`, `K28.6/7`, `K28.14/15`) check the same admission predicate on the start cursor.
- On K25 classes such as `(0, 32)`, a full walk from entry still stops at the `int64` `T.ld`/`T.st`
  sites (`DD:383`/`DD:388`, `#2804` probe `8114509268`), so rows after that site are verified on the
  launch's start cursor and cut resolver rather than reached by a full walk from entry.

Follow-up text/cut-soundness cleanup on `fork/main` (`575eaf53e`, after `#3009`/`#3010`/`#2887` landed). -/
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
-- (extracted via `rawAllocByName` + `allocClears`; K22 has no `T.alloc_var` and stays on `startRawOf`).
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
-- `UnifiedLaunch.rewrittenLaunchAt`'s own `.program` (`programWith {}`) on the hand-built cursor
-- `syncWarpCursor 768` (shows the launch's cut resolves this exact statement, not walk reachability).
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
-- `.program` with `#2887` `namedBarrierSlot` on the hand-built cursor `namedSyncCursor 768 id 96`
-- (shows the launch's cut resolves this exact statement, not walk reachability). The event theorem
-- holds for every `named` and `id ∈ named` (covering `id = 0`, owner decision (c)); the footprint
-- theorem holds for every `CutSlot` (no `CutSlot.Sound` premise); `k2526_named_cut_sound` below
-- applies `namedBarrierSlot_sound` (`0 ∉ named`) via `UnifiedLaunch.resolveCut_named_sound`.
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
-- Footprint soundness of the K25 unified launch with `namedBarrierSlot r named` (holds for any
-- `CutSlot`, including `0 ∈ named`; `namedBarrierSlot_sound` is not needed here):
theorem k25_10_launch_footprints (r : TileLangNamedBarrier.NamedBarrierReading)
    (named : List Nat) (fuel : Nat) (plan : Ops.FillPlan) (env : Dist.Launch Unit)
    {allocs : Option (List Allocation)} {code : List Statement}
    (hb : UnifiedLaunch.launchBody (outerOf k25Norm) (bodyOf k25Norm) = .ok (allocs, code))
    (actor : Agent) (pc : Except String Cursor)
    (hs : ∀ a p, singleThread k25A0 actor = some a → pc = .ok p → Expr.Scoped a.threadAgent p.names) :
    (((UnifiedLaunch.rewrittenLaunchAt 0 fuel plan env (σ2 []) (singleThread k25A0)
        (outerOf k25Norm) (bodyOf k25Norm) [] none (namedBarrierSlot r named)).program actor).segment
      pc).FootprintSound :=
  UnifiedLaunch.rewrittenLaunchAt_footprints hb actor pc hs
-- Cut-level soundness of `K25.10`/`K26.9`'s named-barrier cut under `0 ∉ named` (uses
-- `namedBarrierSlot_sound` via `UnifiedLaunch.resolveCut_named_sound` to establish warp-counter
-- disjointness and `Expr.Scoped` preservation):
theorem k2526_named_cut_sound (r : TileLangNamedBarrier.NamedBarrierReading)
    {named : List Nat} (h0 : 0 ∉ named) {q : Cursor} {a : Agent}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {n : Next (Except String Cursor)}
    (h : UnifiedLaunch.resolveCut (namedBarrierSlot r named) q k2526NamedStmt a layout = .ok n) :
    ∃ head k c id, n = .emitGroup head [] k ∧
      head.actor = a ∧
      head.data = .noValue ∧
      id ∈ named ∧
      (∀ w, WarpSyncCut.phaseObject named c w ≠ .phase c id) ∧
      ((∃ op d mo, head.event = .bump ⟨.phase c id, op, d, mo⟩) ∨
       (∃ cmp th mo, head.event = .wait (.phase c id) cmp th mo)) ∧
      (∀ rs p', Expr.Scoped a q.names → k rs = .ok p' → Expr.Scoped a p'.names) :=
  UnifiedLaunch.resolveCut_named_sound (namedBarrierSlot_sound r h0) h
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
-- `UnifiedLaunch.rewrittenLaunchAt`'s own `.program` (`programWith {}`) on the hand-built cursor
-- `syncWarpCursor 768` (shows the launch's cut resolves this exact statement, not walk reachability).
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
-- `.program` with `#2887` `namedBarrierSlot` on the hand-built cursor `namedSyncCursor 768 id 96`
-- (shows the launch's cut resolves this exact statement, not walk reachability). The event theorem
-- holds for every `named` and `id ∈ named` (covering `id = 0`, owner decision (c)); the footprint
-- theorem holds for every `CutSlot` (no `CutSlot.Sound` premise); `k2526_named_cut_sound` above
-- applies `namedBarrierSlot_sound` (`0 ∉ named`) to `k2526NamedStmt`.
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
-- Footprint soundness of the K26 unified launch with `namedBarrierSlot r named` (holds for any
-- `CutSlot`, including `0 ∈ named`; `namedBarrierSlot_sound` is not needed here):
theorem k26_9_launch_footprints (r : TileLangNamedBarrier.NamedBarrierReading)
    (named : List Nat) (fuel : Nat) (plan : Ops.FillPlan) (env : Dist.Launch Unit)
    {allocs : Option (List Allocation)} {code : List Statement}
    (hb : UnifiedLaunch.launchBody (outerOf k26Norm) (bodyOf k26Norm) = .ok (allocs, code))
    (actor : Agent) (pc : Except String Cursor)
    (hs : ∀ a p, singleThread k26A0 actor = some a → pc = .ok p → Expr.Scoped a.threadAgent p.names) :
    (((UnifiedLaunch.rewrittenLaunchAt 0 fuel plan env (σ2 []) (singleThread k26A0)
        (outerOf k26Norm) (bodyOf k26Norm) [] none (namedBarrierSlot r named)).program actor).segment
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
-- on the hand-built cursor `syncWarpCursor 768` (pass-level; not walk reachability).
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
-- + resolved via `programWith (namedBarrierSlot r named)` on the hand-built cursor
-- `namedSyncCursor 768 id 96` (pass-level; holds for every `named` and `id ∈ named`, covering `id = 0`).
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
-- (pass-level `rawAllocByName` + `allocClears` on unrewritten body behind gap 2).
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
local scalar calculations and writes to the actor's own storage.
After the acquire a second check follows the elected sender's path
into the first outer iteration. -/
section
open WarpShuffleShared

/-! ### Elected sender cut before the named barrier

The pinned DD factory (DD:255,259–264 and 534,538–542) computes
threads per rank from the world size. With eight ranks, tx 128
has responsible rank 1 and intra-rank warp 1 (DD:303–307,573–577).
The test exercises only the input slice leading up to the elected wait. -/
private def headRegion : Expr.Region :=
  ⟨⟨.global 0, ⟨"channel_head_idx"⟩, 0⟩, Expr.denseAxes [10, 8], .int, Bool.false⟩

private def routeRegion : Expr.Region :=
  ⟨⟨.global 0, ⟨"is_token_in_rank"⟩, 0⟩, Expr.denseAxes [4, 8], .bool, Bool.false⟩

/-- The tensors warp 3 reads and writes before the named barrier, with the
DD shapes (int32): `channel_prefix_matrix` is [num_ranks, num_channels]
(DD:48,161) and `channel_start_offset`, `channel_end_offset` are
[num_channels, num_ranks] (DD:50–51,195–196). The host clears both offset
tensors on every rank (DD:94–95,203–204), so the fixture's int 0 is their
initial value; with no routed token the prefix matrix is 0 (DD:113–118).
The two offset tensors are on the symmetric heap. That evidence comes from
the repository's DeepEP v1 port, not from DD itself:
bench/dist/deepep_v1/dispatch.py:184–189 documents "the four int32 `[C, R]`
cells" (`channel_start_offset`, `channel_end_offset`, `channel_head_idx`,
`channel_tail_idx`) as NVSHMEM symmetric tensors, and dispatch.py:97,99 store
to them through `dl.symm_at`. DD:59,61 make the same stores with
`dst_pe=responsible_rank` but do not show where the tensors are allocated.
`senderInput` marks them symmetric (decision on #2804 round 3, option (b)). -/
private def prefixRegion : Expr.Region :=
  ⟨⟨.global 0, ⟨"channel_prefix_matrix"⟩, 0⟩, Expr.denseAxes [8, 10], .int, Bool.false⟩

private def startRegion : Expr.Region :=
  ⟨⟨.global 0, ⟨"channel_start_offset"⟩, 0⟩, Expr.denseAxes [10, 8], .int, Bool.false⟩

private def endRegion : Expr.Region :=
  ⟨⟨.global 0, ⟨"channel_end_offset"⟩, 0⟩, Expr.denseAxes [10, 8], .int, Bool.false⟩

/-- `send_head` is [num_tokens, num_ranks] int32 (DD:48). Warp 3's elected
lane writes `send_head[0, 1]` before the named barrier (DD:82). It is a host
output (`torch.empty` in dispatch.py:202), so the fixture's int 0 is an
arbitrary initial value that nothing on the path reads. -/
private def sendHeadRegion : Expr.Region :=
  ⟨⟨.global 0, ⟨"send_head"⟩, 0⟩, Expr.denseAxes [4, 8], .int, Bool.false⟩

/-- DD:283–292,556–565,783–795 and buffer.py:84–107,134–141 at 9ba8a605:
the symmetric int32 channel head has shape [10,8] and the sender's
ordinary bool routing tensor [4,8]. Use deepep_utils.py:14,19–29,48
(20 SMs, 10 channels, send 6, buffer 256). No count argument. -/
private def senderInput (p : Program) (tx : Nat) : ScaleArgs :=
  let ranks : Nat := 8
  let threads : Nat := 768
  { mkArgs threads 0 tx (bindersOf p) [] [(`channel_head_idx, .region headRegion),
      (`is_token_in_rank, .region routeRegion), (`channel_prefix_matrix, .region prefixRegion),
      (`channel_start_offset, .region startRegion), (`channel_end_offset, .region endRegion),
      (`send_head, .region sendHeadRegion)] with
    numRanks := ranks
    grid := [20]
    symmetric := fun n => n == ⟨"channel_head_idx"⟩ || n == ⟨"channel_start_offset"⟩ ||
      n == ⟨"channel_end_offset"⟩
    signalRegion := fun b => if b.region == ⟨"channel_head_idx"⟩ then some .int32 else none
    consts := [(`num_threads_per_rank, .integer (threads / ranks)),
      (`num_warps_per_rank, .integer ((threads / 32) / ranks)), (`num_ranks, .integer ranks),
      (`threads, .integer threads), (`num_tokens, .integer 4), (`num_sms, .integer 20),
      (`num_channels, .integer (20 / 2 : Nat)), (`num_max_send_tokens, .integer 6),
      (`num_recv_buffer_tokens, .integer 256), (`rank, .integer 0)] }

/-- The start bindings. Without `R`, `bindLaunch`'s captures (the control);
with `R`, also `bindLaunchR`'s world size `#num_ranks` (#3058). -/
private def bindsOf (R : Bool) (a : ScaleArgs) : List (Name × Expr.Scalar) :=
  if R then a.boundConsts ++ [a.ranksConst] else a.boundConsts

private def bindR (R : Bool) (threads : Agent → Option ScaleArgs)
    (L : Launch (Except String Scale.Cursor)) : Launch (Except String Scale.Cursor) :=
  if R then bindLaunchR threads L else bindLaunch threads L

private theorem bindR_start (R : Bool) (threads : Agent → Option ScaleArgs)
    (L : Launch (Except String Scale.Cursor)) {a : ScaleArgs} {actor : Agent}
    (h : threads actor = some a) :
    (bindR R threads L).start actor =
      (L.start actor).map (Except.map (Cursor.bindConsts (bindsOf R a))) := by
  cases R
  · exact bindLaunch_start threads L h
  · exact bindLaunchR_start threads L h

private theorem bindR_program (R : Bool) (threads : Agent → Option ScaleArgs)
    (L : Launch (Except String Scale.Cursor)) : (bindR R threads L).program = L.program := by
  cases R <;> rfl

/-- Global device memory of any rank. -/
private def onDevice (p : Addr) : Bool :=
  match p.space with | .global _ => Bool.true | _ => Bool.false

/-- DD:96,205: the host clears `channel_head_idx` on **every** rank before the
launch, so the head word is 0 in its counting view (`.nat`) at every rank,
not only at rank 0. A wait reads a word's count from memory
(`Machine.count?`); `Launch.initialCount` is 0 on every word by definition.
All top-k entries may be -1 (get_dispatch_layout.py:127–145). The other
control routes one token to rank 1. Neither input bypasses the wait. -/
private def inputMem (routed : Bool) : DistState :=
  ⟨8, fun p =>
    if onDevice p && p.region == ⟨"channel_head_idx"⟩ then VeriTile.Triton.MemCell.of .nat 0
    else if p.space == .global 0 && p.region == ⟨"is_token_in_rank"⟩ then
      VeriTile.Triton.MemCell.of .bool (routed && p.offset == 1)
    else VeriTile.Triton.MemCell.of .int (0 : Int), (DistState.single default).context⟩

/-- The head word's counting view is 0 on every rank and at every offset
(DD:96,205), by evaluation of the fixture. -/
private theorem inputMem_head (routed : Bool) (r : Rank) (o : Nat) :
    ((inputMem routed).cell ⟨.global r, ⟨"channel_head_idx"⟩, o⟩).readAs .nat = some 0 := by
  simp [inputMem, onDevice]

/-- `Launch.initialCount` is 0 on a word in every launch (Exec.lean); the
fixture memory supplies the value the wait reads. -/
private theorem head_initialCount {P : Type} (l : Launch P) (p : Addr) : l.initialCount (.word p) = 0 := rfl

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
    if Unroll.stop [`channel_head_idx] s then
      match s with
      | .invoke fn [] => if fn = `T.sync_warp then some (f, ss ++ after) else none
      | _ => none
    else if CursorWhile.hasStopOrCtrl [`channel_head_idx] [s] then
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

private def headArgs : List Argument :=
  [.pos (.index `channel_head_idx [.atIndex (.ident `responsible_channel), .atIndex (.ident `rank)]),
   .pos (.ident WaitCut.thresholdName), .pos (.ident `responsible_rank)]

private def calcStep (ctx : Worker) (f : Expr.Frame) (s : Statement) : Except String Expr.Frame :=
  match s with
  | .assign (.variable n) (.call ..) =>
    match ctx.allocs.find? (·.name == n) with
    | some a => (allocFx ctx a).run f
    | none => Expr.step f s
  | _ => Expr.step f s

private def intAt (f : Expr.Frame) (n : Name) : Option Int :=
  match f.names.lookup n with | some (.integer i) => some i | _ => none

open private scaleArg? from VeriTile.TileLang.DSL.Accepted

private def matchesHead (args : List Argument) : Bool :=
  match scaleArg? args `peer 2 with
  | some (.ident n) => decide (n = `responsible_rank)
  | _ => Bool.false

private def scalarAssign : Statement → Bool
  | .assign (.variable _) _ | .assign (.index ..) _ => Bool.true
  | _ => Bool.false

private theorem calcStep_eq (ctx : Worker) (lib : Ops.Library) (s : Statement)
    (f : Expr.Frame) (hs : scalarAssign s = Bool.true) :
    (stmtFx ctx s lib).run f = calcStep ctx f s := by
  unfold scalarAssign at hs
  split at hs
  · rename_i n v
    cases v <;> try rfl
    simp only [stmtFx, calcStep]
    split <;> (rename_i he; rw [he])
    rfl
  · rfl
  · cases hs

private def nextHead (ctx : Worker) (f : Expr.Frame) (s : Statement) (tl : List Statement)
    (go : Expr.Frame → List Statement → Option Expr.Frame) : Option Expr.Frame :=
  if Unroll.stop [`channel_head_idx] s then
    match s with
    | .invoke fn args =>
      if fn = `T.wait_ge ∧ matchesHead args = Bool.true ∧ (args == headArgs) = Bool.true ∧
          (f.names.lookup MemCut.ranksName).isNone = Bool.true ∧
          intAt f `responsible_rank = some 1 then some f else none
    | _ => none
  else if CursorWhile.hasStopOrCtrl [`channel_head_idx] [s] then
    match s with
    | .branch c y z =>
      match Expr.eval f c with
      | .ok (.boolean b) =>
        let arm := if b then y else z
        if arm.isEmpty then go f tl else go f arm
      | _ => none
    | .whileLoop c body =>
      match Expr.eval f c with
      | .ok (.boolean Bool.true) => go f body
      | _ => none
    | _ => none
  else if scalarAssign s then (calcStep ctx f s).toOption.bind (go · tl) else none

private def untilHead (ctx : Worker) : Nat → Expr.Frame → List Statement → Option Expr.Frame
  | 0, _, _ | _, _, [] => none
  | k+1, f, s::tl => nextHead ctx f s tl (untilHead ctx k)

private def resumed (g : Expr.Frame) (tail : List Statement) : Scale.Cursor :=
  let start := Cursor.start g tail [`channel_head_idx]
  let bump := start.warpBarrierNext syncWarpStmt 0
  (Cursor.start (bump.frame g.memory) tail [`channel_head_idx]).warpBarrierNext syncWarpStmt 1

private def checkReturn (ctx : Worker) (g : Expr.Frame) (tail : List Statement) : Bool :=
  let q := resumed g tail
  (untilHead ctx 25 (q.frame g.memory) q.todo).isSome

/-! ### The elected wait with the world size bound (`bindLaunchR`, #3058)

`checkWait` is the positive twin of `checkReturn`. It follows the same
selected path from the first acquire to the elected `T.wait_ge` and accepts
only scalar statements, the elected branch and one entry into the outer token
loop (`k` counts loop entries against the walk's fuel). At the wait it checks
the bindings the resolver reads: peer `responsible_rank = 1`, the hoisted
threshold −250, world size 8, the TileScale source pin and the int32 head
word `channel_head_idx[0, 0]` at rank 0. Every buffer bound at the acquire is
accessible without the symmetric heap (`homeB (fun _ => false)`). -/

open private wordAt from VeriTile.TileLang.Scale.Cursor

private def headWord : Value :=
  .index `channel_head_idx [.atIndex (.ident `responsible_channel), .atIndex (.ident `rank)]

/-- Peer 1's copy of the head word `channel_head_idx[0, 0]`. -/
private def peerHead : Addr := ⟨.global 1, ⟨"channel_head_idx"⟩, 0⟩

private def isHeadArgs : List Argument → Bool
  | [.pos (.index `channel_head_idx [.atIndex (.ident `responsible_channel), .atIndex (.ident `rank)]),
     .pos (.ident t), .pos (.ident `responsible_rank)] => decide (t = WaitCut.thresholdName)
  | _ => Bool.false

/-- A computable copy of the cursor's private `wordAt` (same body). -/
private def wordAtC (q : Scale.Cursor) (v : Value) : Except String Expr.Region := do
  let .index n cs := v | throw "expected an indexed word"
  unless q.signals.contains n do throw "expected a declared signal"
  unless !cs.isEmpty && (Params.indicesNames cs).isEmpty do
    throw "expected scalar signal indices"
  let some (.region view) := q.names.lookup n | throw "unbound signal"
  let r ← view.select (← Expr.subscripts (q.frame (.single default)) cs)
  unless r.axes.isEmpty && (r.dtype == .int || r.dtype == .nat) do throw "expected one integer signal cell"
  return r

private theorem wordAtC_eq (q : Scale.Cursor) (v : Value) : wordAt q v = wordAtC q v := rfl

private def waitReady (f : Expr.Frame) : Bool :=
  intAt f `responsible_rank == some 1 && intAt f WaitCut.thresholdName == some (-250) &&
  intAt f MemCut.ranksName == some 8 && (f.names.lookup MemCut.deepEPName).isNone &&
  match wordAtC (Cursor.start f [] [`channel_head_idx]) headWord with
  | .ok w => decide (w.dtype = .int) && !w.int64 &&
      decide (w.base = ⟨.global 0, ⟨"channel_head_idx"⟩, 0⟩)
  | .error _ => Bool.false

private def nextWait (ctx : Worker) (k : Nat) (f : Expr.Frame) (s : Statement) (tl : List Statement)
    (go : Nat → Expr.Frame → List Statement → Option Expr.Frame) : Option Expr.Frame :=
  if Unroll.stop [`channel_head_idx] s then
    match s with
    | .invoke fn args =>
      if fn = `T.wait_ge ∧ isHeadArgs args = Bool.true ∧ waitReady f = Bool.true then some f else none
    | _ => none
  else if CursorWhile.hasStopOrCtrl [`channel_head_idx] [s] then
    match s with
    | .branch c y z =>
      match Expr.eval f c with
      | .ok (.boolean b) =>
        let arm := if b then y else z
        if arm.isEmpty then go k f tl else go k f arm
      | _ => none
    | .whileLoop c body =>
      match k, Expr.eval f c with
      | k + 1, .ok (.boolean Bool.true) => go k f body
      | _, _ => none
    | _ => none
  else if scalarAssign s then (calcStep ctx f s).toOption.bind (go k · tl) else none

private def untilWait (ctx : Worker) : Nat → Nat → Expr.Frame → List Statement → Option Expr.Frame
  | 0, _, _, _ | _, _, _, [] => none
  | n+1, k, f, s::tl => nextWait ctx k f s tl (untilWait ctx n)

/-- `checkWait` on an explicit memory `σ` (the memory the walk starts from). -/
private def checkWaitAt (ctx : Worker) (σ : DistState) (g : Expr.Frame) (tail : List Statement) : Bool :=
  let q := resumed g tail
  Expr.homeB (fun _ => Bool.false) ctx.agent q.names && (untilWait ctx 25 1 (q.frame σ) q.todo).isSome

private def checkWait (ctx : Worker) (g : Expr.Frame) (tail : List Statement) : Bool :=
  checkWaitAt ctx g.memory g tail

private def retCheck (R : Bool) (ctx : Worker) (g : Expr.Frame) (tail : List Statement) : Bool :=
  if R then checkWait ctx g tail else checkReturn ctx g tail

private def senderCheck (R : Bool) (p : Program) (tx : Nat) : Bool :=
  let a := senderInput p tx
  match prepared p with
  | .error _ => Bool.false
  | .ok (allocs, code) =>
    match UnifiedLaunch.elimContinueL code with
    | .error _ => Bool.false
    | .ok body =>
      match ThreadReturn.uniformCheck body with
      | .error _ => Bool.false
      | .ok _ =>
        match sharedExchangeStartAt 0 (Nested.entry allocs a) (inputMem Bool.false) code [`channel_head_idx] none with
        | .error _ => Bool.false
        | .ok q =>
          let pc := q.bindConsts (bindsOf R a)
          match toWarp a.threadAgent 16 (pc.frame (inputMem Bool.false)) pc.todo [] with
          | none => Bool.false
          | some (g, tail) =>
            pc.pending.isNone && decide (pc.signals = [`channel_head_idx]) && pc.terminal.isNone &&
            (match WarpSyncCut.threadsOf g.names, WarpSyncCut.phaseOf g.names with
             | .ok 768, .ok 0 => Bool.true
             | _, _ => Bool.false) &&
            (tx % 32 != 0 || retCheck R (Nested.entry allocs a).worker g tail)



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
    (h : plain a f s = Bool.true) (hm : f.memory = inputMem Bool.false) (hr : Expr.step f s = .ok g) :
    g.memory = inputMem Bool.false := by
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
      · rename_i c t hspace
        simp only [Bool.and_eq_true, decide_eq_true_eq] at h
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
          have cell : (inputMem Bool.false).cell v.base = VeriTile.Triton.MemCell.of .int (0 : Int) := by
            simp [inputMem, onDevice, hspace]
          rw [← cell]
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
    (ok : chk (syncWarpStmt :: tail) g = .ok ()) (hm : f.memory = inputMem Bool.false) :
    g.memory = inputMem Bool.false ∧
    Follows a symm (CursorWhile.walkLWith ctx [`channel_head_idx] chk lib onWhile none none ss after K) f g tail := by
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
            have arms : (CursorWhile.hasStopOrCtrl [`channel_head_idx] y || CursorWhile.hasStopOrCtrl [`channel_head_idx] z) =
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
                CursorWhile.walkSWith ctx [`channel_head_idx] chk lib onWhile none none s (ss ++ after) rest =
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

-- The sender warp `wp` (3, 4 or 5) of the K25/K26 fixture.
variable {wp : Nat} [hwp : Fact (3 ≤ wp ∧ wp ≤ 5)]
-- The memory the warp's post-acquire walks start from.
variable {M0 : DistState}

private instance : Fact (3 ≤ 3 ∧ 3 ≤ 5) := ⟨by decide⟩
private instance : Fact (3 ≤ 4 ∧ 4 ≤ 5) := ⟨by decide⟩
private instance : Fact (3 ≤ 5 ∧ 5 ≤ 5) := ⟨by decide⟩

private theorem wp_lt : wp < 768 / WarpSyncCut.width := by
  have := hwp.out; unfold WarpSyncCut.width; omega

private theorem reaches_warp (ctx : Worker) (slot : UnifiedLaunch.CutSlot)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (fuel : Nat) (lib : Ops.Library)
    (symm : VeriTile.Triton.RegionName → Bool) (pc : Scale.Cursor)
    (g : Expr.Frame) (tail : List Statement)
    {tx : Nat} (ha : ctx.agent = .thread cta0 wp tx)
    (hn : pc.pending = none) (hs : pc.signals = [`channel_head_idx]) (ht : pc.terminal = none)
    (hw : WarpSyncCut.threadsOf g.names = .ok 768) (hk : WarpSyncCut.phaseOf g.names = .ok 0)
    (h : toWarp ctx.agent 16 (pc.frame (inputMem Bool.false)) pc.todo [] = some (g, tail)) :
    g.memory = inputMem Bool.false ∧ Follows ctx.agent symm (walkWithPhase slot ctx layout fuel pc lib)
       (pc.frame (inputMem Bool.false)) g tail ∧
    (programWithPhase slot ctx layout fuel lib).next (.ok pc) (inputMem Bool.false) =
      .emitGroup ⟨.thread cta0 wp tx, WarpSyncCut.half slot.named cta0 wp 0, .noValue⟩ []
        (fun _ => .ok ((Cursor.start g tail [`channel_head_idx]).warpBarrierNext syncWarpStmt 0)) := by
  have cut : cutInWithPhase slot ctx layout (Nested.resume pc (syncWarpStmt :: tail)) g =
      .ok (.emitGroup ⟨.thread cta0 wp tx, WarpSyncCut.half slot.named cta0 wp 0, .noValue⟩ []
        (fun _ => .ok ((Cursor.start g tail [`channel_head_idx]).warpBarrierNext syncWarpStmt 0))) := by
    rw [cutInWithPhase_sync_warp slot ctx layout _ _ (ss := tail)
      (by simp [Nested.resume, ht]) (by simp [Nested.resume]), ha]
    simp only [Nested.resume, hs]
    exact Cursor.resolveWarpBarrier_spec _ _ _ (threads := 768) hw hk (by decide) wp_lt
  have ok : checkWithPhase slot ctx layout pc (syncWarpStmt :: tail) g = .ok () := by
    simp [checkWithPhase, cut]
  have hf : g.memory = inputMem Bool.false ∧ Follows ctx.agent symm (walkWithPhase slot ctx layout fuel pc lib)
      (pc.frame (inputMem Bool.false)) g tail := by
    simp only [walkWithPhase, hn, hs, LocalWord.writeback, CursorWhile.walkL]
    refine And.imp_right (follows_seq (u := pc.frame (inputMem Bool.false)) rfl rfl (fun _ h => by cases h)) ?_
    exact follow_prefix _ _ _ _ _ _ _ _ _ _ _ h ok rfl
  refine ⟨hf.1, hf.2, ?_⟩
  simp [programWithPhase, bind, Except.bind, hf.2.1, cut, Except.toOption]


private def sender (wp i : Nat) : Agent := .thread cta0 wp (32 * wp + i)

private theorem arrival_run {P : Type} (l : Launch P) (s₀ : Config P) (a : Agent)
    (free : ∀ p, ¬ InFlight s₀.trace p) (empty : s₀.pending = []) (named : List Nat)
    (pc : P) (k : List (Option VeriTile.Triton.MemCell) → P)
    (init : s₀.pc a = some (.ready pc))
    (owner : ((l.program a).segment pc).agent = a)
    (access : ∀ p ∈ ((l.program a).segment pc).reads s₀.mem ∪
        ((l.program a).segment pc).writes s₀.mem, AccessibleAt l.symm a p)
    (success : ((l.program a).segment pc).run s₀.mem = some s₀.mem)
    (next : (l.program a).next pc s₀.mem =
      .emitGroup ⟨a, WarpSyncCut.half named cta0 wp 0, .noValue⟩ [] k) :
    ∃ s, Run l s₀ [.agent a, .agent a] s ∧
      s.mem = s₀.mem ∧ s.pending = [] ∧ s.trace = s₀.trace ++ [(a, WarpSyncCut.half named cta0 wp 0)] ∧
      s.pc a = some (.ready (k [none])) ∧ (∀ b, b ≠ a → s.pc b = s₀.pc b) := by
  let seg := (l.program a).segment pc
  have st := step.segment (l := l) (s := s₀) init rfl owner
    (fun p hp => ⟨access p hp, free p⟩) success
  let evt : Emission := ⟨a, WarpSyncCut.half named cta0 wp 0, .noValue⟩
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
        ⟨WarpSyncCut.phaseObject named cta0 wp, .add, 1, .atomic .cta .release⟩
        (Counter.value l.initialCount t.trace (WarpSyncCut.phaseObject named cta0 wp)) (fun _ => rfl)
  have st' := step.fire (l := l) (s := t) hpc
    (fun x hx => by simp only [List.mem_singleton] at hx; subst x; change a.within a; cases a <;> simp [Agent.within, Agent.rankOf, Agent.cta?]) fire
  have st₀ : step l s₀ (.agent a) t := by simpa only [empty] using st
  refine ⟨_, .cons st₀ (.cons st' (.nil _)), rfl, rfl, ?_, ?_, ?_⟩
  · simp [Machine.trace, hist, Occurrence.event?, evt]
  · simp
  · intro b hb; simp [t, hb]
private theorem no_wait (q : Scale.Cursor) (a : Agent) (args : List Argument)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (hw : q.names.lookup MemCut.ranksName = none)
    (hp : intAt (q.frame (σ2 [])) `responsible_rank = some 1)
    (hm : matchesHead args = Bool.true) :
    ∃ e, q.resolveWait a .ge args layout = .error e := by
  have peer : scaleArg? args `peer 2 = some (.ident `responsible_rank) := by
    unfold matchesHead at hm
    split at hm
    · rename_i n he; rw [he, of_decide_eq_true hm]
    · cases hm
  have resp : q.names.lookup `responsible_rank = some (.integer 1) := by
    simp only [intAt, Cursor.frame] at hp
    split at hp
    · rename_i i hi; cases hp; exact hi
    · cases hp
  have arg : q.peArg (some (.ident `responsible_rank)) = .ok (some 1) := by
    simp [Cursor.peArg, Params.valueNames, Params.attributeBase, Expr.eval, resp, Cursor.frame,
      pure, Except.pure, bind, Except.bind]
  have no (b : Addr) : MemCut.peer a q.names b (some 1) =
      .error "peer access needs the world size" := by
    simp [MemCut.peer, MemCut.ranksOf, hw, bind, Except.bind, pure, Except.pure]
  unfold Cursor.resolveWait
  simp only [peer, arg, bind, Except.bind, no]
  repeat' split
  all_goals exact ⟨_, rfl⟩

private theorem fails_check (slot : UnifiedLaunch.CutSlot) (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Scale.Cursor)
    (hp : p.terminal = none) (f : Expr.Frame) (ss : List Statement) (args : List Argument)
    (hw : f.names.lookup MemCut.ranksName = none)
    (hr : intAt f `responsible_rank = some 1)
    (hm : matchesHead args = Bool.true) :
    ∃ e, checkWithPhase slot ctx layout p (.invoke `T.wait_ge args :: ss) f = .error e := by
  obtain ⟨e, refuse⟩ := no_wait (Cursor.start f ss p.signals) ctx.agent args layout hw hr hm
  refine ⟨e, ?_⟩
  unfold checkWithPhase
  rw [cutInWithPhase]
  simp only [Nested.resume, hp]
  split
  · rename_i _ _ _ _ _ hu
    simp [Unroll.unitHead?] at hu
  · simp only [UnifiedLaunch.cutAfterWith, Cursor.rest]
    have hdrop : (Statement.invoke `T.wait_ge args :: ss).dropWhile (fun s => !Cursor.site p.signals s) =
        Statement.invoke `T.wait_ge args :: ss := by simp [Cursor.site]
    rw [hdrop]
    change (fun _ => ()) <$> (Cursor.start f ss p.signals).resolveWait ctx.agent .ge args layout = _
    rw [refuse]; rfl

private theorem replay_rejected (slot : UnifiedLaunch.CutSlot) (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Scale.Cursor)
    (hp : p.terminal = none) (lib : Ops.Library) (n : Nat) (f g : Expr.Frame)
    (ss : List Statement) (h : untilHead ctx n f ss = some g)
    (fuel : Nat) (breakK contK : Option Walk) (after : List Statement) (K : Walk) :
    ∃ e, (CursorWhile.walkL ctx [`channel_head_idx] (checkWithPhase slot ctx layout p)
      lib fuel breakK contK ss after K).run f = .error e := by
  let sig := [`channel_head_idx]
  let chk := checkWithPhase slot ctx layout p
  induction n generalizing f ss fuel breakK contK after K with
  | zero => simp [untilHead] at h
  | succ n ih =>
    cases ss with
    | nil => simp [untilHead] at h
    | cons s ss =>
      rw [untilHead] at h
      unfold nextHead at h
      unfold CursorWhile.walkL at *
      rw [CursorWhile.walkLWith]
      split at h
      · split at h
        · rename_i fn args hs
          split at h
          · rename_i he
            obtain ⟨rfl, hm, _, hw, hr⟩ := he
            obtain ⟨e, err⟩ := fails_check slot ctx layout p hp f (ss ++ after) args
              (Option.isNone_iff_eq_none.mp hw) hr hm
            exact ⟨e, by simp [CursorWhile.walkSWith, Unroll.stop, Cursor.site, Walk.leaf, err]⟩
          · cases h
        · cases h
      · rename_i hn
        simp only [Bool.not_eq_true] at hn
        split at h
        · rename_i hc
          split at h
          · rename_i c y z
            have arms : (CursorWhile.hasStopOrCtrl sig y || CursorWhile.hasStopOrCtrl sig z) =
                Bool.true := by
              simp only [sig, CursorWhile.hasStopOrCtrl, Macro.anyNestedList, Macro.anyNested,
                CursorWhile.isLoopCtrl, hn, Bool.false_or, Bool.or_false] at hc ⊢
              exact hc
            unfold sig at arms
            split at h
            · rename_i b he
              simp only [CursorWhile.walkSWith, hn, arms, Bool.false_eq_true, ↓reduceIte,
                Walk.cond, he, bind, Except.bind]
              cases b <;> simp at h ⊢
              · cases z with
                | nil => rw [CursorWhile.walkLWith]; exact ih _ _ h _ _ _ _ _
                | cons => exact ih _ _ (by simpa using h) _ _ _ _ _
              · cases y with
                | nil => rw [CursorWhile.walkLWith]; exact ih _ _ h _ _ _ _ _
                | cons => exact ih _ _ (by simpa using h) _ _ _ _ _
            · cases h
          · rename_i c body
            have loop : CursorWhile.hasStopOrCtrl [`channel_head_idx] body = Bool.true := by
              simp only [CursorWhile.hasStopOrCtrl, Macro.anyNestedList, Macro.anyNested,
                CursorWhile.isLoopCtrl, hn, Bool.false_or, Bool.or_false] at hc ⊢
              exact hc
            split at h
            · rename_i he
              simp only [CursorWhile.walkSWith, loop, ↓reduceIte]
              cases fuel with
              | zero => exact ⟨CursorWhile.fuelRefusal, by simp [CursorWhile.walkWhile, Walk.cond, he, bind, Except.bind, Walk.fail]⟩
              | succ fuel =>
                simp only [CursorWhile.walkWhile, Walk.cond, he, bind, Except.bind]
                exact ih _ _ h _ _ _ _ _
            · cases h
          · cases h
        · rename_i hc
          simp only [Bool.not_eq_true] at hc
          split at h
          · rename_i hs
            cases he : calcStep ctx f s with
            | error e => simp [he, Except.toOption] at h
            | ok u =>
              simp [he, Except.toOption] at h
              have eq (rest : Walk) :
                  CursorWhile.walkSWith ctx sig chk lib (CursorWhile.walkWhile ctx sig chk lib fuel)
                    breakK contK s (ss ++ after) rest = Walk.seq (stmtFx ctx s lib) rest := by
                cases s <;> try contradiction
                simp [sig, CursorWhile.walkSWith, hn, hc]
              unfold chk sig at eq
              rw [eq]
              simp only [Walk.seq, calcStep_eq ctx lib s f hs, he, bind, Except.bind]
              exact ih _ _ h _ _ _ _ _
          · cases h

private theorem after_acquire (slot : UnifiedLaunch.CutSlot) (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (fuel : Nat) (lib : Ops.Library)
    (g : Expr.Frame) (tail : List Statement) (cert : checkReturn ctx g tail = Bool.true) :
    ((programWithPhase slot ctx layout fuel lib).segment (.ok (resumed g tail))).run g.memory = none := by
  unfold checkReturn at cert
  obtain ⟨u, he⟩ := Option.isSome_iff_exists.mp cert
  let q := resumed g tail
  obtain ⟨e, err⟩ := replay_rejected slot ctx layout q rfl lib 25 (q.frame g.memory) u q.todo he
    fuel none none [] (.leaf (checkWithPhase slot ctx layout q []) [])
  change ((Prod.fst <$> (walkWithPhase slot ctx layout fuel q lib).run
    (q.frame g.memory)).toOption.map (·.memory)) = none
  have hn : q.pending = none := rfl
  have hs : q.signals = [`channel_head_idx] := rfl
  simp only [walkWithPhase, hn, hs, LocalWord.writeback, Walk.seq, Fx.ok, bind, Except.bind, err]
  rfl


/-! ### The elected wait resolves once the world size is bound -/

/-- Accessible without the symmetric heap means accessible in every launch. -/
private theorem acc_lift {symm : VeriTile.Triton.RegionName → Bool} {a : Agent} {p : Addr}
    (h : AccessibleAt (fun _ => Bool.false) a p) : AccessibleAt symm a p := by
  obtain ⟨h₁, h₂⟩ := h
  refine ⟨h₁, ?_⟩
  revert h₂
  cases p.space <;> simp <;> exact fun h => Or.inl h

private def Reaches (a : Agent) (w : Walk) (f g : Expr.Frame) (r : List Statement) : Prop :=
  w.run f = .ok (g, r) ∧ ∀ p ∈ w.reads f ∪ w.writes f, AccessibleAt (fun _ => Bool.false) a p

private theorem reaches_seq {a : Agent} {w : Walk} {f g u : Expr.Frame} {r : List Statement} {x : Fx}
    (hx : x.run f = .ok u) (hr : ∀ p ∈ x.reads f ∪ x.writes f, AccessibleAt (fun _ => Bool.false) a p)
    (h : Reaches a w u g r) : Reaches a (Walk.seq x w) f g r := by
  obtain ⟨run, acc⟩ := h
  refine ⟨by simp [Walk.seq, hx, bind, Except.bind, run], ?_⟩
  intro p hp
  simp only [Walk.seq, Fx.seq, Walk.fx, hx, Set.mem_union] at hp
  rcases hp with (hp | hp) | (hp | hp)
  · exact hr p (.inl hp)
  · exact acc p (.inl hp)
  · exact hr p (.inr hp)
  · exact acc p (.inr hp)

private theorem reaches_cond {a : Agent} {k : Expr.Scalar → Walk} {f g : Expr.Frame}
    {r : List Statement} {c : Value} {v : Expr.Scalar}
    (hH : Expr.Home (fun _ => Bool.false) a f.names)
    (he : Expr.eval f c = .ok v) (h : Reaches a (k v) f g r) :
    Reaches a (Walk.cond (Expr.eval · c) (Expr.evalReads · c) k) f g r := by
  obtain ⟨run, acc⟩ := h
  refine ⟨by simp [Walk.cond, he, bind, Except.bind, run], ?_⟩
  intro p hp
  simp only [Walk.cond, Fx.cond, Walk.fx, he, Set.mem_union] at hp
  rcases hp with (hp | hp) | hp
  · exact Expr.evalReads_home hH c p hp
  · exact acc p (.inl hp)
  · exact acc p (.inr hp)

private theorem leaf_empty (chk : Expr.Frame → Except String Unit) (r : List Statement)
    (f : Expr.Frame) (q : Addr) (hq : q ∈ (Walk.leaf chk r).reads f ∪ (Walk.leaf chk r).writes f) :
    False := by
  simp only [Walk.leaf, Fx.cond, Set.mem_union] at hq
  cases h : chk f <;> simp [h, Fx.ok] at hq

private theorem scalar_home (ctx : Worker) (lib : Ops.Library) (ha : AllocsScoped ctx)
    {s : Statement} (hs : scalarAssign s = Bool.true) :
    FxHome (fun _ => Bool.false) ctx.agent (stmtFx ctx s lib) := by
  unfold scalarAssign at hs
  split at hs
  · rename_i n v
    cases v
    case call fn args =>
      simp only [stmtFx]
      split
      · rename_i al hal
        exact allocFx_home ha (List.mem_of_find?_eq_some hal)
      · exact FxHome.stepFx_home _
    all_goals exact FxHome.stepFx_home _
  · exact FxHome.stepFx_home _
  · cases hs

private theorem isHeadArgs_eq {args : List Argument} (h : isHeadArgs args = Bool.true) :
    args = headArgs := by
  unfold isHeadArgs at h
  split at h
  · rename_i t
    rw [of_decide_eq_true h]; rfl
  · cases h

/-- The wait cut at the head of the remaining statements is the resolver's wait. -/
private theorem wait_cut (slot : UnifiedLaunch.CutSlot) (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Scale.Cursor)
    (hp : p.terminal = none) (f : Expr.Frame) (ss : List Statement) :
    cutInWithPhase slot ctx layout (Nested.resume p (.invoke `T.wait_ge headArgs :: ss)) f =
      (Cursor.start f ss p.signals).resolveWait ctx.agent .ge headArgs layout := by
  rw [cutInWithPhase]
  simp only [Nested.resume, hp]
  split
  · rename_i _ _ _ _ _ hu
    simp [Unroll.unitHead?] at hu
  · simp only [UnifiedLaunch.cutAfterWith, Cursor.rest]
    have hdrop : (Statement.invoke `T.wait_ge headArgs :: ss).dropWhile
        (fun s => !Cursor.site p.signals s) = Statement.invoke `T.wait_ge headArgs :: ss := by
      simp [Cursor.site]
    rw [hdrop]
    rfl

private theorem reaches_wait (slot : UnifiedLaunch.CutSlot) (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Scale.Cursor)
    (hp : p.terminal = none) (lib : Ops.Library) (ha : AllocsScoped ctx)
    (resolves : ∀ f r, waitReady f = Bool.true →
      ∃ n, (Cursor.start f r p.signals).resolveWait ctx.agent .ge headArgs layout = .ok n)
    (n k : Nat) (f g : Expr.Frame) (ss : List Statement) (h : untilWait ctx n k f ss = some g)
    (hH : Expr.Home (fun _ => Bool.false) ctx.agent f.names)
    (fuel : Nat) (hk : k ≤ fuel) (breakK contK : Option Walk) (after : List Statement) (K : Walk) :
    waitReady g = Bool.true ∧ ∃ r, Reaches ctx.agent
      (CursorWhile.walkLWith ctx [`channel_head_idx] (checkWithPhase slot ctx layout p) lib
        (CursorWhile.walkWhile ctx [`channel_head_idx] (checkWithPhase slot ctx layout p) lib fuel)
        breakK contK ss after K) f g (.invoke `T.wait_ge headArgs :: r) := by
  let sig := [`channel_head_idx]
  let chk := checkWithPhase slot ctx layout p
  induction n generalizing k f ss fuel breakK contK after K with
  | zero => simp [untilWait] at h
  | succ n ih =>
    cases ss with
    | nil => simp [untilWait] at h
    | cons s ss =>
      rw [untilWait] at h
      unfold nextWait at h
      rw [CursorWhile.walkLWith]
      split at h
      · split at h
        · rename_i fn args hs
          split at h
          · rename_i he
            obtain ⟨rfl, hargs, hw⟩ := he
            have := isHeadArgs_eq hargs
            subst this
            simp only [Option.some.injEq] at h
            subst h
            obtain ⟨nx, hn⟩ := resolves f (ss ++ after) hw
            refine ⟨hw, ss ++ after, ?_, ?_⟩
            · simp [CursorWhile.walkSWith, Unroll.stop, Cursor.site, Walk.leaf, checkWithPhase,
                wait_cut slot ctx layout p hp, hn]
            · intro q hq
              exact (leaf_empty _ _ _ q (by simpa [CursorWhile.walkSWith, Unroll.stop, Cursor.site] using hq)).elim
          · cases h
        · cases h
      · rename_i hn
        simp only [Bool.not_eq_true] at hn
        split at h
        · rename_i hc
          split at h
          · rename_i c y z
            have arms : (CursorWhile.hasStopOrCtrl sig y || CursorWhile.hasStopOrCtrl sig z) =
                Bool.true := by
              simp only [sig, CursorWhile.hasStopOrCtrl, Macro.anyNestedList, Macro.anyNested,
                CursorWhile.isLoopCtrl, hn, Bool.false_or, Bool.or_false] at hc ⊢
              exact hc
            unfold sig at arms
            split at h
            · rename_i b he
              simp only [CursorWhile.walkSWith, hn, arms, Bool.false_eq_true, ↓reduceIte]
              obtain ⟨hw, r, hr⟩ : waitReady g = Bool.true ∧ ∃ r, Reaches ctx.agent
                  ((fun
                    | .boolean Bool.true => CursorWhile.walkLWith ctx [`channel_head_idx]
                        (checkWithPhase slot ctx layout p) lib
                        (CursorWhile.walkWhile ctx [`channel_head_idx] (checkWithPhase slot ctx layout p) lib fuel)
                        breakK contK y (ss ++ after) (CursorWhile.walkLWith ctx [`channel_head_idx]
                          (checkWithPhase slot ctx layout p) lib
                          (CursorWhile.walkWhile ctx [`channel_head_idx] (checkWithPhase slot ctx layout p) lib fuel)
                          breakK contK ss after K)
                    | .boolean Bool.false => CursorWhile.walkLWith ctx [`channel_head_idx]
                        (checkWithPhase slot ctx layout p) lib
                        (CursorWhile.walkWhile ctx [`channel_head_idx] (checkWithPhase slot ctx layout p) lib fuel)
                        breakK contK z (ss ++ after) (CursorWhile.walkLWith ctx [`channel_head_idx]
                          (checkWithPhase slot ctx layout p) lib
                          (CursorWhile.walkWhile ctx [`channel_head_idx] (checkWithPhase slot ctx layout p) lib fuel)
                          breakK contK ss after K)
                    | _ => Walk.fail "expected a boolean condition" : Expr.Scalar → Walk) (.boolean b))
                  f g (.invoke `T.wait_ge headArgs :: r) := by
                cases b <;> simp at h ⊢
                · cases z with
                  | nil => rw [CursorWhile.walkLWith]; exact ih _ _ _ h hH _ hk _ _ _ _
                  | cons => exact ih _ _ _ (by simpa using h) hH _ hk _ _ _ _
                · cases y with
                  | nil => rw [CursorWhile.walkLWith]; exact ih _ _ _ h hH _ hk _ _ _ _
                  | cons => exact ih _ _ _ (by simpa using h) hH _ hk _ _ _ _
              exact ⟨hw, r, reaches_cond hH he hr⟩
            · cases h
          · rename_i c body
            have loop : CursorWhile.hasStopOrCtrl [`channel_head_idx] body = Bool.true := by
              simp only [CursorWhile.hasStopOrCtrl, Macro.anyNestedList, Macro.anyNested,
                CursorWhile.isLoopCtrl, hn, Bool.false_or, Bool.or_false] at hc ⊢
              exact hc
            split at h
            · rename_i k' he
              simp only [CursorWhile.walkSWith, loop, ↓reduceIte]
              obtain ⟨fuel', rfl⟩ : ∃ fuel', fuel = fuel' + 1 := ⟨fuel - 1, by omega⟩
              obtain ⟨hw, r, hr⟩ := ih _ _ _ h hH fuel' (by omega) _ _ _ _
              exact ⟨hw, r, reaches_cond hH he hr⟩
            · cases h
          · cases h
        · rename_i hc
          simp only [Bool.not_eq_true] at hc
          split at h
          · rename_i hs
            cases he : calcStep ctx f s with
            | error e => simp [he, Except.toOption] at h
            | ok u =>
              simp [he, Except.toOption] at h
              have eq (rest : Walk) :
                  CursorWhile.walkSWith ctx sig chk lib (CursorWhile.walkWhile ctx sig chk lib fuel)
                    breakK contK s (ss ++ after) rest = Walk.seq (stmtFx ctx s lib) rest := by
                cases s <;> try contradiction
                simp [sig, CursorWhile.walkSWith, hn, hc]
              unfold chk sig at eq
              rw [eq]
              have home := scalar_home ctx lib ha hs
              have run : (stmtFx ctx s lib).run f = .ok u := (calcStep_eq ctx lib s f hs).trans he
              obtain ⟨hw, r, hr⟩ := ih _ _ _ h (home.keeps f u hH run) _ hk _ _ _ _
              exact ⟨hw, r, reaches_seq run
                (fun q hq => hq.elim (home.reads f hH q) (home.writes f hH q)) hr⟩
          · cases h

/-- UNSIGNED. With the world size bound (`bindLaunchR`), the quoted wait of
the elected sender resolves: the event is the TileScale `wait_ge` row at
peer 1's copy of `channel_head_idx[0, 0]` with threshold 0 (the hoisted
−250 clamps), acquire at system scope. This is the positive twin of
`exchange_sender_wait_refusal`. -/
theorem exchange_sender_wait_resolves (f : Expr.Frame) (r : List Statement) (a : Agent)
    (hrk : a.rankOf = 0)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (hl : layout peerHead = some .int32)
    (hw : waitReady f = Bool.true) :
    let q := Cursor.start f r [`channel_head_idx]
    ∃ e, Comm.lowerWait .ge "sys" "acquire" {MemCut.args a peerHead with value := 0} =
        some (.events [e]) ∧
      q.resolveWait a .ge headArgs layout = .ok (.emitGroup ⟨a, e, .noValue⟩ [] fun _ => .ok q) := by
  intro q
  have hs : q.signals = [`channel_head_idx] := rfl
  unfold waitReady at hw
  simp only [Bool.and_eq_true, beq_iff_eq, Option.isNone_iff_eq_none] at hw
  obtain ⟨⟨⟨⟨hp, ht⟩, hn⟩, hd⟩, hword⟩ := hw
  split at hword
  case h_2 => cases hword
  rename_i w hwd
  simp only [Bool.and_eq_true, decide_eq_true_eq, Bool.not_eq_true'] at hword
  obtain ⟨⟨hdt, h64⟩, hbase⟩ := hword
  have look (n : Name) (i : Int) (h : intAt f n = some i) :
      q.names.lookup n = some (.integer i) := by
    simp only [intAt, q, Cursor.start] at h ⊢
    split at h
    · rename_i j hj; cases h; exact hj
    · cases h
  have word : wordAt q (.index `channel_head_idx
      [.atIndex (.ident `responsible_channel), .atIndex (.ident `rank)]) = .ok w := by
    rw [wordAtC_eq, ← hwd]; rfl
  have peer : q.peArg (some (.ident `responsible_rank)) = .ok (some 1) := by
    simp [Cursor.peArg, Params.valueNames, Params.attributeBase, Expr.eval,
      look _ _ hp, Cursor.frame, pure, Except.pure, bind, Except.bind]
  have ranks : MemCut.ranksOf q.names = .ok 8 := by
    simp [MemCut.ranksOf, look _ _ hn]
  have src : MemCut.sourceOf q.names = .tileScale71e7145 := by
    have hd' : q.names.lookup MemCut.deepEPName = none := hd
    simp [MemCut.sourceOf, hd']
  have mp : MemCut.peer a q.names w.base (some 1) = .ok peerHead := by
    simp [MemCut.peer, ranks, hbase, hrk, bind, Except.bind, pure, Except.pure]
    rfl
  have threshold : WaitCut.threshold .ge (-250) = .ok (.ge, 0) := by rfl
  have strings : WaitCut.strings q.names .ge none none = .ok ("sys", "acquire") := by
    simp [WaitCut.strings, src]
  have low := Comm.lowerWait_eq (scope := "sys") (semantics := "acquire")
    (m := .atomic .sys .acquire) rfl .ge {MemCut.args a peerHead with value := 0}
  refine ⟨_, low, ?_⟩
  have thr : q.names.lookup WaitCut.thresholdName = some (.integer (-250)) := look _ _ ht
  have binds : TileSignature.binds ⟨[`value, `expected, `peer, `scope, `semantics], 2, 5⟩ headArgs =
      Bool.true := by decide
  have mode : Comm.waitMode "sys" "acquire" = some (.atomic .sys .acquire) := rfl
  simp only [headArgs] at binds
  simp only [WaitCut.thresholdName] at thr binds
  simp [Cursor.resolveWait, headArgs, scaleArg?, Params.valueNames, Params.attributeBase, strings,
    Expr.eval, Cursor.frame, thr, threshold, word, hdt, h64, peer, mp, hl, WaitCut.thresholdName,
    binds, Comm.lowerWait_eq mode, bind, Except.bind, pure, Except.pure]

/-- After the first acquire the elected sender's next segment runs to the
elected wait, with every footprint cell accessible, and its next action is
the resolved wait. -/
private theorem after_acquire_wait (slot : UnifiedLaunch.CutSlot) (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (fuel : Nat) (hf : 0 < fuel)
    (lib : Ops.Library) (hk : ContractsSoundAt ctx lib) (ha : AllocsScoped ctx) (hrk : ctx.agent.rankOf = 0)
    (hl : layout peerHead = some .int32)
    (g : Expr.Frame) (tail : List Statement) (σ : DistState)
    (cert : checkWaitAt ctx σ g tail = Bool.true) :
    let c := resumed g tail
    let seg := (programWithPhase slot ctx layout fuel lib).segment (.ok c)
    ∃ m e, seg.run σ = some m ∧ m.cell peerHead = σ.cell peerHead ∧
      (∀ b ∈ seg.reads σ ∪ seg.writes σ, AccessibleAt (fun _ => Bool.false) ctx.agent b) ∧
      Comm.lowerWait .ge "sys" "acquire" {MemCut.args ctx.agent peerHead with value := 0} =
        some (.events [e]) ∧
      ∃ q, (programWithPhase slot ctx layout fuel lib).next (.ok c) σ =
        .emitGroup ⟨ctx.agent, e, .noValue⟩ [] (fun _ => .ok q) ∧
      ∃ u r, (walkWithPhase slot ctx layout fuel c lib).run (c.frame σ) =
          .ok (u, .invoke `T.wait_ge headArgs :: r) ∧ m = u.memory ∧ q = Cursor.start u r [`channel_head_idx] := by
  intro c seg
  unfold checkWaitAt at cert
  simp only [Bool.and_eq_true] at cert
  obtain ⟨home, some⟩ := cert
  obtain ⟨u, hu⟩ := Option.isSome_iff_exists.mp some
  have hs : c.signals = [`channel_head_idx] := rfl
  have resolves : ∀ f r, waitReady f = Bool.true →
      ∃ n, (Cursor.start f r c.signals).resolveWait ctx.agent .ge headArgs layout = .ok n := by
    intro f r hw
    obtain ⟨e, -, he⟩ := exchange_sender_wait_resolves f r ctx.agent hrk layout hl hw
    exact ⟨_, he⟩
  have hH : Expr.Home (fun _ => Bool.false) ctx.agent (c.frame σ).names :=
    Expr.home_of_homeB home
  obtain ⟨hw, r, run, acc⟩ := reaches_wait slot ctx layout c rfl lib ha resolves 25 1 _ u c.todo hu hH
    fuel hf none none [] (.leaf (checkWithPhase slot ctx layout c []) [])
  have hn : c.pending = none := rfl
  have walk : (walkWithPhase slot ctx layout fuel c lib).run (c.frame σ) =
      .ok (u, .invoke `T.wait_ge headArgs :: r) := by
    simp only [walkWithPhase, hn, hs, LocalWord.writeback, Walk.seq, Fx.ok, bind, Except.bind]
    exact run
  obtain ⟨e, low, res⟩ := exchange_sender_wait_resolves u r ctx.agent hrk layout hl hw
  have acc : ∀ b ∈ seg.reads σ ∪ seg.writes σ,
      AccessibleAt (fun _ => Bool.false) ctx.agent b := by
    intro b hb
    change b ∈ (walkWithPhase slot ctx layout fuel c lib).reads (c.frame σ) ∪
      (walkWithPhase slot ctx layout fuel c lib).writes (c.frame σ) at hb
    simp only [walkWithPhase, hn, hs, LocalWord.writeback, Walk.seq, Fx.seq, Walk.fx, Fx.ok,
      Set.mem_union] at hb
    try simp only [CursorWhile.walkL] at acc
    rcases hb with (hb | hb) | (hb | hb)
    · cases hb
    · exact acc b (.inl hb)
    · cases hb
    · exact acc b (.inr hb)
  -- Frame: peer 1's head word is not in the write set, which is accessible
  -- without the symmetric heap from rank 0.
  have hsc : Expr.Scoped ctx.agent c.names := fun n r hm =>
    (ViewName.visible_iff_accessible _ _).2 (hH n r hm).1
  have fp := programWithPhase_sound (slot := slot) hk ha layout fuel (.ok c)
    (fun p hp => by cases hp; exact hsc)
  have remote : ¬ AccessibleAt (fun _ => Bool.false) ctx.agent peerHead :=
    not_accessibleAt_of_remote_not_symm (r := 1) rfl (by rw [hrk]; decide) rfl
  have srun := programWithPhase_segment_run_of_walk (σ := σ) walk
  refine ⟨u.memory, e, srun, fp.frame _ _ srun peerHead (fun hw => remote (acc _ (.inr hw))), acc, low,
    Cursor.start u r [`channel_head_idx], ?_, u, r, walk, rfl, rfl⟩
  · show ((walkWithPhase slot ctx layout fuel c lib).run (c.frame σ) >>= fun fr =>
      cutInWithPhase slot ctx layout (Nested.resume c fr.2) fr.1).toOption.getD .finish = _
    rw [walk]
    simp only [bind, Except.bind, wait_cut slot ctx layout c rfl, hs, res, Except.toOption,
      Option.getD_some]

/-! ### The other senders after the acquire (round 2, step 2.1)

After its first acquire a sender that is not elected follows the same
selected path: the scalar token-loop set-up, one entry into the outer token
loop, the elected branch not taken (its lane is not 0), and the second
`T.sync_warp` with phase 2. `untilSync` is `untilWait` with that stop. The
walks run in a fixed order (senders 1 to 31, then the elected sender 0), each
on the memory the previous ones left (`chain`), so every value a walk reads
is recovered from the exact memory at its turn. -/

private def syncReady (f : Expr.Frame) : Bool :=
  (match WarpSyncCut.threadsOf f.names with | .ok 768 => Bool.true | _ => Bool.false) &&
  (match WarpSyncCut.phaseOf f.names with | .ok 2 => Bool.true | _ => Bool.false)

private def nextSync (ctx : Worker) (k : Nat) (f : Expr.Frame) (s : Statement) (tl : List Statement)
    (go : Nat → Expr.Frame → List Statement → Option Expr.Frame) : Option Expr.Frame :=
  if Unroll.stop [`channel_head_idx] s then
    match s with
    | .invoke fn args =>
      if fn = `T.sync_warp ∧ args.isEmpty = Bool.true ∧ syncReady f = Bool.true then some f else none
    | _ => none
  else if CursorWhile.hasStopOrCtrl [`channel_head_idx] [s] then
    match s with
    | .branch c y z =>
      match Expr.eval f c with
      | .ok (.boolean b) =>
        let arm := if b then y else z
        if arm.isEmpty then go k f tl else go k f arm
      | _ => none
    | .whileLoop c body =>
      match k, Expr.eval f c with
      | k + 1, .ok (.boolean Bool.true) => go k f body
      | _, _ => none
    | _ => none
  else if scalarAssign s then (calcStep ctx f s).toOption.bind (go k · tl) else none

private def untilSync (ctx : Worker) : Nat → Nat → Expr.Frame → List Statement → Option Expr.Frame
  | 0, _, _, _ | _, _, _, [] => none
  | n+1, k, f, s::tl => nextSync ctx k f s tl (untilSync ctx n)

private abbrev MK := Expr.Frame → Option (Expr.Frame × List Statement)

private def simpleS : Statement → Bool
  | .assign (.variable _) _ | .assign (.index ..) _ | .update .. => Bool.true
  | _ => Bool.false

private def armRun (ctx : Worker) : List Statement → Expr.Frame → Option Expr.Frame
  | [], f => some f
  | s :: ss, f => if simpleS s then (calcStep ctx f s).toOption.bind (armRun ctx ss) else none

private def leafM (tgt : Statement → Expr.Frame → Bool) (s : Statement) (after : List Statement) : MK :=
  fun f => if tgt s f then some (f, s :: after) else none

section
variable (ctx : Worker) (tgt : Statement → Expr.Frame → Bool)

mutual
private def mS (onW : Option MK → Option MK → Value → List Statement → List Statement → MK → MK)
    (bK cK : Option MK) (s : Statement) (after : List Statement) (K : MK) : MK :=
  match s with
  | .breakLoop => match bK with | some k => k | none => fun _ => none
  | .continueLoop => match cK with | some k => k | none => fun _ => none
  | .branch c y z =>
    if Unroll.stop [`channel_head_idx] (.branch c y z) then leafM tgt (.branch c y z) after
    else if CursorWhile.hasStopOrCtrl [`channel_head_idx] y ||
        CursorWhile.hasStopOrCtrl [`channel_head_idx] z then fun f =>
      match Expr.eval f c with
      | .ok (.boolean Bool.true) => mL onW bK cK y after K f
      | .ok (.boolean Bool.false) => mL onW bK cK z after K f
      | _ => none
    else fun f =>
      match Expr.eval f c with
      | .ok (.boolean b) => (armRun ctx (if b then y else z) f).bind K
      | _ => none
  | .whileLoop c body =>
    if CursorWhile.hasStopOrCtrl [`channel_head_idx] body then onW bK cK c body after K
    else fun _ => none
  | .loop bs it args body =>
    if Unroll.stop [`channel_head_idx] (.loop bs it args body) then leafM tgt (.loop bs it args body) after
    else fun _ => none
  | s =>
    if Unroll.stop [`channel_head_idx] s then leafM tgt s after
    else if CursorWhile.hasStopOrCtrl [`channel_head_idx] [s] then fun _ => none
    else if simpleS s then fun f => (calcStep ctx f s).toOption.bind K
    else fun _ => none

private def mL (onW : Option MK → Option MK → Value → List Statement → List Statement → MK → MK)
    (bK cK : Option MK) (l after : List Statement) (K : MK) : MK :=
  match l with
  | [] => K
  | s :: ss => mS onW bK cK s (ss ++ after) (mL onW bK cK ss after K)
end

private def mW : Nat → Option MK → Option MK → Value → List Statement → List Statement → MK → MK
  | 0, _, _, c, _, _, K => fun f =>
    match Expr.eval f c with
    | .ok (.boolean Bool.false) => K f
    | _ => none
  | n + 1, bK, cK, c, body, after, K => fun f =>
    match Expr.eval f c with
    | .ok (.boolean Bool.false) => K f
    | .ok (.boolean Bool.true) =>
      mL ctx tgt (mW n) (some K) (some (mW n bK cK c body after K)) body (.whileLoop c body :: after)
        (mW n bK cK c body after K) f
    | _ => none
end

/-- The mirror walk of a cursor's statements, as `walkWithPhase` runs them. -/
private def mirror (ctx : Worker) (tgt : Statement → Expr.Frame → Bool) (fuel : Nat)
    (f : Expr.Frame) (ss : List Statement) : Option (Expr.Frame × List Statement) :=
  mL ctx tgt (mW ctx tgt fuel) none none ss [] (fun _ => none) f

/-! ### Warp 3's elected lane: executable part (round 5, step 3)

Warp 3's elected sender (tx 96, send warp 0 of rank 1) first stores twice to peer 1
(DD:58–61): `T.st(channel_start_offset[responsible_channel, rank], -value - 1, scope="sys",
sem="relaxed", dst_pe=responsible_rank)`, then the same store to `channel_end_offset`.
Each lowers to one `.access .store p (.atomic .sys .relaxed)` event. -/

/-- A computable copy of `Cursor.memCell` (same body). -/
private def memCellC (q : Scale.Cursor) (v : Value) : Except String Expr.Region := do
  let .index n cs := v | throw "expected an indexed cell"
  unless !cs.isEmpty && (Params.indicesNames cs).isEmpty do throw "expected scalar cell indices"
  let some (.region view) := q.names.lookup n | throw "unbound buffer"
  let r ← view.select (← Expr.subscripts (q.frame (.single default)) cs)
  unless r.axes.isEmpty && r.dtype == .int && !r.int64 do throw "expected one int32 cell"
  return r

private theorem memCellC_eq (q : Scale.Cursor) (v : Value) : q.memCell v = memCellC q v := rfl

/-- A computable copy of `Cursor.peArg` (same body). -/
private def peArgC (q : Scale.Cursor) : Option Value → Except String (Option Int)
  | none => .ok none
  | some v => do
    unless (Params.valueNames v).isEmpty do throw "expected a scalar peer operand"
    let .integer k ← Expr.eval (q.frame (.single default)) v | throw "expected an integer peer operand"
    return some k

private theorem peArgC_eq (q : Scale.Cursor) (v : Option Value) : q.peArg v = peArgC q v := by
  cases v <;> rfl

/-- The plan of a `T.st(buf[cs], v, scope="sys", sem="relaxed", dst_pe=pe)` cut of agent `a`
at frame `f`: the peer address and the stored cell, when every step `resolveSt` takes
succeeds. -/
private def stPlan (a : Agent) (f : Expr.Frame) (args : List Argument) :
    Option (Addr × VeriTile.Triton.MemCell) :=
  let q := Cursor.start f [] [`channel_head_idx]
  match scaleArg? args `dst 0, scaleArg? args `value 1, scaleArg? args `scope 2, scaleArg? args `sem 3,
      scaleArg? args `na 4, scaleArg? args `dst_pe 5 with
  | some (.index n cs), some v, some (.string "sys"), some (.string "relaxed"), none, some pe =>
    if TileSignature.binds ⟨[`dst, `value, `scope, `sem, `na, `dst_pe], 2, 6⟩ args = Bool.true ∧
        (Params.valueNames v).isEmpty = Bool.true ∧ q.signals.contains n = Bool.false then
      match memCellC q (.index n cs), peArgC q (some pe) with
      | .ok r, .ok (some k) =>
        match MemCut.peer a q.names r.base (some k), Expr.eval (q.frame (.single default)) v with
        | .ok p, .ok x =>
          match MemCut.storeCell x with
          | .ok c => some (p, c)
          | .error _ => none
        | _, _ => none
      | _, _ => none
    else none
  | _, _, _, _, _, _ => none

/-- The fixture's symmetric heap (`senderInput`'s `symmetric`). -/
private def stSymm : VeriTile.Triton.RegionName → Bool := fun n =>
  n == ⟨"channel_head_idx"⟩ || n == ⟨"channel_start_offset"⟩ || n == ⟨"channel_end_offset"⟩

private def stTgt (a : Agent) (s : Statement) (f : Expr.Frame) : Bool :=
  match s with
  | .invoke fn args => fn == `T.st && (stPlan a f args).isSome
  | _ => Bool.false

/-- The first `T.sync_warp` (phase 0) of a 768-thread block. -/
private def sync0Tgt (s : Statement) (f : Expr.Frame) : Bool :=
  match s with
  | .invoke fn [] => fn == `T.sync_warp &&
    (match WarpSyncCut.threadsOf f.names with | .ok 768 => Bool.true | _ => Bool.false) &&
    (match WarpSyncCut.phaseOf f.names with | .ok 0 => Bool.true | _ => Bool.false)
  | _ => Bool.false

/-- One store segment: the walk from `c` on `m` to a peer `T.st`; the store's
continuation cursor, the memory after the store (`DistState.putCell`, the fixture's
cell store), the address and the cell. -/
private def stStep (ctx : Worker) (c : Scale.Cursor) (m : DistState) :
    Option (Scale.Cursor × DistState × Addr × VeriTile.Triton.MemCell) :=
  if Expr.homeB (fun _ => Bool.false) ctx.agent c.names then
    match mirror ctx (stTgt ctx.agent) 1 (c.frame m) c.todo with
    | some (f, .invoke fn args :: r) =>
      if fn = `T.st then
        (stPlan ctx.agent f args).bind fun x =>
          if decide (AccessibleAt stSymm ctx.agent x.1) then
            some (Cursor.start f r [`channel_head_idx], f.memory.putCell x.1 x.2, x.1, x.2)
          else none
      else none
    | _ => none
  else none

/-- Warp 3's elected sender from its start cursor `pc` on the fixture memory: two
store segments, then the walk to its first `T.sync_warp`; the frame and the rest there. -/
private def path96 (ctx : Worker) (pc : Scale.Cursor) : Option (Expr.Frame × List Statement) :=
  (stStep ctx pc (inputMem Bool.false)).bind fun x =>
  (stStep ctx x.1 x.2.1).bind fun y =>
  if Expr.homeB (fun _ => Bool.false) ctx.agent y.1.names then
    match mirror ctx sync0Tgt 1 (y.1.frame y.2.1) y.1.todo with
    | some (f, s :: r) => if sync0Tgt s f then some (f, r) else none
    | _ => none
  else none

/-- `path96` on the generated start cursor of tx 96 (as in `senderCheck`), with the
pipeline's checks. -/
private def path96Of (p : Program) : Option (Worker × Scale.Cursor × Expr.Frame × List Statement) :=
  let a := senderInput p 96
  match prepared p with
  | .error _ => none
  | .ok (allocs, code) =>
    match UnifiedLaunch.elimContinueL code with
    | .error _ => none
    | .ok body =>
      match ThreadReturn.uniformCheck body with
      | .error _ => none
      | .ok _ =>
        match sharedExchangeStartAt 0 (Nested.entry allocs a) (inputMem Bool.false) code [`channel_head_idx] none with
        | .error _ => none
        | .ok q =>
          let pc := q.bindConsts (bindsOf Bool.true a)
          if pc.pending.isNone && decide (pc.signals = [`channel_head_idx]) && pc.terminal.isNone &&
              (toWarp a.threadAgent 16 (pc.frame (inputMem Bool.false)) pc.todo []).isNone then
            (path96 (Nested.entry allocs a).worker pc).map fun x => ((Nested.entry allocs a).worker, pc, x.1, x.2)
          else none

#guard [k25Norm, k26Norm].all fun p => (path96Of p).isSome

/-- The worker and the post-acquire cursor of sender `tx`, from the same
pipeline as `senderCheck` (with the world size bound). -/
private def postOf (p : Program) (tx : Nat) : Option (Worker × Scale.Cursor) :=
  let a := senderInput p tx
  match prepared p with
  | .error _ => none
  | .ok (allocs, code) =>
    match sharedExchangeStartAt 0 (Nested.entry allocs a) (inputMem Bool.false) code [`channel_head_idx] none with
    | .error _ => none
    | .ok q =>
      let pc := q.bindConsts (bindsOf Bool.true a)
      match toWarp a.threadAgent 16 (pc.frame (inputMem Bool.false)) pc.todo [] with
      | none =>
        -- warp 3's elected sender: its cursor after the two peer stores (`path96`)
        if tx = 96 then (path96 (Nested.entry allocs a).worker pc).map fun x =>
          ((Nested.entry allocs a).worker, resumed x.1 x.2)
        else none
      | some (g, tail) => some ((Nested.entry allocs a).worker, resumed g tail)

/-- Sender `tx`'s post-acquire walk to its second `T.sync_warp` on memory `m`. -/
private def postStep (p : Program) (tx : Nat) (m : DistState) : Option DistState :=
  match postOf p tx with
  | none => none
  | some (ctx, c) =>
    if Expr.homeB (fun _ => Bool.false) ctx.agent c.names then
      (untilSync ctx 25 1 (c.frame m) c.todo).map (·.memory)
    else none

/-- The memory after the post-acquire segments of senders 1 to `n`, in order. -/
private def chain (p : Program) (wp : Nat) (M0 : DistState) : Nat → Option DistState
  | 0 => some M0
  | n+1 => (chain p wp M0 n).bind (postStep p (32 * wp + (n + 1)))

/-- The elected sender's post-acquire walk to its wait, on the memory after
senders 1 to 31. -/
private def lastCheck (p : Program) (wp : Nat) (M0 : DistState) : Bool :=
  match postOf p (32 * wp + 0), chain p wp M0 31 with
  | some (ctx, c), some m =>
    Expr.homeB (fun _ => Bool.false) ctx.agent c.names && (untilWait ctx 25 1 (c.frame m) c.todo).isSome
  | _, _ => Bool.false

private def postCheck (p : Program) (wp : Nat) (M0 : DistState) : Bool := (chain p wp M0 31).isSome && lastCheck p wp M0

#guard postCheck k25Norm 4 (inputMem Bool.false)
#guard postCheck k26Norm 4 (inputMem Bool.false)

private theorem join {P : Type} {l : Launch P} {u v w : Config P} {xs ys : Schedule}
    (h : Run l u xs v) (k : Run l v ys w) : Run l u (xs ++ ys) w := by
  induction h with
  | nil => exact k
  | cons a _ ih => exact .cons a (ih k)

private abbrev SenderPC := Except String Scale.Cursor

/-- The fixture launch. Its symmetric heap is the senders' own `symmetric`
field (decision on #2804 round 2, option (b)): `channel_head_idx` (DD:96,205,
buffer.py:84–107 at 9ba8a605) and the two offset tensors (from the repository's
port, bench/dist/deepep_v1/dispatch.py:184–189, not from DD itself).
Its cell store is the concrete `DistState.putCell` (`Protocol.Examples.writes`,
decision on #2804 round 4, option (b)): a fixture narrowing of the same kind as
`symm`, so that the memory after warp 3's two peer stores (DD:59,61) stays a
concrete `DistState`. `env` supplies everything else. -/
private noncomputable def exchange (R : Bool) (p : Program) (fuel : Nat) (plan : Ops.FillPlan)
    (env : Launch Unit) (slot : UnifiedLaunch.CutSlot) (threads : Agent → Option ScaleArgs) :=
  bindR R threads (sharedExchangeRewrittenLaunchAt 0 fuel plan
    { env with symm := (senderInput p 128).symmetric, cells := VeriTile.Dist.Protocol.Examples.writes }
    (inputMem Bool.false) threads (outerOf p) (bodyOf p) [`channel_head_idx] none slot)

private theorem exchange_symm (R : Bool) (p : Program) (fuel : Nat) (plan : Ops.FillPlan)
    (env : Launch Unit) (slot : UnifiedLaunch.CutSlot) (threads : Agent → Option ScaleArgs) :
    (exchange R p fuel plan env slot threads).symm = (senderInput p 128).symmetric := by
  cases R <;>
  · show (sharedExchangeRewrittenLaunchAt 0 fuel plan
      { env with symm := (senderInput p 128).symmetric, cells := VeriTile.Dist.Protocol.Examples.writes }
      (inputMem Bool.false) threads (outerOf p) (bodyOf p) [`channel_head_idx] none slot).symm = _
    unfold sharedExchangeRewrittenLaunchAt
    split <;> rfl

/-- What the elected sender does after its first acquire returns. Without the
world size (`R = false`) its next segment fails. With it (`R = true`) the
segment runs with accessible footprints and its next action is the resolved
elected wait on peer 1's head word. -/
private def Ret (wp : Nat) (R : Bool) (l : Launch SenderPC) (c : SenderPC) : Prop :=
  if R then
    ∃ m e, ((l.program (sender wp 0)).segment c).agent = sender wp 0 ∧
      ((l.program (sender wp 0)).segment c).run (inputMem Bool.false) = some m ∧
      m.cell peerHead = (inputMem Bool.false).cell peerHead ∧
      (∀ b ∈ ((l.program (sender wp 0)).segment c).reads (inputMem Bool.false) ∪
        ((l.program (sender wp 0)).segment c).writes (inputMem Bool.false),
        AccessibleAt (fun _ => Bool.false) (sender wp 0) b) ∧
      Comm.lowerWait .ge "sys" "acquire" {MemCut.args (sender wp 0) peerHead with value := 0} =
        some (.events [e]) ∧
      ∃ q, (l.program (sender wp 0)).next c (inputMem Bool.false) =
        .emitGroup ⟨sender wp 0, e, .noValue⟩ [] (fun _ => .ok q)
  else ((l.program (sender wp 0)).segment c).run (inputMem Bool.false) = none

private def AtAcquire (wp : Nat) (R : Bool) (p : Program) (l : Launch SenderPC) (named : List Nat)
    (s : Config SenderPC) (i : Nat) : Prop :=
  ∃ k, s.pc (sender wp i) =
    some (.waiting ⟨sender wp i, WarpSyncCut.half named cta0 wp 1, .noValue⟩ [] k) ∧
      (i = 0 → Ret wp R l (k [none])) ∧
      (R = Bool.true → ∀ ctx c, postOf p (32 * wp + i) = some (ctx, c) → k [none] = .ok c)

/-- `AtAcquire` without the elected sender's `Ret`: sender `i` waits on its first
acquire, and its continuation is the cursor `postOf` computes. -/
private def Waits (wp : Nat) (p : Program) (l : Launch SenderPC) (named : List Nat)
    (s : Config SenderPC) (i : Nat) : Prop :=
  ∃ k, s.pc (sender wp i) =
    some (.waiting ⟨sender wp i, WarpSyncCut.half named cta0 wp 1, .noValue⟩ [] k) ∧
      ∀ ctx c, postOf p (32 * wp + i) = some (ctx, c) → k [none] = .ok c

private theorem AtAcquire.waits {wp : Nat} {p : Program} {l : Launch SenderPC} {named : List Nat}
    {s : Config SenderPC} {i : Nat} (h : AtAcquire wp Bool.true p l named s i) : Waits wp p l named s i :=
  let ⟨k, h1, _, h3⟩ := h; ⟨k, h1, h3 rfl⟩

private theorem sender_turn (R : Bool) (p : Program) (i : Nat) (hi : i < 32)
    (h : senderCheck R p (32 * wp + i) = Bool.true) (fuel : Nat) (hf : R = Bool.true → 0 < fuel) (plan : Ops.FillPlan)
    (env : Launch Unit) (slot : UnifiedLaunch.CutSlot) (threads : Agent → Option ScaleArgs)
    (mem : threads (sender wp i) = some (senderInput p (32 * wp + i))) (s₀ : Config SenderPC) :
    let l := exchange R p fuel plan env slot threads
    s₀.pc (sender wp i) = (l.initial (inputMem Bool.false)).pc (sender wp i) → s₀.mem = inputMem Bool.false →
    s₀.pending = [] → (∀ b, ¬ InFlight s₀.trace b) →
    ∃ s, Run l s₀ [.agent (sender wp i), .agent (sender wp i), .agent (sender wp i)] s ∧
      s.mem = inputMem Bool.false ∧ s.pending = [] ∧
      s.trace = s₀.trace ++ [(sender wp i, WarpSyncCut.half slot.named cta0 wp 0)] ∧
      AtAcquire wp R p l slot.named s i ∧ (∀ b, b ≠ sender wp i → s.pc b = s₀.pc b) := by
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
  simp only [Bool.and_eq_true, Option.isNone_iff_eq_none, decide_eq_true_eq] at h
  obtain ⟨⟨⟨⟨hn, hs⟩, ht⟩, hc⟩, post⟩ := h
  split at hc
  case h_2 => cases hc
  rename_i hw hk
  let a := senderInput p (32 * wp + i)
  let pc := q.bindConsts (bindsOf R a)
  let ctx := (Nested.entry allocs a).worker
  let lib := Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding plan
  have ident : a.threadAgent = (sender wp i) := by
    simp [a, senderInput, mkArgs, ScaleArgs.threadAgent, ScaleArgs.warpIdx, ScaleArgs.linearThreadIdx,
      Scale.warpSize, sender, cta0]
    omega
  have self : threads a.threadAgent = some a := by rw [ident]; exact mem
  have init : (l.initial (inputMem Bool.false)).pc (sender wp i) = some (.ready (.ok pc)) := by
    rw [← ident]
    simp only [Launch.initial, l, exchange, bindR_start R threads _ self,
      sharedExchangeRewrittenLaunchAt, hb, sharedExchangeLaunchAt, he, hu]
    rw [← Nested.entry_agent allocs a, Nested.withAllocs_entry self]
    simp only [Option.map_some, ↓reduceIte]
    exact congrArg (fun x => some (Dist.Cursor.ready (Except.map (Cursor.bindConsts (bindsOf R a)) x))) hp
  have prog : l.program (sender wp i) = programWithPhase slot ctx a.signalRegion fuel lib := by
    unfold l exchange
    rw [bindR_program, ← ident, sharedExchangeRewrittenLaunchAt_program hb self]
  have ha : ctx.agent = (sender wp i) := by
    cases allocs <;> simp [ctx, Nested.entry, a, senderInput, mkArgs, ScaleArgs.worker,
      ScaleArgs.execContext, Worker.agent, ScaleArgs.warpIdx, ScaleArgs.linearThreadIdx,
      Scale.warpSize, sender, cta0] <;> omega
  obtain ⟨hz, ⟨run, rd, wr⟩, nxt⟩ := reaches_warp ctx slot a.signalRegion fuel lib l.symm pc
    g tail ha hn hs ht hw hk (by rw [ha, ← ident]; exact hpref)
  have access : ∀ b ∈ ((l.program (sender wp i)).segment (.ok pc)).reads (inputMem Bool.false) ∪
      ((l.program (sender wp i)).segment (.ok pc)).writes (inputMem Bool.false), AccessibleAt l.symm (sender wp i) b := by
    rw [prog, ← ha]
    intro b hmem
    change b ∈ (walkWithPhase slot ctx a.signalRegion fuel pc lib).reads (pc.frame (inputMem Bool.false)) ∪
      (walkWithPhase slot ctx a.signalRegion fuel pc lib).writes (pc.frame (inputMem Bool.false)) at hmem
    rw [rd, Set.empty_union] at hmem
    exact wr b hmem
  have succ : ((l.program (sender wp i)).segment (.ok pc)).run (inputMem Bool.false) = some g.memory := by
    rw [prog]
    change ((Prod.fst <$> (walkWithPhase slot ctx a.signalRegion fuel pc lib).run
      (pc.frame (inputMem Bool.false))).toOption.map (·.memory)) = _
    rw [run]; rfl
  obtain ⟨s, hr, hsm, hsp, tr, hc, other⟩ := arrival_run l s₀ (sender wp i) free hemp slot.named (.ok pc)
    (fun _ => .ok ((Cursor.start g tail [`channel_head_idx]).warpBarrierNext syncWarpStmt 0))
    (same.trans init) (by rw [prog]; exact ha) (by rw [hmem]; exact access)
    (by rw [hmem, succ, hz]) (by rw [hmem, prog]; exact nxt)
  let q' := (Cursor.start g tail [`channel_head_idx]).warpBarrierNext syncWarpStmt 0
  have res : (Cursor.start (q'.frame s.mem) tail [`channel_head_idx]).resolveWarpBarrier slot.named
      syncWarpStmt ctx.agent =
      .ok (.emitGroup ⟨(sender wp i), WarpSyncCut.half slot.named cta0 wp 1, .noValue⟩ []
        fun _ => .ok ((Cursor.start (q'.frame s.mem) tail [`channel_head_idx]).warpBarrierNext syncWarpStmt 1)) := by
    rw [ha]
    exact Cursor.resolveWarpBarrier_spec _ _ _ (threads := 768) hw (by rfl) (by decide) wp_lt
  have nxt' : (l.program (sender wp i)).next (.ok q') s.mem =
      .emitGroup ⟨(sender wp i), WarpSyncCut.half slot.named cta0 wp 1, .noValue⟩ []
        (fun _ => .ok ((Cursor.start (q'.frame s.mem) tail [`channel_head_idx]).warpBarrierNext syncWarpStmt 1)) := by
    rw [prog]
    exact programWithPhase_next_sync_warp (ss := tail) rfl rfl rfl res
  let seg := (l.program (sender wp i)).segment (.ok q')
  have empty : seg.run s.mem = some s.mem ∧ seg.reads s.mem = ∅ ∧ seg.writes s.mem = ∅ := by
    unfold seg
    rw [prog]
    exact programWithPhase_segment_sync_warp_empty (ss := tail) rfl rfl rfl res
  have st := step.segment (l := l) (s := s) (a := (sender wp i)) (pc := .ok q') (seg := seg)
    hc rfl (by unfold seg; rw [prog]; exact ha)
    (fun b hb => by simp [empty.2.1, empty.2.2] at hb) empty.1
  refine ⟨_, join hr (.cons st (.nil _)), hsm.trans hmem, hsp, ?_, ?_, ?_⟩
  · simpa [Machine.trace, Occurrence.event?] using tr
  · unfold AtAcquire
    simp only [Function.update_self, nxt', Next.cursor, Option.some.injEq, Dist.Cursor.waiting.injEq]
    refine ⟨_, ⟨trivial, trivial, rfl⟩, ?_, ?_⟩
    rotate_left
    · intro hR ctx' c' hpo
      subst hR
      have e : postOf p (32 * wp + i) = some ((Nested.entry allocs a).worker, resumed g tail) := by
        simp only [postOf, prepared, hb, hp, hpref]; rfl
      rw [e] at hpo
      cases hpo
      rfl
    intro hi
    subst i
    have cert : retCheck R ctx g tail = Bool.true := by simpa [ctx, a] using post
    cases R
    · simp only [Ret, retCheck] at cert ⊢
      rw [prog]
      exact hz ▸ after_acquire slot ctx a.signalRegion fuel lib g tail cert
    · simp only [Ret, retCheck, if_true] at cert ⊢
      have hrk : ctx.agent.rankOf = 0 := by rw [ha]; rfl
      have hl : a.signalRegion peerHead = some .int32 := by
        simp [a, senderInput, peerHead]
      have hk : ContractsSoundAt ctx lib := by
        cases allocs <;> exact contractsSoundAt_threadLibraryAt _ plan
      obtain ⟨m, e, run, frame, acc, low, q, nx, -⟩ := after_acquire_wait slot ctx a.signalRegion fuel (hf rfl)
        lib hk (thread_allocsScoped _ _ _) hrk hl g tail g.memory cert
      rw [prog, ← hz]
      refine ⟨m, e, ha, run, frame, fun b hb => ?_, ha ▸ low, q, ha ▸ nx⟩
      exact ha ▸ acc b hb
  · intro b hb; simp [hb, other b hb]


/-- The sender threads 96–191 of CTA 0: warps 3, 4 and 5, the 96 participants
of rank 1's named barrier. -/
private def senderWarp (p : Program) : Agent → Option ScaleArgs
  | .thread c w t =>
    if c = cta0 ∧ 3 ≤ w ∧ w ≤ 5 ∧ 32 * w ≤ t ∧ t < 32 * w + 32 then some (senderInput p t) else none
  | _ => none

private def warpCheck (wp : Nat) (R : Bool) (p : Program) : Bool :=
  (List.range 32).all fun i => senderCheck R p (32 * wp + i)

#guard warpCheck 4 Bool.false k25Norm
#guard warpCheck 4 Bool.false k26Norm
#guard warpCheck 4 Bool.true k25Norm
#guard warpCheck 4 Bool.true k26Norm

private def turns (wp : Nat) : Nat → Schedule
  | 0 => []
  | n+1 => turns wp n ++ [.agent (sender wp n), .agent (sender wp n), .agent (sender wp n)]

private def arrivals (wp : Nat) (named : List Nat) : Nat → Trace
  | 0 => []
  | n+1 => arrivals wp named n ++ [(sender wp n, WarpSyncCut.half named cta0 wp 0)]

private theorem no_pending (named : List Nat) (n : Nat) (p : Addr) :
    ¬ InFlight (arrivals wp named n) p := by
  rintro ⟨t, ht, _⟩
  have h : t.pending (arrivals wp named n) = 0 := by
    clear ht
    induction n with
    | zero => simp [Transfer.pending, arrivals]
    | succ n ih =>
      simpa [arrivals, Transfer.pending, WarpSyncCut.half] using ih
  omega

private theorem phase_count {P : Type} (l : Launch P) (named : List Nat)
    (hi : l.initialCount (WarpSyncCut.phaseObject named cta0 wp) = 0) (n : Nat) :
    Counter.value l.initialCount (arrivals wp named n) (WarpSyncCut.phaseObject named cta0 wp) = n := by
  induction n with
  | zero => exact hi
  | succ n ih =>
    rw [arrivals, Counter.value, List.foldl_append]
    unfold Counter.value at ih
    rw [ih]
    simp [WarpSyncCut.half, Event.bump?, SignalOp.apply]

private theorem run_senders (R : Bool) (p : Program) (h : warpCheck wp R p = Bool.true)
    (fuel : Nat) (hf : R = Bool.true → 0 < fuel) (plan : Ops.FillPlan) (env : Launch Unit)
    (slot : UnifiedLaunch.CutSlot) (n : Nat) (hn : n ≤ 32) :
    let l := exchange R p fuel plan env slot (senderWarp p)
    ∃ s, Run l (l.initial (inputMem Bool.false)) (turns wp n) s ∧ s.mem = inputMem Bool.false ∧ s.pending = [] ∧
      s.trace = arrivals wp slot.named n ∧ (∀ i, i < n → AtAcquire wp R p l slot.named s i) ∧
      (∀ i, n ≤ i → s.pc (sender wp i) = (l.initial (inputMem Bool.false)).pc (sender wp i)) := by
  intro l
  induction n with
  | zero => exact ⟨_, .nil _, rfl, rfl, rfl, fun _ hi => by omega, fun _ _ => rfl⟩
  | succ n ih =>
    obtain ⟨s, run, mem, pending, tr, waits, same⟩ := ih (by omega)
    have cert : senderCheck R p (32 * wp + n) = Bool.true :=
      List.all_eq_true.mp h n (List.mem_range.mpr (by omega))
    obtain ⟨t, stepN, mem', pending', tr', waited, others⟩ :=
      sender_turn R p n (by omega) cert fuel hf plan env slot (senderWarp p)
        (by have := hwp.out; simp [senderWarp, sender]; omega)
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


private theorem return_first {p : Program} (l : Launch SenderPC) (named : List Nat) (s : Config SenderPC)
    (empty : s.pending = []) (mem : s.mem = inputMem Bool.false) (waits : AtAcquire wp Bool.false p l named s 0)
    (count : Counter.value l.initialCount s.trace (WarpSyncCut.phaseObject named cta0 wp) = 32) :
    ∃ t, step l s (.agent (sender wp 0)) t ∧
      t.trace = s.trace ++ [(sender wp 0, WarpSyncCut.half named cta0 wp 1)] ∧ Fault l t := by
  obtain ⟨k, pc, dead, -⟩ := waits
  have dead0 : ((l.program (sender wp 0)).segment (k [none])).run (inputMem Bool.false) = none := by
    have := dead rfl; simpa [Ret] using this
  let e : Emission := ⟨sender wp 0, WarpSyncCut.half named cta0 wp 1, .noValue⟩
  have ret : FireGroup l (sender wp 0) s.toMachine [e]
      { s.toMachine with history := s.history ++ [.issued (sender wp 0) e] } [none] := by
    refine FireGroup.cons ?_ ?_ ?_ ?_ (FireGroup.nil _)
    · intro _ _ _ hm; simp [e, WarpSyncCut.half, Event.accesses, WarpSyncCut.phaseObject] at hm
    · intro _ _ _ hm; simp [e, WarpSyncCut.half, Event.accesses, WarpSyncCut.phaseObject] at hm
    · rintro (⟨old, hold, _⟩ | ⟨⟨_, _, he⟩, _⟩)
      · rw [empty] at hold; cases hold
      · simp [e, WarpSyncCut.half, WarpSyncCut.phaseObject] at he
    · exact Fire.wait (l := l) (s := s.toMachine) (sender wp 0)
        (WarpSyncCut.phaseObject named cta0 wp) .ge 32 (.atomic .cta .acquire) 32
        (congrArg some count) (Nat.le_refl 32)
  refine ⟨_, step.fire pc (fun x hx => by simp only [List.mem_singleton] at hx; subst x; rfl)
    ret, ?_, ?_⟩
  · simp [Machine.trace, Occurrence.event?, e]
  · refine .inl ⟨sender wp 0, .ready (k [none]), by simp, ?_, trivial⟩
    rintro ⟨_, st⟩
    cases st with
    | segment hat code _ _ hrun =>
      simp only [Function.update_self, Option.some.injEq, Dist.Cursor.ready.injEq] at hat
      subst_vars
      simp only [mem, dead0] at hrun
      cases hrun
    | fire hat => simp at hat

/-- UNSIGNED. The K25 and K26 bound sender fixtures (guards above) start at
the generated cursor. On CTA 0, threads 128 through 159 run their own prefixes
and each fires a release before waiting. At 31 arrivals thread 128 cannot
return. The 32nd arrival enables its actual acquire. Only the first warp
barrier of warp 4 fires. The returned sender's next segment faults before
its named barrier. With zero fuel the walk can already fail at the loop.
The executable guards check the prefix premise on both generated programs.
Binding does not check allocation against fixed names or establish equality
to syntax substitution. -/
theorem exchange_sender_arrives (p : Program) (h : warpCheck 4 Bool.false p = Bool.true)
    (fuel : Nat) (plan : Ops.FillPlan) (env : Launch Unit) (slot : UnifiedLaunch.CutSlot) :
    let l := exchange Bool.false p fuel plan env slot (senderWarp p)
    l.initialCount (WarpSyncCut.phaseObject slot.named cta0 4) = 0 →
    ∃ s t u, Run l (l.initial (inputMem Bool.false)) (turns 4 31) s ∧
      s.trace = arrivals 4 slot.named 31 ∧ AtAcquire 4 Bool.false p l slot.named s 0 ∧
      (¬ ∃ v, step l s (.agent (sender 4 0)) v) ∧
      Run l s [.agent (sender 4 31), .agent (sender 4 31), .agent (sender 4 31)] t ∧
      t.trace = arrivals 4 slot.named 32 ∧ step l t (.agent (sender 4 0)) u ∧
      Run l (l.initial (inputMem Bool.false)) (turns 4 32 ++ [.agent (sender 4 0)]) u ∧
      u.trace = arrivals 4 slot.named 32 ++ [(sender 4 0, WarpSyncCut.half slot.named cta0 4 1)] ∧ Fault l u := by
  intro l zero
  obtain ⟨s, run, mem, empty, tr, waits, same⟩ :=
    run_senders Bool.false p h fuel (fun h => by cases h) plan env slot 31 (by decide)
  have w := waits 0 (by decide)
  have blocked : ¬ ∃ v, step l s (.agent (sender 4 0)) v := by
    obtain ⟨k, pc, _⟩ := w
    exact sharedExchange_barrier_blocks_before_quorum (l := l) (r := 0) (w := 4)
      (c := cta0) (lane := 32 * 4) (named := slot.named) pc
      (by rw [tr, phase_count _ _ zero]; decide)
  have cert : senderCheck Bool.false p (32 * 4 + 31) = Bool.true :=
    List.all_eq_true.mp h 31 (List.mem_range.mpr (by decide))
  obtain ⟨t, last, hmem, hemp, tr', _, other⟩ :=
    sender_turn Bool.false p 31 (by decide) cert fuel (fun h => by cases h) plan env slot (senderWarp p) (by simp [senderWarp, sender])
      s (same 31 le_rfl) mem empty (by rw [tr]; exact no_pending _ _)
  have tr32 : t.trace = arrivals 4 slot.named 32 := by rw [tr', tr]; rfl
  have wt : AtAcquire 4 Bool.false p l slot.named t 0 := by
    unfold AtAcquire
    rw [other _ (by simp [sender])]
    exact w
  obtain ⟨u, fire, final, fault⟩ := return_first l slot.named t hemp hmem wt (by rw [tr32, phase_count _ _ zero])
  exact ⟨s, t, u, run, tr, w, blocked, last, tr32, fire, join (join run last)
    (.cons fire (.nil _)), by rw [final, tr32], fault⟩

private theorem acquire_fires (l : Launch SenderPC) (named : List Nat) (s : Config SenderPC)
    (empty : s.pending = []) {k : List (Option VeriTile.Triton.MemCell) → SenderPC}
    (pc : s.pc (sender wp 0) = some (.waiting ⟨sender wp 0, WarpSyncCut.half named cta0 wp 1, .noValue⟩ [] k))
    (count : Counter.value l.initialCount s.trace (WarpSyncCut.phaseObject named cta0 wp) = 32) :
    ∃ t, step l s (.agent (sender wp 0)) t ∧
      t.trace = s.trace ++ [(sender wp 0, WarpSyncCut.half named cta0 wp 1)] ∧
      t.mem = s.mem ∧ t.pending = [] ∧ t.pc (sender wp 0) = some (.ready (k [none])) := by
  let e : Emission := ⟨sender wp 0, WarpSyncCut.half named cta0 wp 1, .noValue⟩
  have ret : FireGroup l (sender wp 0) s.toMachine [e]
      { s.toMachine with history := s.history ++ [.issued (sender wp 0) e] } [none] := by
    refine FireGroup.cons ?_ ?_ ?_ ?_ (FireGroup.nil _)
    · intro _ _ _ hm; simp [e, WarpSyncCut.half, Event.accesses, WarpSyncCut.phaseObject] at hm
    · intro _ _ _ hm; simp [e, WarpSyncCut.half, Event.accesses, WarpSyncCut.phaseObject] at hm
    · rintro (⟨old, hold, _⟩ | ⟨⟨_, _, he⟩, _⟩)
      · rw [empty] at hold; cases hold
      · simp [e, WarpSyncCut.half, WarpSyncCut.phaseObject] at he
    · exact Fire.wait (l := l) (s := s.toMachine) (sender wp 0)
        (WarpSyncCut.phaseObject named cta0 wp) .ge 32 (.atomic .cta .acquire) 32
        (congrArg some count) (Nat.le_refl 32)
  refine ⟨_, step.fire pc (fun x hx => by simp only [List.mem_singleton] at hx; subst x; rfl)
    ret, ?_, rfl, empty, by simp⟩
  simp [Machine.trace, Occurrence.event?, e]

private theorem no_pending_ret (named : List Nat) (p : Addr) :
    ¬ InFlight (arrivals wp named 32 ++ [(sender wp 0, WarpSyncCut.half named cta0 wp 1)]) p := by
  rintro ⟨t, ht, _⟩
  have h : t.pending (arrivals wp named 32) = 0 := by
    clear ht
    generalize 32 = n
    induction n with
    | zero => simp [Transfer.pending, arrivals]
    | succ n ih =>
      simpa [arrivals, Transfer.pending, WarpSyncCut.half] using ih
  have h' : t.pending (arrivals wp named 32 ++ [(sender wp 0, WarpSyncCut.half named cta0 wp 1)]) = 0 := by
    simpa [Transfer.pending, WarpSyncCut.half] using h
  omega

/-- UNSIGNED. **K25/K26 from `(bindLaunchR threads l).initial`, round 1.**
The same eight-rank sender fixture (warp 4 of CTA 0, threads 128 to 159),
started by `bindLaunchR`, which also binds the world size `#num_ranks`.
Threads 128 through 159 run their own prefixes and each fires a release
before waiting (`K25.3`/`K26.3`). At 31 arrivals thread 128 cannot return.
After the 32nd arrival its acquire fires. Its next segment then runs, with
every footprint cell accessible, to the elected `T.wait_ge` (DD:316, DC
analogue), and that wait now resolves: thread 128 is left waiting on the
TileScale `wait_ge` event at peer 1's copy of `channel_head_idx[0, 0]` with
threshold 0. The run has fuel at least 1 for the token loop. The executable
guards check the prefix and wait premises on both generated programs.
Binding does not check allocation against fixed names or establish equality
to syntax substitution; no tensor of the fixture is named `#num_ranks`. -/
theorem exchange_sender_reaches_wait (p : Program) (h : warpCheck 4 Bool.true p = Bool.true)
    (fuel : Nat) (hf : 0 < fuel) (plan : Ops.FillPlan) (env : Launch Unit)
    (slot : UnifiedLaunch.CutSlot) :
    let l := exchange Bool.true p fuel plan env slot (senderWarp p)
    l.initialCount (WarpSyncCut.phaseObject slot.named cta0 4) = 0 →
    ∃ s t u v e q, Run l (l.initial (inputMem Bool.false)) (turns 4 31) s ∧
      s.trace = arrivals 4 slot.named 31 ∧ (¬ ∃ w, step l s (.agent (sender 4 0)) w) ∧
      Run l s [.agent (sender 4 31), .agent (sender 4 31), .agent (sender 4 31)] t ∧
      t.trace = arrivals 4 slot.named 32 ∧ step l t (.agent (sender 4 0)) u ∧
      step l u (.agent (sender 4 0)) v ∧
      Run l (l.initial (inputMem Bool.false)) (turns 4 32 ++ [.agent (sender 4 0), .agent (sender 4 0)]) v ∧
      Comm.lowerWait .ge "sys" "acquire" {MemCut.args (sender 4 0) peerHead with value := 0} =
        some (.events [e]) ∧
      v.pc (sender 4 0) = some (.waiting ⟨sender 4 0, e, .noValue⟩ [] (fun _ => .ok q)) ∧
      v.toMachine.count? l.initialCount (.word peerHead) = some 0 ∧ v.pending = [] ∧
      ¬ InFlight v.trace peerHead := by
  intro l zero
  obtain ⟨s, run, mem, empty, tr, waits, same⟩ :=
    run_senders Bool.true p h fuel (fun _ => hf) plan env slot 31 (by decide)
  have w := waits 0 (by decide)
  have blocked : ¬ ∃ v, step l s (.agent (sender 4 0)) v := by
    obtain ⟨k, pc, _⟩ := w
    exact sharedExchange_barrier_blocks_before_quorum (l := l) (r := 0) (w := 4)
      (c := cta0) (lane := 32 * 4) (named := slot.named) pc
      (by rw [tr, phase_count _ _ zero]; decide)
  have cert : senderCheck Bool.true p (32 * 4 + 31) = Bool.true :=
    List.all_eq_true.mp h 31 (List.mem_range.mpr (by decide))
  obtain ⟨t, last, hmem, hemp, tr', _, other⟩ :=
    sender_turn Bool.true p 31 (by decide) cert fuel (fun _ => hf) plan env slot (senderWarp p)
      (by simp [senderWarp, sender]) s (same 31 le_rfl) mem empty (by rw [tr]; exact no_pending _ _)
  have tr32 : t.trace = arrivals 4 slot.named 32 := by rw [tr', tr]; rfl
  obtain ⟨k, pc, ret, -⟩ := w
  have pc' : t.pc (sender 4 0) = some (.waiting ⟨sender 4 0, WarpSyncCut.half slot.named cta0 4 1, .noValue⟩ [] k) := by
    rw [other _ (by simp [sender])]; exact pc
  obtain ⟨u, fire, utr, umem, uemp, upc⟩ := acquire_fires l slot.named t hemp pc'
    (by rw [tr32, phase_count _ _ zero])
  obtain ⟨m, e, own, srun, frame, acc, low, q, nx⟩ := ret rfl
  have st := step.segment (l := l) (s := u) (a := sender 4 0) (pc := k [none]) upc rfl own
    (fun b hb => ⟨acc_lift (acc b (by rw [umem, hmem] at hb; exact hb)),
      by rw [utr, tr32]; exact no_pending_ret _ _⟩)
    (by rw [umem, hmem]; exact srun)
  refine ⟨s, t, u, _, e, q, run, tr, blocked, last, tr32, fire, st,
    join (join run last) (.cons fire (.cons st (.nil _))), low, ?_, ?_, uemp, ?_⟩
  · show (Function.update u.pc (sender 4 0) (((l.program (sender 4 0)).next (k [none]) u.mem).cursor))
      (sender 4 0) = _
    rw [Function.update_self, umem, hmem, nx]
    rfl
  · show (m.cell peerHead).readAs .nat = some 0
    rw [frame]; exact inputMem_head _ 1 0
  · show ¬ InFlight ((u.history ++ [_]).filterMap Occurrence.event?) peerHead
    rw [List.filterMap_append]
    simp only [Occurrence.event?, List.filterMap_cons_none, List.filterMap_nil, List.append_nil]
    change ¬ InFlight u.trace peerHead
    rw [utr, tr32]; exact no_pending_ret _ _

private theorem reaches_sync (slot : UnifiedLaunch.CutSlot) (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Scale.Cursor)
    (lib : Ops.Library) (ha : AllocsScoped ctx)
    (resolves : ∀ f r, syncReady f = Bool.true →
      checkWithPhase slot ctx layout p (syncWarpStmt :: r) f = .ok ())
    (n k : Nat) (f g : Expr.Frame) (ss : List Statement) (h : untilSync ctx n k f ss = some g)
    (hH : Expr.Home (fun _ => Bool.false) ctx.agent f.names)
    (fuel : Nat) (hk : k ≤ fuel) (breakK contK : Option Walk) (after : List Statement) (K : Walk) :
    syncReady g = Bool.true ∧ ∃ r, Reaches ctx.agent
      (CursorWhile.walkLWith ctx [`channel_head_idx] (checkWithPhase slot ctx layout p) lib
        (CursorWhile.walkWhile ctx [`channel_head_idx] (checkWithPhase slot ctx layout p) lib fuel)
        breakK contK ss after K) f g (syncWarpStmt :: r) := by
  let sig := [`channel_head_idx]
  let chk := checkWithPhase slot ctx layout p
  induction n generalizing k f ss fuel breakK contK after K with
  | zero => simp [untilSync] at h
  | succ n ih =>
    cases ss with
    | nil => simp [untilSync] at h
    | cons s ss =>
      rw [untilSync] at h
      unfold nextSync at h
      rw [CursorWhile.walkLWith]
      split at h
      · split at h
        · rename_i fn args hs
          split at h
          · rename_i he
            obtain ⟨rfl, hargs, hw⟩ := he
            have := List.isEmpty_iff.mp hargs
            subst this
            simp only [Option.some.injEq] at h
            subst h
            have hn : checkWithPhase slot ctx layout p (.invoke `T.sync_warp [] :: (ss ++ after)) f = .ok () :=
              resolves f (ss ++ after) hw
            refine ⟨hw, ss ++ after, ?_, ?_⟩
            · simp [CursorWhile.walkSWith, Unroll.stop, Cursor.site, Walk.leaf, syncWarpStmt, hn]
            · intro q hq
              exact (leaf_empty _ _ _ q (by simpa [CursorWhile.walkSWith, Unroll.stop, Cursor.site] using hq)).elim
          · cases h
        · cases h
      · rename_i hn
        simp only [Bool.not_eq_true] at hn
        split at h
        · rename_i hc
          split at h
          · rename_i c y z
            have arms : (CursorWhile.hasStopOrCtrl sig y || CursorWhile.hasStopOrCtrl sig z) =
                Bool.true := by
              simp only [sig, CursorWhile.hasStopOrCtrl, Macro.anyNestedList, Macro.anyNested,
                CursorWhile.isLoopCtrl, hn, Bool.false_or, Bool.or_false] at hc ⊢
              exact hc
            unfold sig at arms
            split at h
            · rename_i b he
              simp only [CursorWhile.walkSWith, hn, arms, Bool.false_eq_true, ↓reduceIte]
              obtain ⟨hw, r, hr⟩ : syncReady g = Bool.true ∧ ∃ r, Reaches ctx.agent
                  ((fun
                    | .boolean Bool.true => CursorWhile.walkLWith ctx [`channel_head_idx]
                        (checkWithPhase slot ctx layout p) lib
                        (CursorWhile.walkWhile ctx [`channel_head_idx] (checkWithPhase slot ctx layout p) lib fuel)
                        breakK contK y (ss ++ after) (CursorWhile.walkLWith ctx [`channel_head_idx]
                          (checkWithPhase slot ctx layout p) lib
                          (CursorWhile.walkWhile ctx [`channel_head_idx] (checkWithPhase slot ctx layout p) lib fuel)
                          breakK contK ss after K)
                    | .boolean Bool.false => CursorWhile.walkLWith ctx [`channel_head_idx]
                        (checkWithPhase slot ctx layout p) lib
                        (CursorWhile.walkWhile ctx [`channel_head_idx] (checkWithPhase slot ctx layout p) lib fuel)
                        breakK contK z (ss ++ after) (CursorWhile.walkLWith ctx [`channel_head_idx]
                          (checkWithPhase slot ctx layout p) lib
                          (CursorWhile.walkWhile ctx [`channel_head_idx] (checkWithPhase slot ctx layout p) lib fuel)
                          breakK contK ss after K)
                    | _ => Walk.fail "expected a boolean condition" : Expr.Scalar → Walk) (.boolean b))
                  f g (syncWarpStmt :: r) := by
                cases b <;> simp at h ⊢
                · cases z with
                  | nil => rw [CursorWhile.walkLWith]; exact ih _ _ _ h hH _ hk _ _ _ _
                  | cons => exact ih _ _ _ (by simpa using h) hH _ hk _ _ _ _
                · cases y with
                  | nil => rw [CursorWhile.walkLWith]; exact ih _ _ _ h hH _ hk _ _ _ _
                  | cons => exact ih _ _ _ (by simpa using h) hH _ hk _ _ _ _
              exact ⟨hw, r, reaches_cond hH he hr⟩
            · cases h
          · rename_i c body
            have loop : CursorWhile.hasStopOrCtrl [`channel_head_idx] body = Bool.true := by
              simp only [CursorWhile.hasStopOrCtrl, Macro.anyNestedList, Macro.anyNested,
                CursorWhile.isLoopCtrl, hn, Bool.false_or, Bool.or_false] at hc ⊢
              exact hc
            split at h
            · rename_i k' he
              simp only [CursorWhile.walkSWith, loop, ↓reduceIte]
              obtain ⟨fuel', rfl⟩ : ∃ fuel', fuel = fuel' + 1 := ⟨fuel - 1, by omega⟩
              obtain ⟨hw, r, hr⟩ := ih _ _ _ h hH fuel' (by omega) _ _ _ _
              exact ⟨hw, r, reaches_cond hH he hr⟩
            · cases h
          · cases h
        · rename_i hc
          simp only [Bool.not_eq_true] at hc
          split at h
          · rename_i hs
            cases he : calcStep ctx f s with
            | error e => simp [he, Except.toOption] at h
            | ok u =>
              simp [he, Except.toOption] at h
              have eq (rest : Walk) :
                  CursorWhile.walkSWith ctx sig chk lib (CursorWhile.walkWhile ctx sig chk lib fuel)
                    breakK contK s (ss ++ after) rest = Walk.seq (stmtFx ctx s lib) rest := by
                cases s <;> try contradiction
                simp [sig, CursorWhile.walkSWith, hn, hc]
              unfold chk sig at eq
              rw [eq]
              have home := scalar_home ctx lib ha hs
              have run : (stmtFx ctx s lib).run f = .ok u := (calcStep_eq ctx lib s f hs).trans he
              obtain ⟨hw, r, hr⟩ := ih _ _ _ h (home.keeps f u hH run) _ hk _ _ _ _
              exact ⟨hw, r, reaches_seq run
                (fun q hq => hq.elim (home.reads f hH q) (home.writes f hH q)) hr⟩
          · cases h


/-! ### A computable mirror of the while-loop walk (round 3)

`mS`/`mL`/`mW` follow `CursorWhile.walkSWith`/`walkLWith`/`walkWhile`
statement by statement, with the same `break`/`continue` continuations and
the same loop latch, so a walk may leave a `while` loop (round 3, step 2.3).
They accept a stop only where `tgt` accepts it and a plain statement only when
it is a scalar assignment, an update, or a site-free branch whose taken arm has
only those. `mirror_run` shows that a mirror result is the walk's own result;
the footprint comes from `CursorWhile.walkL_home`. -/
private def Sim (κ : MK) (W : Walk) : Prop := ∀ f g r, κ f = some (g, r) → W.run f = .ok (g, r)

private def OSim (o : Option MK) (w : Option Walk) : Prop :=
  ∀ κ, o = some κ → ∃ W, w = some W ∧ Sim κ W

private theorem simple_scalar {s : Statement} (h : simpleS s = Bool.true) (ctx : Worker) (lib : Ops.Library)
    (f : Expr.Frame) : (stmtFx ctx s lib).run f = calcStep ctx f s := by
  unfold simpleS at h
  split at h
  · exact calcStep_eq ctx lib _ f rfl
  · exact calcStep_eq ctx lib _ f rfl
  · rfl
  · cases h

private theorem armRun_sound (ctx : Worker) (lib : Ops.Library) :
    ∀ (l : List Statement) (f u : Expr.Frame), armRun ctx l f = some u → (stmtsFx ctx l lib).run f = .ok u
  | [], f, u, h => by simp [armRun] at h; subst h; rfl
  | s :: ss, f, u, h => by
    simp only [armRun] at h
    split at h
    · rename_i hs
      cases he : calcStep ctx f s with
      | error e => simp [he, Except.toOption] at h
      | ok v =>
        simp only [he, Except.toOption, Option.bind_some] at h
        have := armRun_sound ctx lib ss v u h
        simp only [stmtsFx, Fx.seq, simple_scalar hs ctx lib f, he, bind, Except.bind]
        exact this
    · cases h

private theorem leafM_sound (tgt : Statement → Expr.Frame → Bool) (chk : List Statement → Expr.Frame → Except String Unit)
    (resolves : ∀ s f r, tgt s f = Bool.true → chk (s :: r) f = .ok ()) (s : Statement) (after : List Statement) :
    Sim (leafM tgt s after) (Walk.leaf (chk (s :: after)) (s :: after)) := by
  intro f g r h
  simp only [leafM] at h
  split at h
  · rename_i ht
    simp only [Option.some.injEq, Prod.mk.injEq] at h
    obtain ⟨rfl, rfl⟩ := h
    simp [Walk.leaf, resolves s f after ht]
  · cases h

section
variable (ctx : Worker) (tgt : Statement → Expr.Frame → Bool) (lib : Ops.Library)
  (chk : List Statement → Expr.Frame → Except String Unit)

private theorem seq_sim {s : Statement} (hs : simpleS s = Bool.true) {mK : MK} {K : Walk} (hK : Sim mK K) :
    Sim (fun f => (calcStep ctx f s).toOption.bind mK) (Walk.seq (stmtFx ctx s lib) K) := by
  intro f g r h
  cases he : calcStep ctx f s with
  | error e => simp [he, Except.toOption] at h
  | ok u =>
    simp only [he, Except.toOption, Option.bind_some] at h
    simp only [Walk.seq, simple_scalar hs ctx lib f, he, bind, Except.bind]
    exact hK u g r h

mutual
private theorem mS_sound
    (resolves : ∀ s f r, tgt s f = Bool.true → chk (s :: r) f = .ok ())
    (onW : Option MK → Option MK → Value → List Statement → List Statement → MK → MK)
    (onWhile : CursorWhile.WhileHandler)
    (hw : ∀ mb mc c body after mK bK cK K, OSim mb bK → OSim mc cK → Sim mK K →
      Sim (onW mb mc c body after mK) (onWhile bK cK c body after K))
    (mb mc : Option MK) (bK cK : Option Walk) (hb : OSim mb bK) (hc : OSim mc cK)
    (s : Statement) (after : List Statement) (mK : MK) (K : Walk) (hK : Sim mK K) :
    Sim (mS ctx tgt onW mb mc s after mK)
      (CursorWhile.walkSWith ctx [`channel_head_idx] chk lib onWhile bK cK s after K) := by
  cases s
  case breakLoop =>
    intro f g r h
    simp only [mS] at h
    cases hm : mb with
    | none => rw [hm] at h; cases h
    | some k =>
      rw [hm] at h
      obtain ⟨W, hW, hs⟩ := hb k hm
      simp only [CursorWhile.walkSWith, hW]
      exact hs f g r h
  case continueLoop =>
    intro f g r h
    simp only [mS] at h
    cases hm : mc with
    | none => rw [hm] at h; cases h
    | some k =>
      rw [hm] at h
      obtain ⟨W, hW, hs⟩ := hc k hm
      simp only [CursorWhile.walkSWith, hW]
      exact hs f g r h
  case branch c y z =>
    simp only [mS, CursorWhile.walkSWith]
    split
    · exact leafM_sound tgt chk resolves _ _
    · split
      · intro f g r h
        dsimp only at h
        simp only [Walk.cond, bind, Except.bind]
        split at h
        · rename_i he; rw [he]
          exact mL_sound resolves onW onWhile hw mb mc bK cK hb hc y after mK K hK f g r h
        · rename_i he; rw [he]
          exact mL_sound resolves onW onWhile hw mb mc bK cK hb hc z after mK K hK f g r h
        · cases h
      · intro f g r h
        dsimp only at h
        split at h
        · rename_i b he
          cases ha : armRun ctx (if b then y else z) f with
          | none => rw [ha] at h; cases h
          | some u =>
            rw [ha, Option.bind_some] at h
            have hr := armRun_sound ctx lib _ f u ha
            simp only [Walk.seq, stmtFx, Fx.cond, he, bind, Except.bind]
            cases b <;> simp only [Bool.false_eq_true, ↓reduceIte, ite_true] at hr ⊢ <;>
              rw [hr] <;> exact hK u g r h
        · cases h
  case whileLoop c body =>
    simp only [mS, CursorWhile.walkSWith]
    split
    · exact hw mb mc c body after mK bK cK K hb hc hK
    · intro f g r h; cases h
  case loop bs it args body =>
    simp only [mS, CursorWhile.walkSWith]
    split
    · exact leafM_sound tgt chk resolves _ _
    · intro f g r h; cases h
  all_goals
    simp only [mS, CursorWhile.walkSWith]
    split
    · exact leafM_sound tgt chk resolves _ _
    · split
      · intro f g r h; cases h
      · split
        · rename_i hs
          exact seq_sim ctx lib hs hK
        · intro f g r h; cases h

private theorem mL_sound
    (resolves : ∀ s f r, tgt s f = Bool.true → chk (s :: r) f = .ok ())
    (onW : Option MK → Option MK → Value → List Statement → List Statement → MK → MK)
    (onWhile : CursorWhile.WhileHandler)
    (hw : ∀ mb mc c body after mK bK cK K, OSim mb bK → OSim mc cK → Sim mK K →
      Sim (onW mb mc c body after mK) (onWhile bK cK c body after K))
    (mb mc : Option MK) (bK cK : Option Walk) (hb : OSim mb bK) (hc : OSim mc cK)
    (l after : List Statement) (mK : MK) (K : Walk) (hK : Sim mK K) :
    Sim (mL ctx tgt onW mb mc l after mK)
      (CursorWhile.walkLWith ctx [`channel_head_idx] chk lib onWhile bK cK l after K) := by
  cases l with
  | nil => exact hK
  | cons s ss =>
    exact mS_sound resolves onW onWhile hw mb mc bK cK hb hc s (ss ++ after) _ _
      (mL_sound resolves onW onWhile hw mb mc bK cK hb hc ss after mK K hK)
end

/-- A mirror with loop budget `n` agrees with every walk whose budget is at least `n`. -/
private theorem mW_sound (resolves : ∀ s f r, tgt s f = Bool.true → chk (s :: r) f = .ok ()) :
    ∀ (n fuel : Nat), n ≤ fuel → ∀ mb mc c body after mK bK cK K, OSim mb bK → OSim mc cK → Sim mK K →
    Sim (mW ctx tgt n mb mc c body after mK)
      (CursorWhile.walkWhile ctx [`channel_head_idx] chk lib fuel bK cK c body after K)
  | 0, fuel, _, mb, mc, c, body, after, mK, bK, cK, K, _, _, hK => by
    intro f g r h
    simp only [mW] at h
    split at h
    · rename_i he
      cases fuel <;> simp only [CursorWhile.walkWhile, Walk.cond, bind, Except.bind, he] <;> exact hK f g r h
    · cases h
  | n + 1, 0, hle, _, _, _, _, _, _, _, _, _, _, _, _ => absurd hle (by omega)
  | n + 1, fuel + 1, hle, mb, mc, c, body, after, mK, bK, cK, K, hb, hc, hK => by
    have hl := mW_sound resolves n fuel (by omega) mb mc c body after mK bK cK K hb hc hK
    intro f g r h
    simp only [mW] at h
    simp only [CursorWhile.walkWhile, Walk.cond, bind, Except.bind]
    split at h
    · rename_i he; rw [he]; exact hK f g r h
    · rename_i he; rw [he]
      exact mL_sound ctx tgt lib chk resolves (mW ctx tgt n) (CursorWhile.walkWhile ctx [`channel_head_idx] chk lib fuel)
        (fun mb' mc' c' body' after' mK' bK' cK' K' hb' hc' hK' =>
          mW_sound resolves n fuel (by omega) mb' mc' c' body' after' mK' bK' cK' K' hb' hc' hK')
        (some mK) (some _) (some K) (some _)
        (fun κ hκ => ⟨K, rfl, by cases hκ; exact hK⟩)
        (fun κ hκ => ⟨_, rfl, by cases hκ; exact hl⟩)
        body _ _ _ hl f g r h
    · cases h
end

/-- A mirror result is the walk's own result. -/
private theorem mirror_run (slot : UnifiedLaunch.CutSlot) (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (fuel : Nat) (p : Scale.Cursor) (lib : Ops.Library)
    (hp : p.pending = none) (hs : p.signals = [`channel_head_idx])
    (tgt : Statement → Expr.Frame → Bool)
    (resolves : ∀ s f r, tgt s f = Bool.true → checkWithPhase slot ctx layout p (s :: r) f = .ok ())
    (n : Nat) (hn : n ≤ fuel) (σ : DistState) (g : Expr.Frame) (r : List Statement)
    (h : mirror ctx tgt n (p.frame σ) p.todo = some (g, r)) :
    (walkWithPhase slot ctx layout fuel p lib).run (p.frame σ) = .ok (g, r) := by
  simp only [walkWithPhase, hp, hs, LocalWord.writeback, Walk.seq, Fx.ok, bind, Except.bind]
  exact mL_sound ctx tgt lib (checkWithPhase slot ctx layout p) resolves _ _
    (fun mb mc c body after mK bK cK K hb hc hK => mW_sound ctx tgt lib _ resolves n fuel hn mb mc c body after mK bK cK K hb hc hK)
    none none none none (fun _ h => by cases h) (fun _ h => by cases h) p.todo [] _ _
    (fun _ _ _ h => by cases h) _ g r h


/-! ### Round 2, step 2.1: the other 31 senders reach the second warp barrier -/

private theorem syncReady_spec {f : Expr.Frame} (h : syncReady f = Bool.true) :
    WarpSyncCut.threadsOf f.names = .ok 768 ∧ WarpSyncCut.phaseOf f.names = .ok 2 := by
  unfold syncReady at h
  simp only [Bool.and_eq_true] at h
  obtain ⟨h1, h2⟩ := h
  constructor
  · split at h1 <;> first | assumption | cases h1
  · split at h2 <;> first | assumption | cases h2

/-- The cut at a `T.sync_warp` of warp 4 is the barrier half the phase selects. -/
private theorem sync_cut (slot : UnifiedLaunch.CutSlot) (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (c : Scale.Cursor) {tx j : Nat}
    (ha : ctx.agent = .thread cta0 wp tx) (ht : c.terminal = none)
    (f : Expr.Frame) (r : List Statement)
    (hw : WarpSyncCut.threadsOf f.names = .ok 768) (hk : WarpSyncCut.phaseOf f.names = .ok j) :
    cutInWithPhase slot ctx layout (Nested.resume c (syncWarpStmt :: r)) f =
      .ok (.emitGroup ⟨.thread cta0 wp tx, WarpSyncCut.half slot.named cta0 wp j, .noValue⟩ []
        (fun _ => .ok ((Cursor.start f r c.signals).warpBarrierNext syncWarpStmt j))) := by
  rw [cutInWithPhase_sync_warp slot ctx layout _ _ (ss := r)
    (by simp [Nested.resume, ht]) (by simp [Nested.resume]), ha]
  simp only [Nested.resume]
  exact Cursor.resolveWarpBarrier_spec _ _ _ (threads := 768) hw hk (by decide) wp_lt

/-- What `postOf` gives: the sender's program, identity, contracts, scoped
allocations, and a resumed cursor. -/
private theorem post_prog (p : Program) (i : Nat) (hi : i < 32) (fuel : Nat) (plan : Ops.FillPlan)
    (env : Launch Unit) (slot : UnifiedLaunch.CutSlot) {ctx : Worker} {c : Scale.Cursor}
    (h : postOf p (32 * wp + i) = some (ctx, c)) :
    (exchange Bool.true p fuel plan env slot (senderWarp p)).program (sender wp i) =
      programWithPhase slot ctx (senderInput p (32 * wp + i)).signalRegion fuel
        (Ops.threadLibraryAt (senderInput p (32 * wp + i)).worker.mode (senderInput p (32 * wp + i)).worker.support
          (senderInput p (32 * wp + i)).worker.rounding plan) ∧
    ctx.agent = sender wp i ∧
    ContractsSoundAt ctx (Ops.threadLibraryAt (senderInput p (32 * wp + i)).worker.mode
      (senderInput p (32 * wp + i)).worker.support (senderInput p (32 * wp + i)).worker.rounding plan) ∧
    AllocsScoped ctx ∧ ∃ g tail, c = resumed g tail := by
  unfold postOf prepared at h
  dsimp only at h
  split at h
  · cases h
  rename_i allocs code hb
  split at h
  · cases h
  rename_i q hq
  have key : ctx = (Nested.entry allocs (senderInput p (32 * wp + i))).worker ∧
      ∃ g tail, c = resumed g tail := by
    split at h
    · split at h
      · cases hx : path96 (Nested.entry allocs (senderInput p (32 * wp + i))).worker
          ((q.bindConsts (bindsOf Bool.true (senderInput p (32 * wp + i))))) with
        | none => rw [hx] at h; cases h
        | some x =>
          rw [hx] at h
          simp only [Option.map_some, Option.some.injEq, Prod.mk.injEq] at h
          exact ⟨h.1.symm, x.1, x.2, h.2.symm⟩
      · cases h
    · simp only [Option.some.injEq, Prod.mk.injEq] at h
      exact ⟨h.1.symm, _, _, h.2.symm⟩
  obtain ⟨rfl, g, tail, rfl⟩ := key
  let a := senderInput p (32 * wp + i)
  have ident : a.threadAgent = (sender wp i) := by
    simp [a, senderInput, mkArgs, ScaleArgs.threadAgent, ScaleArgs.warpIdx, ScaleArgs.linearThreadIdx,
      Scale.warpSize, sender, cta0]
    omega
  have self : senderWarp p a.threadAgent = some a := by
    rw [ident]; have := hwp.out; simp [senderWarp, sender, a]; omega
  refine ⟨?_, ?_, ?_, thread_allocsScoped _ _ _, g, tail, rfl⟩
  · unfold exchange
    rw [bindR_program, ← ident, sharedExchangeRewrittenLaunchAt_program hb self]
  · cases allocs <;> simp [Nested.entry, a, senderInput, mkArgs, ScaleArgs.worker,
      ScaleArgs.execContext, Worker.agent, ScaleArgs.warpIdx, ScaleArgs.linearThreadIdx,
      Scale.warpSize, sender, cta0] <;> omega
  · cases allocs <;> exact contractsSoundAt_threadLibraryAt _ plan

/-- A warp-4 acquire half fires once the phase count reaches its threshold. -/
private theorem wait_fires (l : Launch SenderPC) (named : List Nat) (s : Config SenderPC) (i n : Nat)
    (hn : n % 2 = 1) (empty : s.pending = []) {k : List (Option VeriTile.Triton.MemCell) → SenderPC}
    (pc : s.pc (sender wp i) = some (.waiting ⟨sender wp i, WarpSyncCut.half named cta0 wp n, .noValue⟩ [] k))
    (count : (n / 2 + 1) * WarpSyncCut.width ≤
      Counter.value l.initialCount s.trace (WarpSyncCut.phaseObject named cta0 wp)) :
    ∃ t, step l s (.agent (sender wp i)) t ∧
      t.trace = s.trace ++ [(sender wp i, WarpSyncCut.half named cta0 wp n)] ∧
      t.mem = s.mem ∧ t.pending = [] ∧
      t.pc = Function.update s.pc (sender wp i) (some (.ready (k [none]))) := by
  have hh : WarpSyncCut.half named cta0 wp n =
      .wait (WarpSyncCut.phaseObject named cta0 wp) .ge ((n / 2 + 1) * WarpSyncCut.width)
        (.atomic .cta .acquire) := by
    simp [WarpSyncCut.half, hn]
  rw [hh] at pc ⊢
  let e : Emission := ⟨sender wp i, .wait (WarpSyncCut.phaseObject named cta0 wp) .ge
    ((n / 2 + 1) * WarpSyncCut.width) (.atomic .cta .acquire), .noValue⟩
  have ret : FireGroup l (sender wp i) s.toMachine [e]
      { s.toMachine with history := s.history ++ [.issued (sender wp i) e] } [none] := by
    refine FireGroup.cons ?_ ?_ ?_ ?_ (FireGroup.nil _)
    · intro _ _ _ hm; simp [e, Event.accesses, WarpSyncCut.phaseObject] at hm
    · intro _ _ _ hm; simp [e, Event.accesses, WarpSyncCut.phaseObject] at hm
    · rintro (⟨old, hold, _⟩ | ⟨⟨_, _, he⟩, _⟩)
      · rw [empty] at hold; cases hold
      · simp [e] at he
    · exact Fire.wait (l := l) (s := s.toMachine) (sender wp i)
        (WarpSyncCut.phaseObject named cta0 wp) .ge _ (.atomic .cta .acquire) _ rfl count
  refine ⟨_, step.fire pc (fun x hx => by
      simp only [List.mem_singleton] at hx; subst x
      change (sender wp i).within (sender wp i); simp [sender, Agent.within, Agent.rankOf, Agent.cta?])
    ret, ?_, rfl, empty, rfl⟩
  simp [Machine.trace, Occurrence.event?, e]

/-- A warp-4 release half fires at once. -/
private theorem bump_fires (l : Launch SenderPC) (named : List Nat) (s : Config SenderPC) (i n : Nat)
    (hn : n % 2 = 0) (empty : s.pending = []) {k : List (Option VeriTile.Triton.MemCell) → SenderPC}
    (pc : s.pc (sender wp i) = some (.waiting ⟨sender wp i, WarpSyncCut.half named cta0 wp n, .noValue⟩ [] k)) :
    ∃ t, step l s (.agent (sender wp i)) t ∧
      t.trace = s.trace ++ [(sender wp i, WarpSyncCut.half named cta0 wp n)] ∧
      t.mem = s.mem ∧ t.pending = [] ∧
      t.pc = Function.update s.pc (sender wp i) (some (.ready (k [none]))) := by
  have hh : WarpSyncCut.half named cta0 wp n =
      .bump ⟨WarpSyncCut.phaseObject named cta0 wp, .add, 1, .atomic .cta .release⟩ := by
    simp [WarpSyncCut.half, hn]
  rw [hh] at pc ⊢
  let e : Emission := ⟨sender wp i, .bump ⟨WarpSyncCut.phaseObject named cta0 wp, .add, 1, .atomic .cta .release⟩,
    .noValue⟩
  have fire : FireGroup l (sender wp i) s.toMachine [e]
      ⟨s.mem, s.history ++ [.issued (sender wp i) e], []⟩ [none] := by
    refine FireGroup.cons ?_ ?_ ?_ ?_ (FireGroup.nil _)
    · intro _ _ _ hm; simp [e, Event.accesses, Bump.accesses, WarpSyncCut.phaseObject] at hm
    · intro _ _ _ hm; simp [e, Event.accesses, Bump.accesses, WarpSyncCut.phaseObject] at hm
    · rintro (⟨old, hold, _⟩ | ⟨⟨_, _, he⟩, _⟩)
      · rw [empty] at hold; cases hold
      · simp [e, WarpSyncCut.phaseObject] at he
    · rw [← empty]
      exact Fire.bump (l := l) (s := s.toMachine) (sender wp i)
        ⟨WarpSyncCut.phaseObject named cta0 wp, .add, 1, .atomic .cta .release⟩
        (Counter.value l.initialCount s.trace (WarpSyncCut.phaseObject named cta0 wp)) (fun _ => rfl)
  refine ⟨_, step.fire pc (fun x hx => by
      simp only [List.mem_singleton] at hx; subst x
      change (sender wp i).within (sender wp i); simp [sender, Agent.within, Agent.rankOf, Agent.cta?])
    fire, ?_, rfl, rfl, rfl⟩
  simp [Machine.trace, Occurrence.event?, e]

/-- An event that initiates no transfer leaves no cell in flight. -/
private theorem free_append {tr : Trace} (h : ∀ b, ¬ InFlight tr b) (x : Agent × Event)
    (hx : ∀ t, x.2 ≠ .initiate t) (b : Addr) : ¬ InFlight (tr ++ [x]) b := by
  rintro ⟨t, ht, hb⟩
  refine h b ⟨t, ?_, hb⟩
  have e1 : (tr ++ [x]).countP (fun y => y.2 = .initiate t) = tr.countP (fun y => y.2 = .initiate t) := by
    simp [List.countP_append, hx t]
  have e2 : tr.countP (fun y => y.2 = .complete t) ≤ (tr ++ [x]).countP (fun y => y.2 = .complete t) := by
    simp [List.countP_append]
  unfold Transfer.pending at ht ⊢
  omega

private theorem half_no_initiate (named : List Nat) (a : Agent) (n : Nat) (t : Transfer) :
    (a, WarpSyncCut.half named cta0 wp n).2 ≠ .initiate t := by
  intro h; unfold WarpSyncCut.half at h; split at h <;> cases h

/-- The cursor after the second acquire, from the frame `f` at the second
`T.sync_warp` and the statements `r` after it (as in `post_turn`). -/
private def afterSecond (f : Expr.Frame) (r : List Statement) : Scale.Cursor :=
  let cont := (Cursor.start f r [`channel_head_idx]).warpBarrierNext syncWarpStmt 2
  (Cursor.start (cont.frame f.memory) r [`channel_head_idx]).warpBarrierNext syncWarpStmt 3

/-- Sender `i`'s walk from cursor `c`, as its program runs it. -/
private noncomputable def walkOf (p : Program) (wp i fuel : Nat) (plan : Ops.FillPlan) (slot : UnifiedLaunch.CutSlot)
    (ctx : Worker) (c : Scale.Cursor) : Walk :=
  walkWithPhase slot ctx (senderInput p (32 * wp + i)).signalRegion fuel c
    (Ops.threadLibraryAt (senderInput p (32 * wp + i)).worker.mode (senderInput p (32 * wp + i)).worker.support
      (senderInput p (32 * wp + i)).worker.rounding plan)

/-- Sender `i` (not elected) after its first acquire: the acquire fires, its
segment runs on memory `M` to the second `T.sync_warp` (reading and writing only
cells it may access without the symmetric heap, leaving peer 1's head word as
it was), its second release fires, and it waits on the second acquire. -/
private theorem post_turn (p : Program) (i : Nat) (hi : i < 32)
    (fuel : Nat) (hf : 0 < fuel) (plan : Ops.FillPlan) (env : Launch Unit) (slot : UnifiedLaunch.CutSlot)
    (M M' : DistState) (hstep : postStep p (32 * wp + i) M = some M') (s : Config SenderPC) :
    let l := exchange Bool.true p fuel plan env slot (senderWarp p)
    Waits wp p l slot.named s i → s.mem = M → s.pending = [] → (∀ b, ¬ InFlight s.trace b) →
    32 ≤ Counter.value l.initialCount s.trace (WarpSyncCut.phaseObject slot.named cta0 wp) →
    ∃ t, Run l s [.agent (sender wp i), .agent (sender wp i), .agent (sender wp i), .agent (sender wp i)] t ∧
      t.mem = M' ∧ M'.cell peerHead = M.cell peerHead ∧ t.pending = [] ∧
      t.trace = s.trace ++ [(sender wp i, WarpSyncCut.half slot.named cta0 wp 1),
        (sender wp i, WarpSyncCut.half slot.named cta0 wp 2)] ∧
      (∃ k, t.pc (sender wp i) =
        some (.waiting ⟨sender wp i, WarpSyncCut.half slot.named cta0 wp 3, .noValue⟩ [] k)) ∧
      (∀ ctx c, postOf p (32 * wp + i) = some (ctx, c) → ∃ f r,
        (walkOf p wp i fuel plan slot ctx c).run (c.frame M) = .ok (f, syncWarpStmt :: r) ∧
        t.pc (sender wp i) = some (.waiting ⟨sender wp i, WarpSyncCut.half slot.named cta0 wp 3, .noValue⟩ []
          (fun _ => .ok (afterSecond f r)))) ∧
      (∀ b, b ≠ sender wp i → t.pc b = s.pc b) := by
  intro l at_ hm hemp free count
  unfold postStep at hstep
  split at hstep
  · cases hstep
  rename_i ctx c hpo
  split at hstep
  swap
  · cases hstep
  rename_i home
  cases hu : untilSync ctx 25 1 (c.frame M) c.todo with
  | none => simp [hu] at hstep
  | some f =>
  simp only [hu, Option.map_some, Option.some.injEq] at hstep
  subst hstep
  obtain ⟨prog, ha, hk, hal, g, tail, rfl⟩ := post_prog p i hi fuel plan env slot hpo
  have ha' : ctx.agent = .thread cta0 wp (32 * wp + i) := ha
  let layout := (senderInput p (32 * wp + i)).signalRegion
  let lib := Ops.threadLibraryAt (senderInput p (32 * wp + i)).worker.mode (senderInput p (32 * wp + i)).worker.support
    (senderInput p (32 * wp + i)).worker.rounding plan
  let c := resumed g tail
  obtain ⟨k, pc, post⟩ := at_
  have kc : k [none] = .ok c := post ctx _ hpo
  -- 1. the first acquire
  obtain ⟨t1, st1, tr1, mem1, emp1, pc1⟩ := wait_fires l slot.named s i 1 rfl hemp pc count
  -- 2. the walk to the second `T.sync_warp`
  have hH : Expr.Home (fun _ => Bool.false) ctx.agent (c.frame M).names := Expr.home_of_homeB home
  obtain ⟨hw, r, run, acc0⟩ := reaches_sync slot ctx layout c lib hal
    (fun f r hr => by
      obtain ⟨h1, h2⟩ := syncReady_spec hr
      simp [checkWithPhase, sync_cut slot ctx layout c ha' rfl f r h1 h2])
    25 1 _ f c.todo hu hH fuel hf none none [] (.leaf (checkWithPhase slot ctx layout c []) [])
  obtain ⟨h1, h2⟩ := syncReady_spec hw
  have hn : c.pending = none := rfl
  have hs : c.signals = [`channel_head_idx] := rfl
  have walk : (walkWithPhase slot ctx layout fuel c lib).run (c.frame M) = .ok (f, syncWarpStmt :: r) := by
    simp only [walkWithPhase, hn, hs, LocalWord.writeback, Walk.seq, Fx.ok, bind, Except.bind]
    exact run
  let seg := (programWithPhase slot ctx layout fuel lib).segment (.ok c)
  have acc : ∀ b ∈ seg.reads M ∪ seg.writes M, AccessibleAt (fun _ => Bool.false) ctx.agent b := by
    intro b hb
    change b ∈ (walkWithPhase slot ctx layout fuel c lib).reads (c.frame M) ∪
      (walkWithPhase slot ctx layout fuel c lib).writes (c.frame M) at hb
    simp only [walkWithPhase, hn, hs, LocalWord.writeback, Walk.seq, Fx.seq, Walk.fx, Fx.ok,
      Set.mem_union] at hb
    try simp only [CursorWhile.walkL] at acc0
    rcases hb with (hb | hb) | (hb | hb)
    · cases hb
    · exact acc0 b (.inl hb)
    · cases hb
    · exact acc0 b (.inr hb)
  have hsc : Expr.Scoped ctx.agent c.names := fun n r hm =>
    (ViewName.visible_iff_accessible _ _).2 (hH n r hm).1
  have fp := programWithPhase_sound (slot := slot) hk hal layout fuel (.ok c)
    (fun p hp => by cases hp; exact hsc)
  have remote : ¬ AccessibleAt (fun _ => Bool.false) ctx.agent peerHead :=
    not_accessibleAt_of_remote_not_symm (r := 1) rfl (by rw [ha]; show (1 : Nat) ≠ 0; decide) rfl
  have srun := programWithPhase_segment_run_of_walk (σ := M) walk
  have frame : f.memory.cell peerHead = M.cell peerHead :=
    fp.frame _ _ srun peerHead (fun hw => remote (acc _ (.inr hw)))
  let cont := (Cursor.start f r [`channel_head_idx]).warpBarrierNext syncWarpStmt 2
  have nx : (programWithPhase slot ctx layout fuel lib).next (.ok c) M =
      .emitGroup ⟨sender wp i, WarpSyncCut.half slot.named cta0 wp 2, .noValue⟩ [] (fun _ => .ok cont) := by
    show ((walkWithPhase slot ctx layout fuel c lib).run (c.frame M) >>= fun fr =>
      cutInWithPhase slot ctx layout (Nested.resume c fr.2) fr.1).toOption.getD .finish = _
    rw [walk]
    simp only [bind, Except.bind, sync_cut slot ctx layout c ha' rfl f r h1 h2, Except.toOption,
      Option.getD_some]
    rfl
  have pc1' : t1.pc (sender wp i) = some (.ready (.ok c)) := by rw [pc1, Function.update_self, kc]
  have st2 := step.segment (l := l) (s := t1) (a := sender wp i) (pc := .ok c) pc1' rfl
    (by rw [prog]; exact ha)
    (fun b hb => ⟨ha ▸ acc_lift (acc b (by rw [prog, mem1, hm] at hb; exact hb)),
      by rw [tr1]; exact free_append free _ (half_no_initiate _ _ _) b⟩)
    (by rw [prog, mem1, hm]; exact srun)
  -- 3. the second release
  let t2 : Config SenderPC := { t1 with
    mem := f.memory
    history := t1.history ++ [.segment (sender wp i) (((l.program (sender wp i)).segment (.ok c)).reads t1.mem)
      (((l.program (sender wp i)).segment (.ok c)).writes t1.mem)]
    pc := Function.update t1.pc (sender wp i) (((l.program (sender wp i)).next (.ok c) t1.mem).cursor) }
  have pc2 : t2.pc (sender wp i) =
      some (.waiting ⟨sender wp i, WarpSyncCut.half slot.named cta0 wp 2, .noValue⟩ [] (fun _ => .ok cont)) := by
    show Function.update t1.pc (sender wp i) _ (sender wp i) = _
    rw [Function.update_self, prog, mem1, hm, nx]; rfl
  have tr2 : t2.trace = t1.trace := by
    show (t1.history ++ [_]).filterMap Occurrence.event? = t1.history.filterMap Occurrence.event?
    simp [Occurrence.event?]
  obtain ⟨t3, st3, tr3, mem3, emp3, pc3⟩ := bump_fires l slot.named t2 i 2 rfl emp1 pc2
  -- 4. the second `T.sync_warp` again: the acquire half
  have pc3' : t3.pc (sender wp i) = some (.ready (.ok cont)) := by rw [pc3, Function.update_self]
  have res : (Cursor.start (cont.frame t3.mem) r [`channel_head_idx]).resolveWarpBarrier slot.named
      syncWarpStmt ctx.agent =
      .ok (.emitGroup ⟨sender wp i, WarpSyncCut.half slot.named cta0 wp 3, .noValue⟩ []
        fun _ => .ok ((Cursor.start (cont.frame t3.mem) r [`channel_head_idx]).warpBarrierNext syncWarpStmt 3)) := by
    rw [ha']
    exact Cursor.resolveWarpBarrier_spec _ _ _ (threads := 768) h1 (by rfl) (by decide) wp_lt
  have nx' : (l.program (sender wp i)).next (.ok cont) t3.mem =
      .emitGroup ⟨sender wp i, WarpSyncCut.half slot.named cta0 wp 3, .noValue⟩ []
        (fun _ => .ok ((Cursor.start (cont.frame t3.mem) r [`channel_head_idx]).warpBarrierNext syncWarpStmt 3)) := by
    rw [prog]
    exact programWithPhase_next_sync_warp (ss := r) rfl rfl rfl res
  have empty := programWithPhase_segment_sync_warp_empty (slot := slot) (layout := layout) (fuel := fuel)
    (lib := lib) (p := cont) (ss := r) (σ := t3.mem) rfl rfl rfl res
  have st4 := step.segment (l := l) (s := t3) (a := sender wp i) (pc := .ok cont) pc3' rfl
    (by rw [prog]; exact ha)
    (fun b hb => by rw [prog, empty.2.1, empty.2.2] at hb; simp at hb) (by rw [prog]; exact empty.1)
  refine ⟨_, .cons st1 (.cons st2 (.cons st3 (.cons st4 (.nil _)))), ?_, frame, emp3, ?_, ?_, ?_, ?_⟩
  · show t3.mem = f.memory
    rw [mem3]
  · show (t3.history ++ [_]).filterMap Occurrence.event? = _
    simp only [List.filterMap_append, Occurrence.event?, List.filterMap_cons_none, List.filterMap_nil,
      List.append_nil]
    change t3.trace = _
    rw [tr3, tr2, tr1]
    simp
  · refine ⟨fun _ => .ok ((Cursor.start (cont.frame t3.mem) r [`channel_head_idx]).warpBarrierNext
      syncWarpStmt 3), ?_⟩
    show Function.update t3.pc (sender wp i) _ (sender wp i) = _
    rw [Function.update_self, nx']
    rfl
  · intro ctx' c' hpo'
    rw [hpo] at hpo'
    obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Option.some.inj hpo')
    refine ⟨f, r, walk, ?_⟩
    show Function.update t3.pc (sender wp i) _ (sender wp i) = _
    rw [Function.update_self, nx', mem3]
    rfl
  · intro b hb
    show Function.update t3.pc (sender wp i) _ b = _
    rw [Function.update_of_ne hb, pc3, Function.update_of_ne hb]
    show Function.update t1.pc (sender wp i) _ b = _
    rw [Function.update_of_ne hb, pc1, Function.update_of_ne hb]

private def postTurns (wp : Nat) : Nat → Schedule
  | 0 => []
  | n+1 => postTurns wp n ++
      [.agent (sender wp (n+1)), .agent (sender wp (n+1)), .agent (sender wp (n+1)), .agent (sender wp (n+1))]

private def postTrace (wp : Nat) (named : List Nat) : Nat → Trace
  | 0 => []
  | n+1 => postTrace wp named n ++
      [(sender wp (n+1), WarpSyncCut.half named cta0 wp 1), (sender wp (n+1), WarpSyncCut.half named cta0 wp 2)]

private theorem post_count {P : Type} (l : Launch P) (named : List Nat)
    (hi : l.initialCount (WarpSyncCut.phaseObject named cta0 wp) = 0) (n : Nat) :
    Counter.value l.initialCount (arrivals wp named 32 ++ postTrace wp named n)
      (WarpSyncCut.phaseObject named cta0 wp) = 32 + n := by
  induction n with
  | zero => rw [postTrace, List.append_nil]; exact phase_count l named hi 32
  | succ n ih =>
    rw [postTrace, ← List.append_assoc, Counter.value, List.foldl_append]
    unfold Counter.value at ih
    rw [ih]
    simp [WarpSyncCut.half, Event.bump?, SignalOp.apply, Nat.add_assoc]

private theorem post_count' {P : Type} (l : Launch P) (named : List Nat) (T : Trace) (n : Nat) :
    Counter.value l.initialCount (T ++ postTrace wp named n) (WarpSyncCut.phaseObject named cta0 wp) =
      Counter.value l.initialCount T (WarpSyncCut.phaseObject named cta0 wp) + n := by
  induction n with
  | zero => simp [postTrace]
  | succ n ih =>
    rw [postTrace, ← List.append_assoc, Counter.value, List.foldl_append]
    unfold Counter.value at ih
    rw [ih]
    simp [WarpSyncCut.half, Event.bump?, SignalOp.apply, Nat.add_assoc, Counter.value]

private theorem chain_mono (p : Program) (n d : Nat) (h : (chain p wp M0 (n + d)).isSome = Bool.true) :
    (chain p wp M0 n).isSome = Bool.true := by
  induction d with
  | zero => exact h
  | succ d ih =>
    apply ih
    rw [← Nat.add_assoc, chain] at h
    cases e : chain p wp M0 (n + d) with
    | none => rw [e] at h; cases h
    | some _ => rfl

private theorem run_post (p : Program) (hc : (chain p wp M0 31).isSome = Bool.true)
    (fuel : Nat) (hf : 0 < fuel) (plan : Ops.FillPlan) (env : Launch Unit) (slot : UnifiedLaunch.CutSlot)
    (s₀ : Config SenderPC) (m0 : s₀.mem = M0) (e0 : s₀.pending = [])
    (c0 : Counter.value (exchange Bool.true p fuel plan env slot (senderWarp p)).initialCount s₀.trace
      (WarpSyncCut.phaseObject slot.named cta0 wp) = 32) (f0 : ∀ b, ¬ InFlight s₀.trace b)
    (w0 : ∀ i, i < 32 →
      Waits wp p (exchange Bool.true p fuel plan env slot (senderWarp p)) slot.named s₀ i)
    (n : Nat) (hn : n ≤ 31) :
    ∃ s M, Run (exchange Bool.true p fuel plan env slot (senderWarp p)) s₀ (postTurns wp n) s ∧
      chain p wp M0 n = some M ∧ s.mem = M ∧
      M.cell peerHead = M0.cell peerHead ∧ s.pending = [] ∧
      s.trace = s₀.trace ++ postTrace wp slot.named n ∧ (∀ b, ¬ InFlight s.trace b) ∧
      (∀ i, 0 < i → i ≤ n → ∃ k, s.pc (sender wp i) =
        some (.waiting ⟨sender wp i, WarpSyncCut.half slot.named cta0 wp 3, .noValue⟩ [] k)) ∧
      (∀ i, 0 < i → i ≤ n → ∀ ctx c, postOf p (32 * wp + i) = some (ctx, c) → ∃ M f r, chain p wp M0 (i - 1) = some M ∧
        (walkOf p wp i fuel plan slot ctx c).run (c.frame M) = .ok (f, syncWarpStmt :: r) ∧
        s.pc (sender wp i) = some (.waiting ⟨sender wp i, WarpSyncCut.half slot.named cta0 wp 3, .noValue⟩ []
          (fun _ => .ok (afterSecond f r)))) ∧
      (∀ i, (i = 0 ∨ n < i) → s.pc (sender wp i) = s₀.pc (sender wp i)) ∧
      (∀ b, (∀ i, i < 32 → b ≠ sender wp i) → s.pc b = s₀.pc b) := by
  induction n with
  | zero =>
    refine ⟨s₀, _, .nil _, rfl, m0, rfl, e0, by rw [postTrace, List.append_nil], f0,
      fun _ h h' => by omega, fun _ h h' => by omega, fun _ _ => rfl, fun _ _ => rfl⟩
  | succ n ih =>
    obtain ⟨s, M, run, hM, mem, cell, emp, tr, free, waits, conts, same, oth⟩ := ih (by omega)
    have some' := chain_mono p (n + 1) (31 - (n + 1)) (by rw [show n + 1 + (31 - (n + 1)) = 31 by omega]; exact hc)
    rw [chain, hM, Option.bind_some] at some'
    obtain ⟨M', hM'⟩ := Option.isSome_iff_exists.mp some'
    have at_ : Waits wp p (exchange Bool.true p fuel plan env slot (senderWarp p)) slot.named s (n + 1) := by
      have := w0 (n + 1) (by omega)
      unfold Waits at this ⊢
      rw [same (n + 1) (.inr (by omega))]
      exact this
    have count : 32 ≤ Counter.value (exchange Bool.true p fuel plan env slot (senderWarp p)).initialCount
        s.trace (WarpSyncCut.phaseObject slot.named cta0 wp) := by
      rw [tr, post_count', c0]; omega
    obtain ⟨t, step4, tmem, tcell, temp, ttr, twait, tcont, tother⟩ :=
      post_turn p (n + 1) (by omega) fuel hf plan env slot M M' hM' s at_ mem emp free count
    refine ⟨t, M', join run step4, by rw [chain, hM, Option.bind_some, hM'], tmem, tcell.trans cell, temp,
      ?_, ?_, ?_, ?_, ?_, ?_⟩
    · rw [ttr, tr, postTrace, List.append_assoc]
    · rw [ttr]
      intro b
      have h1 := free_append free _ (half_no_initiate (wp := wp) slot.named (sender wp (n + 1)) 1)
      have h2 := free_append h1 _ (half_no_initiate (wp := wp) slot.named (sender wp (n + 1)) 2) b
      simpa using h2
    · intro i hi hin
      by_cases e : i = n + 1
      · subst e; exact twait
      · rw [tother _ (by simp [sender]; omega)]
        exact waits i hi (by omega)
    · intro i hi hin ctx c hpo
      by_cases e : i = n + 1
      · subst e
        obtain ⟨f, r, hw, hpc⟩ := tcont ctx c hpo
        exact ⟨M, f, r, hM, hw, hpc⟩
      · obtain ⟨M₀, f, r, h₀, hw, hpc⟩ := conts i hi (by omega) ctx c hpo
        exact ⟨M₀, f, r, h₀, hw, by rw [tother _ (by simp [sender]; omega)]; exact hpc⟩
    · intro i hi
      rw [tother _ (by simp [sender]; omega)]
      exact same i (by omega)
    · intro b hb
      rw [tother _ (hb (n + 1) (by omega))]
      exact oth b hb

/-- UNSIGNED. **K25/K26 round 2, step 2.1.** The same eight-rank sender fixture,
started by `bindLaunchR`. After the 32 first arrivals (`turns 4 32`), each of the
senders 1 to 31 in turn takes its first acquire, runs its own post-acquire
segment on the memory the earlier ones left (`chain`) to the second
`T.sync_warp` (phase 2), fires its second release and waits on the second
acquire. The elected sender 0 then takes its first acquire and runs its
segment, on the memory after the other 31, to the elected `T.wait_ge`. In the
final configuration the second warp barrier has 63 of its 64 arrivals, each of
the 31 waiting senders is blocked, and thread 128 waits on peer 1's head word,
whose counting view is 0 (fixture, DD:96,205). Every segment's footprint is
accessible without the symmetric heap. `postCheck` is an executable
certificate, checked by `#guard` on both kernels. -/
theorem exchange_senders_second_barrier (p : Program) (h : warpCheck 4 Bool.true p = Bool.true)
    (hc : postCheck p 4 (inputMem Bool.false) = Bool.true) (fuel : Nat) (hf : 0 < fuel) (plan : Ops.FillPlan) (env : Launch Unit)
    (slot : UnifiedLaunch.CutSlot) :
    let l := exchange Bool.true p fuel plan env slot (senderWarp p)
    l.initialCount (WarpSyncCut.phaseObject slot.named cta0 4) = 0 →
    ∃ s v e q, Run l (l.initial (inputMem Bool.false)) (turns 4 32 ++ postTurns 4 31) s ∧
      s.trace = arrivals 4 slot.named 32 ++ postTrace 4 slot.named 31 ∧
      Counter.value l.initialCount s.trace (WarpSyncCut.phaseObject slot.named cta0 4) = 63 ∧
      Run l s [.agent (sender 4 0), .agent (sender 4 0)] v ∧
      (∀ i, 0 < i → i < 32 → (∃ k, v.pc (sender 4 i) =
        some (.waiting ⟨sender 4 i, WarpSyncCut.half slot.named cta0 4 3, .noValue⟩ [] k)) ∧
        ¬ ∃ w, step l v (.agent (sender 4 i)) w) ∧
      Comm.lowerWait .ge "sys" "acquire" {MemCut.args (sender 4 0) peerHead with value := 0} =
        some (.events [e]) ∧
      v.pc (sender 4 0) = some (.waiting ⟨sender 4 0, e, .noValue⟩ [] (fun _ => .ok q)) ∧
      v.toMachine.count? l.initialCount (.word peerHead) = some 0 ∧ v.pending = [] ∧
      ¬ InFlight v.trace peerHead := by
  intro l zero
  obtain ⟨s₀, run0, mem0, emp0, tr0, waits0, -⟩ :=
    run_senders Bool.true p h fuel (fun _ => hf) plan env slot 32 le_rfl
  simp only [postCheck, Bool.and_eq_true] at hc
  obtain ⟨hc1, hc2⟩ := hc
  obtain ⟨s, M, run1, hM, smem, cell, semp, str, sfree, waits, -, same, -⟩ :=
    run_post p hc1 fuel hf plan env slot s₀ mem0 emp0 (by rw [tr0]; exact phase_count _ _ zero 32)
      (by rw [tr0]; exact no_pending _ _) (fun i hi => (waits0 i hi).waits) 31 le_rfl
  rw [tr0] at str
  have count : Counter.value l.initialCount s.trace (WarpSyncCut.phaseObject slot.named cta0 4) = 63 := by
    rw [str, post_count _ _ zero]
  obtain ⟨k, pc0, -, post0⟩ := waits0 0 (by decide)
  have pc0' : s.pc (sender 4 0) =
      some (.waiting ⟨sender 4 0, WarpSyncCut.half slot.named cta0 4 1, .noValue⟩ [] k) :=
    (same 0 (.inl rfl)).trans pc0
  obtain ⟨u, st1, utr, umem, uemp, upc⟩ :=
    wait_fires l slot.named s 0 1 rfl semp pc0' (by rw [count]; decide)
  unfold lastCheck at hc2
  split at hc2
  swap
  · cases hc2
  rename_i ctx c M' hpo hch
  rw [hM] at hch
  cases hch
  obtain ⟨prog, ha, hk, hal, g, tail, rfl⟩ := post_prog p 0 (by decide) fuel plan env slot hpo
  have kc : k [none] = .ok (resumed g tail) := post0 rfl ctx _ hpo
  have hrk : ctx.agent.rankOf = 0 := by rw [ha]; rfl
  have hl : (senderInput p (32 * 4 + 0)).signalRegion peerHead = some .int32 := by
    simp [senderInput, peerHead]
  obtain ⟨m, e, srun, frame, acc, low, q, nx, -⟩ :=
    after_acquire_wait slot ctx _ fuel hf _ hk hal hrk hl g tail M hc2
  have upc' : u.pc (sender 4 0) = some (.ready (.ok (resumed g tail))) := by
    rw [upc, Function.update_self, kc]
  have st2 := step.segment (l := l) (s := u) (a := sender 4 0) (pc := .ok (resumed g tail)) upc' rfl
    (by rw [prog]; exact ha)
    (fun b hb => ⟨ha ▸ acc_lift (acc b (by rw [prog, umem, smem] at hb; exact hb)),
      by rw [utr]; exact free_append sfree _ (half_no_initiate _ _ _) b⟩)
    (by rw [prog, umem, smem]; exact srun)
  have vtrace : (u.history ++ [Occurrence.segment (sender 4 0)
      (((l.program (sender 4 0)).segment (.ok (resumed g tail))).reads u.mem)
      (((l.program (sender 4 0)).segment (.ok (resumed g tail))).writes u.mem)]).filterMap Occurrence.event? =
      s.trace ++ [(sender 4 0, WarpSyncCut.half slot.named cta0 4 1)] := by
    rw [List.filterMap_append]
    simp only [Occurrence.event?, List.filterMap_cons_none, List.filterMap_nil, List.append_nil]
    exact utr
  refine ⟨s, _, e, q, join run0 run1, str, count, .cons st1 (.cons st2 (.nil _)), ?_, low, ?_, ?_, uemp, ?_⟩
  · intro i hi0 hi
    have hne : sender 4 i ≠ sender 4 0 := by simp [sender]; omega
    have vpc : (Function.update u.pc (sender 4 0)
        (((l.program (sender 4 0)).next (.ok (resumed g tail)) u.mem).cursor)) (sender 4 i) = s.pc (sender 4 i) := by
      rw [Function.update_of_ne hne, upc, Function.update_of_ne hne]
    obtain ⟨kk, hkk⟩ := waits i hi0 (by omega)
    refine ⟨⟨kk, vpc.trans hkk⟩, ?_⟩
    exact sharedExchange_barrier_blocks_before_quorum (l := l) (r := 1) (w := 4)
      (c := cta0) (lane := 32 * 4 + i) (named := slot.named) (vpc.trans hkk)
      (by
        show Counter.value l.initialCount ((u.history ++ [_]).filterMap Occurrence.event?) _ < _
        rw [vtrace, Counter.value, List.foldl_append]
        unfold Counter.value at count
        rw [count]
        simp [WarpSyncCut.half, Event.bump?, WarpSyncCut.width])
  · show (Function.update u.pc (sender 4 0)
      (((l.program (sender 4 0)).next (.ok (resumed g tail)) u.mem).cursor)) (sender 4 0) = _
    rw [Function.update_self, umem, smem, prog, nx, ha]
    rfl
  · show (m.cell peerHead).readAs .nat = some 0
    rw [frame, cell]; exact inputMem_head _ 1 0
  · show ¬ InFlight ((u.history ++ [_]).filterMap Occurrence.event?) peerHead
    rw [vtrace]
    exact free_append sfree _ (half_no_initiate _ _ _) peerHead

/-! ### Round 3, steps 2.2–2.4: warp 4 from the second barrier to the named arrival

Executable certificates on the generated programs, with the mirror walk
(budget 1, so they hold for every launch fuel at least 1). Each walk runs on
the memory at its turn:
* the elected sender's walk to its wait on the memory after senders 1..31
  (`chain p wp M0 31`), then, after the wait, its walk to the second `T.sync_warp`;
* each sender's cursor after the second acquire is `afterSecond`;
* the 32 walks from there to `T.sync_threads(responsible_rank,
  num_threads_per_rank)` run in the order 0, 1, ..., 31 (`namedChain`), each on
  the memory the earlier ones left. They read `is_token_in_rank[0, 1]`, which
  is the fixture's `false` (nothing on the path writes it), take the
  eliminated `continue` arm and leave the chunk loop. -/
private def waitTgt (s : Statement) (f : Expr.Frame) : Bool :=
  match s with
  | .invoke fn args => fn == `T.wait_ge && isHeadArgs args && waitReady f
  | _ => Bool.false

private def sync2Tgt (s : Statement) (f : Expr.Frame) : Bool :=
  match s with
  | .invoke fn [] => fn == `T.sync_warp && syncReady f
  | _ => Bool.false

private def namedReady (f : Expr.Frame) : Bool :=
  intAt f `responsible_rank == some 1 && intAt f `num_threads_per_rank == some 96 &&
  (match SyncCut.threadsOf f.names with | .ok 768 => Bool.true | _ => Bool.false) &&
  (match NamedSyncCut.phaseOf 1 f.names with | .ok 0 => Bool.true | _ => Bool.false)

private def namedTgt (s : Statement) (f : Expr.Frame) : Bool :=
  match s with
  | .invoke fn [.pos (.ident a), .pos (.ident b)] =>
    fn == `T.sync_threads && a == `responsible_rank && b == `num_threads_per_rank && namedReady f
  | _ => Bool.false


/-- Sender `tx` (not elected): its cursor after the second acquire, from its
walk on `m` to the second `T.sync_warp`. -/
private def post2Of (p : Program) (tx : Nat) (m : DistState) : Option (Worker × Scale.Cursor) :=
  match postOf p tx with
  | some (ctx, c) =>
    match mirror ctx sync2Tgt 1 (c.frame m) c.todo with
    | some (f, x :: r) => if sync2Tgt x f then some (ctx, afterSecond f r) else none
    | _ => none
  | none => none

/-- The elected sender: its walk to the wait on `chain p wp M0 31`, then after the
wait its walk to the second `T.sync_warp`; the cursor after the second acquire
and the memory then. -/
private def elected2Of (p : Program) (wp : Nat) (M0 : DistState) : Option (Worker × Scale.Cursor × DistState) :=
  match postOf p (32 * wp + 0), chain p wp M0 31 with
  | some (ctx, c), some m =>
    match mirror ctx waitTgt 1 (c.frame m) c.todo with
    | some (u, y :: r) =>
      let q := Cursor.start u r [`channel_head_idx]
      match mirror ctx sync2Tgt 1 (q.frame u.memory) q.todo with
      | some (f, x :: r') => if waitTgt y u && sync2Tgt x f then some (ctx, afterSecond f r', f.memory) else none
      | _ => none
    | _ => none
  | _, _ => none

/-- One walk from a cursor after the second acquire to the named arrival. -/
private def namedStep (ctx : Worker) (q : Scale.Cursor) (m : DistState) : Option DistState :=
  if Expr.homeB (fun _ => Bool.false) ctx.agent q.names then
    match mirror ctx namedTgt 1 (q.frame m) q.todo with
    | some (f, x :: _) => if namedTgt x f then some f.memory else none
    | _ => none
  else none

/-- The cursor of sender `i` after the second acquire. -/
private def second (p : Program) (wp : Nat) (M0 : DistState) (i : Nat) : Option (Worker × Scale.Cursor) :=
  if i = 0 then (elected2Of p wp M0).map fun x => (x.1, x.2.1)
  else (chain p wp M0 (i - 1)).bind (post2Of p (32 * wp + i))

/-- The memory after the named-arrival walks of senders 0 to `n - 1`, in order. -/
private def namedChain (p : Program) (wp : Nat) (M0 : DistState) : Nat → Option DistState
  | 0 => (elected2Of p wp M0).map (·.2.2)
  | n + 1 => (namedChain p wp M0 n).bind fun m => (second p wp M0 n).bind fun x => namedStep x.1 x.2 m

private def namedCheck (p : Program) (wp : Nat) (M0 : DistState) : Bool := (namedChain p wp M0 32).isSome

#guard namedCheck k25Norm 4 (inputMem Bool.false)
#guard namedCheck k26Norm 4 (inputMem Bool.false)

private theorem sync2Tgt_spec {s : Statement} {f : Expr.Frame} (h : sync2Tgt s f = Bool.true) :
    s = syncWarpStmt ∧ syncReady f = Bool.true := by
  unfold sync2Tgt at h
  split at h
  · simp only [Bool.and_eq_true, beq_iff_eq] at h
    obtain ⟨rfl, h⟩ := h
    exact ⟨rfl, h⟩
  · cases h

private theorem namedTgt_spec {s : Statement} {f : Expr.Frame} (h : namedTgt s f = Bool.true) :
    s = k2526NamedStmt ∧ namedReady f = Bool.true := by
  unfold namedTgt at h
  split at h
  · simp only [Bool.and_eq_true, beq_iff_eq] at h
    obtain ⟨⟨⟨rfl, rfl⟩, rfl⟩, h⟩ := h
    exact ⟨rfl, h⟩
  · cases h

private theorem waitTgt_spec {s : Statement} {f : Expr.Frame} (h : waitTgt s f = Bool.true) :
    s = .invoke `T.wait_ge headArgs ∧ waitReady f = Bool.true := by
  unfold waitTgt at h
  split at h
  · simp only [Bool.and_eq_true, beq_iff_eq] at h
    obtain ⟨⟨rfl, ha⟩, hw⟩ := h
    exact ⟨by rw [isHeadArgs_eq ha], hw⟩
  · cases h

/-- The walk of a program cursor touches only cells accessible without the symmetric heap. -/
private theorem walkPhase_home (slot : UnifiedLaunch.CutSlot) (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (fuel : Nat) (c : Scale.Cursor)
    (lib : Ops.Library) (hk : ContractsHome (fun _ => Bool.false) ctx lib) (ha : AllocsScoped ctx) :
    WalkHome (fun _ => Bool.false) ctx.agent (walkWithPhase slot ctx layout fuel c lib) :=
  WalkHome.seq (LocalWord.writeback_home _ _)
    (CursorWhile.walkL_home ctx c.signals (checkWithPhase slot ctx layout c) _
      (hk := hk) (ha := ha) fuel none none
      (fun _ h => by cases h) (fun _ h => by cases h) c.todo [] _ (WalkHome.leaf _ _))

/-- The named arrival `T.sync_threads(responsible_rank, num_threads_per_rank)` at id 1
with 96 participants, under the named-barrier slot. -/
private theorem named_cut (rd : TileLangNamedBarrier.NamedBarrierReading) (named : List Nat)
    (h1 : 1 ∈ named) (ctx : Worker) (layout : Addr → Option Frontend.SignalRegion.Reading)
    (p : Scale.Cursor) (hp : p.terminal = none) (hs : p.signals = [`channel_head_idx]) {tx : Nat}
    (ha : ctx.agent = .thread cta0 wp tx) (f : Expr.Frame) (r : List Statement)
    (hr : namedReady f = Bool.true) :
    cutInWithPhase (namedBarrierSlot rd named) ctx layout (Nested.resume p (k2526NamedStmt :: r)) f =
      .ok (.emitGroup ⟨.thread cta0 wp tx, NamedSyncCut.half named cta0 768 1 96 0, .noValue⟩ []
        (fun _ => .ok ((Cursor.start f r [`channel_head_idx]).namedBarrierNext k2526NamedStmt 1 0))) := by
  have hsite : Cursor.site p.signals k2526NamedStmt = Bool.true := by rw [hs]; decide
  have hunit : Unroll.unitHead? p.signals k2526NamedStmt = none := Unroll.unitHead_site hsite
  unfold namedReady at hr
  simp only [Bool.and_eq_true, beq_iff_eq] at hr
  obtain ⟨⟨⟨hid, hcnt⟩, hth⟩, hph⟩ := hr
  have hth' : SyncCut.threadsOf f.names = .ok 768 := by split at hth <;> first | assumption | cases hth
  have hph' : NamedSyncCut.phaseOf 1 f.names = .ok 0 := by split at hph <;> first | assumption | cases hph
  have look (n : Name) (i : Int) (h : intAt f n = some i) :
      (Cursor.start f r [`channel_head_idx]).names.lookup n = some (.integer i) := by
    simp only [intAt, Cursor.start] at h ⊢
    split at h
    · rename_i j hj; cases h; exact hj
    · cases h
  rw [cutInWithPhase]
  simp only [Nested.resume, hp]
  split
  · rename_i _ _ _ _ _ hu
    rw [hunit] at hu
    cases hu
  · simp only [UnifiedLaunch.cutAfterWith, Cursor.rest]
    have hdrop : (k2526NamedStmt :: r).dropWhile (fun s => !Cursor.site p.signals s) = k2526NamedStmt :: r := by
      simp [hsite]
    rw [hdrop, hs]
    dsimp only [k2526NamedStmt]
    rw [UnifiedLaunch.resolveCut_named_slot _ rfl, ha]
    exact Cursor.resolveNamedBarrier_thread
      (idExpr := .ident `responsible_rank) (countExpr := .ident `num_threads_per_rank)
      (id := 1) (count := 96) (threads := 768) (k := 0)
      rfl (by decide) (by decide)
      (by simp [Expr.eval, Cursor.frame, look _ _ hid, pure, Except.pure])
      (by simp [Expr.eval, Cursor.frame, look _ _ hcnt, pure, Except.pure])
      h1 (by decide) (by decide) hth' hph'

/-- The elected sender's wait on peer 1's head word fires once the word's count is 0. -/
private theorem head_wait_fires (l : Launch SenderPC) (s : Config SenderPC) (md : VeriTile.Dist.Mode)
    (q : Scale.Cursor) (hsym : l.symm ⟨"channel_head_idx"⟩ = Bool.true) (empty : s.pending = [])
    (pc : s.pc (sender wp 0) = some (.waiting
      ⟨sender wp 0, .wait (.word peerHead) (Comm.Relation.cmp .ge) 0 md, .noValue⟩ [] (fun _ => .ok q)))
    (cnt : s.toMachine.count? l.initialCount (.word peerHead) = some 0)
    (free : ¬ InFlight s.trace peerHead) :
    ∃ t, step l s (.agent (sender wp 0)) t ∧
      t.trace = s.trace ++ [(sender wp 0, .wait (.word peerHead) (Comm.Relation.cmp .ge) 0 md)] ∧
      t.mem = s.mem ∧ t.pending = [] ∧
      t.pc = Function.update s.pc (sender wp 0) (some (.ready (.ok q))) := by
  let e : Emission := ⟨sender wp 0, .wait (.word peerHead) (Comm.Relation.cmp .ge) 0 md, .noValue⟩
  have ret : FireGroup l (sender wp 0) s.toMachine [e]
      { s.toMachine with history := s.history ++ [.issued (sender wp 0) e] } [some (.of .nat 0)] := by
    refine FireGroup.cons ?_ ?_ ?_ ?_ (FireGroup.nil _)
    · simp only [e, Event.AccessibleBy, Event.accesses, List.mem_singleton, Prod.mk.injEq]
      rintro _ _ _ ⟨rfl, rfl, rfl⟩
      simp [AccessibleAt, Accessible, peerHead, hsym]
    · intro _ b _ hm
      simp only [e, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hm
      rw [hm.2.1]; exact free
    · rintro (⟨old, hold, _⟩ | ⟨⟨_, _, he⟩, _⟩)
      · rw [empty] at hold; cases hold
      · simp [e] at he
    · exact Fire.wait (l := l) (s := s.toMachine) (sender wp 0) (.word peerHead) (Comm.Relation.cmp .ge) 0 md 0
        cnt (by simp [Comm.Relation.cmp, Cmp.holds])
  refine ⟨_, step.fire pc (fun x hx => by
      simp only [List.mem_singleton] at hx; subst x
      change (sender wp 0).within (sender wp 0); simp [sender, Agent.within])
    ret, ?_, rfl, empty, rfl⟩
  simp [Machine.trace, Occurrence.event?, e]

/-- A named-barrier release half fires at once. -/
private theorem named_bump_fires (l : Launch SenderPC) (named : List Nat) (s : Config SenderPC) (i : Nat)
    (empty : s.pending = []) {k : List (Option VeriTile.Triton.MemCell) → SenderPC}
    (pc : s.pc (sender wp i) = some (.waiting ⟨sender wp i, NamedSyncCut.half named cta0 768 1 96 0, .noValue⟩ [] k)) :
    ∃ t, step l s (.agent (sender wp i)) t ∧
      t.trace = s.trace ++ [(sender wp i, NamedSyncCut.half named cta0 768 1 96 0)] ∧
      t.mem = s.mem ∧ t.pending = [] ∧
      t.pc = Function.update s.pc (sender wp i) (some (.ready (k [none]))) := by
  have hh : NamedSyncCut.half named cta0 768 1 96 0 =
      .bump ⟨NamedSyncCut.phaseObject named cta0 768 1, .add, 1, .atomic .cta .release⟩ := by
    simp [NamedSyncCut.half]
  have ho : NamedSyncCut.phaseObject named cta0 768 1 = .phase cta0 1 := by
    simp [NamedSyncCut.phaseObject, TileLangNamedBarrier.namedPhaseObject]
  rw [hh, ho] at pc ⊢
  let e : Emission := ⟨sender wp i, .bump ⟨.phase cta0 1, .add, 1, .atomic .cta .release⟩, .noValue⟩
  have fire : FireGroup l (sender wp i) s.toMachine [e]
      ⟨s.mem, s.history ++ [.issued (sender wp i) e], []⟩ [none] := by
    refine FireGroup.cons ?_ ?_ ?_ ?_ (FireGroup.nil _)
    · intro _ _ _ hm; simp [e, Event.accesses, Bump.accesses] at hm
    · intro _ _ _ hm; simp [e, Event.accesses, Bump.accesses] at hm
    · rintro (⟨old, hold, _⟩ | ⟨⟨_, _, he⟩, _⟩)
      · rw [empty] at hold; cases hold
      · simp [e] at he
    · rw [← empty]
      exact Fire.bump (l := l) (s := s.toMachine) (sender wp i)
        ⟨.phase cta0 1, .add, 1, .atomic .cta .release⟩
        (Counter.value l.initialCount s.trace (.phase cta0 1)) (fun _ => rfl)
  refine ⟨_, step.fire pc (fun x hx => by
      simp only [List.mem_singleton] at hx; subst x
      change (sender wp i).within (sender wp i); simp [sender, Agent.within])
    fire, ?_, rfl, rfl, rfl⟩
  simp [Machine.trace, Occurrence.event?, e]

private noncomputable abbrev libOf (p : Program) (wp i : Nat) (plan : Ops.FillPlan) : Ops.Library :=
  Ops.threadLibraryAt (senderInput p (32 * wp + i)).worker.mode (senderInput p (32 * wp + i)).worker.support
    (senderInput p (32 * wp + i)).worker.rounding plan

/-- A named participant whose program is `programWithPhase … ctx` (as `post_prog` gives). -/
private def ProgAt (p : Program) (wp i fuel : Nat) (plan : Ops.FillPlan) (env : Launch Unit)
    (slot : UnifiedLaunch.CutSlot) (ctx : Worker) : Prop :=
  (exchange Bool.true p fuel plan env slot (senderWarp p)).program (sender wp i) =
    programWithPhase slot ctx (senderInput p (32 * wp + i)).signalRegion fuel (libOf p wp i plan) ∧
  ctx.agent = sender wp i ∧ AllocsScoped ctx

/-- A sender ready at cursor `c` whose mirror walk on `M` reaches the second
`T.sync_warp`: the segment runs, the second release fires, and the sender
waits on the second acquire at `afterSecond`. -/
private theorem sync2_turn (p : Program) (i fuel : Nat) (hf : 0 < fuel) (plan : Ops.FillPlan)
    (env : Launch Unit) (slot : UnifiedLaunch.CutSlot) (ctx : Worker) (c : Scale.Cursor)
    (hn : c.pending = none) (ht : c.terminal = none) (hs : c.signals = [`channel_head_idx])
    (prog : (exchange Bool.true p fuel plan env slot (senderWarp p)).program (sender wp i) =
      programWithPhase slot ctx (senderInput p (32 * wp + i)).signalRegion fuel (libOf p wp i plan))
    (ha : ctx.agent = sender wp i) (hk : ContractsSoundAt ctx (libOf p wp i plan)) (hal : AllocsScoped ctx)
    (hH0 : Expr.Home (fun _ => Bool.false) ctx.agent c.names)
    (M : DistState) (f : Expr.Frame) (x : Statement) (r : List Statement)
    (hm : mirror ctx sync2Tgt 1 (c.frame M) c.todo = some (f, x :: r)) (hx : sync2Tgt x f = Bool.true)
    (s : Config SenderPC) (pc : s.pc (sender wp i) = some (.ready (.ok c))) (hmem : s.mem = M)
    (hemp : s.pending = []) (free : ∀ b, ¬ InFlight s.trace b) :
    let l := exchange Bool.true p fuel plan env slot (senderWarp p)
    ∃ t, Run l s [.agent (sender wp i), .agent (sender wp i), .agent (sender wp i)] t ∧
      t.mem = f.memory ∧ f.memory.cell peerHead = M.cell peerHead ∧ t.pending = [] ∧
      t.trace = s.trace ++ [(sender wp i, WarpSyncCut.half slot.named cta0 wp 2)] ∧
      t.pc (sender wp i) = some (.waiting ⟨sender wp i, WarpSyncCut.half slot.named cta0 wp 3, .noValue⟩ []
        (fun _ => .ok (afterSecond f r))) ∧
      (∀ b, b ≠ sender wp i → t.pc b = s.pc b) := by
  intro l
  obtain ⟨rfl, hr⟩ := sync2Tgt_spec hx
  obtain ⟨h1, h2⟩ := syncReady_spec hr
  have ha' : ctx.agent = .thread cta0 wp (32 * wp + i) := ha
  let layout := (senderInput p (32 * wp + i)).signalRegion
  let lib := libOf p wp i plan
  have walk : (walkWithPhase slot ctx layout fuel c lib).run (c.frame M) = .ok (f, syncWarpStmt :: r) :=
    mirror_run slot ctx layout fuel c lib hn hs sync2Tgt
      (fun s g r' h => by
        obtain ⟨rfl, hr'⟩ := sync2Tgt_spec h
        obtain ⟨g1, g2⟩ := syncReady_spec hr'
        simp [checkWithPhase, sync_cut slot ctx layout c ha' ht g r' g1 g2])
      1 hf M f _ hm
  have hH : Expr.Home (fun _ => Bool.false) ctx.agent (c.frame M).names := hH0
  have wh := walkPhase_home slot ctx layout fuel c lib (threadLibraryAt_contractsHome _ ctx _ _ _ plan) hal
  let seg := (programWithPhase slot ctx layout fuel lib).segment (.ok c)
  have acc : ∀ b ∈ seg.reads M ∪ seg.writes M, AccessibleAt (fun _ => Bool.false) ctx.agent b := by
    intro b hb
    change b ∈ (walkWithPhase slot ctx layout fuel c lib).reads (c.frame M) ∪
      (walkWithPhase slot ctx layout fuel c lib).writes (c.frame M) at hb
    rcases hb with hb | hb
    · exact wh.reads _ hH b hb
    · exact wh.writes _ hH b hb
  have hsc : Expr.Scoped ctx.agent c.names := fun n r hm =>
    (ViewName.visible_iff_accessible _ _).2 (hH n r hm).1
  have fp := programWithPhase_sound (slot := slot) hk hal layout fuel (.ok c)
    (fun p hp => by cases hp; exact hsc)
  have remote : ¬ AccessibleAt (fun _ => Bool.false) ctx.agent peerHead :=
    not_accessibleAt_of_remote_not_symm (r := 1) rfl (by rw [ha]; show (1 : Nat) ≠ 0; decide) rfl
  have srun := programWithPhase_segment_run_of_walk (σ := M) walk
  have frame : f.memory.cell peerHead = M.cell peerHead :=
    fp.frame _ _ srun peerHead (fun hw => remote (acc _ (.inr hw)))
  let cont := (Cursor.start f r [`channel_head_idx]).warpBarrierNext syncWarpStmt 2
  have nx : (programWithPhase slot ctx layout fuel lib).next (.ok c) M =
      .emitGroup ⟨sender wp i, WarpSyncCut.half slot.named cta0 wp 2, .noValue⟩ [] (fun _ => .ok cont) := by
    show ((walkWithPhase slot ctx layout fuel c lib).run (c.frame M) >>= fun fr =>
      cutInWithPhase slot ctx layout (Nested.resume c fr.2) fr.1).toOption.getD .finish = _
    rw [walk]
    simp only [bind, Except.bind, sync_cut slot ctx layout c ha' ht f r h1 h2, Except.toOption,
      Option.getD_some, hs]
    rfl
  have st2 := step.segment (l := l) (s := s) (a := sender wp i) (pc := .ok c) pc rfl
    (by rw [prog]; exact ha)
    (fun b hb => ⟨ha ▸ acc_lift (acc b (by rw [prog, hmem] at hb; exact hb)), free b⟩)
    (by rw [prog, hmem]; exact srun)
  let t2 : Config SenderPC := { s with
    mem := f.memory
    history := s.history ++ [.segment (sender wp i) (((l.program (sender wp i)).segment (.ok c)).reads s.mem)
      (((l.program (sender wp i)).segment (.ok c)).writes s.mem)]
    pc := Function.update s.pc (sender wp i) (((l.program (sender wp i)).next (.ok c) s.mem).cursor) }
  have pc2 : t2.pc (sender wp i) =
      some (.waiting ⟨sender wp i, WarpSyncCut.half slot.named cta0 wp 2, .noValue⟩ [] (fun _ => .ok cont)) := by
    show Function.update s.pc (sender wp i) _ (sender wp i) = _
    rw [Function.update_self, prog, hmem, nx]; rfl
  have tr2 : t2.trace = s.trace := by
    show (s.history ++ [_]).filterMap Occurrence.event? = s.history.filterMap Occurrence.event?
    simp [Occurrence.event?]
  obtain ⟨t3, st3, tr3, mem3, emp3, pc3⟩ := bump_fires l slot.named t2 i 2 rfl hemp pc2
  have pc3' : t3.pc (sender wp i) = some (.ready (.ok cont)) := by rw [pc3, Function.update_self]
  have res : (Cursor.start (cont.frame t3.mem) r [`channel_head_idx]).resolveWarpBarrier slot.named
      syncWarpStmt ctx.agent =
      .ok (.emitGroup ⟨sender wp i, WarpSyncCut.half slot.named cta0 wp 3, .noValue⟩ []
        fun _ => .ok ((Cursor.start (cont.frame t3.mem) r [`channel_head_idx]).warpBarrierNext syncWarpStmt 3)) := by
    rw [ha']
    exact Cursor.resolveWarpBarrier_spec _ _ _ (threads := 768) h1 (by rfl) (by decide) wp_lt
  have nx' : (l.program (sender wp i)).next (.ok cont) t3.mem =
      .emitGroup ⟨sender wp i, WarpSyncCut.half slot.named cta0 wp 3, .noValue⟩ []
        (fun _ => .ok ((Cursor.start (cont.frame t3.mem) r [`channel_head_idx]).warpBarrierNext syncWarpStmt 3)) := by
    rw [prog]
    exact programWithPhase_next_sync_warp (ss := r) rfl rfl rfl res
  have empty := programWithPhase_segment_sync_warp_empty (slot := slot) (layout := layout) (fuel := fuel)
    (lib := lib) (p := cont) (ss := r) (σ := t3.mem) rfl rfl rfl res
  have st4 := step.segment (l := l) (s := t3) (a := sender wp i) (pc := .ok cont) pc3' rfl
    (by rw [prog]; exact ha)
    (fun b hb => by rw [prog, empty.2.1, empty.2.2] at hb; simp at hb) (by rw [prog]; exact empty.1)
  refine ⟨_, .cons st2 (.cons st3 (.cons st4 (.nil _))), ?_, frame, emp3, ?_, ?_, ?_⟩
  · show t3.mem = f.memory
    rw [mem3]
  · show (t3.history ++ [_]).filterMap Occurrence.event? = _
    simp only [List.filterMap_append, Occurrence.event?, List.filterMap_cons_none, List.filterMap_nil,
      List.append_nil]
    change t3.trace = _
    rw [tr3, tr2]
  · show Function.update t3.pc (sender wp i) _ (sender wp i) = _
    rw [Function.update_self, nx', mem3]
    rfl
  · intro b hb
    show Function.update t3.pc (sender wp i) _ b = _
    rw [Function.update_of_ne hb, pc3, Function.update_of_ne hb]
    show Function.update s.pc (sender wp i) _ b = _
    rw [Function.update_of_ne hb]

/-- A sender waiting on the second acquire at cursor `q`: the acquire fires, its
walk on `M` runs to the named barrier, and its named arrival fires. -/
private theorem named_turn (p : Program) (i fuel : Nat) (hf : 0 < fuel) (plan : Ops.FillPlan)
    (env : Launch Unit) (rd : TileLangNamedBarrier.NamedBarrierReading) (named : List Nat) (h1 : 1 ∈ named)
    (ctx : Worker) (q : Scale.Cursor)
    (hn : q.pending = none) (ht : q.terminal = none) (hs : q.signals = [`channel_head_idx])
    (prog : (exchange Bool.true p fuel plan env (namedBarrierSlot rd named) (senderWarp p)).program (sender wp i) =
      programWithPhase (namedBarrierSlot rd named) ctx (senderInput p (32 * wp + i)).signalRegion fuel (libOf p wp i plan))
    (ha : ctx.agent = sender wp i) (hal : AllocsScoped ctx)
    (M M' : DistState) (hstep : namedStep ctx q M = some M')
    (s : Config SenderPC)
    (pc : s.pc (sender wp i) = some (.waiting ⟨sender wp i, WarpSyncCut.half named cta0 wp 3, .noValue⟩ []
      (fun _ => .ok q)))
    (hmem : s.mem = M) (hemp : s.pending = []) (free : ∀ b, ¬ InFlight s.trace b)
    (count : (3 / 2 + 1) * WarpSyncCut.width ≤ Counter.value
      (exchange Bool.true p fuel plan env (namedBarrierSlot rd named) (senderWarp p)).initialCount s.trace
      (WarpSyncCut.phaseObject named cta0 wp)) :
    let l := exchange Bool.true p fuel plan env (namedBarrierSlot rd named) (senderWarp p)
    ∃ t, Run l s [.agent (sender wp i), .agent (sender wp i), .agent (sender wp i)] t ∧
      t.mem = M' ∧ t.pending = [] ∧
      t.trace = s.trace ++ [(sender wp i, WarpSyncCut.half named cta0 wp 3),
        (sender wp i, NamedSyncCut.half named cta0 768 1 96 0)] ∧
      (∃ f r, namedReady f = Bool.true ∧ t.pc (sender wp i) = some (.ready (.ok
        ((Cursor.start f r [`channel_head_idx]).namedBarrierNext k2526NamedStmt 1 0)))) ∧
      (∀ b, b ≠ sender wp i → t.pc b = s.pc b) := by
  intro l
  let slot := namedBarrierSlot rd named
  unfold namedStep at hstep
  split at hstep
  swap
  · cases hstep
  rename_i home
  split at hstep
  · rename_i f x rest hm
    split at hstep
    swap
    · cases hstep
    rename_i hx
    simp only [Option.some.injEq] at hstep
    subst hstep
    obtain ⟨rfl, hr⟩ := namedTgt_spec hx
    have ha' : ctx.agent = .thread cta0 wp (32 * wp + i) := ha
    let layout := (senderInput p (32 * wp + i)).signalRegion
    let lib := libOf p wp i plan
    obtain ⟨t1, st1, tr1, mem1, emp1, pc1⟩ := wait_fires l named s i 3 rfl hemp pc count
    have walk : (walkWithPhase slot ctx layout fuel q lib).run (q.frame M) = .ok (f, k2526NamedStmt :: rest) :=
      mirror_run slot ctx layout fuel q lib hn hs namedTgt
        (fun s g r' h => by
          obtain ⟨rfl, hr'⟩ := namedTgt_spec h
          simp [checkWithPhase, slot, named_cut rd named h1 ctx layout q ht hs ha' g r' hr'])
        1 hf M f _ hm
    have hH : Expr.Home (fun _ => Bool.false) ctx.agent (q.frame M).names := Expr.home_of_homeB home
    have wh := walkPhase_home slot ctx layout fuel q lib (threadLibraryAt_contractsHome _ ctx _ _ _ plan) hal
    have acc : ∀ b ∈ ((programWithPhase slot ctx layout fuel lib).segment (.ok q)).reads M ∪
        ((programWithPhase slot ctx layout fuel lib).segment (.ok q)).writes M,
        AccessibleAt (fun _ => Bool.false) ctx.agent b := by
      intro b hb
      change b ∈ (walkWithPhase slot ctx layout fuel q lib).reads (q.frame M) ∪
        (walkWithPhase slot ctx layout fuel q lib).writes (q.frame M) at hb
      rcases hb with hb | hb
      · exact wh.reads _ hH b hb
      · exact wh.writes _ hH b hb
    have srun := programWithPhase_segment_run_of_walk (σ := M) walk
    have nx : (programWithPhase slot ctx layout fuel lib).next (.ok q) M =
        .emitGroup ⟨sender wp i, NamedSyncCut.half named cta0 768 1 96 0, .noValue⟩ []
          (fun _ => .ok ((Cursor.start f rest [`channel_head_idx]).namedBarrierNext k2526NamedStmt 1 0)) := by
      show ((walkWithPhase slot ctx layout fuel q lib).run (q.frame M) >>= fun fr =>
        cutInWithPhase slot ctx layout (Nested.resume q fr.2) fr.1).toOption.getD .finish = _
      rw [walk]
      simp only [bind, Except.bind, slot, named_cut rd named h1 ctx layout q ht hs ha' f rest hr,
        Except.toOption, Option.getD_some]
      rfl
    have pc1' : t1.pc (sender wp i) = some (.ready (.ok q)) := by rw [pc1, Function.update_self]
    have st2 := step.segment (l := l) (s := t1) (a := sender wp i) (pc := .ok q) pc1' rfl
      (by rw [prog]; exact ha)
      (fun b hb => ⟨ha ▸ acc_lift (acc b (by rw [prog, mem1, hmem] at hb; exact hb)),
        by rw [tr1]; exact free_append free _ (half_no_initiate _ _ _) b⟩)
      (by rw [prog, mem1, hmem]; exact srun)
    let t2 : Config SenderPC := { t1 with
      mem := f.memory
      history := t1.history ++ [.segment (sender wp i) (((l.program (sender wp i)).segment (.ok q)).reads t1.mem)
        (((l.program (sender wp i)).segment (.ok q)).writes t1.mem)]
      pc := Function.update t1.pc (sender wp i) (((l.program (sender wp i)).next (.ok q) t1.mem).cursor) }
    have pc2 : t2.pc (sender wp i) =
        some (.waiting ⟨sender wp i, NamedSyncCut.half named cta0 768 1 96 0, .noValue⟩ []
          (fun _ => .ok ((Cursor.start f rest [`channel_head_idx]).namedBarrierNext k2526NamedStmt 1 0))) := by
      show Function.update t1.pc (sender wp i) _ (sender wp i) = _
      rw [Function.update_self, prog, mem1, hmem, nx]; rfl
    have tr2 : t2.trace = t1.trace := by
      show (t1.history ++ [_]).filterMap Occurrence.event? = t1.history.filterMap Occurrence.event?
      simp [Occurrence.event?]
    obtain ⟨t3, st3, tr3, mem3, emp3, pc3⟩ := named_bump_fires l named t2 i emp1 pc2
    refine ⟨t3, .cons st1 (.cons st2 (.cons st3 (.nil _))), mem3, emp3, ?_, ⟨f, rest, hr, ?_⟩, ?_⟩
    · rw [tr3, tr2, tr1]; simp
    · rw [pc3, Function.update_self]
    · intro b hb
      rw [pc3, Function.update_of_ne hb]
      show Function.update t1.pc (sender wp i) _ b = _
      rw [Function.update_of_ne hb, pc1, Function.update_of_ne hb]
  · cases hstep

private def namedTurns (wp : Nat) : Nat → Schedule
  | 0 => []
  | n+1 => namedTurns wp n ++ [.agent (sender wp n), .agent (sender wp n), .agent (sender wp n)]

private def namedTrace (wp : Nat) (named : List Nat) : Nat → Trace
  | 0 => []
  | n+1 => namedTrace wp named n ++
      [(sender wp n, WarpSyncCut.half named cta0 wp 3), (sender wp n, NamedSyncCut.half named cta0 768 1 96 0)]

private theorem named_count_mono {P : Type} (l : Launch P) (named : List Nat) (tr : Trace) (n : Nat) :
    Counter.value l.initialCount tr (WarpSyncCut.phaseObject named cta0 wp) ≤
      Counter.value l.initialCount (tr ++ namedTrace wp named n) (WarpSyncCut.phaseObject named cta0 wp) := by
  induction n with
  | zero => simp [namedTrace]
  | succ n ih =>
    refine ih.trans ?_
    rw [namedTrace, ← List.append_assoc]
    generalize tr ++ namedTrace wp named n = T
    simp only [Counter.value, List.foldl_append, List.foldl_cons, List.foldl_nil]
    generalize List.foldl _ _ T = v
    simp only [WarpSyncCut.half, NamedSyncCut.half, Event.bump?]
    simp only [show (3 : Nat) % 2 = 1 from rfl, show (0 : Nat) % 2 = 0 from rfl, one_ne_zero,
      ↓reduceIte]
    first
      | (split_ifs <;> simp [SignalOp.apply])
      | simp [SignalOp.apply]

/-- What sender `i`'s cursor after the second acquire comes from. -/
private theorem second_spec {p : Program} {i : Nat} {ctx : Worker} {q : Scale.Cursor}
    (h : second p wp M0 i = some (ctx, q)) :
    (∃ c, postOf p (32 * wp + i) = some (ctx, c)) ∧ ∃ f r, q = afterSecond f r := by
  unfold second at h
  split at h
  · rename_i hi
    subst hi
    cases he : elected2Of p wp M0 with
    | none => rw [he] at h; cases h
    | some x =>
      rw [he] at h
      simp only [Option.map_some, Option.some.injEq] at h
      unfold elected2Of at he
      split at he
      · split at he
        · dsimp only at he
          split at he
          · split at he
            · cases he
              simp only [Prod.mk.injEq] at h
              obtain ⟨rfl, rfl⟩ := h
              exact ⟨⟨_, by assumption⟩, _, _, rfl⟩
            · cases he
          · cases he
        · cases he
      · cases he
  · cases hm : chain p wp M0 (i - 1) with
    | none => rw [hm] at h; cases h
    | some M =>
      rw [hm, Option.bind_some] at h
      unfold post2Of at h
      split at h
      · split at h
        · split at h
          · simp only [Option.some.injEq, Prod.mk.injEq] at h
            obtain ⟨rfl, rfl⟩ := h
            exact ⟨⟨_, by assumption⟩, _, _, rfl⟩
          · cases h
        · cases h
      · cases h

private theorem namedChain_second (p : Program) (n : Nat) (h : (namedChain p wp M0 (n + 1)).isSome = Bool.true) :
    (namedChain p wp M0 n).isSome = Bool.true ∧ ∃ x M M', second p wp M0 n = some x ∧ namedChain p wp M0 n = some M ∧
      namedStep x.1 x.2 M = some M' ∧ namedChain p wp M0 (n + 1) = some M' := by
  rw [namedChain] at h
  cases hm : namedChain p wp M0 n with
  | none => rw [hm] at h; cases h
  | some M =>
    rw [hm, Option.bind_some] at h
    cases hs : second p wp M0 n with
    | none => rw [hs] at h; cases h
    | some x =>
      rw [hs, Option.bind_some] at h
      obtain ⟨M', hM'⟩ := Option.isSome_iff_exists.mp h
      exact ⟨rfl, x, M, M', rfl, rfl, hM', by rw [namedChain, hm, Option.bind_some, hs, Option.bind_some, hM']⟩

private theorem namedChain_mono (p : Program) (n d : Nat) (h : (namedChain p wp M0 (n + d)).isSome = Bool.true) :
    (namedChain p wp M0 n).isSome = Bool.true := by
  induction d with
  | zero => exact h
  | succ d ih => exact ih (namedChain_second p (n + d) (by rw [← Nat.add_assoc] at h; exact h)).1

private theorem run_named (p : Program) (hn : namedCheck p wp M0 = Bool.true) (fuel : Nat) (hf : 0 < fuel)
    (plan : Ops.FillPlan) (env : Launch Unit) (rd : TileLangNamedBarrier.NamedBarrierReading)
    (named : List Nat) (h1 : 1 ∈ named) (w₀ : Config SenderPC) (M₀ : DistState)
    (h0 : namedChain p wp M0 0 = some M₀) (m0 : w₀.mem = M₀) (e0 : w₀.pending = [])
    (f0 : ∀ b, ¬ InFlight w₀.trace b)
    (c0 : 64 ≤ Counter.value (exchange Bool.true p fuel plan env (namedBarrierSlot rd named) (senderWarp p)).initialCount
      w₀.trace (WarpSyncCut.phaseObject named cta0 wp))
    (w0 : ∀ i, i < 32 → ∀ ctx q, second p wp M0 i = some (ctx, q) →
      w₀.pc (sender wp i) = some (.waiting ⟨sender wp i, WarpSyncCut.half named cta0 wp 3, .noValue⟩ [] (fun _ => .ok q)))
    (n : Nat) (hn32 : n ≤ 32) :
    let l := exchange Bool.true p fuel plan env (namedBarrierSlot rd named) (senderWarp p)
    ∃ s M, Run l w₀ (namedTurns wp n) s ∧ namedChain p wp M0 n = some M ∧ s.mem = M ∧ s.pending = [] ∧
      s.trace = w₀.trace ++ namedTrace wp named n ∧ (∀ b, ¬ InFlight s.trace b) ∧
      (∀ i, i < n → ∃ ctx f r, ProgAt p wp i fuel plan env (namedBarrierSlot rd named) ctx ∧
        namedReady f = Bool.true ∧ s.pc (sender wp i) = some (.ready (.ok
        ((Cursor.start f r [`channel_head_idx]).namedBarrierNext k2526NamedStmt 1 0)))) ∧
      (∀ i, n ≤ i → s.pc (sender wp i) = w₀.pc (sender wp i)) ∧
      (∀ b, (∀ i, i < 32 → b ≠ sender wp i) → s.pc b = w₀.pc b) := by
  intro l
  induction n with
  | zero => exact ⟨w₀, M₀, .nil _, h0, m0, e0, by simp [namedTrace], f0, fun _ h => by omega, fun _ _ => rfl,
      fun _ _ => rfl⟩
  | succ n ih =>
    obtain ⟨s, M, run, hM, mem, emp, tr, free, done, same, oth⟩ := ih (by omega)
    have hsome := namedChain_mono p (n + 1) (32 - (n + 1))
      (by rw [show n + 1 + (32 - (n + 1)) = 32 by omega]; exact hn)
    obtain ⟨-, ⟨ctx, q⟩, M₁, M', hsec, hM₁, hstep, hM'⟩ := namedChain_second p n hsome
    rw [hM] at hM₁; cases hM₁
    obtain ⟨⟨c, hpo⟩, f, r, rfl⟩ := second_spec hsec
    obtain ⟨prog, ha, -, hal, -⟩ := post_prog p n (by omega) fuel plan env (namedBarrierSlot rd named) hpo
    have pc : s.pc (sender wp n) = some (.waiting ⟨sender wp n, WarpSyncCut.half named cta0 wp 3, .noValue⟩ []
        (fun _ => .ok (afterSecond f r))) := by
      rw [same n le_rfl]; exact w0 n (by omega) ctx _ hsec
    have count : (3 / 2 + 1) * WarpSyncCut.width ≤ Counter.value l.initialCount s.trace
        (WarpSyncCut.phaseObject named cta0 wp) := by
      rw [tr]; exact le_trans (by simpa [WarpSyncCut.width] using c0) (named_count_mono _ _ _ _)
    obtain ⟨t, st, tmem, temp, ttr, tdone, tother⟩ :=
      named_turn p n fuel hf plan env rd named h1 ctx (afterSecond f r) rfl rfl rfl prog ha hal M M' hstep
        s pc mem emp free count
    refine ⟨t, M', join run st, hM', tmem, temp, ?_, ?_, ?_, ?_, ?_⟩
    · rw [ttr, tr, namedTrace, List.append_assoc]
    · rw [ttr]
      intro b
      have g1 := free_append free _ (half_no_initiate (wp := wp) named (sender wp n) 3)
      have g2 := free_append g1 (sender wp n, NamedSyncCut.half named cta0 768 1 96 0)
        (fun t h => by unfold NamedSyncCut.half at h; split at h <;> cases h) b
      simpa using g2
    · intro i hi
      by_cases e : i = n
      · subst e
        obtain ⟨f', r', hr', hpc'⟩ := tdone
        exact ⟨ctx, f', r', ⟨prog, ha, hal⟩, hr', hpc'⟩
      · rw [tother _ (by simp [sender]; omega)]; exact done i (by omega)
    · intro i hi
      rw [tother _ (by simp [sender]; omega)]; exact same i (by omega)
    · intro b hb
      rw [tother _ (hb n (by omega))]; exact oth b hb

/-! ### Warps 3 and 5 up to their first cut (executable only, round 2, step 2.5)

`untilAny` follows the same selected path as `untilWait` and stops at the
first cut site, whatever it is. -/
private def nextAny (ctx : Worker) (k : Nat) (f : Expr.Frame) (s : Statement) (tl : List Statement)
    (go : Nat → Expr.Frame → List Statement → Option (Expr.Frame × Statement)) :
    Option (Expr.Frame × Statement) :=
  if Unroll.stop [`channel_head_idx] s then some (f, s)
  else if CursorWhile.hasStopOrCtrl [`channel_head_idx] [s] then
    match s with
    | .branch c y z =>
      match Expr.eval f c with
      | .ok (.boolean b) =>
        let arm := if b then y else z
        if arm.isEmpty then go k f tl else go k f (arm ++ tl)
      | _ => none
    | .whileLoop c body =>
      match k, Expr.eval f c with
      | k + 1, .ok (.boolean Bool.true) => go k f body
      | _, _ => none
    | _ => none
  else if scalarAssign s then (calcStep ctx f s).toOption.bind (go k · tl) else none

private def untilAny (ctx : Worker) : Nat → Nat → Expr.Frame → List Statement → Option (Expr.Frame × Statement)
  | 0, _, _, _ | _, _, _, [] => none
  | n+1, k, f, s::tl => nextAny ctx k f s tl (untilAny ctx n)

private def firstCut (p : Program) (tx : Nat) : Option (Expr.Frame × Statement) :=
  let a := senderInput p tx
  match prepared p with
  | .error _ => none
  | .ok (allocs, code) =>
    match sharedExchangeStartAt 0 (Nested.entry allocs a) (inputMem Bool.false) code [`channel_head_idx] none with
    | .error _ => none
    | .ok q =>
      let pc := q.bindConsts (bindsOf Bool.true a)
      untilAny (Nested.entry allocs a).worker 40 1 (pc.frame (inputMem Bool.false)) pc.todo

-- Warp 3's elected lane (tx 96, send warp 0) stops first at its peer `T.st` of
-- `channel_start_offset` to rank 1 (DD:59); its other lanes and warp 5 stop at
-- their first `T.sync_warp`. Executable only: the Dist.Run for warps 3 and 5 is
-- the next step.
#guard [k25Norm, k26Norm].all fun p =>
  (match firstCut p 96 with
   | some (f, .invoke fn (.pos (.index n _) :: _)) =>
     fn == `T.st && n == `channel_start_offset && intAt f `responsible_rank == some 1
   | _ => Bool.false) &&
  [97, 127, 160, 161, 191].all fun tx => match firstCut p tx with
    | some (f, s) => s == syncWarpStmt && intAt f `responsible_rank == some 1
    | none => Bool.false

/-- UNSIGNED. The resolved elected wait is a `wait_ge` on peer 1's head word
with threshold 0. It reads only that word, so rank 0 may perform it exactly
when `channel_head_idx` is on the launch's symmetric heap (`l.symm`, which
the launch takes from `env`). -/
theorem exchange_elected_wait_access (symm : VeriTile.Triton.RegionName → Bool) (e : Event)
    (low : Comm.lowerWait .ge "sys" "acquire" {MemCut.args (sender 4 0) peerHead with value := 0} =
      some (.events [e])) :
    (∃ md, e = .wait (.word peerHead) (Comm.Relation.cmp .ge) 0 md) ∧
    (e.AccessibleBy symm (sender 4 0) ↔ symm ⟨"channel_head_idx"⟩ = Bool.true) := by
  rw [Comm.lowerWait_eq (m := .atomic .sys .acquire) rfl] at low
  simp only [Option.some.injEq, Primitive.Instance.events.injEq, List.cons.injEq, and_true] at low
  subst low
  refine ⟨⟨_, rfl⟩, ?_⟩
  simp only [Event.AccessibleBy, Event.accesses, MemCut.args, List.mem_singleton, Prod.mk.injEq]
  constructor
  · intro h
    simpa [AccessibleAt, Accessible, peerHead, sender, cta0, Agent.rankOf] using
      h _ _ _ ⟨rfl, rfl, rfl⟩
  · rintro h _ _ _ ⟨rfl, rfl, rfl⟩
    simp [AccessibleAt, Accessible, peerHead, h]

/-- UNSIGNED. For the elected sender's quoted wait arguments and its
observed bindings, even a valid signal and peer cannot supply missing
world-size metadata. This is a resolver result, not a scheduler fault. -/
theorem exchange_sender_wait_refusal (q : Scale.Cursor) (a : Agent) (layout : Addr → Option Frontend.SignalRegion.Reading)
    (hs : q.signals = [`channel_head_idx])
    (hw : q.names.lookup MemCut.ranksName = none)
    (hp : q.names.lookup `responsible_rank = some (.integer 1))
    (hc : q.names.lookup `responsible_channel = some (.integer 0))
    (hr : q.names.lookup `rank = some (.integer 0))
    (ht : q.names.lookup WaitCut.thresholdName = some (.integer (-250)))
    (hb : q.names.lookup `channel_head_idx = some (.region headRegion)) :
    q.resolveWait a .ge headArgs layout = .error "peer access needs the world size" := by
  have word : wordAt q (.index `channel_head_idx
      [.atIndex (.ident `responsible_channel), .atIndex (.ident `rank)]) =
      .ok {headRegion with axes := []} := by
    simp [wordAt, hs, hb, Params.indicesNames, Params.valueNames,
      Params.attributeBase, Expr.subscripts, Expr.eval, Cursor.frame, hc, hr, bind, Except.bind,
      pure, Except.pure]
    rfl
  have peer : q.peArg (some (.ident `responsible_rank)) = .ok (some 1) := by
    simp [Cursor.peArg, Params.valueNames, Params.attributeBase, Expr.eval, hp, Cursor.frame, pure, Except.pure, bind, Except.bind]
  have threshold : WaitCut.threshold .ge (-250) = .ok (.ge, 0) := by rfl
  have no : MemCut.peer a q.names headRegion.base (some 1) =
      .error "peer access needs the world size" := by
    simp [MemCut.peer, MemCut.ranksOf, hw, bind, Except.bind, pure, Except.pure]
  have strings : ∃ sc sem, WaitCut.strings q.names .ge none none = .ok (sc,sem) := by
    unfold WaitCut.strings
    cases MemCut.sourceOf q.names <;> cases WaitCut.a6 q.names <;> simp
  obtain ⟨sc, sem, hstr⟩ := strings
  simp [Cursor.resolveWait, headArgs, scaleArg?, Params.valueNames, Params.attributeBase, hstr,
    Expr.eval, Cursor.frame, ht, threshold, word, peer, no, bind, Except.bind, pure, Except.pure]
  rfl
private def electedCheck (p : Program) (routed : Bool) : Bool := Id.run do
  let a := senderInput p 128
  let m := inputMem routed
  let .ok (allocs, code) := prepared p | return Bool.false
  let b := Nested.entry allocs a
  let .ok q := sharedExchangeStartAt 0 b m code [`channel_head_idx] none | return Bool.false
  let pc := q.bindConsts a.boundConsts
  let some (g, ls) := toWarp a.threadAgent 16 (pc.frame m) pc.todo [] | return Bool.false
  -- Check the exact diagnostic inputs in both routing controls. Only the
  -- all-false instance has a Dist.Run proof above.
  let start := Cursor.start g ls pc.signals
  let bump := start.warpBarrierNext syncWarpStmt 0
  let next := (Cursor.start (bump.frame g.memory) ls pc.signals).warpBarrierNext syncWarpStmt 1
  let some f := untilHead b.worker 25 (next.frame g.memory) next.todo | return Bool.false
  let some (.region v) := f.names.lookup `channel_head_idx | return Bool.false
  return pc.signals == [`channel_head_idx] && v == headRegion &&
    intAt f `num_ranks == some 8 && intAt f `num_threads_per_rank == some 96 &&
    intAt f `responsible_rank == some 1 && intAt f `responsible_channel == some 0 &&
    intAt f `rank == some 0 && intAt f WaitCut.thresholdName == some (-250) &&
    (f.names.lookup MemCut.ranksName).isNone

#guard electedCheck k25Norm Bool.false && electedCheck k25Norm Bool.true
#guard electedCheck k26Norm Bool.false && electedCheck k26Norm Bool.true

/-! ### The named-barrier count is the program's own (8173291775 (c))

The factory prelude (DD:255–264) computes `num_threads_per_rank = threads // num_ranks`.
`Params.prelude` on the quoted factory with 768 threads and 8 ranks gives 96. The fixture's
capture is that value, and at the elected wait of the `bindLaunchR` run (`checkWait`'s
frame) the binding the named barrier `T.sync_threads(responsible_rank, num_threads_per_rank)`
(`K25.10`/`K26.9`) reads is 96, with id `responsible_rank = 1`. -/
private def factoryCount (p : Program) : Option Int :=
  match p.definition with
  | .factory fn _ _ _ =>
    match Params.prelude [(`threads, .integer 768), (`num_ranks, .integer 8)] (Params.preludeOf fn.body) with
    | .ok (σ, _) => match σ.lookup `num_threads_per_rank with
      | some v => match Params.evalStatic v with
        | .ok (.int n) => some n
        | _ => none
      | none => none
    | .error _ => none
  | _ => none

private def waitFrame (p : Program) : Option Expr.Frame := Id.run do
  let a := senderInput p 128
  let .ok (allocs, code) := prepared p | return none
  let b := Nested.entry allocs a
  let .ok q := sharedExchangeStartAt 0 b (inputMem Bool.false) code [`channel_head_idx] none | return none
  let pc := q.bindConsts (bindsOf Bool.true a)
  let some (g, ls) := toWarp a.threadAgent 16 (pc.frame (inputMem Bool.false)) pc.todo [] | return none
  let r := resumed g ls
  untilWait b.worker 25 1 (r.frame g.memory) r.todo

#guard factoryCount k25P == some 96 && factoryCount k26P == some 96
#guard [k25P, k26P].all fun p =>
  let n := UnifiedLaunch.dropRankTensor p
  (match (senderInput n 128).consts.lookup `num_threads_per_rank with
   | some (.integer c) => some c == factoryCount p
   | _ => Bool.false) &&
  match waitFrame n with
  | some f => intAt f `num_threads_per_rank == factoryCount p && intAt f `responsible_rank == some 1
  | none => Bool.false
-- The named barrier is still ahead of the elected sender in both kernels.
#guard [k25Norm, k26Norm].all fun p => match prepared p with
  | .ok (_, code) => (collectStmts (fun s => s == k2526NamedStmt) code).length > 0
  | .error _ => Bool.false

/-- Sender `i ≥ 1`: the continuation `run_post` records is the cursor `second` computes. -/
private theorem second_post (p : Program) (i : Nat) (hi0 : 0 < i) (hi : i < 32) (fuel : Nat) (hf : 0 < fuel)
    (plan : Ops.FillPlan) (env : Launch Unit) (slot : UnifiedLaunch.CutSlot) (P : Scale.Cursor → Prop)
    {ctx₂ : Worker} {q₂ : Scale.Cursor} (h₂ : second p wp M0 i = some (ctx₂, q₂))
    (conts : ∀ ctx c, postOf p (32 * wp + i) = some (ctx, c) → ∃ M f r, chain p wp M0 (i - 1) = some M ∧
      (walkOf p wp i fuel plan slot ctx c).run (c.frame M) = .ok (f, syncWarpStmt :: r) ∧ P (afterSecond f r)) :
    P q₂ := by
  unfold second at h₂
  rw [if_neg (by omega)] at h₂
  cases hM : chain p wp M0 (i - 1) with
  | none => rw [hM] at h₂; cases h₂
  | some M' =>
    rw [hM, Option.bind_some] at h₂
    unfold post2Of at h₂
    split at h₂
    · rename_i ctx c hpo
      split at h₂
      · rename_i f' x r' hm
        split at h₂
        · simp only [Option.some.injEq, Prod.mk.injEq] at h₂
          obtain ⟨rfl, rfl⟩ := h₂
          obtain ⟨M, f, r, hM2, hw, hP⟩ := conts ctx c hpo
          rw [show M = M' from Option.some.inj (hM2.symm.trans hM)] at hw
          obtain ⟨-, ha, -, -, g, tail, rfl⟩ := post_prog p i hi fuel plan env slot hpo
          have ha' : ctx.agent = .thread cta0 wp (32 * wp + i) := ha
          have hw' := mirror_run slot ctx (senderInput p (32 * wp + i)).signalRegion fuel (resumed g tail)
            (libOf p wp i plan) rfl rfl sync2Tgt
            (fun s g' r'' h => by
              obtain ⟨rfl, hr'⟩ := sync2Tgt_spec h
              obtain ⟨g1, g2⟩ := syncReady_spec hr'
              simp [checkWithPhase, sync_cut slot ctx _ (resumed g tail) ha' rfl g' r'' g1 g2])
            1 hf M' f' _ hm
          have e := hw.symm.trans hw'
          simp only [Except.ok.injEq, Prod.mk.injEq, List.cons.injEq] at e
          obtain ⟨rfl, -, rfl⟩ := e
          exact hP
        · cases h₂
      · cases h₂
    · cases h₂

private def electedTurns (wp : Nat) : Schedule :=
  [.agent (sender wp 0), .agent (sender wp 0), .agent (sender wp 0), .agent (sender wp 0), .agent (sender wp 0),
   .agent (sender wp 0)]

/-- What the lowered elected wait is, for any elected sender. -/
private theorem elected_low (a : Agent) (e : Event)
    (low : Comm.lowerWait .ge "sys" "acquire" {MemCut.args a peerHead with value := 0} = some (.events [e])) :
    ∃ md, e = .wait (.word peerHead) (Comm.Relation.cmp .ge) 0 md := by
  rw [Comm.lowerWait_eq (m := .atomic .sys .acquire) rfl] at low
  simp only [Option.some.injEq, Primitive.Instance.events.injEq, List.cons.injEq, and_true] at low
  subst low
  exact ⟨_, rfl⟩

/-- Rounds 2 and 3 for any sender warp `wp`, from a configuration `s₀` in which
the warp's 32 first arrivals are in the trace and every sender waits on its first
acquire: the post-acquire walks start from `M0`, peer 1's head word reads 0 in `M0`,
and the agents outside the warp are left as they are. -/
private theorem warp_named (p : Program) (hc : postCheck p wp M0 = Bool.true)
    (hn : namedCheck p wp M0 = Bool.true) (fuel : Nat) (hf : 0 < fuel)
    (plan : Ops.FillPlan) (env : Launch Unit) (rd : TileLangNamedBarrier.NamedBarrierReading)
    (named : List Nat) (h1 : 1 ∈ named) (hhead : (M0.cell peerHead).readAs .nat = some 0)
    (s₀ : Config SenderPC) :
    let l := exchange Bool.true p fuel plan env (namedBarrierSlot rd named) (senderWarp p)
    s₀.mem = M0 → s₀.pending = [] → (∀ b, ¬ InFlight s₀.trace b) →
    Counter.value l.initialCount s₀.trace (WarpSyncCut.phaseObject named cta0 wp) = 32 →
    (∀ i, i < 32 → Waits wp p l named s₀ i) →
    ∃ s w md, Run l s₀ (postTurns wp 31 ++ electedTurns wp) s ∧
      s.trace = (s₀.trace ++ postTrace wp named 31) ++
        [(sender wp 0, WarpSyncCut.half named cta0 wp 1),
         (sender wp 0, .wait (.word peerHead) (Comm.Relation.cmp .ge) 0 md),
         (sender wp 0, WarpSyncCut.half named cta0 wp 2)] ∧
      Counter.value l.initialCount s.trace (WarpSyncCut.phaseObject named cta0 wp) = 64 ∧
      Run l s (namedTurns wp 32) w ∧ w.trace = s.trace ++ namedTrace wp named 32 ∧
      namedChain p wp M0 32 = some w.mem ∧ w.pending = [] ∧ (∀ b, ¬ InFlight w.trace b) ∧
      (∀ i, i < 32 → ∃ ctx f r, ProgAt p wp i fuel plan env (namedBarrierSlot rd named) ctx ∧
        namedReady f = Bool.true ∧ w.pc (sender wp i) = some (.ready (.ok
        ((Cursor.start f r [`channel_head_idx]).namedBarrierNext k2526NamedStmt 1 0)))) ∧
      (∀ b, (∀ i, i < 32 → b ≠ sender wp i) → w.pc b = s₀.pc b) := by
  intro l mem0 emp0 free0 cnt0 waits0
  simp only [postCheck, Bool.and_eq_true] at hc
  obtain ⟨hc1, hc2⟩ := hc
  obtain ⟨s, M, run1, hM, smem, cell, semp, str, sfree, -, conts, same, oth1⟩ :=
    run_post p hc1 fuel hf plan env (namedBarrierSlot rd named) s₀ mem0 emp0 cnt0 free0 waits0 31 le_rfl
  have str' : s.trace = s₀.trace ++ postTrace wp named 31 := str
  have count : Counter.value l.initialCount s.trace (WarpSyncCut.phaseObject named cta0 wp) = 63 := by
    rw [str', post_count', cnt0]
  obtain ⟨k, pc0, post0⟩ := waits0 0 (by decide)
  have pc0' : s.pc (sender wp 0) =
      some (.waiting ⟨sender wp 0, WarpSyncCut.half named cta0 wp 1, .noValue⟩ [] k) :=
    (same 0 (.inl rfl)).trans pc0
  obtain ⟨u, st1, utr, umem, uemp, upc⟩ :=
    wait_fires l named s 0 1 rfl semp pc0' (by rw [count]; decide)
  have hc2' := hc2
  unfold lastCheck at hc2
  split at hc2
  swap
  · cases hc2
  rename_i ctx c M' hpo hch
  rw [hM] at hch
  cases hch
  obtain ⟨prog, ha, hk, hal, g, tail, rfl⟩ := post_prog p 0 (by decide) fuel plan env (namedBarrierSlot rd named) hpo
  have kc : k [none] = .ok (resumed g tail) := post0 ctx _ hpo
  have hrk : ctx.agent.rankOf = 0 := by rw [ha]; rfl
  have hl : (senderInput p (32 * wp + 0)).signalRegion peerHead = some .int32 := by
    simp [senderInput, peerHead]
  have hc2w : checkWaitAt ctx M g tail = Bool.true := hc2
  obtain ⟨m, e, srun, frame, acc, low, q, nx, u0, r0, walk0, hmu, hq⟩ :=
    after_acquire_wait (namedBarrierSlot rd named) ctx _ fuel hf _ hk hal hrk hl g tail M hc2w
  have upc' : u.pc (sender wp 0) = some (.ready (.ok (resumed g tail))) := by
    rw [upc, Function.update_self, kc]
  have st2 := step.segment (l := l) (s := u) (a := sender wp 0) (pc := .ok (resumed g tail)) upc' rfl
    (by rw [prog]; exact ha)
    (fun b hb => ⟨ha ▸ acc_lift (acc b (by rw [prog, umem, smem] at hb; exact hb)),
      by rw [utr]; exact free_append sfree _ (half_no_initiate _ _ _) b⟩)
    (by rw [prog, umem, smem]; exact srun)
  obtain ⟨md, rfl⟩ := elected_low _ e low
  -- the configuration after the elected segment
  obtain ⟨v, stv, vmem, vemp, vtr, vpc, vother⟩ : ∃ v, step l u (.agent (sender wp 0)) v ∧ v.mem = m ∧
      v.pending = [] ∧ v.trace = s.trace ++ [(sender wp 0, WarpSyncCut.half named cta0 wp 1)] ∧
      v.pc (sender wp 0) = some (.waiting ⟨sender wp 0, .wait (.word peerHead) (Comm.Relation.cmp .ge) 0 md, .noValue⟩
        [] (fun _ => .ok q)) ∧ (∀ b, b ≠ sender wp 0 → v.pc b = s.pc b) := by
    refine ⟨_, st2, rfl, uemp, ?_, ?_, ?_⟩
    · show (u.history ++ [_]).filterMap Occurrence.event? = _
      rw [List.filterMap_append]
      simp only [Occurrence.event?, List.filterMap_cons_none, List.filterMap_nil, List.append_nil]
      exact utr
    · show Function.update u.pc (sender wp 0) _ (sender wp 0) = _
      rw [Function.update_self, umem, smem, prog, nx, ha]
      rfl
    · intro b hb
      show Function.update u.pc (sender wp 0) _ b = _
      rw [Function.update_of_ne hb, upc, Function.update_of_ne hb]
  have vfree : ∀ b, ¬ InFlight v.trace b := by
    rw [vtr]; exact fun b => free_append sfree _ (half_no_initiate _ _ _) b
  have hsym : l.symm ⟨"channel_head_idx"⟩ = Bool.true := by
    rw [exchange_symm]; simp [senderInput]
  have cnt : v.toMachine.count? l.initialCount (.word peerHead) = some 0 := by
    show (v.mem.cell peerHead).readAs .nat = some 0
    rw [vmem, frame, cell]; exact hhead
  obtain ⟨w1, st3, w1tr, w1mem, w1emp, w1pc⟩ := head_wait_fires l v md q hsym vemp vpc cnt (vfree peerHead)
  -- the mirror walks behind `elected2Of`
  have h0s : (namedChain p wp M0 0).isSome = Bool.true := namedChain_mono p 0 32 (by simpa using hn)
  cases he : elected2Of p wp M0 with
  | none => simp [namedChain, he] at h0s
  | some x0 =>
  have he' := he
  unfold elected2Of at he'
  simp only [hpo, hM] at he'
  split at he'
  swap
  · cases he'
  rename_i u' y r' hm1
  try dsimp only at he'
  split at he'
  swap
  · cases he'
  rename_i f x r'' hm2
  split at he'
  swap
  · cases he'
  rename_i hyx
  simp only [Option.some.injEq] at he'
  subst he'
  simp only [Bool.and_eq_true] at hyx
  obtain ⟨hy, hx⟩ := hyx
  have ha' : ctx.agent = .thread cta0 wp (32 * wp) := ha
  have hw1 := mirror_run (namedBarrierSlot rd named) ctx (senderInput p (32 * wp + 0)).signalRegion fuel
    (resumed g tail) (libOf p wp 0 plan) rfl rfl waitTgt
    (fun s g' r₂ h => by
      obtain ⟨rfl, hw⟩ := waitTgt_spec h
      obtain ⟨e', -, he'⟩ := exchange_sender_wait_resolves g' r₂ ctx.agent hrk _ hl hw
      have hs' : (resumed g tail).signals = [`channel_head_idx] := rfl
      simp only [checkWithPhase, wait_cut _ ctx _ (resumed g tail) rfl g' r₂, hs']
      exact (congrArg (Functor.map fun _ => ()) he').trans rfl)
    1 hf M u' _ hm1
  have eq0 := walk0.symm.trans hw1
  simp only [Except.ok.injEq, Prod.mk.injEq, List.cons.injEq] at eq0
  obtain ⟨rfl, -, rfl⟩ := eq0
  -- the elected sender after its wait: the second barrier
  have hH0 : Expr.Home (fun _ => Bool.false) ctx.agent ((resumed g tail).frame M).names := by
    unfold checkWaitAt at hc2w
    simp only [Bool.and_eq_true] at hc2w
    exact Expr.home_of_homeB hc2w.1
  have wh0 := walkPhase_home (namedBarrierSlot rd named) ctx (senderInput p (32 * wp + 0)).signalRegion fuel
    (resumed g tail) (libOf p wp 0 plan) (threadLibraryAt_contractsHome _ ctx _ _ _ plan) hal
  have hHu : Expr.Home (fun _ => Bool.false) ctx.agent u0.names :=
    wh0.keeps _ u0 hH0 (by show Prod.fst <$> _ = _; rw [walk0]; rfl)
  have w1pc' : w1.pc (sender wp 0) = some (.ready (.ok (Cursor.start u0 r0 [`channel_head_idx]))) := by
    rw [w1pc, Function.update_self, hq]
  obtain ⟨w2, run3, w2mem, -, w2emp, w2tr, w2pc, w2other⟩ :=
    sync2_turn p 0 fuel hf plan env (namedBarrierSlot rd named) ctx (Cursor.start u0 r0 [`channel_head_idx])
      rfl rfl rfl prog ha hk hal hHu u0.memory f x r'' hm2 hx w1 w1pc'
      (by rw [w1mem, vmem, hmu]) w1emp (by rw [w1tr]; exact fun b => free_append vfree _ (fun t h => by cases h) b)
  have w2tr' : w2.trace = (s₀.trace ++ postTrace wp named 31) ++
      [(sender wp 0, WarpSyncCut.half named cta0 wp 1), (sender wp 0, .wait (.word peerHead) (Comm.Relation.cmp .ge) 0 md),
        (sender wp 0, WarpSyncCut.half named cta0 wp 2)] := by
    rw [w2tr, w1tr, vtr, str']; simp; rfl
  have count64 : Counter.value l.initialCount w2.trace (WarpSyncCut.phaseObject named cta0 wp) = 64 := by
    rw [w2tr', Counter.value, List.foldl_append]
    rw [← str']
    unfold Counter.value at count
    rw [count]
    simp [WarpSyncCut.half, Event.bump?, SignalOp.apply]
  have w2free : ∀ b, ¬ InFlight w2.trace b := by
    rw [w2tr, w1tr]
    intro b
    exact free_append (fun b => free_append vfree _ (fun t h => by cases h) b) _ (half_no_initiate _ _ _) b
  have hM0 : namedChain p wp M0 0 = some f.memory := by simp [namedChain, he]
  have w0 : ∀ i, i < 32 → ∀ ctx' q', second p wp M0 i = some (ctx', q') →
      w2.pc (sender wp i) = some (.waiting ⟨sender wp i, WarpSyncCut.half named cta0 wp 3, .noValue⟩ []
        (fun _ => .ok q')) := by
    intro i hi ctx' q' hs
    by_cases i0 : i = 0
    · subst i0
      simp only [second, if_pos, he, Option.map_some, Option.some.injEq, Prod.mk.injEq] at hs
      obtain ⟨-, rfl⟩ := hs
      exact w2pc
    · have hne : sender wp i ≠ sender wp 0 := by simp [sender]; omega
      rw [w2other _ hne, w1pc, Function.update_of_ne hne, vother _ hne]
      exact second_post p i (by omega) hi fuel hf plan env (namedBarrierSlot rd named)
        (fun q => s.pc (sender wp i) = some (.waiting ⟨sender wp i, WarpSyncCut.half named cta0 wp 3, .noValue⟩ []
          (fun _ => .ok q))) hs
        (fun ctx c hpo => by
          obtain ⟨M, f, r, h1, h2, h3⟩ := conts i (by omega) (by omega) ctx c hpo
          exact ⟨M, f, r, h1, h2, h3⟩)
  obtain ⟨w, Mw, runw, hMw, wmem, wemp, wtr, wfree, wdone, -, wsame⟩ :=
    run_named p hn fuel hf plan env rd named h1 w2 f.memory hM0 w2mem w2emp w2free (by rw [count64]) w0 32 le_rfl
  refine ⟨w2, w, md, join run1 (.cons st1 (.cons stv (.cons st3 run3))), w2tr', count64, runw, wtr,
    hMw.trans (congrArg some wmem.symm), wemp, wfree, wdone, ?_⟩
  intro b hb
  have h0 : b ≠ sender wp 0 := hb 0 (by decide)
  rw [wsame b hb, w2other _ h0, w1pc, Function.update_of_ne h0, vother _ h0, oth1 b hb]

/-- UNSIGNED. **K25/K26 round 3, steps 2.2–2.4.** The eight-rank sender fixture,
started by `bindLaunchR`, with the named-barrier slot (`namedBarrierSlot rd named`,
`1 ∈ named`). After the runs of rounds 1 and 2 (`turns 4 32 ++ postTurns 4 31`), the
elected sender 0 takes its first acquire, runs to its elected `T.wait_ge` on peer
1's head word, and the wait fires: the word's counting view is 0 (fixture,
DD:96,205) and the word is on the launch's symmetric heap (the fixture's own
`symmetric`, decision on #2804 round 2). It runs to the second `T.sync_warp`
and fires the 64th arrival. Then each of the 32 senders in the order 0..31
takes the second acquire, walks through the chunk loop (it reads
`is_token_in_rank[0, 1]`, the fixture's `false`, which nothing on the path
writes; takes the eliminated `continue` arm; leaves the loop) to
`T.sync_threads(responsible_rank, num_threads_per_rank)` and fires its named
arrival (id 1, 96 participants). Every walk runs on the memory at its turn,
and every footprint is accessible without the symmetric heap. `postCheck` and
`namedCheck` are executable certificates, checked by `#guard` on both kernels.
Warps 3 and 5 (the other 64 participants) are not run here. -/
theorem exchange_warp4_named_arrivals (p : Program) (h : warpCheck 4 Bool.true p = Bool.true)
    (hc : postCheck p 4 (inputMem Bool.false) = Bool.true) (hn : namedCheck p 4 (inputMem Bool.false) = Bool.true) (fuel : Nat) (hf : 0 < fuel)
    (plan : Ops.FillPlan) (env : Launch Unit) (rd : TileLangNamedBarrier.NamedBarrierReading)
    (named : List Nat) (h1 : 1 ∈ named) :
    let l := exchange Bool.true p fuel plan env (namedBarrierSlot rd named) (senderWarp p)
    l.initialCount (WarpSyncCut.phaseObject named cta0 4) = 0 →
    ∃ s w e, Run l (l.initial (inputMem Bool.false)) ((turns 4 32 ++ postTurns 4 31) ++ electedTurns 4) s ∧
      s.trace = (arrivals 4 named 32 ++ postTrace 4 named 31) ++
        [(sender 4 0, WarpSyncCut.half named cta0 4 1), (sender 4 0, e), (sender 4 0, WarpSyncCut.half named cta0 4 2)] ∧
      (∃ md, e = .wait (.word peerHead) (Comm.Relation.cmp .ge) 0 md) ∧
      Counter.value l.initialCount s.trace (WarpSyncCut.phaseObject named cta0 4) = 64 ∧
      Run l s (namedTurns 4 32) w ∧ w.trace = s.trace ++ namedTrace 4 named 32 ∧
      ∀ i, i < 32 → ∃ f r, w.pc (sender 4 i) = some (.ready (.ok
        ((Cursor.start f r [`channel_head_idx]).namedBarrierNext k2526NamedStmt 1 0))) := by
  intro l zero
  obtain ⟨s₀, run0, mem0, emp0, tr0, waits0, -⟩ :=
    run_senders Bool.true p h fuel (fun _ => hf) plan env (namedBarrierSlot rd named) 32 le_rfl
  simp only [postCheck, Bool.and_eq_true] at hc
  obtain ⟨hc1, hc2⟩ := hc
  obtain ⟨s, M, run1, hM, smem, cell, semp, str, sfree, -, conts, same, -⟩ :=
    run_post p hc1 fuel hf plan env (namedBarrierSlot rd named) s₀ mem0 emp0 (by rw [tr0]; exact phase_count _ _ zero 32)
      (by rw [tr0]; exact no_pending _ _) (fun i hi => (waits0 i hi).waits) 31 le_rfl
  rw [tr0] at str
  have str' : s.trace = arrivals 4 named 32 ++ postTrace 4 named 31 := str
  have count : Counter.value l.initialCount s.trace (WarpSyncCut.phaseObject named cta0 4) = 63 := by
    rw [str', post_count _ _ zero]
  obtain ⟨k, pc0, -, post0⟩ := waits0 0 (by decide)
  have pc0' : s.pc (sender 4 0) =
      some (.waiting ⟨sender 4 0, WarpSyncCut.half named cta0 4 1, .noValue⟩ [] k) :=
    (same 0 (.inl rfl)).trans pc0
  obtain ⟨u, st1, utr, umem, uemp, upc⟩ :=
    wait_fires l named s 0 1 rfl semp pc0' (by rw [count]; decide)
  have hc2' := hc2
  unfold lastCheck at hc2
  split at hc2
  swap
  · cases hc2
  rename_i ctx c M' hpo hch
  rw [hM] at hch
  cases hch
  obtain ⟨prog, ha, hk, hal, g, tail, rfl⟩ := post_prog p 0 (by decide) fuel plan env (namedBarrierSlot rd named) hpo
  have kc : k [none] = .ok (resumed g tail) := post0 rfl ctx _ hpo
  have hrk : ctx.agent.rankOf = 0 := by rw [ha]; rfl
  have hl : (senderInput p (32 * 4 + 0)).signalRegion peerHead = some .int32 := by
    simp [senderInput, peerHead]
  have hc2w : checkWaitAt ctx M g tail = Bool.true := hc2
  obtain ⟨m, e, srun, frame, acc, low, q, nx, u0, r0, walk0, hmu, hq⟩ :=
    after_acquire_wait (namedBarrierSlot rd named) ctx _ fuel hf _ hk hal hrk hl g tail M hc2w
  have upc' : u.pc (sender 4 0) = some (.ready (.ok (resumed g tail))) := by
    rw [upc, Function.update_self, kc]
  have st2 := step.segment (l := l) (s := u) (a := sender 4 0) (pc := .ok (resumed g tail)) upc' rfl
    (by rw [prog]; exact ha)
    (fun b hb => ⟨ha ▸ acc_lift (acc b (by rw [prog, umem, smem] at hb; exact hb)),
      by rw [utr]; exact free_append sfree _ (half_no_initiate _ _ _) b⟩)
    (by rw [prog, umem, smem]; exact srun)
  obtain ⟨⟨md, rfl⟩, -⟩ := exchange_elected_wait_access l.symm e low
  -- the configuration after the elected segment
  obtain ⟨v, stv, vmem, vemp, vtr, vpc, vother⟩ : ∃ v, step l u (.agent (sender 4 0)) v ∧ v.mem = m ∧
      v.pending = [] ∧ v.trace = s.trace ++ [(sender 4 0, WarpSyncCut.half named cta0 4 1)] ∧
      v.pc (sender 4 0) = some (.waiting ⟨sender 4 0, .wait (.word peerHead) (Comm.Relation.cmp .ge) 0 md, .noValue⟩
        [] (fun _ => .ok q)) ∧ (∀ b, b ≠ sender 4 0 → v.pc b = s.pc b) := by
    refine ⟨_, st2, rfl, uemp, ?_, ?_, ?_⟩
    · show (u.history ++ [_]).filterMap Occurrence.event? = _
      rw [List.filterMap_append]
      simp only [Occurrence.event?, List.filterMap_cons_none, List.filterMap_nil, List.append_nil]
      exact utr
    · show Function.update u.pc (sender 4 0) _ (sender 4 0) = _
      rw [Function.update_self, umem, smem, prog, nx, ha]
      rfl
    · intro b hb
      show Function.update u.pc (sender 4 0) _ b = _
      rw [Function.update_of_ne hb, upc, Function.update_of_ne hb]
  have vfree : ∀ b, ¬ InFlight v.trace b := by
    rw [vtr]; exact fun b => free_append sfree _ (half_no_initiate _ _ _) b
  have hsym : l.symm ⟨"channel_head_idx"⟩ = Bool.true := by
    rw [exchange_symm]; simp [senderInput]
  have cnt : v.toMachine.count? l.initialCount (.word peerHead) = some 0 := by
    show (v.mem.cell peerHead).readAs .nat = some 0
    rw [vmem, frame, cell]; exact inputMem_head _ 1 0
  obtain ⟨w1, st3, w1tr, w1mem, w1emp, w1pc⟩ := head_wait_fires l v md q hsym vemp vpc cnt (vfree peerHead)
  -- the mirror walks behind `elected2Of`
  have h0s : (namedChain p 4 (inputMem Bool.false) 0).isSome = Bool.true := namedChain_mono p 0 32 (by simpa using hn)
  cases he : elected2Of p 4 (inputMem Bool.false) with
  | none => simp [namedChain, he] at h0s
  | some x0 =>
  have he' := he
  unfold elected2Of at he'
  simp only [hpo, hM] at he'
  split at he'
  swap
  · cases he'
  rename_i u' y r' hm1
  try dsimp only at he'
  split at he'
  swap
  · cases he'
  rename_i f x r'' hm2
  split at he'
  swap
  · cases he'
  rename_i hyx
  simp only [Option.some.injEq] at he'
  subst he'
  simp only [Bool.and_eq_true] at hyx
  obtain ⟨hy, hx⟩ := hyx
  have ha' : ctx.agent = .thread cta0 4 (32 * 4) := ha
  have hw1 := mirror_run (namedBarrierSlot rd named) ctx (senderInput p (32 * 4 + 0)).signalRegion fuel
    (resumed g tail) (libOf p 4 0 plan) rfl rfl waitTgt
    (fun s g' r₂ h => by
      obtain ⟨rfl, hw⟩ := waitTgt_spec h
      obtain ⟨e', -, he'⟩ := exchange_sender_wait_resolves g' r₂ ctx.agent hrk _ hl hw
      have hs' : (resumed g tail).signals = [`channel_head_idx] := rfl
      simp only [checkWithPhase, wait_cut _ ctx _ (resumed g tail) rfl g' r₂, hs']
      exact (congrArg (Functor.map fun _ => ()) he').trans rfl)
    1 hf M u' _ hm1
  have eq0 := walk0.symm.trans hw1
  simp only [Except.ok.injEq, Prod.mk.injEq, List.cons.injEq] at eq0
  obtain ⟨rfl, -, rfl⟩ := eq0
  -- the elected sender after its wait: the second barrier
  have hH0 : Expr.Home (fun _ => Bool.false) ctx.agent ((resumed g tail).frame M).names := by
    unfold checkWaitAt at hc2w
    simp only [Bool.and_eq_true] at hc2w
    exact Expr.home_of_homeB hc2w.1
  have wh0 := walkPhase_home (namedBarrierSlot rd named) ctx (senderInput p (32 * 4 + 0)).signalRegion fuel
    (resumed g tail) (libOf p 4 0 plan) (threadLibraryAt_contractsHome _ ctx _ _ _ plan) hal
  have hHu : Expr.Home (fun _ => Bool.false) ctx.agent u0.names :=
    wh0.keeps _ u0 hH0 (by show Prod.fst <$> _ = _; rw [walk0]; rfl)
  have w1pc' : w1.pc (sender 4 0) = some (.ready (.ok (Cursor.start u0 r0 [`channel_head_idx]))) := by
    rw [w1pc, Function.update_self, hq]
  obtain ⟨w2, run3, w2mem, -, w2emp, w2tr, w2pc, w2other⟩ :=
    sync2_turn p 0 fuel hf plan env (namedBarrierSlot rd named) ctx (Cursor.start u0 r0 [`channel_head_idx])
      rfl rfl rfl prog ha hk hal hHu u0.memory f x r'' hm2 hx w1 w1pc'
      (by rw [w1mem, vmem, hmu]) w1emp (by rw [w1tr]; exact fun b => free_append vfree _ (fun t h => by cases h) b)
  have w2tr' : w2.trace = (arrivals 4 named 32 ++ postTrace 4 named 31) ++
      [(sender 4 0, WarpSyncCut.half named cta0 4 1), (sender 4 0, .wait (.word peerHead) (Comm.Relation.cmp .ge) 0 md),
        (sender 4 0, WarpSyncCut.half named cta0 4 2)] := by
    rw [w2tr, w1tr, vtr, str']; simp; rfl
  have count64 : Counter.value l.initialCount w2.trace (WarpSyncCut.phaseObject named cta0 4) = 64 := by
    rw [w2tr', Counter.value, List.foldl_append]
    rw [← str']
    unfold Counter.value at count
    rw [count]
    simp [WarpSyncCut.half, Event.bump?, SignalOp.apply]
  have w2free : ∀ b, ¬ InFlight w2.trace b := by
    rw [w2tr, w1tr]
    intro b
    exact free_append (fun b => free_append vfree _ (fun t h => by cases h) b) _ (half_no_initiate _ _ _) b
  have hM0 : namedChain p 4 (inputMem Bool.false) 0 = some f.memory := by simp [namedChain, he]
  have w0 : ∀ i, i < 32 → ∀ ctx' q', second p 4 (inputMem Bool.false) i = some (ctx', q') →
      w2.pc (sender 4 i) = some (.waiting ⟨sender 4 i, WarpSyncCut.half named cta0 4 3, .noValue⟩ []
        (fun _ => .ok q')) := by
    intro i hi ctx' q' hs
    by_cases i0 : i = 0
    · subst i0
      simp only [second, if_pos, he, Option.map_some, Option.some.injEq, Prod.mk.injEq] at hs
      obtain ⟨-, rfl⟩ := hs
      exact w2pc
    · have hne : sender 4 i ≠ sender 4 0 := by simp [sender]; omega
      rw [w2other _ hne, w1pc, Function.update_of_ne hne, vother _ hne]
      exact second_post p i (by omega) hi fuel hf plan env (namedBarrierSlot rd named)
        (fun q => s.pc (sender 4 i) = some (.waiting ⟨sender 4 i, WarpSyncCut.half named cta0 4 3, .noValue⟩ []
          (fun _ => .ok q))) hs
        (fun ctx c hpo => by
          obtain ⟨M, f, r, h1, h2, h3⟩ := conts i (by omega) (by omega) ctx c hpo
          exact ⟨M, f, r, h1, h2, h3⟩)
  obtain ⟨w, Mw, runw, -, -, -, wtr, -, wdone, -, -⟩ :=
    run_named p hn fuel hf plan env rd named h1 w2 f.memory hM0 w2mem w2emp w2free (by rw [count64]) w0 32 le_rfl
  exact ⟨w2, w, _, join (join run0 run1) (.cons st1 (.cons stv (.cons st3 run3))), w2tr', ⟨md, rfl⟩, count64,
    runw, wtr, fun i hi => let ⟨_, f, r, _, _, h⟩ := wdone i hi; ⟨f, r, h⟩⟩


/-! ### Step 3.2: warp 5 after warp 4 (round 4)

Warp 5 takes the same path as warp 4. Its 32 first segments run on the
fixture memory at the start, next to warp 4's. Its post-acquire walks start from
the memory warp 4 leaves (`namedChain p 4 (inputMem false) 32`), and so do the
certificates in `warp5Check`. The counters of the two warps' barriers and of the
named barrier are distinct (`Primitive.warpPhaseId`), so each warp's events leave
the other counters as they were. -/

/-- The first segments of warp `wp`, from any configuration in which its senders
are at their start cursors on the fixture memory. -/
private theorem run_senders_from (R : Bool) (p : Program) (h : warpCheck wp R p = Bool.true)
    (fuel : Nat) (hf : R = Bool.true → 0 < fuel) (plan : Ops.FillPlan) (env : Launch Unit)
    (slot : UnifiedLaunch.CutSlot) (s₀ : Config SenderPC) (m0 : s₀.mem = inputMem Bool.false)
    (e0 : s₀.pending = []) (f0 : ∀ b, ¬ InFlight s₀.trace b)
    (i0 : ∀ i, i < 32 → s₀.pc (sender wp i) =
      ((exchange R p fuel plan env slot (senderWarp p)).initial (inputMem Bool.false)).pc (sender wp i))
    (n : Nat) (hn : n ≤ 32) :
    let l := exchange R p fuel plan env slot (senderWarp p)
    ∃ s, Run l s₀ (turns wp n) s ∧ s.mem = inputMem Bool.false ∧ s.pending = [] ∧
      s.trace = s₀.trace ++ arrivals wp slot.named n ∧ (∀ b, ¬ InFlight s.trace b) ∧
      (∀ i, i < n → AtAcquire wp R p l slot.named s i) ∧
      (∀ i, n ≤ i → i < 32 → s.pc (sender wp i) = (l.initial (inputMem Bool.false)).pc (sender wp i)) ∧
      (∀ b, (∀ i, i < 32 → b ≠ sender wp i) → s.pc b = s₀.pc b) := by
  intro l
  induction n with
  | zero => exact ⟨s₀, .nil _, m0, e0, by simp [arrivals], f0, fun _ hi => by omega, fun i _ hi => i0 i hi,
      fun _ _ => rfl⟩
  | succ n ih =>
    obtain ⟨s, run, mem, pending, tr, free, waits, same, oth⟩ := ih (by omega)
    have cert : senderCheck R p (32 * wp + n) = Bool.true :=
      List.all_eq_true.mp h n (List.mem_range.mpr (by omega))
    obtain ⟨t, stepN, mem', pending', tr', waited, others⟩ :=
      sender_turn R p n (by omega) cert fuel hf plan env slot (senderWarp p)
        (by have := hwp.out; simp [senderWarp, sender]; omega)
        s (same n le_rfl (by omega)) mem pending free
    refine ⟨t, join run stepN, mem', pending', ?_, ?_, ?_, ?_, ?_⟩
    · rw [tr', tr, arrivals, List.append_assoc]
    · rw [tr']; exact free_append free _ (half_no_initiate _ _ _)
    · intro i hi
      by_cases e : i = n
      · subst i; exact waited
      · unfold AtAcquire
        rw [others _ (by simp [sender, e])]
        exact waits i (by omega)
    · intro i hi hi'
      rw [others _ (by simp [sender]; omega)]
      exact same i (by omega) hi'
    · intro b hb
      rw [others _ (hb n (by omega))]
      exact oth b hb

/-! ### Warp 3, lanes 1–31 (round 5, step 2)

Warp 3's lanes other than the elected one (tx 97–127) skip the two peer stores
(DD:58–61) and stop at their first `T.sync_warp`, as warps 4 and 5 do. -/

/-- The first-segment certificates of lanes 1–31 of warp `wp`. -/
private def lanesCheck (wp : Nat) (R : Bool) (p : Program) : Bool :=
  (List.range 31).all fun i => senderCheck R p (32 * wp + (i + 1))

#guard lanesCheck 3 Bool.true k25Norm
#guard lanesCheck 3 Bool.true k26Norm

/-- The first segments of lanes 1 to `n` of warp `wp`. -/
private def laneTurns (wp : Nat) : Nat → Schedule
  | 0 => []
  | n+1 => laneTurns wp n ++ [.agent (sender wp (n + 1)), .agent (sender wp (n + 1)), .agent (sender wp (n + 1))]

private def laneArrivals (wp : Nat) (named : List Nat) : Nat → Trace
  | 0 => []
  | n+1 => laneArrivals wp named n ++ [(sender wp (n + 1), WarpSyncCut.half named cta0 wp 0)]

/-- The first segments of lanes 1 to `n` of warp `wp`, from any configuration in
which they are at their start cursors on the fixture memory. -/
private theorem run_lanes_from (R : Bool) (p : Program) (h : lanesCheck wp R p = Bool.true)
    (fuel : Nat) (hf : R = Bool.true → 0 < fuel) (plan : Ops.FillPlan) (env : Launch Unit)
    (slot : UnifiedLaunch.CutSlot) (s₀ : Config SenderPC) (m0 : s₀.mem = inputMem Bool.false)
    (e0 : s₀.pending = []) (f0 : ∀ b, ¬ InFlight s₀.trace b)
    (i0 : ∀ i, 0 < i → i < 32 → s₀.pc (sender wp i) =
      ((exchange R p fuel plan env slot (senderWarp p)).initial (inputMem Bool.false)).pc (sender wp i))
    (n : Nat) (hn : n ≤ 31) :
    let l := exchange R p fuel plan env slot (senderWarp p)
    ∃ s, Run l s₀ (laneTurns wp n) s ∧ s.mem = inputMem Bool.false ∧ s.pending = [] ∧
      s.trace = s₀.trace ++ laneArrivals wp slot.named n ∧ (∀ b, ¬ InFlight s.trace b) ∧
      (∀ i, 0 < i → i ≤ n → AtAcquire wp R p l slot.named s i) ∧
      (∀ i, n < i → i < 32 → s.pc (sender wp i) = (l.initial (inputMem Bool.false)).pc (sender wp i)) ∧
      (∀ b, (∀ i, 0 < i → i < 32 → b ≠ sender wp i) → s.pc b = s₀.pc b) := by
  intro l
  induction n with
  | zero => exact ⟨s₀, .nil _, m0, e0, by simp [laneArrivals], f0, fun _ h h' => by omega,
      fun i hi hi' => i0 i hi hi', fun _ _ => rfl⟩
  | succ n ih =>
    obtain ⟨s, run, mem, pending, tr, free, waits, same, oth⟩ := ih (by omega)
    have cert : senderCheck R p (32 * wp + (n + 1)) = Bool.true :=
      List.all_eq_true.mp h n (List.mem_range.mpr (by omega))
    obtain ⟨t, stepN, mem', pending', tr', waited, others⟩ :=
      sender_turn R p (n + 1) (by omega) cert fuel hf plan env slot (senderWarp p)
        (by have := hwp.out; simp [senderWarp, sender]; omega)
        s (same (n + 1) (by omega) (by omega)) mem pending free
    refine ⟨t, join run stepN, mem', pending', ?_, ?_, ?_, ?_, ?_⟩
    · rw [tr', tr, laneArrivals, List.append_assoc]
    · rw [tr']; exact free_append free _ (half_no_initiate _ _ _)
    · intro i hi hin
      by_cases e : i = n + 1
      · subst i; exact waited
      · unfold AtAcquire
        rw [others _ (by simp [sender]; omega)]
        exact waits i hi (by omega)
    · intro i hi hi'
      rw [others _ (by simp [sender]; omega)]
      exact same i (by omega) hi'
    · intro b hb
      rw [others _ (hb (n + 1) (by omega) (by omega))]
      exact oth b hb

omit hwp in
private theorem laneArrivals_bumps (w : Nat) (named : List Nat) (n : Nat) :
    ∀ x ∈ laneArrivals w named n, ∀ b, x.2.bump? = some b → b.counter = WarpSyncCut.phaseObject named cta0 w := by
  induction n with
  | zero => simp [laneArrivals]
  | succ n ih =>
    intro x hx b hb
    simp only [laneArrivals, List.mem_append, List.mem_singleton] at hx
    rcases hx with hx | rfl
    · exact ih x hx b hb
    · simp [WarpSyncCut.half, Event.bump?] at hb; rw [← hb]

omit hwp in
private theorem laneArrivals_count {P : Type} (l : Launch P) (w : Nat) (named : List Nat) (T : Trace) (n : Nat) :
    Counter.value l.initialCount (T ++ laneArrivals w named n) (WarpSyncCut.phaseObject named cta0 w) =
      Counter.value l.initialCount T (WarpSyncCut.phaseObject named cta0 w) + n := by
  induction n with
  | zero => simp [laneArrivals]
  | succ n ih =>
    rw [laneArrivals, ← List.append_assoc, Counter.value, List.foldl_append]
    unfold Counter.value at ih
    rw [ih]
    simp [WarpSyncCut.half, Event.bump?, SignalOp.apply, Nat.add_assoc, Counter.value]

omit hwp in
/-- A trace whose bumps all act on other counters leaves `c` as it was. -/
private theorem value_skip {P : Type} (l : Launch P) (c : Counter) (T X : Trace)
    (h : ∀ x ∈ X, ∀ b, x.2.bump? = some b → b.counter ≠ c) :
    Counter.value l.initialCount (T ++ X) c = Counter.value l.initialCount T c := by
  induction X using List.reverseRecOn with
  | nil => simp
  | append_singleton X x ih =>
    rw [← List.append_assoc, Counter.value, List.foldl_append]
    have ih' := ih (fun y hy => h y (List.mem_append_left _ hy))
    unfold Counter.value at ih'
    rw [ih']
    cases hb : x.2.bump? with
    | none => simp [hb, Counter.value]
    | some b => simp [hb, h x (by simp) b hb, Counter.value]

omit hwp in
private theorem arrivals_bumps (w : Nat) (named : List Nat) (n : Nat) :
    ∀ x ∈ arrivals w named n, ∀ b, x.2.bump? = some b → b.counter = WarpSyncCut.phaseObject named cta0 w := by
  induction n with
  | zero => simp [arrivals]
  | succ n ih =>
    intro x hx b hb
    simp only [arrivals, List.mem_append, List.mem_singleton] at hx
    rcases hx with hx | rfl
    · exact ih x hx b hb
    · simp [WarpSyncCut.half, Event.bump?] at hb; rw [← hb]

omit hwp in
private theorem postTrace_bumps (w : Nat) (named : List Nat) (n : Nat) :
    ∀ x ∈ postTrace w named n, ∀ b, x.2.bump? = some b → b.counter = WarpSyncCut.phaseObject named cta0 w := by
  induction n with
  | zero => simp [postTrace]
  | succ n ih =>
    intro x hx b hb
    simp only [postTrace, List.mem_append, List.mem_cons, List.not_mem_nil, or_false] at hx
    rcases hx with hx | rfl | rfl
    · exact ih x hx b hb
    · simp [WarpSyncCut.half, Event.bump?] at hb
    · simp [WarpSyncCut.half, Event.bump?] at hb; rw [← hb]

omit hwp in
private theorem namedTrace_bumps (w : Nat) (named : List Nat) (n : Nat) :
    ∀ x ∈ namedTrace w named n, ∀ b, x.2.bump? = some b → b.counter = .phase cta0 1 := by
  induction n with
  | zero => simp [namedTrace]
  | succ n ih =>
    intro x hx b hb
    simp only [namedTrace, List.mem_append, List.mem_cons, List.not_mem_nil, or_false] at hx
    rcases hx with hx | rfl | rfl
    · exact ih x hx b hb
    · simp [WarpSyncCut.half, Event.bump?] at hb
    · simp [NamedSyncCut.half, NamedSyncCut.phaseObject, TileLangNamedBarrier.namedPhaseObject,
        Event.bump?] at hb; rw [← hb]

omit hwp in
private theorem elected_bumps (w : Nat) (named : List Nat) (md : VeriTile.Dist.Mode) :
    ∀ x ∈ [(sender w 0, WarpSyncCut.half named cta0 w 1),
      (sender w 0, Event.wait (.word peerHead) (Comm.Relation.cmp .ge) 0 md),
      (sender w 0, WarpSyncCut.half named cta0 w 2)],
      ∀ b, x.2.bump? = some b → b.counter = WarpSyncCut.phaseObject named cta0 w := by
  intro x hx b hb
  simp only [List.mem_cons, List.not_mem_nil, or_false] at hx
  rcases hx with rfl | rfl | rfl
  · simp [WarpSyncCut.half, Event.bump?] at hb
  · simp [Event.bump?] at hb
  · simp [WarpSyncCut.half, Event.bump?] at hb; rw [← hb]

omit hwp in
private theorem namedTrace_count {P : Type} (l : Launch P) (w : Nat) (named : List Nat) (T : Trace) (n : Nat) :
    Counter.value l.initialCount (T ++ namedTrace w named n) (.phase cta0 1) =
      Counter.value l.initialCount T (.phase cta0 1) + n := by
  induction n with
  | zero => simp [namedTrace]
  | succ n ih =>
    rw [namedTrace, ← List.append_assoc, Counter.value, List.foldl_append]
    unfold Counter.value at ih
    rw [ih]
    simp [WarpSyncCut.half, NamedSyncCut.half, NamedSyncCut.phaseObject,
      TileLangNamedBarrier.namedPhaseObject, Event.bump?, SignalOp.apply, Nat.add_assoc, Counter.value]

omit hwp in
private theorem arrivals_count {P : Type} (l : Launch P) (w : Nat) (named : List Nat) (T : Trace) (n : Nat) :
    Counter.value l.initialCount (T ++ arrivals w named n) (WarpSyncCut.phaseObject named cta0 w) =
      Counter.value l.initialCount T (WarpSyncCut.phaseObject named cta0 w) + n := by
  induction n with
  | zero => simp [arrivals]
  | succ n ih =>
    rw [arrivals, ← List.append_assoc, Counter.value, List.foldl_append]
    unfold Counter.value at ih
    rw [ih]
    simp [WarpSyncCut.half, Event.bump?, SignalOp.apply, Nat.add_assoc, Counter.value]

omit hwp in
private theorem warp_ne (named : List Nat) {v w : Nat} (h : v ≠ w) :
    WarpSyncCut.phaseObject named cta0 v ≠ WarpSyncCut.phaseObject named cta0 w := by
  simp [WarpSyncCut.phaseObject, Primitive.warpPhaseId]; omega

omit hwp in
private theorem warp_ne_named {named : List Nat} (h1 : 1 ∈ named) (w : Nat) :
    WarpSyncCut.phaseObject named cta0 w ≠ .phase cta0 1 := by
  simp only [WarpSyncCut.phaseObject, ne_eq, Counter.phase.injEq, true_and]
  exact Primitive.warpPhaseId_ne_named h1 w

/-- The certificates of warp 5: its first segments, and its post-acquire and
named walks from the memory warp 4 leaves, in which peer 1's head word still
reads 0. -/
private def warp5Check (p : Program) : Bool :=
  warpCheck 5 Bool.true p && match namedChain p 4 (inputMem Bool.false) 32 with
  | some M => postCheck p 5 M && namedCheck p 5 M && ((M.cell peerHead).readAs .nat == some 0)
  | none => Bool.false

#guard warp5Check k25Norm
#guard warp5Check k26Norm

/-- UNSIGNED. **K25/K26 round 4, step 3.2.** The eight-rank sender fixture,
started by `bindLaunchR`, with the named-barrier slot (`1 ∈ named`) and the sender
launch widened to warps 3–5. Warps 4 and 5 first run their 32 first segments each
on the fixture memory (`turns 4 32 ++ turns 5 32`). Then warp 4 runs rounds 2
and 3 as in `exchange_warp4_named_arrivals`, and after it warp 5 runs the same
rounds on the memory warp 4 leaves: its elected sender (tx 160) also waits on
peer 1's head word, which still reads 0 (`warp5Check`). All 64 senders of warps 4
and 5 fire their named arrival (id 1, 96 participants), so the named counter
has 64 arrivals more than its initial count. No transfer is in flight, and
nothing is pending. The only premises are the two warp-phase counts. Warp 3,
whose elected lane stores to peer 1 first, is not run here. -/
theorem exchange_warps45_named_arrivals (p : Program) (h4 : warpCheck 4 Bool.true p = Bool.true)
    (hc4 : postCheck p 4 (inputMem Bool.false) = Bool.true)
    (hn4 : namedCheck p 4 (inputMem Bool.false) = Bool.true) (h5 : warp5Check p = Bool.true)
    (fuel : Nat) (hf : 0 < fuel) (plan : Ops.FillPlan) (env : Launch Unit)
    (rd : TileLangNamedBarrier.NamedBarrierReading) (named : List Nat) (h1 : 1 ∈ named) :
    let l := exchange Bool.true p fuel plan env (namedBarrierSlot rd named) (senderWarp p)
    l.initialCount (WarpSyncCut.phaseObject named cta0 4) = 0 →
    l.initialCount (WarpSyncCut.phaseObject named cta0 5) = 0 →
    ∃ w, Run l (l.initial (inputMem Bool.false))
        (((turns 4 32 ++ turns 5 32) ++ ((postTurns 4 31 ++ electedTurns 4) ++ namedTurns 4 32)) ++
          ((postTurns 5 31 ++ electedTurns 5) ++ namedTurns 5 32)) w ∧
      w.pending = [] ∧ (∀ b, ¬ InFlight w.trace b) ∧
      Counter.value l.initialCount w.trace (.phase cta0 1) = l.initialCount (.phase cta0 1) + 64 ∧
      ∀ v i, (v = 4 ∨ v = 5) → i < 32 → ∃ f r, w.pc (sender v i) = some (.ready (.ok
        ((Cursor.start f r [`channel_head_idx]).namedBarrierNext k2526NamedStmt 1 0))) := by
  intro l z4 z5
  have tr0 : (l.initial (inputMem Bool.false)).trace = [] := rfl
  have init0 : ∀ b, ¬ InFlight (l.initial (inputMem Bool.false)).trace b := by
    rw [tr0]; rintro b ⟨t, ht, _⟩; simp [Transfer.pending] at ht
  have ne45 : ∀ i j, sender 5 i ≠ sender 4 j := by intro i j; simp [sender]
  have ne54 : ∀ i j, sender 4 i ≠ sender 5 j := by intro i j; simp [sender]
  simp only [warp5Check, Bool.and_eq_true] at h5
  obtain ⟨h5w, h5r⟩ := h5
  obtain ⟨s1, r1, m1, e1, t1, f1, a1, -, o1⟩ :=
    run_senders_from (wp := 4) Bool.true p h4 fuel (fun _ => hf) plan env (namedBarrierSlot rd named)
      (l.initial (inputMem Bool.false)) rfl rfl init0 (fun _ _ => rfl) 32 le_rfl
  obtain ⟨s2, r2, m2, e2, t2, f2, a2, -, o2⟩ :=
    run_senders_from (wp := 5) Bool.true p h5w fuel (fun _ => hf) plan env (namedBarrierSlot rd named)
      s1 m1 e1 f1 (fun i _ => o1 _ (fun j _ => ne45 i j)) 32 le_rfl
  have c4 : Counter.value l.initialCount s2.trace (WarpSyncCut.phaseObject named cta0 4) = 32 := by
    rw [t2, value_skip _ _ _ _ (fun x hx b hb => by
      rw [arrivals_bumps 5 _ 32 x hx b hb]; exact warp_ne _ (by decide)), t1, tr0, List.nil_append]
    exact phase_count _ _ z4 32
  obtain ⟨s4, w4, md4, rs4, ts4, -, rn4, tn4, hM4, we4, wf4, wd4, wo4⟩ :=
    warp_named (wp := 4) (M0 := inputMem Bool.false) p hc4 hn4 fuel hf plan env rd named h1
      (inputMem_head _ 1 0) s2 m2 e2 f2 c4 (fun i hi => by
        have := (a1 i hi).waits
        unfold Waits at this ⊢
        rw [o2 _ (fun j _ => ne54 i j)]
        exact this)
  rw [hM4] at h5r
  simp only [Bool.and_eq_true, beq_iff_eq] at h5r
  obtain ⟨⟨hc5, hn5⟩, hh5⟩ := h5r
  have c5 : Counter.value l.initialCount w4.trace (WarpSyncCut.phaseObject named cta0 5) = 32 := by
    have skip4 : ∀ c, c = WarpSyncCut.phaseObject named cta0 4 ∨ c = .phase cta0 1 →
        c ≠ WarpSyncCut.phaseObject named cta0 5 := by
      rintro c (rfl | rfl)
      · exact warp_ne _ (by decide)
      · exact (warp_ne_named h1 5).symm
    rw [tn4, value_skip _ _ _ _ (fun x hx b hb => skip4 _ (.inr (namedTrace_bumps 4 _ 32 x hx b hb))), ts4,
      value_skip _ _ _ _ (fun x hx b hb => skip4 _ (.inl (elected_bumps 4 _ md4 x hx b hb))),
      value_skip _ _ _ _ (fun x hx b hb => skip4 _ (.inl (postTrace_bumps 4 _ 31 x hx b hb))), t2]
    show Counter.value l.initialCount (s1.trace ++ arrivals 5 named 32) _ = 32
    rw [arrivals_count, t1, tr0,
      value_skip _ _ [] _ (fun x hx b hb =>
        skip4 _ (.inl (arrivals_bumps 4 (namedBarrierSlot rd named).named 32 x hx b hb)))]
    simp [Counter.value, z5]
  obtain ⟨s5, w5, md5, rs5, ts5, -, rn5, tn5, -, we5, wf5, wd5, wo5⟩ :=
    warp_named (wp := 5) (M0 := w4.mem) p hc5 hn5 fuel hf plan env rd named h1 hh5 w4 rfl we4 wf4 c5
      (fun i hi => by
        have := (a2 i hi).waits
        unfold Waits at this ⊢
        rw [wo4 _ (fun j _ => ne45 i j)]
        exact this)
  refine ⟨w5, join (join (join r1 r2) (join rs4 rn4)) (join rs5 rn5), we5, wf5, ?_, ?_⟩
  · have hn : ∀ w', WarpSyncCut.phaseObject named cta0 w' ≠ .phase cta0 1 := warp_ne_named h1
    rw [tn5, namedTrace_count, ts5,
      value_skip _ _ _ _ (fun x hx b hb => by rw [elected_bumps 5 _ md5 x hx b hb]; exact hn 5),
      value_skip _ _ _ _ (fun x hx b hb => by rw [postTrace_bumps 5 _ 31 x hx b hb]; exact hn 5),
      tn4, namedTrace_count, ts4,
      value_skip _ _ _ _ (fun x hx b hb => by rw [elected_bumps 4 _ md4 x hx b hb]; exact hn 4),
      value_skip _ _ _ _ (fun x hx b hb => by rw [postTrace_bumps 4 _ 31 x hx b hb]; exact hn 4), t2,
      value_skip _ _ _ _ (fun x hx b hb => by rw [arrivals_bumps 5 _ 32 x hx b hb]; exact hn 5), t1, tr0,
      value_skip _ _ [] _ (fun x hx b hb => by rw [arrivals_bumps 4 _ 32 x hx b hb]; exact hn 4)]
    simp [Counter.value]
  · rintro v i (rfl | rfl) hi
    · rw [wo5 _ (fun j _ => ne54 i j)]; exact let ⟨_, f, r, _, _, h⟩ := wd4 i hi; ⟨f, r, h⟩
    · exact let ⟨_, f, r, _, _, h⟩ := wd5 i hi; ⟨f, r, h⟩

/-! ### Warp 3's elected lane: the run (round 5, step 3) -/

omit hwp in
/-- `T.st(…, scope="sys", sem="relaxed")` of either pin is one relaxed system-scope store. -/
private theorem lower_st_sys_relaxed (source) (a : Agent) (p : Addr) :
    Mem.lower source .st "sys" "relaxed" (MemCut.args a p) =
      some (.lanes [[.access .store p (.atomic .sys .relaxed)]]) := by
  cases source <;> rfl

omit hwp in
/-- **Store-cut success, system scope.** `T.st(buf[cs], value, scope="sys", sem="relaxed",
dst_pe=pe)` resolves, when the cell, the peer operand, the peer address, the lexical value
and its int32 cell resolve and `buf` is not a declared signal, to one relaxed system-scope
store of that cell by `a` at the peer address, continuing with the cursor itself. -/
private theorem resolveSt_sys_relaxed {q : Scale.Cursor} {a : Agent} {args : List Argument} {n : Name}
    {cs : List Index} {value pe : Value} {r : Expr.Region} {k : Int} {p : Addr} {x : Expr.Scalar}
    {cell : VeriTile.Triton.MemCell}
    (hb : TileSignature.binds ⟨[`dst, `value, `scope, `sem, `na, `dst_pe], 2, 6⟩ args = Bool.true)
    (h0 : scaleArg? args `dst 0 = some (.index n cs)) (h1 : scaleArg? args `value 1 = some value)
    (h2 : scaleArg? args `scope 2 = some (.string "sys")) (h3 : scaleArg? args `sem 3 = some (.string "relaxed"))
    (h4 : scaleArg? args `na 4 = none) (h5 : scaleArg? args `dst_pe 5 = some pe)
    (hm : q.memCell (.index n cs) = .ok r) (hk : q.peArg (some pe) = .ok (some k))
    (hp : MemCut.peer a q.names r.base (some k) = .ok p) (hs : q.signals.contains n = Bool.false)
    (hv : Params.valueNames value = []) (hx : Expr.eval (q.frame (.single default)) value = .ok x)
    (hc : MemCut.storeCell x = .ok cell) :
    q.resolveSt a args =
      .ok (.emitGroup ⟨a, .access .store p (.atomic .sys .relaxed), .store cell⟩ [] fun _ => .ok q) := by
  unfold Cursor.resolveSt
  simp only [hb, h0, h1, h2, h3, h4, h5, Option.getD_some, Option.getD_none, MemCut.naLiteral, hv, hm, hk,
    hp, hs, hx, hc, lower_st_sys_relaxed, bind, Except.bind, pure, Except.pure, if_true, if_false,
    Bool.false_eq_true, List.isEmpty_nil]

omit hwp in
private theorem stPlan_spec {a : Agent} {f : Expr.Frame} {args : List Argument} {p : Addr}
    {v : VeriTile.Triton.MemCell} (h : stPlan a f args = some (p, v)) (r : List Statement) :
    (Cursor.start f r [`channel_head_idx]).resolveSt a args =
      .ok (.emitGroup ⟨a, .access .store p (.atomic .sys .relaxed), .store v⟩ []
        fun _ => .ok (Cursor.start f r [`channel_head_idx])) := by
  unfold stPlan at h
  split at h
  next n cs v' pe h0 h1 h2 h3 h4 h5 =>
    dsimp only at h
    split at h
    next hc =>
      obtain ⟨hb, hv, hs⟩ := hc
      split at h
      next r' k hm hk =>
        split at h
        next p' x hp hx =>
          split at h
          next c hcell =>
            simp only [Option.some.injEq, Prod.mk.injEq] at h
            obtain ⟨rfl, rfl⟩ := h
            exact resolveSt_sys_relaxed hb h0 h1 h2 h3 h4 h5 (by rw [memCellC_eq]; exact hm)
              (by rw [peArgC_eq]; exact hk) hp hs (List.isEmpty_iff.mp hv) hx hcell
          next => cases h
        next => cases h
      next => cases h
    next => cases h
  next => cases h

omit hwp in
/-- The cut at a `T.st` is the store the cursor resolves. -/
private theorem st_cut (slot : UnifiedLaunch.CutSlot) (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Scale.Cursor)
    (hp : p.terminal = none) (f : Expr.Frame) (args : List Argument) (ss : List Statement) :
    cutInWithPhase slot ctx layout (Nested.resume p (.invoke `T.st args :: ss)) f =
      (Cursor.start f ss p.signals).resolveSt ctx.agent args := by
  rw [cutInWithPhase]
  simp only [Nested.resume, hp]
  split
  · rename_i _ _ _ _ _ hu
    simp [Unroll.unitHead?] at hu
  · simp only [UnifiedLaunch.cutAfterWith, Cursor.rest]
    have hdrop : (Statement.invoke `T.st args :: ss).dropWhile
        (fun s => !Cursor.site p.signals s) = Statement.invoke `T.st args :: ss := by
      simp [Cursor.site]
    rw [hdrop]
    rfl

private theorem exchange_cells (R : Bool) (p : Program) (fuel : Nat) (plan : Ops.FillPlan)
    (env : Launch Unit) (slot : UnifiedLaunch.CutSlot) (threads : Agent → Option ScaleArgs) :
    (exchange R p fuel plan env slot threads).cells = VeriTile.Dist.Protocol.Examples.writes := by
  cases R <;>
  · show (sharedExchangeRewrittenLaunchAt 0 fuel plan
      { env with symm := (senderInput p 128).symmetric, cells := VeriTile.Dist.Protocol.Examples.writes }
      (inputMem Bool.false) threads (outerOf p) (bodyOf p) [`channel_head_idx] none slot).cells = _
    unfold sharedExchangeRewrittenLaunchAt
    split <;> rfl

omit hwp in
/-- A store fires and writes its cell with the fixture's cell store. -/
private theorem store_fires (l : Launch SenderPC) (s : Config SenderPC) (a : Agent) (p : Addr)
    (v : VeriTile.Triton.MemCell) (hc : l.cells = VeriTile.Dist.Protocol.Examples.writes)
    (hacc : AccessibleAt l.symm a p) (hin : ¬ InFlight s.trace p) (empty : s.pending = [])
    (hw : a.within a) {k : List (Option VeriTile.Triton.MemCell) → SenderPC}
    (pc : s.pc a = some (.waiting ⟨a, .access .store p (.atomic .sys .relaxed), .store v⟩ [] k)) :
    ∃ t, step l s (.agent a) t ∧ t.trace = s.trace ++ [(a, .access .store p (.atomic .sys .relaxed))] ∧
      t.mem = s.mem.putCell p v ∧ t.pending = [] ∧
      t.pc = Function.update s.pc a (some (.ready (k [none]))) := by
  let e : Emission := ⟨a, .access .store p (.atomic .sys .relaxed), .store v⟩
  have fire : FireGroup l a s.toMachine [e] ⟨s.mem.putCell p v, s.history ++ [.issued a e], []⟩ [none] := by
    refine FireGroup.cons ?_ ?_ ?_ ?_ (FireGroup.nil _)
    · intro kd q m hm
      simp [e, Event.accesses] at hm
      rw [hm.2.1]; exact hacc
    · intro kd q m hm
      simp [e, Event.accesses] at hm
      rw [hm.2.1]; exact hin
    · rintro (⟨old, hold, _⟩ | ⟨⟨_, _, he⟩, _⟩)
      · rw [empty] at hold; cases hold
      · simp [e] at he
    · have fs := Fire.store (l := l) (s := s.toMachine) a p (.atomic .sys .relaxed) v
      rw [hc] at fs
      rw [← empty]
      exact fs
  refine ⟨_, step.fire pc (fun x hx => by simp only [List.mem_singleton] at hx; subst x; exact hw) fire,
    ?_, rfl, rfl, rfl⟩
  simp [Machine.trace, Occurrence.event?, e]

/-- One segment of sender `i` from cursor `c` on memory `M`, as its mirror walk
`mirror ctx tgt` runs it; its next action is the cut at the statement it stops at. -/
private theorem mirror_step (p : Program) (i fuel : Nat) (hf : 0 < fuel) (plan : Ops.FillPlan)
    (env : Launch Unit) (slot : UnifiedLaunch.CutSlot) (ctx : Worker) (c : Scale.Cursor)
    (hn : c.pending = none) (hs : c.signals = [`channel_head_idx])
    (prog : (exchange Bool.true p fuel plan env slot (senderWarp p)).program (sender wp i) =
      programWithPhase slot ctx (senderInput p (32 * wp + i)).signalRegion fuel (libOf p wp i plan))
    (ha : ctx.agent = sender wp i) (hal : AllocsScoped ctx)
    (hH0 : Expr.Home (fun _ => Bool.false) ctx.agent c.names)
    (tgt : Statement → Expr.Frame → Bool)
    (resolves : ∀ s f r, tgt s f = Bool.true →
      checkWithPhase slot ctx (senderInput p (32 * wp + i)).signalRegion c (s :: r) f = .ok ())
    (M : DistState) (f : Expr.Frame) (x : Statement) (r : List Statement)
    (hm : mirror ctx tgt 1 (c.frame M) c.todo = some (f, x :: r))
    (s : Config SenderPC) (pc : s.pc (sender wp i) = some (.ready (.ok c))) (hmem : s.mem = M)
    (free : ∀ b, ¬ InFlight s.trace b) :
    ∃ t, step (exchange Bool.true p fuel plan env slot (senderWarp p)) s (.agent (sender wp i)) t ∧
      t.mem = f.memory ∧ t.pending = s.pending ∧ t.trace = s.trace ∧
      t.pc = Function.update s.pc (sender wp i) (((cutInWithPhase slot ctx (senderInput p (32 * wp + i)).signalRegion
        (Nested.resume c (x :: r)) f).toOption.getD .finish).cursor) := by
  let l := exchange Bool.true p fuel plan env slot (senderWarp p)
  let layout := (senderInput p (32 * wp + i)).signalRegion
  let lib := libOf p wp i plan
  have walk : (walkWithPhase slot ctx layout fuel c lib).run (c.frame M) = .ok (f, x :: r) :=
    mirror_run slot ctx layout fuel c lib hn hs tgt resolves 1 hf M f _ hm
  have hH : Expr.Home (fun _ => Bool.false) ctx.agent (c.frame M).names := hH0
  have wh := walkPhase_home slot ctx layout fuel c lib (threadLibraryAt_contractsHome _ ctx _ _ _ plan) hal
  have acc : ∀ b ∈ ((programWithPhase slot ctx layout fuel lib).segment (.ok c)).reads M ∪
      ((programWithPhase slot ctx layout fuel lib).segment (.ok c)).writes M,
      AccessibleAt (fun _ => Bool.false) ctx.agent b := by
    intro b hb
    change b ∈ (walkWithPhase slot ctx layout fuel c lib).reads (c.frame M) ∪
      (walkWithPhase slot ctx layout fuel c lib).writes (c.frame M) at hb
    rcases hb with hb | hb
    · exact wh.reads _ hH b hb
    · exact wh.writes _ hH b hb
  have srun := programWithPhase_segment_run_of_walk (σ := M) walk
  have nx : (programWithPhase slot ctx layout fuel lib).next (.ok c) M =
      (cutInWithPhase slot ctx layout (Nested.resume c (x :: r)) f).toOption.getD .finish := by
    show ((walkWithPhase slot ctx layout fuel c lib).run (c.frame M) >>= fun fr =>
      cutInWithPhase slot ctx layout (Nested.resume c fr.2) fr.1).toOption.getD .finish = _
    rw [walk]; rfl
  have st := step.segment (l := l) (s := s) (a := sender wp i) (pc := .ok c) pc rfl
    (by rw [prog]; exact ha)
    (fun b hb => ⟨ha ▸ acc_lift (acc b (by rw [prog, hmem] at hb; exact hb)), free b⟩)
    (by rw [prog, hmem]; exact srun)
  refine ⟨_, st, rfl, rfl, ?_, ?_⟩
  · show (s.history ++ [_]).filterMap Occurrence.event? = s.history.filterMap Occurrence.event?
    simp [Occurrence.event?]
  · show Function.update s.pc (sender wp i) _ = _
    rw [prog, hmem, nx]

omit hwp in
private theorem stStep_spec {ctx : Worker} {c q : Scale.Cursor} {m m' : DistState} {p : Addr}
    {v : VeriTile.Triton.MemCell} (h : stStep ctx c m = some (q, m', p, v)) :
    Expr.Home (fun _ => Bool.false) ctx.agent c.names ∧ AccessibleAt stSymm ctx.agent p ∧
      ∃ f args r, mirror ctx (stTgt ctx.agent) 1 (c.frame m) c.todo = some (f, .invoke `T.st args :: r) ∧
        stPlan ctx.agent f args = some (p, v) ∧ q = Cursor.start f r [`channel_head_idx] ∧
        m' = f.memory.putCell p v := by
  unfold stStep at h
  split at h
  swap
  · cases h
  rename_i home
  split at h
  · rename_i f fn args r hm
    split at h
    swap
    · cases h
    rename_i hfn
    subst hfn
    cases hp : stPlan ctx.agent f args with
    | none => rw [hp] at h; cases h
    | some x =>
      rw [hp, Option.bind_some] at h
      split at h
      swap
      · cases h
      rename_i hacc
      simp only [Option.some.injEq, Prod.mk.injEq] at h
      obtain ⟨rfl, rfl, rfl, rfl⟩ := h
      exact ⟨Expr.home_of_homeB home, of_decide_eq_true hacc, f, args, r, hm, hp, rfl, rfl⟩
  · cases h

/-- Sender `i` at cursor `c` on memory `M`: its store segment (`stStep`) runs and the
store fires, writing the peer cell with the fixture's cell store. -/
private theorem store_turn (p : Program) (i fuel : Nat) (hf : 0 < fuel) (plan : Ops.FillPlan)
    (env : Launch Unit) (slot : UnifiedLaunch.CutSlot) (ctx : Worker) (c q : Scale.Cursor)
    (hn : c.pending = none) (hs : c.signals = [`channel_head_idx]) (ht : c.terminal = none)
    (prog : (exchange Bool.true p fuel plan env slot (senderWarp p)).program (sender wp i) =
      programWithPhase slot ctx (senderInput p (32 * wp + i)).signalRegion fuel (libOf p wp i plan))
    (ha : ctx.agent = sender wp i) (hal : AllocsScoped ctx)
    (M M' : DistState) (pa : Addr) (v : VeriTile.Triton.MemCell) (hst : stStep ctx c M = some (q, M', pa, v))
    (s : Config SenderPC) (pc : s.pc (sender wp i) = some (.ready (.ok c))) (hmem : s.mem = M)
    (hemp : s.pending = []) (free : ∀ b, ¬ InFlight s.trace b) :
    let l := exchange Bool.true p fuel plan env slot (senderWarp p)
    ∃ t, Run l s [.agent (sender wp i), .agent (sender wp i)] t ∧ t.mem = M' ∧ t.pending = [] ∧
      t.trace = s.trace ++ [(sender wp i, .access .store pa (.atomic .sys .relaxed))] ∧
      t.pc = Function.update s.pc (sender wp i) (some (.ready (.ok q))) := by
  intro l
  obtain ⟨home, hacc, f, args, r, hm, hplan, rfl, rfl⟩ := stStep_spec hst
  have resolves : ∀ s f r, stTgt ctx.agent s f = Bool.true →
      checkWithPhase slot ctx (senderInput p (32 * wp + i)).signalRegion c (s :: r) f = .ok () := by
    intro s f r h
    unfold stTgt at h
    split at h
    · rename_i fn args
      simp only [Bool.and_eq_true, beq_iff_eq, Option.isSome_iff_exists] at h
      obtain ⟨rfl, ⟨⟨p', v'⟩, hpv⟩⟩ := h
      simp only [checkWithPhase, st_cut slot ctx _ c ht f args r, hs, stPlan_spec hpv r]
      rfl
    · cases h
  obtain ⟨t1, st1, m1, e1, tr1, pc1⟩ := mirror_step p i fuel hf plan env slot ctx c hn hs prog ha hal home
    (stTgt ctx.agent) resolves M f _ r hm s pc hmem free
  have pc1' : t1.pc (sender wp i) = some (.waiting ⟨sender wp i, .access .store pa (.atomic .sys .relaxed),
      .store v⟩ [] (fun _ => .ok (Cursor.start f r [`channel_head_idx]))) := by
    rw [pc1, Function.update_self, st_cut slot ctx _ c ht f args r, hs, ha.symm, stPlan_spec hplan r]
    rfl
  have hacc' : AccessibleAt l.symm (sender wp i) pa := by
    rw [exchange_symm, ← ha]; exact hacc
  obtain ⟨t2, st2, tr2, m2, e2, pc2⟩ := store_fires l t1 (sender wp i) pa v (exchange_cells _ _ _ _ _ _ _)
    hacc' (by rw [tr1]; exact free pa) (by rw [e1]; exact hemp)
    (by simp [sender, Agent.within, Agent.rankOf, Agent.cta?]) pc1'
  refine ⟨t2, .cons st1 (.cons st2 (.nil _)), by rw [m2, m1], e2, by rw [tr2, tr1], ?_⟩
  rw [pc2, pc1, Function.update_idem]

omit hwp in
private theorem sync0Tgt_spec {s : Statement} {f : Expr.Frame} (h : sync0Tgt s f = Bool.true) :
    s = syncWarpStmt ∧ WarpSyncCut.threadsOf f.names = .ok 768 ∧ WarpSyncCut.phaseOf f.names = .ok 0 := by
  unfold sync0Tgt at h
  split at h
  · simp only [Bool.and_eq_true, beq_iff_eq] at h
    obtain ⟨⟨rfl, h768⟩, h0⟩ := h
    refine ⟨rfl, ?_, ?_⟩
    · split at h768 <;> first | assumption | cases h768
    · split at h0 <;> first | assumption | cases h0
  · cases h

/-- The certificates of the whole sender launch (round 5, step 4): warp 3's elected path,
its other lanes, the first segments of warps 4 and 5, and the post-acquire and named
walks of warps 4, 5 and 3 in that order, each from the memory the earlier ones leave,
starting from the memory after warp 3's two stores. In each, peer 1's head word reads 0. -/
private def finishCheck (p : Program) : Bool :=
  lanesCheck 3 Bool.true p && warpCheck 4 Bool.true p && warpCheck 5 Bool.true p &&
  match path96Of p with
  | some (_, _, f, _) =>
    postCheck p 4 f.memory && namedCheck p 4 f.memory && ((f.memory.cell peerHead).readAs .nat == some 0) &&
    match namedChain p 4 f.memory 32 with
    | some M4 => postCheck p 5 M4 && namedCheck p 5 M4 && ((M4.cell peerHead).readAs .nat == some 0) &&
      match namedChain p 5 M4 32 with
      | some M5 => postCheck p 3 M5 && namedCheck p 3 M5 && ((M5.cell peerHead).readAs .nat == some 0)
      | none => Bool.false
    | none => Bool.false
  | none => Bool.false

#guard finishCheck k25Norm
#guard finishCheck k26Norm

-- The two stores of tx 96 go to peer 1's `channel_start_offset[0, 0]` and
-- `channel_end_offset[0, 0]` (DD:59,61).
#guard [k25Norm, k26Norm].all fun p => match path96Of p with
  | some (ctx, pc, _, _) => match stStep ctx pc (inputMem Bool.false) with
    | some (q1, m1, p1, _) => decide (p1 = ⟨.global 1, ⟨"channel_start_offset"⟩, 0⟩) &&
      match stStep ctx q1 m1 with
      | some (_, _, p2, _) => decide (p2 = ⟨.global 1, ⟨"channel_end_offset"⟩, 0⟩)
      | none => Bool.false
    | none => Bool.false
  | none => Bool.false

/-- The seven turns of warp 3's elected sender before its first acquire. -/
private def turns96 : Schedule :=
  [.agent (sender 3 0), .agent (sender 3 0), .agent (sender 3 0), .agent (sender 3 0), .agent (sender 3 0),
   .agent (sender 3 0), .agent (sender 3 0)]

/-- What `path96Of` gives: the elected sender's start cursor in the launch, its `postOf`
cursor, and the path. -/
private theorem path96Of_spec {p : Program} {ctx : Worker} {pc : Scale.Cursor} {f : Expr.Frame}
    {r : List Statement} (h : path96Of p = some (ctx, pc, f, r)) (fuel : Nat) (plan : Ops.FillPlan)
    (env : Launch Unit) (slot : UnifiedLaunch.CutSlot) :
    ((exchange Bool.true p fuel plan env slot (senderWarp p)).initial (inputMem Bool.false)).pc (sender 3 0) =
      some (.ready (.ok pc)) ∧ postOf p 96 = some (ctx, resumed f r) ∧ path96 ctx pc = some (f, r) ∧
      pc.pending = none ∧ pc.signals = [`channel_head_idx] ∧ pc.terminal = none := by
  unfold path96Of prepared at h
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
  rename_i q hq
  split at h
  swap
  · cases h
  rename_i hc
  simp only [Bool.and_eq_true, Option.isNone_iff_eq_none, decide_eq_true_eq] at hc
  obtain ⟨⟨⟨hn, hs⟩, ht⟩, hw⟩ := hc
  cases hx : path96 (Nested.entry allocs (senderInput p 96)).worker (q.bindConsts (bindsOf Bool.true (senderInput p 96))) with
  | none => rw [hx] at h; cases h
  | some x =>
  rw [hx] at h
  simp only [Option.map_some, Option.some.injEq, Prod.mk.injEq] at h
  obtain ⟨rfl, rfl, rfl, rfl⟩ := h
  let a := senderInput p 96
  have ident : a.threadAgent = sender 3 0 := by
    simp [a, senderInput, mkArgs, ScaleArgs.threadAgent, ScaleArgs.warpIdx, ScaleArgs.linearThreadIdx,
      Scale.warpSize, sender, cta0] <;> omega
  have self : senderWarp p a.threadAgent = some a := by
    rw [ident]; simp [senderWarp, sender, a] <;> omega
  refine ⟨?_, ?_, by rw [hx], hn, hs, ht⟩
  · rw [← ident]
    simp only [Launch.initial, exchange, bindR_start Bool.true (senderWarp p) _ self,
      sharedExchangeRewrittenLaunchAt, hb, sharedExchangeLaunchAt, he, hu]
    rw [← Nested.entry_agent allocs a, Nested.withAllocs_entry self]
    simp only [Option.map_some, ↓reduceIte]
    exact congrArg (fun x => some (Dist.Cursor.ready (Except.map (Cursor.bindConsts (bindsOf Bool.true a)) x))) hq
  · simp only [postOf, prepared] at hb ⊢
    simp only [hb, hq, hw, ↓reduceIte, hx, Option.map_some]

/-- UNSIGNED (private). **Round 5, step 3.** Warp 3's elected sender (tx 96), from its start
cursor on the fixture memory: its first segment runs to the peer store of
`channel_start_offset[0, 0]` (DD:59); the store fires (`DistState.putCell`); its next segment
assigns `value = channel_prefix_matrix[1, 0]` and runs to the peer store of
`channel_end_offset[0, 0]` (DD:61), which fires; its last segment runs to the first
`T.sync_warp`, whose release fires, and it waits on the first acquire with the
continuation `postOf` gives. -/
private theorem elected3_turn (p : Program) {ctx : Worker} {pc : Scale.Cursor} {f3 : Expr.Frame}
    {r3 : List Statement} (h : path96Of p = some (ctx, pc, f3, r3)) (fuel : Nat) (hf : 0 < fuel)
    (plan : Ops.FillPlan) (env : Launch Unit) (slot : UnifiedLaunch.CutSlot) (s₀ : Config SenderPC) :
    let l := exchange Bool.true p fuel plan env slot (senderWarp p)
    s₀.pc (sender 3 0) = (l.initial (inputMem Bool.false)).pc (sender 3 0) → s₀.mem = inputMem Bool.false →
    s₀.pending = [] → (∀ b, ¬ InFlight s₀.trace b) →
    ∃ s p1 p2, Run l s₀ turns96 s ∧ s.mem = f3.memory ∧ s.pending = [] ∧
      s.trace = s₀.trace ++ [(sender 3 0, .access .store p1 (.atomic .sys .relaxed)),
        (sender 3 0, .access .store p2 (.atomic .sys .relaxed)), (sender 3 0, WarpSyncCut.half slot.named cta0 3 0)] ∧
      (∀ b, ¬ InFlight s.trace b) ∧ Waits 3 p l slot.named s 0 ∧ (∀ b, b ≠ sender 3 0 → s.pc b = s₀.pc b) := by
  intro l same hmem hemp free
  obtain ⟨init, hpo, hpath, hpn, hps, hpt⟩ := path96Of_spec h fuel plan env slot
  obtain ⟨prog, ha, -, hal, -⟩ := post_prog (wp := 3) p 0 (by decide) fuel plan env slot hpo
  unfold path96 at hpath
  cases h1 : stStep ctx pc (inputMem Bool.false) with
  | none => rw [h1] at hpath; cases hpath
  | some x =>
  obtain ⟨q1, m1, p1, v1⟩ := x
  rw [h1, Option.bind_some] at hpath
  cases h2 : stStep ctx q1 m1 with
  | none => rw [h2] at hpath; cases hpath
  | some y =>
  obtain ⟨q2, m2, p2, v2⟩ := y
  rw [h2, Option.bind_some] at hpath
  dsimp only at hpath
  split at hpath
  swap
  · cases hpath
  rename_i home2
  split at hpath
  swap
  · cases hpath
  rename_i f x r hm3
  split at hpath
  swap
  · cases hpath
  rename_i hx
  simp only [Option.some.injEq, Prod.mk.injEq] at hpath
  obtain ⟨rfl, rfl⟩ := hpath
  obtain ⟨-, -, f1, -, r1, -, -, rfl, -⟩ := stStep_spec h1
  obtain ⟨-, -, f2, -, r2, -, -, rfl, -⟩ := stStep_spec h2
  -- the two store turns
  obtain ⟨u1, run1, um1, ue1, ut1, upc1⟩ := store_turn (wp := 3) p 0 fuel hf plan env slot ctx pc _ hpn hps hpt
    prog ha hal _ _ _ _ h1 s₀ (same.trans init) hmem hemp free
  have ufree1 : ∀ b, ¬ InFlight u1.trace b := by
    rw [ut1]; exact free_append free _ (fun t h => by cases h)
  obtain ⟨u2, run2, um2, ue2, ut2, upc2⟩ := store_turn (wp := 3) p 0 fuel hf plan env slot ctx _ _ rfl rfl rfl
    prog ha hal _ _ _ _ h2 u1 (by rw [upc1, Function.update_self]) um1 ue1 ufree1
  have ufree2 : ∀ b, ¬ InFlight u2.trace b := by
    rw [ut2]; exact free_append ufree1 _ (fun t h => by cases h)
  -- the walk to the first `T.sync_warp`
  obtain ⟨rfl, hw, hk⟩ := sync0Tgt_spec hx
  have ha' : ctx.agent = .thread cta0 3 (32 * 3 + 0) := ha
  let c2 := Cursor.start f2 r2 [`channel_head_idx]
  have cut3 := sync_cut (wp := 3) slot ctx (senderInput p (32 * 3 + 0)).signalRegion c2 ha' rfl f r hw hk
  obtain ⟨t3, st3, tm3, te3, tt3, tpc3⟩ := mirror_step (wp := 3) p 0 fuel hf plan env slot ctx c2 rfl rfl prog ha hal
    (Expr.home_of_homeB home2) sync0Tgt
    (fun s g r' h => by
      obtain ⟨rfl, g1, g2⟩ := sync0Tgt_spec h
      simp [checkWithPhase, sync_cut (wp := 3) slot ctx _ c2 ha' rfl g r' g1 g2])
    _ f _ r hm3 u2 (by rw [upc2, Function.update_self]) um2 ufree2
  let q' := (Cursor.start f r [`channel_head_idx]).warpBarrierNext syncWarpStmt 0
  have pc3 : t3.pc (sender 3 0) =
      some (.waiting ⟨sender 3 0, WarpSyncCut.half slot.named cta0 3 0, .noValue⟩ [] (fun _ => .ok q')) := by
    rw [tpc3, Function.update_self, cut3]; rfl
  obtain ⟨t4, st4, tt4, tm4, te4, tpc4⟩ := bump_fires (wp := 3) l slot.named t3 0 0 rfl (by rw [te3, ue2]) pc3
  have pc4 : t4.pc (sender 3 0) = some (.ready (.ok q')) := by rw [tpc4, Function.update_self]
  have res : (Cursor.start (q'.frame t4.mem) r [`channel_head_idx]).resolveWarpBarrier slot.named
      syncWarpStmt ctx.agent =
      .ok (.emitGroup ⟨sender 3 0, WarpSyncCut.half slot.named cta0 3 1, .noValue⟩ []
        fun _ => .ok ((Cursor.start (q'.frame t4.mem) r [`channel_head_idx]).warpBarrierNext syncWarpStmt 1)) := by
    rw [ha]
    exact Cursor.resolveWarpBarrier_spec _ _ _ (threads := 768) hw (by rfl) (by decide) wp_lt
  have nx' : (l.program (sender 3 0)).next (.ok q') t4.mem =
      .emitGroup ⟨sender 3 0, WarpSyncCut.half slot.named cta0 3 1, .noValue⟩ []
        (fun _ => .ok ((Cursor.start (q'.frame t4.mem) r [`channel_head_idx]).warpBarrierNext syncWarpStmt 1)) := by
    rw [prog]
    exact programWithPhase_next_sync_warp (ss := r) rfl rfl rfl res
  have empty := programWithPhase_segment_sync_warp_empty (slot := slot)
    (layout := (senderInput p (32 * 3 + 0)).signalRegion) (fuel := fuel)
    (lib := libOf p 3 0 plan) (p := q') (ss := r) (σ := t4.mem) rfl rfl rfl res
  have st5 := step.segment (l := l) (s := t4) (a := sender 3 0) (pc := .ok q') pc4 rfl
    (by rw [prog]; exact ha)
    (fun b hb => by rw [prog, empty.2.1, empty.2.2] at hb; simp at hb) (by rw [prog]; exact empty.1)
  have m4 : t4.mem = f.memory := by rw [tm4, tm3]
  refine ⟨_, p1, p2, join run1 (join run2 (.cons st3 (.cons st4 (.cons st5 (.nil _))))), m4, te4, ?_, ?_, ?_, ?_⟩
  · show (t4.history ++ [_]).filterMap Occurrence.event? = _
    simp only [List.filterMap_append, Occurrence.event?, List.filterMap_cons_none, List.filterMap_nil,
      List.append_nil]
    change t4.trace = _
    rw [tt4, tt3, ut2, ut1]
    simp
  · intro b
    show ¬ InFlight ((t4.history ++ [_]).filterMap Occurrence.event?) b
    simp only [List.filterMap_append, Occurrence.event?, List.filterMap_cons_none, List.filterMap_nil,
      List.append_nil]
    change ¬ InFlight t4.trace b
    rw [tt4, tt3]
    exact free_append ufree2 _ (half_no_initiate _ _ _) b
  · refine ⟨fun _ => .ok ((Cursor.start (q'.frame t4.mem) r [`channel_head_idx]).warpBarrierNext syncWarpStmt 1), ?_, ?_⟩
    · show Function.update t4.pc (sender 3 0) _ (sender 3 0) = _
      rw [Function.update_self, nx']
      rfl
    · intro ctx' c' hpo'
      rw [show (32 * 3 + 0 : Nat) = 96 from rfl, hpo] at hpo'
      obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Option.some.inj hpo')
      rw [m4]
      rfl
  · intro b hb
    show Function.update t4.pc (sender 3 0) _ b = _
    rw [Function.update_of_ne hb, tpc4, Function.update_of_ne hb, tpc3, Function.update_of_ne hb, upc2,
      Function.update_of_ne hb, upc1, Function.update_of_ne hb]

/-! ### The named return (round 5, step 4) -/

/-- The named cut `T.sync_threads(responsible_rank, num_threads_per_rank)` at any named phase `k`. -/
private theorem named_cut_at (rd : TileLangNamedBarrier.NamedBarrierReading) (named : List Nat)
    (h1 : 1 ∈ named) (ctx : Worker) (layout : Addr → Option Frontend.SignalRegion.Reading)
    (p : Scale.Cursor) (hp : p.terminal = none) (hs : p.signals = [`channel_head_idx]) {tx : Nat}
    (ha : ctx.agent = .thread cta0 wp tx) (f : Expr.Frame) (r : List Statement) (k : Nat)
    (hid : intAt f `responsible_rank = some 1) (hcnt : intAt f `num_threads_per_rank = some 96)
    (hth' : SyncCut.threadsOf f.names = .ok 768) (hph' : NamedSyncCut.phaseOf 1 f.names = .ok k) :
    cutInWithPhase (namedBarrierSlot rd named) ctx layout (Nested.resume p (k2526NamedStmt :: r)) f =
      .ok (.emitGroup ⟨.thread cta0 wp tx, NamedSyncCut.half named cta0 768 1 96 k, .noValue⟩ []
        (fun _ => .ok ((Cursor.start f r [`channel_head_idx]).namedBarrierNext k2526NamedStmt 1 k))) := by
  have hsite : Cursor.site p.signals k2526NamedStmt = Bool.true := by rw [hs]; decide
  have hunit : Unroll.unitHead? p.signals k2526NamedStmt = none := Unroll.unitHead_site hsite
  have look (n : Name) (i : Int) (h : intAt f n = some i) :
      (Cursor.start f r [`channel_head_idx]).names.lookup n = some (.integer i) := by
    simp only [intAt, Cursor.start] at h ⊢
    split at h
    · rename_i j hj; cases h; exact hj
    · cases h
  rw [cutInWithPhase]
  simp only [Nested.resume, hp]
  split
  · rename_i _ _ _ _ _ hu
    rw [hunit] at hu
    cases hu
  · simp only [UnifiedLaunch.cutAfterWith, Cursor.rest]
    have hdrop : (k2526NamedStmt :: r).dropWhile (fun s => !Cursor.site p.signals s) = k2526NamedStmt :: r := by
      simp [hsite]
    rw [hdrop, hs]
    dsimp only [k2526NamedStmt]
    rw [UnifiedLaunch.resolveCut_named_slot _ rfl, ha]
    exact Cursor.resolveNamedBarrier_thread
      (idExpr := .ident `responsible_rank) (countExpr := .ident `num_threads_per_rank)
      (id := 1) (count := 96) (threads := 768) (k := k)
      rfl (by decide) (by decide)
      (by simp [Expr.eval, Cursor.frame, look _ _ hid, pure, Except.pure])
      (by simp [Expr.eval, Cursor.frame, look _ _ hcnt, pure, Except.pure])
      h1 (by decide) (by decide) hth' hph'

omit hwp in
/-- At the named return the frame is the arrival frame with named phase 1. -/
private theorem return_ready {f : Expr.Frame} (hr : namedReady f = Bool.true) (r : List Statement)
    (M : DistState) :
    intAt (((Cursor.start f r [`channel_head_idx]).namedBarrierNext k2526NamedStmt 1 0).frame M)
        `responsible_rank = some 1 ∧
      intAt (((Cursor.start f r [`channel_head_idx]).namedBarrierNext k2526NamedStmt 1 0).frame M)
        `num_threads_per_rank = some 96 ∧
      SyncCut.threadsOf (((Cursor.start f r [`channel_head_idx]).namedBarrierNext k2526NamedStmt 1 0).frame M).names
        = .ok 768 ∧
      NamedSyncCut.phaseOf 1
        (((Cursor.start f r [`channel_head_idx]).namedBarrierNext k2526NamedStmt 1 0).frame M).names = .ok 1 := by
  have hn : (((Cursor.start f r [`channel_head_idx]).namedBarrierNext k2526NamedStmt 1 0).frame M).names =
      (NamedSyncCut.phaseName 1, .integer 1) :: f.names := rfl
  unfold namedReady at hr
  simp only [Bool.and_eq_true, beq_iff_eq] at hr
  obtain ⟨⟨⟨hid, hcnt⟩, hth⟩, -⟩ := hr
  have hth' : SyncCut.threadsOf f.names = .ok 768 := by split at hth <;> first | assumption | cases hth
  have k1 : (`responsible_rank == NamedSyncCut.phaseName 1) = Bool.false := by decide
  have k2 : (`num_threads_per_rank == NamedSyncCut.phaseName 1) = Bool.false := by decide
  have k3 : (SyncCut.threadsName == NamedSyncCut.phaseName 1) = Bool.false := by decide
  have k4 : (NamedSyncCut.phaseName 1 == NamedSyncCut.phaseName 1) = Bool.true := by decide
  rw [hn]
  refine ⟨?_, ?_, ?_, ?_⟩
  · unfold intAt at hid ⊢; rw [hn]; simp only [List.lookup, k1]; exact hid
  · unfold intAt at hcnt ⊢; rw [hn]; simp only [List.lookup, k2]; exact hcnt
  · unfold SyncCut.threadsOf at hth' ⊢; simp only [List.lookup, k3]; exact hth'
  · unfold NamedSyncCut.phaseOf; simp only [List.lookup, k4]; decide

/-- At a cursor whose next statement is the named barrier, the segment reads and writes
nothing, and the next action is the cut (as `programWithPhase_segment_sync_warp_empty`). -/
private theorem named_head_step {slot : UnifiedLaunch.CutSlot} {ctx : Worker}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {fuel : Nat} {lib : Ops.Library}
    {p : Scale.Cursor} {ss : List Statement} {σ : DistState} {ev : Next (Except String Scale.Cursor)}
    (hpend : p.pending = none) (hs : p.signals = [`channel_head_idx]) (htodo : p.todo = k2526NamedStmt :: ss)
    (hcut : cutInWithPhase slot ctx layout (Nested.resume p (k2526NamedStmt :: ss)) (p.frame σ) = .ok ev) :
    (programWithPhase slot ctx layout fuel lib).next (.ok p) σ = ev ∧
    ((programWithPhase slot ctx layout fuel lib).segment (.ok p)).run σ = some σ ∧
    ((programWithPhase slot ctx layout fuel lib).segment (.ok p)).reads σ = ∅ ∧
    ((programWithPhase slot ctx layout fuel lib).segment (.ok p)).writes σ = ∅ := by
  have hstop : Unroll.stop p.signals k2526NamedStmt = Bool.true := by rw [hs]; decide
  have hchk : checkWithPhase slot ctx layout p (k2526NamedStmt :: ss) (p.frame σ) = .ok () := by
    simp [checkWithPhase, hcut]
  have hwalk : (walkWithPhase slot ctx layout fuel p lib).run (p.frame σ) =
      .ok (p.frame σ, k2526NamedStmt :: ss) := by
    simp only [walkWithPhase, hpend, htodo, LocalWord.writeback, Walk.seq, Fx.ok,
      CursorWhile.walkL, CursorWhile.walkLWith, CursorWhile.walkSWith, k2526NamedStmt,
      show Unroll.stop p.signals (Statement.invoke `T.sync_threads [.pos (.ident `responsible_rank), .pos (.ident `num_threads_per_rank)]) = Bool.true from hstop,
      ↓reduceIte, Walk.leaf, bind, Except.bind]
    have hchk' : checkWithPhase slot ctx layout p ((Statement.invoke `T.sync_threads [.pos (.ident `responsible_rank), .pos (.ident `num_threads_per_rank)]) :: ss) (p.frame σ) = .ok () := hchk
    simp [hchk']
  have hreads : (walkWithPhase slot ctx layout fuel p lib).reads (p.frame σ) = ∅ := by
    simp only [walkWithPhase, hpend, htodo, LocalWord.writeback, Walk.seq, Walk.fx, Fx.seq, Fx.ok,
      Fx.cond, CursorWhile.walkL, CursorWhile.walkLWith, CursorWhile.walkSWith, k2526NamedStmt,
      show Unroll.stop p.signals (Statement.invoke `T.sync_threads [.pos (.ident `responsible_rank), .pos (.ident `num_threads_per_rank)]) = Bool.true from hstop,
      ↓reduceIte, Walk.leaf, List.append_nil, Set.empty_union]
    cases checkWithPhase slot ctx layout p ((Statement.invoke `T.sync_threads [.pos (.ident `responsible_rank), .pos (.ident `num_threads_per_rank)]) :: ss) (p.frame σ) <;> rfl
  have hwrites : (walkWithPhase slot ctx layout fuel p lib).writes (p.frame σ) = ∅ := by
    simp only [walkWithPhase, hpend, htodo, LocalWord.writeback, Walk.seq, Walk.fx, Fx.seq, Fx.ok,
      Fx.cond, CursorWhile.walkL, CursorWhile.walkLWith, CursorWhile.walkSWith, k2526NamedStmt,
      show Unroll.stop p.signals (Statement.invoke `T.sync_threads [.pos (.ident `responsible_rank), .pos (.ident `num_threads_per_rank)]) = Bool.true from hstop,
      ↓reduceIte, Walk.leaf, List.append_nil, Set.empty_union]
    cases checkWithPhase slot ctx layout p ((Statement.invoke `T.sync_threads [.pos (.ident `responsible_rank), .pos (.ident `num_threads_per_rank)]) :: ss) (p.frame σ) <;> rfl
  refine ⟨?_, programWithPhase_segment_run_of_walk hwalk, hreads, hwrites⟩
  show ((walkWithPhase slot ctx layout fuel p lib).run (p.frame σ) >>= fun fr =>
      cutInWithPhase slot ctx layout (Nested.resume p fr.2) fr.1).toOption.getD .finish = ev
  rw [hwalk]
  simp [hcut, bind, Except.bind, Except.toOption]

/-- A named participant at its return (`namedBarrierNext … 1 0`): its empty segment runs to
the named cut at phase 1, whose acquire (`wait ≥ 96` on the named counter `.phase cta0 1`)
fires once the counter is at least 96. -/
private theorem named_return (p : Program) (i fuel : Nat) (plan : Ops.FillPlan)
    (env : Launch Unit) (rd : TileLangNamedBarrier.NamedBarrierReading) (named : List Nat) (h1 : 1 ∈ named)
    (ctx : Worker) (hpa : ProgAt p wp i fuel plan env (namedBarrierSlot rd named) ctx)
    (f : Expr.Frame) (r : List Statement) (hr : namedReady f = Bool.true) (s : Config SenderPC)
    (pc : s.pc (sender wp i) = some (.ready (.ok
      ((Cursor.start f r [`channel_head_idx]).namedBarrierNext k2526NamedStmt 1 0))))
    (hemp : s.pending = [])
    (count : 96 ≤ Counter.value (exchange Bool.true p fuel plan env (namedBarrierSlot rd named)
      (senderWarp p)).initialCount s.trace (.phase cta0 1)) :
    ∃ t, Run (exchange Bool.true p fuel plan env (namedBarrierSlot rd named) (senderWarp p)) s
        [.agent (sender wp i), .agent (sender wp i)] t ∧ t.mem = s.mem ∧ t.pending = [] ∧
      t.trace = s.trace ++ [(sender wp i, NamedSyncCut.half named cta0 768 1 96 1)] ∧
      (∃ c, t.pc (sender wp i) = some (.ready c)) ∧ (∀ b, b ≠ sender wp i → t.pc b = s.pc b) := by
  obtain ⟨prog, ha, hal⟩ := hpa
  let l := exchange Bool.true p fuel plan env (namedBarrierSlot rd named) (senderWarp p)
  let q1 := (Cursor.start f r [`channel_head_idx]).namedBarrierNext k2526NamedStmt 1 0
  have ha' : ctx.agent = .thread cta0 wp (32 * wp + i) := ha
  obtain ⟨g1, g2, g3, g4⟩ := return_ready hr r s.mem
  have cut := named_cut_at rd named h1 ctx (senderInput p (32 * wp + i)).signalRegion q1 rfl rfl ha'
    (q1.frame s.mem) r 1 g1 g2 g3 g4
  obtain ⟨nx, srun, sr, sw⟩ := named_head_step (fuel := fuel) (lib := libOf p wp i plan) (p := q1) (ss := r)
    (σ := s.mem) rfl rfl rfl cut
  have st1 := step.segment (l := l) (s := s) (a := sender wp i) (pc := .ok q1) pc rfl
    (by rw [prog]; exact ha) (fun b hb => by rw [prog, sr, sw] at hb; simp at hb) (by rw [prog]; exact srun)
  let t1 : Config SenderPC := { s with
    history := s.history ++ [.segment (sender wp i) (((l.program (sender wp i)).segment (.ok q1)).reads s.mem)
      (((l.program (sender wp i)).segment (.ok q1)).writes s.mem)]
    pc := Function.update s.pc (sender wp i) (((l.program (sender wp i)).next (.ok q1) s.mem).cursor) }
  have hh : NamedSyncCut.half named cta0 768 1 96 1 = .wait (.phase cta0 1) .ge 96 (.atomic .cta .acquire) := by
    simp [NamedSyncCut.half, NamedSyncCut.phaseObject, TileLangNamedBarrier.namedPhaseObject]
  let k := fun (_ : List (Option VeriTile.Triton.MemCell)) =>
    (Except.ok ((Cursor.start (q1.frame s.mem) r [`channel_head_idx]).namedBarrierNext k2526NamedStmt 1 1) : SenderPC)
  have pc1 : t1.pc (sender wp i) = some (.waiting ⟨sender wp i, .wait (.phase cta0 1) .ge 96 (.atomic .cta .acquire),
      .noValue⟩ [] k) := by
    show Function.update s.pc (sender wp i) _ (sender wp i) = _
    rw [Function.update_self, prog, nx, ← hh]
    rfl
  have tr1 : t1.trace = s.trace := by
    show (s.history ++ [_]).filterMap Occurrence.event? = s.history.filterMap Occurrence.event?
    simp [Occurrence.event?]
  let e : Emission := ⟨sender wp i, .wait (.phase cta0 1) .ge 96 (.atomic .cta .acquire), .noValue⟩
  have ret : FireGroup l (sender wp i) t1.toMachine [e]
      { t1.toMachine with history := t1.history ++ [.issued (sender wp i) e] } [none] := by
    refine FireGroup.cons ?_ ?_ ?_ ?_ (FireGroup.nil _)
    · intro _ _ _ hm; simp [e, Event.accesses] at hm
    · intro _ _ _ hm; simp [e, Event.accesses] at hm
    · rintro (⟨old, hold, _⟩ | ⟨⟨_, _, he⟩, _⟩)
      · have : t1.pending = [] := hemp
        rw [this] at hold; cases hold
      · simp [e] at he
    · exact Fire.wait (l := l) (s := t1.toMachine) (sender wp i) (.phase cta0 1) .ge 96 (.atomic .cta .acquire)
        (Counter.value l.initialCount t1.trace (.phase cta0 1)) rfl (by rw [tr1]; exact count)
  refine ⟨_, .cons st1 (.cons (step.fire pc1 (fun x hx => by
      simp only [List.mem_singleton] at hx; subst x
      change (sender wp i).within (sender wp i); simp [sender, Agent.within]) ret) (.nil _)),
    rfl, hemp, ?_, ⟨_, Function.update_self _ _ _⟩, ?_⟩
  · simp [Machine.trace, Occurrence.event?, e, hh, t1]
  · intro b hb
    show Function.update t1.pc (sender wp i) _ b = _
    rw [Function.update_of_ne hb]
    show Function.update s.pc (sender wp i) _ b = _
    rw [Function.update_of_ne hb]

private def retTurns (wp : Nat) : Nat → Schedule
  | 0 => []
  | n+1 => retTurns wp n ++ [.agent (sender wp n), .agent (sender wp n)]

private def retTrace (wp : Nat) (named : List Nat) : Nat → Trace
  | 0 => []
  | n+1 => retTrace wp named n ++ [(sender wp n, NamedSyncCut.half named cta0 768 1 96 1)]

omit hwp in
private theorem retTrace_bumps (w : Nat) (named : List Nat) (n : Nat) :
    ∀ x ∈ retTrace w named n, ∀ b, x.2.bump? = some b → False := by
  induction n with
  | zero => simp [retTrace]
  | succ n ih =>
    intro x hx b hb
    simp only [retTrace, List.mem_append, List.mem_singleton] at hx
    rcases hx with hx | rfl
    · exact ih x hx b hb
    · simp [NamedSyncCut.half, Event.bump?] at hb

omit hwp in
private theorem mem_retTrace (w : Nat) (named : List Nat) {i n : Nat} (h : i < n) :
    (sender w i, NamedSyncCut.half named cta0 768 1 96 1) ∈ retTrace w named n := by
  induction n with
  | zero => omega
  | succ n ih =>
    simp only [retTrace, List.mem_append, List.mem_singleton]
    by_cases e : i = n
    · subst e; exact .inr rfl
    · exact .inl (ih (by omega))

/-- The named returns of the 32 participants of warp `wp`, in order. -/
private theorem run_returns (p : Program) (fuel : Nat) (plan : Ops.FillPlan) (env : Launch Unit)
    (rd : TileLangNamedBarrier.NamedBarrierReading) (named : List Nat) (h1 : 1 ∈ named) (w₀ : Config SenderPC)
    (e0 : w₀.pending = [])
    (c0 : 96 ≤ Counter.value (exchange Bool.true p fuel plan env (namedBarrierSlot rd named)
      (senderWarp p)).initialCount w₀.trace (.phase cta0 1))
    (r0 : ∀ i, i < 32 → ∃ ctx f r, ProgAt p wp i fuel plan env (namedBarrierSlot rd named) ctx ∧
      namedReady f = Bool.true ∧ w₀.pc (sender wp i) = some (.ready (.ok
        ((Cursor.start f r [`channel_head_idx]).namedBarrierNext k2526NamedStmt 1 0))))
    (n : Nat) (hn : n ≤ 32) :
    ∃ s, Run (exchange Bool.true p fuel plan env (namedBarrierSlot rd named) (senderWarp p)) w₀ (retTurns wp n) s ∧
      s.mem = w₀.mem ∧ s.pending = [] ∧ s.trace = w₀.trace ++ retTrace wp named n ∧
      (∀ i, i < n → ∃ c, s.pc (sender wp i) = some (.ready c)) ∧
      (∀ i, n ≤ i → s.pc (sender wp i) = w₀.pc (sender wp i)) ∧
      (∀ b, (∀ i, i < 32 → b ≠ sender wp i) → s.pc b = w₀.pc b) := by
  induction n with
  | zero => exact ⟨w₀, .nil _, rfl, e0, by simp [retTrace], fun _ h => by omega, fun _ _ => rfl, fun _ _ => rfl⟩
  | succ n ih =>
    obtain ⟨s, run, mem, emp, tr, done, same, oth⟩ := ih (by omega)
    obtain ⟨ctx, f, r, hpa, hr, hpc⟩ := r0 n (by omega)
    obtain ⟨t, st, tmem, temp, ttr, tdone, tother⟩ := named_return p n fuel plan env rd named h1 ctx hpa f r hr s
      (by rw [same n le_rfl]; exact hpc) emp
      (by rw [tr, value_skip _ _ _ _ (fun x hx b hb => (retTrace_bumps _ _ _ x hx b hb).elim)]; exact c0)
    refine ⟨t, join run st, tmem.trans mem, temp, by rw [ttr, tr, retTrace, List.append_assoc], ?_, ?_, ?_⟩
    · intro i hi
      by_cases e : i = n
      · subst e; exact tdone
      · rw [tother _ (by simp [sender]; omega)]; exact done i (by omega)
    · intro i hi
      rw [tother _ (by simp [sender]; omega)]; exact same i (by omega)
    · intro b hb
      rw [tother _ (hb n (by omega))]; exact oth b hb


/-- The schedule of the whole sender launch: the first segments of warps 4 and 5 and of warp
3's lanes 1–31, warp 3's elected sender's seven turns, rounds 2 and 3 of warps 4, 5 and 3,
and the named returns of warps 4, 5 and 3. -/
private def finishTurns : Schedule :=
  turns 4 32 ++ turns 5 32 ++ laneTurns 3 31 ++ turns96 ++
    ((postTurns 4 31 ++ electedTurns 4) ++ namedTurns 4 32) ++
    ((postTurns 5 31 ++ electedTurns 5) ++ namedTurns 5 32) ++
    ((postTurns 3 31 ++ electedTurns 3) ++ namedTurns 3 32) ++
    retTurns 4 32 ++ retTurns 5 32 ++ retTurns 3 32

/-- UNSIGNED. **K25/K26 round 5, step 4: K25.10 and K26.9 fire.** The eight-rank sender
fixture, started by `bindLaunchR`, with the named-barrier slot (`1 ∈ named`) and the sender
launch of warps 3–5 (threads 96–191, the 96 participants of rank 1's named barrier). Warp 3's
elected sender (tx 96) first stores to peer 1's `channel_start_offset[0, 0]` and
`channel_end_offset[0, 0]` (DD:59,61), with the fixture's cell store `DistState.putCell`. Then
warps 4, 5 and 3 run rounds 2 and 3, each on the memory the earlier ones leave, and each of the
96 participants fires its named arrival `T.sync_threads(responsible_rank, num_threads_per_rank)`
(id 1, 96 participants). The named counter reaches 96, and each participant's named acquire
(`wait ≥ 96`, the cut at named phase 1) fires. `finishCheck` is the executable certificate,
checked by `#guard` on both kernels. The premises are the three warp-phase counts and the
named-phase count. -/
theorem exchange_named_barrier_fires (p : Program) (h : finishCheck p = Bool.true) (fuel : Nat) (hf : 0 < fuel)
    (plan : Ops.FillPlan) (env : Launch Unit) (rd : TileLangNamedBarrier.NamedBarrierReading)
    (named : List Nat) (h1 : 1 ∈ named) :
    let l := exchange Bool.true p fuel plan env (namedBarrierSlot rd named) (senderWarp p)
    l.initialCount (WarpSyncCut.phaseObject named cta0 3) = 0 →
    l.initialCount (WarpSyncCut.phaseObject named cta0 4) = 0 →
    l.initialCount (WarpSyncCut.phaseObject named cta0 5) = 0 →
    l.initialCount (.phase cta0 1) = 0 →
    ∃ w, Run l (l.initial (inputMem Bool.false)) finishTurns w ∧ w.pending = [] ∧
      Counter.value l.initialCount w.trace (.phase cta0 1) = 96 ∧
      ∀ v i, (v = 3 ∨ v = 4 ∨ v = 5) → i < 32 →
        (sender v i, NamedSyncCut.half named cta0 768 1 96 1) ∈ w.trace ∧
        ∃ c, w.pc (sender v i) = some (.ready c) := by
  intro l z3 z4 z5 zn
  simp only [finishCheck, Bool.and_eq_true] at h
  obtain ⟨⟨⟨h3l, h4w⟩, h5w⟩, hrest⟩ := h
  cases hpath : path96Of p with
  | none => rw [hpath] at hrest; cases hrest
  | some x =>
  obtain ⟨ctx, pc, F, R⟩ := x
  rw [hpath] at hrest
  simp only [Bool.and_eq_true, beq_iff_eq] at hrest
  obtain ⟨⟨⟨hc4, hn4⟩, hh4⟩, hrest⟩ := hrest
  cases hM4 : namedChain p 4 F.memory 32 with
  | none => rw [hM4] at hrest; cases hrest
  | some M4 =>
  rw [hM4] at hrest
  simp only [Bool.and_eq_true, beq_iff_eq] at hrest
  obtain ⟨⟨⟨hc5, hn5⟩, hh5⟩, hrest⟩ := hrest
  cases hM5 : namedChain p 5 M4 32 with
  | none => rw [hM5] at hrest; cases hrest
  | some M5 =>
  rw [hM5] at hrest
  simp only [Bool.and_eq_true, beq_iff_eq] at hrest
  obtain ⟨⟨hc3, hn3⟩, hh3⟩ := hrest
  have ne : ∀ v w i j : Nat, v ≠ w → sender v i ≠ sender w j := by
    intro v w i j hvw e; simp [sender] at e; omega
  have tr0 : (l.initial (inputMem Bool.false)).trace = [] := rfl
  have init0 : ∀ b, ¬ InFlight (l.initial (inputMem Bool.false)).trace b := by
    rw [tr0]; rintro b ⟨t, ht, _⟩; simp [Transfer.pending] at ht
  -- the first segments
  obtain ⟨s1, r1, m1, e1, t1, f1, a1, -, o1⟩ :=
    run_senders_from (wp := 4) Bool.true p h4w fuel (fun _ => hf) plan env (namedBarrierSlot rd named)
      (l.initial (inputMem Bool.false)) rfl rfl init0 (fun _ _ => rfl) 32 le_rfl
  obtain ⟨s2, r2, m2, e2, t2, f2, a2, -, o2⟩ :=
    run_senders_from (wp := 5) Bool.true p h5w fuel (fun _ => hf) plan env (namedBarrierSlot rd named)
      s1 m1 e1 f1 (fun i _ => o1 _ (fun j _ => ne 5 4 i j (by decide))) 32 le_rfl
  obtain ⟨s3, r3, m3, e3, t3, f3, a3, -, o3⟩ :=
    run_lanes_from (wp := 3) Bool.true p h3l fuel (fun _ => hf) plan env (namedBarrierSlot rd named)
      s2 m2 e2 f2 (fun i _ _ => (o2 _ (fun j _ => ne 3 5 i j (by decide))).trans
        (o1 _ (fun j _ => ne 3 4 i j (by decide)))) 31 le_rfl
  have p30 : s3.pc (sender 3 0) = (l.initial (inputMem Bool.false)).pc (sender 3 0) :=
    (o3 _ (fun i hi _ => by simp [sender]; omega)).trans
      ((o2 _ (fun j _ => ne 3 5 0 j (by decide))).trans (o1 _ (fun j _ => ne 3 4 0 j (by decide))))
  obtain ⟨s4, q1, q2, r4, m4, e4, t4, f4, w30, o4⟩ :=
    elected3_turn p hpath fuel hf plan env (namedBarrierSlot rd named) s3 p30 m3 e3 f3
  have nb4 : ∀ x ∈ [(sender 3 0, Event.access .store q1 (.atomic .sys .relaxed)),
      (sender 3 0, Event.access .store q2 (.atomic .sys .relaxed)),
      (sender 3 0, WarpSyncCut.half named cta0 3 0)], ∀ b, x.2.bump? = some b →
      b.counter = WarpSyncCut.phaseObject named cta0 3 := by
    intro x hx b hb
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hx
    rcases hx with rfl | rfl | rfl
    · simp [Event.bump?] at hb
    · simp [Event.bump?] at hb
    · simp [WarpSyncCut.half, Event.bump?] at hb; rw [← hb]
  -- warp 4
  have c4 : Counter.value l.initialCount s4.trace (WarpSyncCut.phaseObject named cta0 4) = 32 := by
    rw [t4, value_skip _ _ _ _ (fun x hx b hb => by rw [nb4 x hx b hb]; exact warp_ne _ (by decide)),
      t3, value_skip _ _ _ _ (fun x hx b hb => by rw [laneArrivals_bumps 3 _ 31 x hx b hb]; exact warp_ne _ (by decide)),
      t2, value_skip _ _ _ _ (fun x hx b hb => by rw [arrivals_bumps 5 _ 32 x hx b hb]; exact warp_ne _ (by decide)),
      t1, tr0, List.nil_append]
    exact phase_count _ _ z4 32
  obtain ⟨y4, x4, md4, ry4, ty4, -, rx4, tx4, hx4, ex4, fx4, dx4, ox4⟩ :=
    warp_named (wp := 4) (M0 := F.memory) p hc4 hn4 fuel hf plan env rd named h1 hh4 s4 m4 e4 f4 c4
      (fun i hi => by
        have := (a1 i hi).waits
        unfold Waits at this ⊢
        rw [o4 _ (ne 4 3 i 0 (by decide)), o3 _ (fun j _ _ => ne 4 3 i j (by decide)),
          o2 _ (fun j _ => ne 4 5 i j (by decide))]
        exact this)
  have eM4 : M4 = x4.mem := Option.some.inj (hM4.symm.trans hx4)
  subst eM4
  -- warp 5
  have c5 : Counter.value l.initialCount x4.trace (WarpSyncCut.phaseObject named cta0 5) = 32 := by
    rw [tx4, value_skip _ _ _ _ (fun x hx b hb => by
        rw [namedTrace_bumps 4 _ 32 x hx b hb]; exact (warp_ne_named h1 5).symm), ty4,
      value_skip _ _ _ _ (fun x hx b hb => by rw [elected_bumps 4 _ md4 x hx b hb]; exact warp_ne _ (by decide)),
      value_skip _ _ _ _ (fun x hx b hb => by rw [postTrace_bumps 4 _ 31 x hx b hb]; exact warp_ne _ (by decide)),
      t4, value_skip _ _ _ _ (fun x hx b hb => by rw [nb4 x hx b hb]; exact warp_ne _ (by decide)),
      t3, value_skip _ _ _ _ (fun x hx b hb => by rw [laneArrivals_bumps 3 _ 31 x hx b hb]; exact warp_ne _ (by decide)),
      t2]
    show Counter.value l.initialCount (s1.trace ++ arrivals 5 named 32) _ = 32
    rw [arrivals_count, t1, tr0,
      value_skip _ _ [] _ (fun x hx b hb => by rw [arrivals_bumps 4 _ 32 x hx b hb]; exact warp_ne _ (by decide))]
    simp [Counter.value, z5]
  obtain ⟨y5, x5, md5, ry5, ty5, -, rx5, tx5, hx5, ex5, fx5, dx5, ox5⟩ :=
    warp_named (wp := 5) (M0 := x4.mem) p hc5 hn5 fuel hf plan env rd named h1 hh5 x4 rfl ex4 fx4 c5
      (fun i hi => by
        have := (a2 i hi).waits
        unfold Waits at this ⊢
        rw [ox4 _ (fun j _ => ne 5 4 i j (by decide)), o4 _ (ne 5 3 i 0 (by decide)),
          o3 _ (fun j _ _ => ne 5 3 i j (by decide))]
        exact this)
  have eM5 : M5 = x5.mem := Option.some.inj (hM5.symm.trans hx5)
  subst eM5
  -- warp 3
  have h31 : Counter.value l.initialCount s3.trace (WarpSyncCut.phaseObject named cta0 3) = 31 := by
    rw [t3]
    show Counter.value l.initialCount (s2.trace ++ laneArrivals 3 named 31) _ = 31
    rw [laneArrivals_count, t2,
      value_skip _ _ _ _ (fun x hx b hb => by rw [arrivals_bumps 5 _ 32 x hx b hb]; exact warp_ne _ (by decide)),
      t1, tr0, value_skip _ _ [] _ (fun x hx b hb => by rw [arrivals_bumps 4 _ 32 x hx b hb]; exact warp_ne _ (by decide))]
    simp [Counter.value, z3]
  have c3 : Counter.value l.initialCount x5.trace (WarpSyncCut.phaseObject named cta0 3) = 32 := by
    rw [tx5, value_skip _ _ _ _ (fun x hx b hb => by
        rw [namedTrace_bumps 5 _ 32 x hx b hb]; exact (warp_ne_named h1 3).symm), ty5,
      value_skip _ _ _ _ (fun x hx b hb => by rw [elected_bumps 5 _ md5 x hx b hb]; exact warp_ne _ (by decide)),
      value_skip _ _ _ _ (fun x hx b hb => by rw [postTrace_bumps 5 _ 31 x hx b hb]; exact warp_ne _ (by decide)),
      tx4, value_skip _ _ _ _ (fun x hx b hb => by
        rw [namedTrace_bumps 4 _ 32 x hx b hb]; exact (warp_ne_named h1 3).symm), ty4,
      value_skip _ _ _ _ (fun x hx b hb => by rw [elected_bumps 4 _ md4 x hx b hb]; exact warp_ne _ (by decide)),
      value_skip _ _ _ _ (fun x hx b hb => by rw [postTrace_bumps 4 _ 31 x hx b hb]; exact warp_ne _ (by decide)),
      t4, Counter.value, List.foldl_append]
    unfold Counter.value at h31
    rw [h31]
    simp [WarpSyncCut.half, Event.bump?, SignalOp.apply]
    all_goals rfl
  obtain ⟨y3, x3, md3, ry3, ty3, -, rx3, tx3, -, ex3, fx3, dx3, ox3⟩ :=
    warp_named (wp := 3) (M0 := x5.mem) p hc3 hn3 fuel hf plan env rd named h1 hh3 x5 rfl ex5 fx5 c3
      (fun i hi => by
        by_cases i0 : i = 0
        · subst i0
          have := w30
          unfold Waits at this ⊢
          rw [ox5 _ (fun j _ => ne 3 5 0 j (by decide)), ox4 _ (fun j _ => ne 3 4 0 j (by decide))]
          exact this
        · have := (a3 i (by omega) (by omega)).waits
          unfold Waits at this ⊢
          rw [ox5 _ (fun j _ => ne 3 5 i j (by decide)), ox4 _ (fun j _ => ne 3 4 i j (by decide)),
            o4 _ (by simp [sender]; omega)]
          exact this)
  -- the named counter
  have hn : ∀ w', WarpSyncCut.phaseObject named cta0 w' ≠ .phase cta0 1 := warp_ne_named h1
  have cN : Counter.value l.initialCount x3.trace (.phase cta0 1) = 96 := by
    rw [tx3, namedTrace_count, ty3,
      value_skip _ _ _ _ (fun x hx b hb => by rw [elected_bumps 3 _ md3 x hx b hb]; exact hn 3),
      value_skip _ _ _ _ (fun x hx b hb => by rw [postTrace_bumps 3 _ 31 x hx b hb]; exact hn 3),
      tx5, namedTrace_count, ty5,
      value_skip _ _ _ _ (fun x hx b hb => by rw [elected_bumps 5 _ md5 x hx b hb]; exact hn 5),
      value_skip _ _ _ _ (fun x hx b hb => by rw [postTrace_bumps 5 _ 31 x hx b hb]; exact hn 5),
      tx4, namedTrace_count, ty4,
      value_skip _ _ _ _ (fun x hx b hb => by rw [elected_bumps 4 _ md4 x hx b hb]; exact hn 4),
      value_skip _ _ _ _ (fun x hx b hb => by rw [postTrace_bumps 4 _ 31 x hx b hb]; exact hn 4),
      t4, value_skip _ _ _ _ (fun x hx b hb => by rw [nb4 x hx b hb]; exact hn 3),
      t3, value_skip _ _ _ _ (fun x hx b hb => by rw [laneArrivals_bumps 3 _ 31 x hx b hb]; exact hn 3),
      t2, value_skip _ _ _ _ (fun x hx b hb => by rw [arrivals_bumps 5 _ 32 x hx b hb]; exact hn 5),
      t1, tr0, value_skip _ _ [] _ (fun x hx b hb => by rw [arrivals_bumps 4 _ 32 x hx b hb]; exact hn 4)]
    simp [Counter.value, zn]
  -- the named returns
  obtain ⟨z4', rz4, -, ez4, tz4, dz4, -, oz4⟩ := run_returns (wp := 4) p fuel plan env rd named h1 x3 ex3
    (by rw [cN]) (fun i hi => by
      rw [ox3 _ (fun j _ => ne 4 3 i j (by decide)), ox5 _ (fun j _ => ne 4 5 i j (by decide))]
      exact dx4 i hi) 32 le_rfl
  have cz4 : Counter.value l.initialCount z4'.trace (.phase cta0 1) = 96 := by
    rw [tz4, value_skip _ _ _ _ (fun x hx b hb => (retTrace_bumps _ _ _ x hx b hb).elim), cN]
  obtain ⟨z5', rz5, -, ez5, tz5, dz5, -, oz5⟩ := run_returns (wp := 5) p fuel plan env rd named h1 z4' ez4
    (by rw [cz4]) (fun i hi => by
      rw [oz4 _ (fun j _ => ne 5 4 i j (by decide)), ox3 _ (fun j _ => ne 5 3 i j (by decide))]
      exact dx5 i hi) 32 le_rfl
  have cz5 : Counter.value l.initialCount z5'.trace (.phase cta0 1) = 96 := by
    rw [tz5, value_skip _ _ _ _ (fun x hx b hb => (retTrace_bumps _ _ _ x hx b hb).elim), cz4]
  obtain ⟨z3', rz3, -, ez3, tz3, dz3, -, oz3⟩ := run_returns (wp := 3) p fuel plan env rd named h1 z5' ez5
    (by rw [cz5]) (fun i hi => by
      rw [oz5 _ (fun j _ => ne 3 5 i j (by decide)), oz4 _ (fun j _ => ne 3 4 i j (by decide))]
      exact dx3 i hi) 32 le_rfl
  refine ⟨z3', join (join (join (join (join (join (join (join (join r1 r2) r3) r4) (join ry4 rx4))
      (join ry5 rx5)) (join ry3 rx3)) rz4) rz5) rz3, ez3,
    by rw [tz3, value_skip _ _ _ _ (fun x hx b hb => (retTrace_bumps _ _ _ x hx b hb).elim), cz5], ?_⟩
  rintro v i (rfl | rfl | rfl) hi
  · exact ⟨by rw [tz3]; exact List.mem_append_right _ (mem_retTrace 3 _ hi), dz3 i hi⟩
  · refine ⟨by rw [tz3, tz5, tz4]; exact List.mem_append_left _ (List.mem_append_left _
      (List.mem_append_right _ (mem_retTrace 4 _ hi))), ?_⟩
    rw [oz3 _ (fun j _ => ne 4 3 i j (by decide)), oz5 _ (fun j _ => ne 4 5 i j (by decide))]
    exact dz4 i hi
  · refine ⟨by rw [tz3, tz5]; exact List.mem_append_left _ (List.mem_append_right _ (mem_retTrace 5 _ hi)), ?_⟩
    rw [oz3 _ (fun j _ => ne 5 3 i j (by decide))]
    exact dz5 i hi

end

/-! ## Axiom audit -/

#axiomsClean VeriTile.Tests.TileScaleClearedRowsGuard.exchange_sender_arrives
#axiomsClean VeriTile.Tests.TileScaleClearedRowsGuard.exchange_sender_reaches_wait
#axiomsClean VeriTile.Tests.TileScaleClearedRowsGuard.exchange_senders_second_barrier
#axiomsClean VeriTile.Tests.TileScaleClearedRowsGuard.exchange_warp4_named_arrivals
#axiomsClean VeriTile.Tests.TileScaleClearedRowsGuard.exchange_warps45_named_arrivals
#axiomsClean VeriTile.Tests.TileScaleClearedRowsGuard.exchange_named_barrier_fires
#axiomsClean VeriTile.Tests.TileScaleClearedRowsGuard.exchange_elected_wait_access
#axiomsClean VeriTile.Tests.TileScaleClearedRowsGuard.exchange_sender_wait_resolves
#axiomsClean VeriTile.Tests.TileScaleClearedRowsGuard.exchange_sender_wait_refusal
#axiomsClean VeriTile.Tests.TileScaleClearedRowsGuard.exchange_entry_fault

#axiomsClean VeriTile.Tests.TileScaleClearedRowsGuard.k25_3_10_exchange
#axiomsClean VeriTile.Tests.TileScaleClearedRowsGuard.k26_3_9_exchange

#axiomsClean VeriTile.Tests.TileScaleClearedRowsGuard.namedBarrierSlot_sound
#axiomsClean VeriTile.Tests.TileScaleClearedRowsGuard.programWith_next_invoke
#axiomsClean VeriTile.Tests.TileScaleClearedRowsGuard.k25_3_syncWarp_on_launch
#axiomsClean VeriTile.Tests.TileScaleClearedRowsGuard.k25_10_namedBarrier_on_launch
#axiomsClean VeriTile.Tests.TileScaleClearedRowsGuard.k25_10_launch_footprints
#axiomsClean VeriTile.Tests.TileScaleClearedRowsGuard.k2526_named_cut_sound
#axiomsClean VeriTile.Tests.TileScaleClearedRowsGuard.k26_3_syncWarp_on_launch
#axiomsClean VeriTile.Tests.TileScaleClearedRowsGuard.k26_9_namedBarrier_on_launch
#axiomsClean VeriTile.Tests.TileScaleClearedRowsGuard.k26_9_launch_footprints
#axiomsClean VeriTile.Tests.TileScaleClearedRowsGuard.k28_5_syncWarp_passLevel
#axiomsClean VeriTile.Tests.TileScaleClearedRowsGuard.k28_8_namedBarrier_passLevel

end VeriTile.Tests.TileScaleClearedRowsGuard
