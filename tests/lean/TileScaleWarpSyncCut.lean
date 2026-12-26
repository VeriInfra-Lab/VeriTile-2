import VeriTile.TileLang.Scale.WarpSyncCut
import bench.tilelang.deepep_v1.intranode.References.DispatchPatched
import bench.tilelang.deepep_v1.intranode.References.CachedDispatchPatched

/-! #2597 (owner list 84 item 4, reading (a)), UNSIGNED candidate. The warp-scope barrier cut of
`T.sync_warp()` (`WarpSyncCut`, `Cursor.resolveCutWithWarp`): events, distinct refusals, counter
isolation, the reuse question for #1557's named-barrier object, and the K25/K26 sender-round sites
from the quoted references. -/
namespace TileScaleWarpSyncCutTests
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale

private def cur (names : List (Name × Expr.Scalar)) : Cursor := ⟨names, [], none, [], [], none, none⟩
private def blk (n : Int) : List (Name × Expr.Scalar) := [(SyncCut.threadsName, .integer n)]
private def sw : Statement := .invoke `T.sync_warp []
private def cta : Cta := ⟨0, [0]⟩

/-- The refusal text of a cut, or `""` when it emits. -/
private def refusal (r : Except String (Next (Except String Cursor))) : String :=
  match r with
  | .error e => e
  | .ok _ => ""

/-! ## Events -/

-- Warp 1 of a 64-thread block, phase 0: the arrival on warp 1's counter.
example : (cur (blk 64)).resolveWarpBarrier [] sw (.thread cta 1 33) =
    .ok (.emitGroup ⟨.thread cta 1 33, WarpSyncCut.half [] cta 1 0, .noValue⟩ []
      fun _ => .ok ((cur (blk 64)).warpBarrierNext sw 0)) :=
  Cursor.resolveWarpBarrier_spec [] _ _ rfl rfl (by decide) (by decide)

-- Phase 3 (the second call's return) waits for `2 * 32` arrivals.
example : WarpSyncCut.half [] cta 0 3 =
    .wait (.phase cta (Primitive.warpPhaseId [] 0)) .ge 64 (.atomic .cta .acquire) := rfl

-- The arrival keeps the statement at the head of `todo`; the return drops it.
#guard ((cur (blk 64)).warpBarrierNext sw 0).todo.length == 1
#guard ((cur (blk 64)).warpBarrierNext sw 1).todo.length == 0
#guard WarpSyncCut.phaseOf ((cur (blk 64)).warpBarrierNext sw 4).names == .ok 5

/-! ## Distinct refusals -/

#guard refusal ((cur []).resolveWarpBarrier [] sw (.thread cta 0 0)) == "sync_warp needs the block thread count"
#guard refusal ((cur (blk 0)).resolveWarpBarrier [] sw (.thread cta 0 0)) == "sync_warp needs a positive block thread count"
#guard refusal ((cur (blk 100)).resolveWarpBarrier [] sw (.thread cta 0 0)) == "sync_warp needs a block of whole warps"
#guard refusal ((cur (blk 64)).resolveWarpBarrier [] sw (.thread cta 2 64)) == "sync_warp: warp index outside the block"
#guard refusal ((cur (blk 64)).resolveWarpBarrier [] sw (.cta cta)) == "sync_warp needs a thread agent"
#guard refusal ((cur ((WarpSyncCut.phaseName, .integer (-1)) :: blk 64)).resolveWarpBarrier [] sw (.thread cta 0 0)) ==
  "negative warp barrier phase"
#guard refusal ((cur ((WarpSyncCut.phaseName, .boolean Bool.true) :: blk 64)).resolveWarpBarrier [] sw (.thread cta 0 0)) ==
  "warp barrier phase is not an integer"
example (q : Cursor) (a : Agent) (layout) :
    q.resolveCutWithWarp (.invoke `T.sync_warp [.pos (.integer (2 ^ 32 - 1))]) a layout =
      .error "sync_warp with a mask has no reading" := rfl
-- The base cut keeps its own refusal; the additive cut is opt-in.
example (q : Cursor) (a : Agent) (layout) :
    q.resolveCut sw a layout = .error "sync_warp has no warp-barrier cut" := by
  simp [sw, Cursor.resolveCut]

/-! ## Isolation and the reuse question (#1557) -/

-- Two warps, the block barrier, and every named id are on different counters.
example : WarpSyncCut.phaseObject [] cta 0 ≠ WarpSyncCut.phaseObject [] cta 1 :=
  WarpSyncCut.phaseObject_ne cta (by decide)
example : WarpSyncCut.phaseObject [] cta 3 ≠ SyncCut.phaseObject cta 512 :=
  WarpSyncCut.phaseObject_ne_syncCut cta (by decide)
-- K25 with 8 ranks: named ids 0..7 (rank numbers). Warp 0's counter is none of them ...
example (id : Nat) (h : id ∈ List.range 8) : WarpSyncCut.phaseObject (List.range 8) cta 0 ≠ .phase cta id :=
  WarpSyncCut.phaseObject_ne_named h cta 0
-- ... while #1557's object for "id = warp number" would be the group barrier of rank 0, which
-- #1557 decision (c) also puts on the block counter: the reuse aliases, so it is not taken.
#guard Primitive.warpPhaseId (List.range 8) 0 == 8
#guard (List.range 8).contains 0 && !(List.range 8).contains (Primitive.warpPhaseId (List.range 8) 0)
-- Why the exposed cut fixes `named = []` (pre-review item 1): with a non-empty list against
-- `resolveCut`'s block counter, warp 1 of `List.range 8` IS the `T.sync_threads()` counter of a
-- 256-thread block (both `.phase cta 9`). The isolation facts hold only for one list on both sides.
example : WarpSyncCut.phaseObject (List.range 8) cta 1 = SyncCut.phaseObject cta 256 := rfl

/-! ## The K25 and K26 sender rounds (`DD:333-339`, `DD:602-608`) -/

private partial def findWhile (p : Value → Bool) : List Statement → Option (List Statement)
  | [] => none
  | s :: ss =>
    let inner := match s with
      | .whileLoop c b => if p c then some b else findWhile p b
      | .branch _ y n => findWhile p y <|> findWhile p n
      | .loop _ _ _ b | .kernel _ _ b | .role _ b => findWhile p b
      | _ => none
    inner <|> findWhile p ss

private def body (p : Program) : List Statement :=
  match p.definition with
  | .factory _ _ pf _ => pf.body
  | .direct fn => fn.body

private def outer : Value := .binary .lt (.ident `token_idx) (.ident `token_end_idx)
private def round (p : Program) : List Statement := (findWhile (reprStr · == reprStr outer) (body p)).getD []
private def k25Round := round VeriTile.Bench.References.DispatchPatched.programP1P2
private def k26Round := round VeriTile.Bench.References.CachedDispatchPatched.programP1

-- The second statement of each round is the operand-free `T.sync_warp()` that this cut reads;
-- for a 256-thread block it emits for each of the 8 warps.
private def emits (r : List Statement) : Bool :=
  match r[1]? with
  | some (Statement.invoke `T.sync_warp []) =>
    (List.range 8).all fun w => refusal ((cur (blk 256)).resolveWarpBarrier [] sw (.thread cta w (32 * w))) == ""
  | _ => Bool.false
#guard emits k25Round
#guard emits k26Round

end TileScaleWarpSyncCutTests
