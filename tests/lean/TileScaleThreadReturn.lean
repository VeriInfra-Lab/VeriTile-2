import VeriTile.TileLang.Scale.ThreadReturn
import bench.tilelang.deepep_v1.intranode.References
import bench.tilelang.deepep_v1.intranode.NcAdmission

/-! #2804 F11. `T.thread_return()` on the DeepEP site K27 `DC:44`–`DC:45`
(`cached_notify_combine_main`, scan CTAs: `if rank_id >= num_ranks: T.thread_return()`), taken
from the quoted reference, and the #2821 review's divergent-return probe. -/
namespace TileScaleThreadReturnTests
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale

private def kernelBody (p : Program) : List Statement :=
  match p.definition with
  | .factory _ _ pf _ => match pf.body.find? (fun | .kernel .. => Bool.true | _ => Bool.false) with
    | some (.kernel _ _ b) => b
    | _ => []
  | _ => []

private def k27 := kernelBody VeriTile.Bench.References.CachedNotifyCombine.program

private def ret : Statement := .invoke `T.thread_return []
private def sync : Statement := .invoke `T.sync_threads []
private def tid : Statement := .assign (.variable `tx) (.call `T.get_thread_binding [])
private def yTx : Statement := .assign (.variable `y) (.ident `tx)

private def isOk {α : Type} : Except String α → Bool
  | .ok _ => Bool.true
  | .error _ => Bool.false

private def errorOf {α : Type} : Except String α → String
  | .ok _ => ""
  | .error e => e

/-- `DC:44` `if rank_id >= num_ranks:` with arm `DC:45` `T.thread_return()`. -/
private def dc44 : Value := .binary .ge (.ident `rank_id) (.ident `num_ranks)

/-- The `else` arm of `if bx == 0` (the scan CTAs). -/
private def scanArm : List Statement → List Statement
  | [_, .branch _ _ no] => no
  | _ => []

/-! ## Positive: K27 -/

-- The quoted body has the return at `DC:44`–`DC:45`, in the scan arm.
#guard ThreadReturn.hasReturn k27
#guard (scanArm k27).contains (.branch dc44 [ret] [])
-- After `elim` the body has no return, and `DC:44` holds the rest of the scan arm in its
-- `else` arm, so the scan sites after it run only on threads with `rank_id < num_ranks`.
#guard match ThreadReturn.elim k27 [] with
  | .ok b => !ThreadReturn.hasReturn b &&
    (scanArm b).any fun | .branch c [] (_ :: _) => c == dc44 | _ => Bool.false
  | .error _ => Bool.false
-- The barriers of K27 are in the `bx == 0` arm only, so the extended check passes.
#guard isOk (ThreadReturn.uniformCheck k27)

/-! ## Refusal -/

-- The #2821 review's probe: a return under `tx < 1`, then a CTA barrier. Before F11 the
-- check passed it (DL-120); now it is refused.
#guard isOk (Nested.uniformCheck [tid, .branch (.binary .lt (.ident `tx) (.integer 1)) [ret] [], sync])
#guard errorOf (ThreadReturn.uniformCheck
  [tid, .branch (.binary .lt (.ident `tx) (.integer 1)) [ret] [], sync]) == Nested.divergentRefusal
-- The same probe with the return in the `else` arm, and one nested a level deeper.
#guard errorOf (ThreadReturn.uniformCheck
  [tid, .branch (.binary .lt (.ident `tx) (.integer 1)) [yTx] [ret], sync]) == Nested.divergentRefusal
#guard errorOf (ThreadReturn.uniformCheck [tid, .branch (.binary .eq (.ident `bx) (.integer 0))
  [.branch (.binary .lt (.ident `tx) (.integer 1)) [ret] []] [], sync]) == Nested.divergentRefusal
-- A return under a CTA-uniform condition before a barrier is admitted.
#guard isOk (ThreadReturn.uniformCheck
  [tid, .branch (.binary .eq (.ident `bx) (.integer 0)) [ret] [], sync])
-- A return inside a loop is refused by name.
#guard errorOf (ThreadReturn.elim [.loop [`i] `T.serial [.pos (.integer 4)] [ret]] []) ==
  ThreadReturn.loopRefusal
-- A top-level return drops the rest.
#guard match ThreadReturn.elim [yTx, ret, sync] [] with
  | .ok [s] => s == yTx
  | _ => Bool.false

/-- A refused body starts no participant. -/
example (env : Launch Unit) (σ : DistState) (threads : Agent → Option ScaleArgs) (actor : Agent) :
    (ThreadReturn.threadLaunch env σ threads
      [tid, .branch (.binary .lt (.ident `tx) (.integer 1)) [ret] [], sync] [] none).start actor =
      (threads actor).map fun _ => .error Nested.divergentRefusal := by
  have he : ThreadReturn.elim [tid, .branch (.binary .lt (.ident `tx) (.integer 1)) [ret] [], sync] [] =
      .ok [tid, .branch (.binary .lt (.ident `tx) (.integer 1)) [] [sync]] := by
    simp [ThreadReturn.elim, ThreadReturn.hasReturn, ThreadReturn.isReturn, Macro.anyNestedList,
      Macro.anyNested, tid, ret, sync, bind, Except.bind, pure, Except.pure]
  have hu : Nested.uniformCheck [tid, .branch (.binary .lt (.ident `tx) (.integer 1)) [] [sync]] =
      .error Nested.divergentRefusal := by rfl
  exact ThreadReturn.threadLaunch_refused (by simp [ThreadReturn.uniformCheck, he, hu, bind, Except.bind]) actor

#print axioms ThreadReturn.elim_nil
#print axioms ThreadReturn.elim_return
#print axioms ThreadReturn.elim_branch
#print axioms ThreadReturn.elim_of_not_hasReturn
#print axioms ThreadReturn.uniformCheck_ok
#print axioms ThreadReturn.uniformCheck_of_not_hasReturn
#print axioms ThreadReturn.threadLaunch_eq
#print axioms ThreadReturn.threadLaunch_start
#print axioms ThreadReturn.threadLaunch_refused

end TileScaleThreadReturnTests
