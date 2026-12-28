import VeriTile.TileLang.Scale.ThreadReturn
import VeriTile.TileLang.Scale.NestedLaunchAt
import VeriTile.TileLang.Scale.Scoped
import VeriTile.TileLang.Scale.BlocksCutMeta
import VeriTile.TileLang.Scale.SyncCutMeta
import VeriTile.TileLang.Ops.GemmSupportConservative
import VeriTile.Meta.StatementAudit
import bench.tilelang.deepep_v1.intranode.References.CachedNotifyCombinePatched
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


/-! ## F11 wired into `Nested.threadLaunchAt` and `WarpShuffle.generatedStart` (#2804)

`Nested.threadLaunchAt` (`Unroll.threadLaunchLib`) checks `ThreadReturn.uniformCheck` and
`WarpShuffle.generatedStart` runs `ThreadReturn.elim` before lowering and rewriting, so K27's
`DC:45` (patched 49) `T.thread_return()` is eliminated before reaching the cursor walk. -/

/-- Divergent `T.thread_return()` before a CTA barrier is refused by `Nested.threadLaunchAt`. -/
theorem divergent_return_nested_refused (plan : Ops.FillPlan) (env : Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) (actor : Agent) :
    (Nested.threadLaunchAt plan env σ threads
      [tid, .branch (.binary .lt (.ident `tx) (.integer 1)) [ret] [], sync] [] none).start actor =
      (threads actor).map fun _ => .error Nested.divergentRefusal := by
  have he : ThreadReturn.elim [tid, .branch (.binary .lt (.ident `tx) (.integer 1)) [ret] [], sync] [] =
      .ok [tid, .branch (.binary .lt (.ident `tx) (.integer 1)) [] [sync]] := by
    simp [ThreadReturn.elim, ThreadReturn.hasReturn, ThreadReturn.isReturn, Macro.anyNestedList,
      Macro.anyNested, tid, ret, sync, bind, Except.bind, pure, Except.pure]
  have hu : Nested.uniformCheck [tid, .branch (.binary .lt (.ident `tx) (.integer 1)) [] [sync]] =
      .error Nested.divergentRefusal := by rfl
  exact Nested.threadLaunchAt_refused (by simp [ThreadReturn.uniformCheck, he, hu, bind, Except.bind]) actor

/-- `T.thread_return()` inside a loop is refused by `Nested.threadLaunchAt`. -/
theorem loop_return_nested_refused (plan : Ops.FillPlan) (env : Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) (actor : Agent) :
    (Nested.threadLaunchAt plan env σ threads
      [.loop [`i] `T.serial [.pos (.integer 4)] [ret]] [] none).start actor =
      (threads actor).map fun _ => .error ThreadReturn.loopRefusal := by
  have he : ThreadReturn.elim [.loop [`i] `T.serial [.pos (.integer 4)] [ret]] [] =
      .error ThreadReturn.loopRefusal := by
    simp +decide [ThreadReturn.elim, ret]
  exact Nested.threadLaunchAt_refused (by simp [ThreadReturn.uniformCheck, he, bind, Except.bind]) actor

/-- `T.thread_return()` inside a loop is refused by `WarpShuffle.generatedStart`. -/
theorem loop_return_generatedStart_refused (a : ScaleArgs) (σ : DistState) (signals : List Name) :
    WarpShuffle.generatedStart a σ [.loop [`i] `T.serial [.pos (.integer 4)] [ret]] signals =
      .error ThreadReturn.loopRefusal := by
  have he : ThreadReturn.elim [.loop [`i] `T.serial [.pos (.integer 4)] [ret]] [] =
      .error ThreadReturn.loopRefusal := by
    simp +decide [ThreadReturn.elim, ret]
  simp [WarpShuffle.generatedStart, he, bind, Except.bind]

/-! ### K27 (`N = 1`, `C = 1`, `M = 0`): `scan32_walk_runs_elim_110` on the generated body -/

/-- `T.clear(n)`. -/
private def clearCall (n : Name) : Statement := .invoke `T.clear [.pos (.ident n)]

/-- Patched 40, after the F14 lowering (the cell is the hoisted allocation). -/
private def acq : Statement :=
  .assign (.variable `barrier_acq) (.call `T.alloc_var [.pos (.string "int32")])

/-- Patched 42, with the F14 scalar rewrite `barrier_acq` → `barrier_acq[0]`. -/
private def ld42 : Statement :=
  .invoke `T.ld [.pos (.index `barrier_signal [.atIndex (.ident `tx)]),
    .pos (.index `barrier_acq [.atIndex (.integer 0)]),
    .keyword `sem (.string "acquire"), .keyword `scope (.string "sys")]

/-- Patched 41–42. -/
private def if41 : Statement := .branch (.binary .lt (.ident `tx) (.ident `num_ranks)) [ld42] []

/-- Patched 43. -/
private def sync43 : Statement := .invoke `T.sync_threads []

/-- The clear arm (`DC:36`–`DC:39`, patched 40–43). -/
private def k27Clear : List Statement :=
  [Cursor.rendezvousCall Bool.false `barrier_signal, clearCall `channel_head_idx,
   clearCall `channel_tail_idx, Cursor.rendezvousCall Bool.true `barrier_signal, acq, if41, sync43]

/-- The scan arm (`DC:41`–`DC:69`, patched 45–73), as `Program.threadBody` lowers it. -/
private def k27Scan : List Statement :=
  [Statement.assign
     (Place.variable `channel_id)
     (Value.binary
       (Binary.sub)
       (Value.ident `bx)
       (Value.integer 1)),
   Statement.assign
     (Place.variable `rank_id)
     (Value.binary
       (Binary.floorDiv)
       (Value.ident `tx)
       (Value.integer 32)),
   Statement.assign
     (Place.variable `lane_id)
     (Value.binary
       (Binary.mod)
       (Value.ident `tx)
       (Value.integer 32)),
   Statement.branch
     (Value.binary
       (Binary.ge)
       (Value.ident `rank_id)
       (Value.ident `num_ranks))
     [Statement.invoke `T.thread_return []]
     [],
   Statement.assign
     (Place.variable `tokens_per_channel)
     (Value.call
       `T.ceildiv
       [Argument.pos (Value.ident `num_recv_tokens),
        Argument.pos (Value.ident `num_channels)]),
   Statement.assign
     (Place.variable `token_start_idx)
     (Value.call
       `T.min
       [Argument.pos
          (Value.binary
            (Binary.mul)
            (Value.ident `tokens_per_channel)
            (Value.ident `channel_id)),
        Argument.pos (Value.ident `num_recv_tokens)]),
   Statement.assign
     (Place.variable `token_end_idx)
     (Value.call
       `T.min
       [Argument.pos
          (Value.binary
            (Binary.add)
            (Value.ident `token_start_idx)
            (Value.ident `tokens_per_channel)),
        Argument.pos (Value.ident `num_recv_tokens)]),
   Statement.assign
     (Place.variable `last_head)
     (Value.call
       `T.alloc_var
       [Argument.pos (Value.string "int32")]),
   Statement.assign
     (Place.index `last_head [Index.atIndex (Value.integer 0)])
     (Value.integer 33554432),
   Statement.loop
     [`token_idx_tail]
     `T.serial
     [Argument.pos
        (Value.binary
          (Binary.sub)
          (Value.ident `token_end_idx)
          (Value.integer 1)),
      Argument.pos
        (Value.binary
          (Binary.sub)
          (Value.ident `token_start_idx)
          (Value.integer 1)),
      Argument.pos (Value.neg (Value.integer 32))]
     [Statement.assign
        (Place.variable `token_idx)
        (Value.binary
          (Binary.sub)
          (Value.ident `token_idx_tail)
          (Value.ident `lane_id)),
      Statement.assign
        (Place.variable `current_head)
        (Value.call
          `T.alloc_var
          [Argument.pos (Value.string "int32")]),
      Statement.branch
        (Value.binary
          (Binary.ge)
          (Value.ident `token_idx)
          (Value.ident `token_start_idx))
        [Statement.invoke
           `T.ld
           [Argument.pos
              (Value.index
                `send_head
                [Index.atIndex (Value.ident `token_idx),
                 Index.atIndex (Value.ident `rank_id)]),
            Argument.pos
              (Value.index
                `current_head
                [Index.atIndex (Value.integer 0)]),
            Argument.keyword `nc (Value.boolean Bool.true)]]
        [Statement.assign
           (Place.index
             `current_head
             [Index.atIndex (Value.integer 0)])
           (Value.neg (Value.integer 1))],
      Statement.assign
        (Place.variable `expected_head)
        (Value.call
          `T.alloc_var
          [Argument.pos (Value.string "int32")]),
      Statement.assign
        (Place.index
          `expected_head
          [Index.atIndex (Value.integer 0)])
        (Value.integer 0),
      Statement.loop
        [`j]
        `T.serial
        [Argument.pos
           (Value.call
             `T.min
             [Argument.pos (Value.integer 32),
              Argument.pos
                (Value.binary
                  (Binary.add)
                  (Value.binary
                    (Binary.sub)
                    (Value.ident `token_idx_tail)
                    (Value.ident `token_start_idx))
                  (Value.integer 1))])]
        [Statement.assign
           (Place.variable `head)
           (Value.call
             `T.tvm_warp_shuffle
             [Argument.pos (Value.neg (Value.integer 1)),
              Argument.pos
                (Value.index
                  `current_head
                  [Index.atIndex (Value.integer 0)]),
              Argument.pos (Value.ident `j),
              Argument.pos (Value.integer 32),
              Argument.pos (Value.integer 32)]),
         Statement.branch
           (Value.binary
             (Binary.lt)
             (Value.ident `head)
             (Value.integer 0))
           [Statement.branch
              (Value.binary
                (Binary.eq)
                (Value.ident `lane_id)
                (Value.ident `j))
              [Statement.assign
                 (Place.index
                   `expected_head
                   [Index.atIndex (Value.integer 0)])
                 (Value.binary
                   (Binary.sub)
                   (Value.neg
                     (Value.index
                       `last_head
                       [Index.atIndex (Value.integer 0)]))
                   (Value.integer 1))]
              []]
           [Statement.assign
              (Place.index
                `last_head
                [Index.atIndex (Value.integer 0)])
              (Value.ident `head)]],
      Statement.branch
        (Value.binary
          (Binary.and)
          (Value.binary
            (Binary.lt)
            (Value.index
              `current_head
              [Index.atIndex (Value.integer 0)])
            (Value.integer 0))
          (Value.binary
            (Binary.ge)
            (Value.ident `token_idx)
            (Value.ident `token_start_idx)))
        [Statement.assign
           (Place.index
             `send_head
             [Index.atIndex (Value.ident `token_idx),
              Index.atIndex (Value.ident `rank_id)])
           (Value.index
             `expected_head
             [Index.atIndex (Value.integer 0)])]
        []]]

/-- #2804 P12. The scan arm with its one warp exchange site `DC:62` read from this thread's
exchange cell (`WarpShuffle.rewrite`). -/
private def k27ScanW : List Statement :=
  [Statement.assign
     (Place.variable `channel_id)
     (Value.binary
       (Binary.sub)
       (Value.ident `bx)
       (Value.integer 1)),
   Statement.assign
     (Place.variable `rank_id)
     (Value.binary
       (Binary.floorDiv)
       (Value.ident `tx)
       (Value.integer 32)),
   Statement.assign
     (Place.variable `lane_id)
     (Value.binary
       (Binary.mod)
       (Value.ident `tx)
       (Value.integer 32)),
   Statement.branch
     (Value.binary
       (Binary.ge)
       (Value.ident `rank_id)
       (Value.ident `num_ranks))
     [Statement.invoke `T.thread_return []]
     [],
   Statement.assign
     (Place.variable `tokens_per_channel)
     (Value.call
       `T.ceildiv
       [Argument.pos (Value.ident `num_recv_tokens),
        Argument.pos (Value.ident `num_channels)]),
   Statement.assign
     (Place.variable `token_start_idx)
     (Value.call
       `T.min
       [Argument.pos
          (Value.binary
            (Binary.mul)
            (Value.ident `tokens_per_channel)
            (Value.ident `channel_id)),
        Argument.pos (Value.ident `num_recv_tokens)]),
   Statement.assign
     (Place.variable `token_end_idx)
     (Value.call
       `T.min
       [Argument.pos
          (Value.binary
            (Binary.add)
            (Value.ident `token_start_idx)
            (Value.ident `tokens_per_channel)),
        Argument.pos (Value.ident `num_recv_tokens)]),
   Statement.assign
     (Place.variable `last_head)
     (Value.call
       `T.alloc_var
       [Argument.pos (Value.string "int32")]),
   Statement.assign
     (Place.index `last_head [Index.atIndex (Value.integer 0)])
     (Value.integer 33554432),
   Statement.loop
     [`token_idx_tail]
     `T.serial
     [Argument.pos
        (Value.binary
          (Binary.sub)
          (Value.ident `token_end_idx)
          (Value.integer 1)),
      Argument.pos
        (Value.binary
          (Binary.sub)
          (Value.ident `token_start_idx)
          (Value.integer 1)),
      Argument.pos (Value.neg (Value.integer 32))]
     [Statement.assign
        (Place.variable `token_idx)
        (Value.binary
          (Binary.sub)
          (Value.ident `token_idx_tail)
          (Value.ident `lane_id)),
      Statement.assign
        (Place.variable `current_head)
        (Value.call
          `T.alloc_var
          [Argument.pos (Value.string "int32")]),
      Statement.branch
        (Value.binary
          (Binary.ge)
          (Value.ident `token_idx)
          (Value.ident `token_start_idx))
        [Statement.invoke
           `T.ld
           [Argument.pos
              (Value.index
                `send_head
                [Index.atIndex (Value.ident `token_idx),
                 Index.atIndex (Value.ident `rank_id)]),
            Argument.pos
              (Value.index
                `current_head
                [Index.atIndex (Value.integer 0)]),
            Argument.keyword `nc (Value.boolean Bool.true)]]
        [Statement.assign
           (Place.index
             `current_head
             [Index.atIndex (Value.integer 0)])
           (Value.neg (Value.integer 1))],
      Statement.assign
        (Place.variable `expected_head)
        (Value.call
          `T.alloc_var
          [Argument.pos (Value.string "int32")]),
      Statement.assign
        (Place.index
          `expected_head
          [Index.atIndex (Value.integer 0)])
        (Value.integer 0),
      Statement.loop
        [`j]
        `T.serial
        [Argument.pos
           (Value.call
             `T.min
             [Argument.pos (Value.integer 32),
              Argument.pos
                (Value.binary
                  (Binary.add)
                  (Value.binary
                    (Binary.sub)
                    (Value.ident `token_idx_tail)
                    (Value.ident `token_start_idx))
                  (Value.integer 1))])]
        [Statement.assign (Place.variable `head) (WarpShuffle.received 0),
         WarpShuffle.advance 0,
         Statement.branch
           (Value.binary
             (Binary.lt)
             (Value.ident `head)
             (Value.integer 0))
           [Statement.branch
              (Value.binary
                (Binary.eq)
                (Value.ident `lane_id)
                (Value.ident `j))
              [Statement.assign
                 (Place.index
                   `expected_head
                   [Index.atIndex (Value.integer 0)])
                 (Value.binary
                   (Binary.sub)
                   (Value.neg
                     (Value.index
                       `last_head
                       [Index.atIndex (Value.integer 0)]))
                   (Value.integer 1))]
              []]
           [Statement.assign
              (Place.index
                `last_head
                [Index.atIndex (Value.integer 0)])
              (Value.ident `head)]],
      Statement.branch
        (Value.binary
          (Binary.and)
          (Value.binary
            (Binary.lt)
            (Value.index
              `current_head
              [Index.atIndex (Value.integer 0)])
            (Value.integer 0))
          (Value.binary
            (Binary.ge)
            (Value.ident `token_idx)
            (Value.ident `token_start_idx)))
        [Statement.assign
           (Place.index
             `send_head
             [Index.atIndex (Value.ident `token_idx),
              Index.atIndex (Value.ident `rank_id)])
           (Value.index
             `expected_head
             [Index.atIndex (Value.integer 0)])]
        []]]

/-- `DC:35`, the CTA test. -/
private def bx0 : Value := .binary .eq (.ident `bx) (.integer 0)

/-- The lowered body: `DC:31`, then the two arms of `DC:35`. -/
private def k27Code : List Statement := [tid, .branch bx0 k27Clear k27Scan]

/-- The hoisted allocations: four int32 scalars with no initializer (`last_head`'s initializer
`2 ** 25` becomes a store of `33554432` into `last_head[0]` in the scan arm). -/
private def k27Allocs : List Allocation :=
  [⟨`barrier_acq, .var (.string "int32") none⟩, ⟨`last_head, .var (.string "int32") none⟩,
   ⟨`current_head, .var (.string "int32") none⟩, ⟨`expected_head, .var (.string "int32") none⟩]


#guard match VeriTile.Bench.References.CachedNotifyCombinePatched.program.threadBody with
  | .ok b => b == ⟨k27Allocs, k27Code⟩
  | .error _ => Bool.false

private def k27Fact (n : Name) (v : Nat) : Statement := .assign (.variable n) (.integer v)

private def k27GenBody110 : List Statement :=
  k27Fact `num_ranks 1 :: k27Fact `num_channels 1 :: k27Fact `num_recv_tokens 0 ::
    SyncCut.declareThreads 128 ::
    (BlocksCut.declare `barrier_signal 0 128 ++ k27Code)

private def k27DenseView (shape : List Nat) (region : String) : Expr.Region :=
  { base := ⟨.global 0, ⟨region⟩, 0⟩, axes := Expr.denseAxes shape, dtype := .int }

private def k27Tensors110 : List (Name × Expr.Scalar) :=
  [(`send_head, .region (k27DenseView [0, 1] "send_head")),
   (`channel_head_idx, .region (k27DenseView [1, 1] "channel_head_idx")),
   (`channel_tail_idx, .region (k27DenseView [1, 1] "channel_tail_idx")),
   (`barrier_signal, .region ⟨⟨.global 0, "barrier_signal", 0⟩, [⟨1, 1⟩], .int, Bool.false⟩)]

private def k27Args110 (b tx : Nat) : ScaleArgs where
  rank := 0
  numRanks := 1
  cta := ⟨0, [b]⟩
  grid := [2]
  binders := [`bx]
  threads := [128, 1, 1]
  threadCoord := [tx, 0, 0]
  tensors := k27Tensors110
  allocs := k27Allocs
  support := Ops.supportConservative

private def k27Agent (b tx : Nat) : Agent := .thread ⟨0, [b]⟩ (tx / 32) tx

private def k27Threads110 : Agent → Option ScaleArgs
  | .thread ⟨0, [b]⟩ w tx => if b ≤ 1 ∧ tx < 128 ∧ w = tx / 32 then some (k27Args110 b tx) else none
  | _ => none

private noncomputable def σ1 : DistState := .single default
private def plan0 : Ops.FillPlan := fun _ => (0, 0, 0)

private noncomputable def k27Lib110 (b tx : Nat) : Ops.Library :=
  Ops.threadLibraryAt (k27Args110 b tx).worker.mode (k27Args110 b tx).worker.support
    (k27Args110 b tx).worker.rounding plan0

private def isWalkErr : Except String (Expr.Frame × List Statement) → Bool
  | .error _ => Bool.true
  | .ok _ => Bool.false

private def k27ElimTop : List Statement → List Statement
  | [] => []
  | .branch c [.invoke `T.thread_return _] [] :: rest => [.branch c [] (k27ElimTop rest)]
  | s :: rest => s :: k27ElimTop rest

private def k27Occ0 : Statement :=
  .assign (.index WarpShuffle.occurrenceName [.atIndex (.integer 0)]) (.integer 0)

private def k27TidL (tx : Nat) : Statement := .assign (.variable `tx) (.integer tx)

private def k27ScanRW : List Statement := (WarpShuffle.rewrite k27Scan).1
private def k27ScanEW : List Statement := (WarpShuffle.rewrite (k27ElimTop k27Scan)).1

private def k27StartBodyElim (tx : Nat) : List Statement :=
  k27Occ0 :: k27Fact `num_ranks 1 :: k27Fact `num_channels 1 :: k27Fact `num_recv_tokens 0 ::
    SyncCut.declareThreads 128 ::
    (BlocksCut.declare `barrier_signal 0 128 ++ [k27TidL tx, .branch bx0 k27Clear k27ScanEW])

private def k27StartBodyUnelim (tx : Nat) : List Statement :=
  k27Occ0 :: k27Fact `num_ranks 1 :: k27Fact `num_channels 1 :: k27Fact `num_recv_tokens 0 ::
    SyncCut.declareThreads 128 ::
    (BlocksCut.declare `barrier_signal 0 128 ++ [k27TidL tx, .branch bx0 k27Clear k27ScanRW])

private def k27BindW (b tx : Nat) : List (Name × Expr.Scalar) :=
  WarpShuffle.bindings ⟨0, [b]⟩ tx 1 WarpShuffle.occurrenceBound

private def k27Frame0 (b : Nat) (σ : DistState) : Expr.Frame :=
  ⟨σ, [(`bx, .integer b)] ++ k27Tensors110, k27Tensors110.map Prod.fst ++ [`bx], none⟩

private def k27FrameW (b tx : Nat) (σ : DistState) : Expr.Frame :=
  ⟨σ, k27BindW b tx ++ (k27Frame0 b σ).names,
    (k27BindW b tx).map (·.1) ++ (k27Frame0 b σ).fixed, none⟩

private def σ1c : DistState :=
  ⟨1, fun _ => VeriTile.Triton.MemCell.of .int (0 : Int), (DistState.single default).context⟩

private noncomputable def walk110 (tx : Nat) (body : List Statement) :
    Except String (Expr.Frame × List Statement) :=
  (Unroll.walk (k27Args110 1 tx).worker (k27Args110 1 tx).signalRegion
      (Cursor.start (k27FrameW 1 tx σ1) body []) (k27Lib110 1 tx)).run
    ((Cursor.start (k27FrameW 1 tx σ1) body []).frame σ1)

-- The generated body has `DC:45` (`T.thread_return()`); `generatedStart` eliminates it on every
-- thread of both CTAs, and the start cursor of thread 32 of CTA 1 has `todo == k27StartBodyElim 32`.
#guard ThreadReturn.hasReturn k27GenBody110
#guard [0, 1].all fun b => (List.range 128).all fun tx =>
  match WarpShuffle.generatedStart (k27Args110 b tx) σ1c k27GenBody110 [] with
  | .ok p => !ThreadReturn.hasReturn p.todo
  | .error _ => Bool.false
#guard match WarpShuffle.generatedStart (k27Args110 1 32) σ1c k27GenBody110 [] with
  | .ok p => p.todo == k27StartBodyElim 32
  | .error _ => Bool.false

private def k27GenBodyElim110 : List Statement :=
  k27Fact `num_ranks 1 :: k27Fact `num_channels 1 :: k27Fact `num_recv_tokens 0 ::
    SyncCut.declareThreads 128 ::
    (BlocksCut.declare `barrier_signal 0 128 ++ [tid, .branch bx0 k27Clear (k27ElimTop k27Scan)])

/-- `ThreadReturn.elim` eliminates `DC:45` in `k27GenBody110`. -/
theorem k27_elim_110 : ThreadReturn.elim k27GenBody110 [] = .ok k27GenBodyElim110 := by
  have hscan : ThreadReturn.elim k27Scan [] = .ok (k27ElimTop k27Scan) := by
    simp +decide [ThreadReturn.elim, k27Scan, k27ElimTop, bind, Except.bind, pure, Except.pure]
  have hclr : ThreadReturn.hasReturn k27Clear = Bool.false := by decide +kernel
  have hclrE : ThreadReturn.elim k27Clear [] = .ok k27Clear :=
    ThreadReturn.elim_of_not_hasReturn k27Clear [] hclr
  simp only [k27GenBody110, k27GenBodyElim110, k27Code, k27Fact, SyncCut.declareThreads,
    BlocksCut.declare, List.cons_append, List.nil_append, tid, bx0]
  simp +decide [ThreadReturn.elim, hclrE, hscan, bind, Except.bind, pure, Except.pure]

/-- `ThreadReturn.uniformCheck` admits `k27GenBody110`. -/
theorem k27_uniform_110 : ThreadReturn.uniformCheck k27GenBody110 = .ok () := by
  decide +kernel

/-- Fuel-bounded kernel-reducible check that a `Value` contains no TileScale scalar query. -/
private def noQueryV : Nat → Value → Bool
  | 0, _ => Bool.false
  | _ + 1, .integer _ | _ + 1, .decimal _ | _ + 1, .string _ | _ + 1, .boolean _
  | _ + 1, .ident _ | _ + 1, .layout _ _ _ | _ + 1, .layoutMap _ _ => Bool.true
  | k + 1, .index _ cs => noQueryIs k cs
  | k + 1, .tuple xs | k + 1, .list xs => noQueryVs k xs
  | k + 1, .neg x | k + 1, .not x => noQueryV k x
  | k + 1, .binary _ x y => noQueryV k x && noQueryV k y
  | k + 1, .conditional c y n => noQueryV k c && noQueryV k y && noQueryV k n
  | k + 1, .call f args => !isScaleScalarQuery f && noQueryAs k args
where
  noQueryVs : Nat → List Value → Bool
    | _, [] => Bool.true
    | 0, _ :: _ => Bool.false
    | k + 1, v :: vs => noQueryV k v && noQueryVs k vs
  noQueryAs : Nat → List Argument → Bool
    | _, [] => Bool.true
    | 0, _ :: _ => Bool.false
    | k + 1, .pos v :: as | k + 1, .keyword _ v :: as => noQueryV k v && noQueryAs k as
  noQueryIs : Nat → List Index → Bool
    | _, [] => Bool.true
    | 0, _ :: _ => Bool.false
    | k + 1, .atIndex v :: cs => noQueryV k v && noQueryIs k cs
    | k + 1, .slice lo hi :: cs =>
      (match lo with | some v => noQueryV k v | none => Bool.true) &&
      (match hi with | some v => noQueryV k v | none => Bool.true) && noQueryIs k cs

private def noQueryP : Place → Bool
  | .index _ cs => noQueryV.noQueryIs 64 cs
  | _ => Bool.true

mutual
private def noQueryS : Statement → Bool
  | .assign p v | .update p _ v => noQueryP p && noQueryV 64 v
  | .annotate _ s d => noQueryV 64 s && noQueryV 64 d
  | .invoke _ args => noQueryV.noQueryAs 64 args
  | .ret v => noQueryV 64 v
  | .branch c y n => noQueryV 64 c && noQueryL y && noQueryL n
  | .loop _ _ args body => noQueryV.noQueryAs 64 args && noQueryL body
  | .kernel .. => Bool.false
  | .role n body => noQueryV 64 n && noQueryL body
  | .assertStatic c _ => noQueryV 64 c
  | .whileLoop c body => noQueryV 64 c && noQueryL body
  | .breakLoop | .continueLoop => Bool.true
private def noQueryL : List Statement → Bool
  | [] => Bool.true
  | s :: ss => noQueryS s && noQueryL ss
end

private theorem noQuery_imp_hasScaleQuery :
    ∀ k,
      (∀ v, noQueryV k v = Bool.true → hasScaleQuery v = Bool.false) ∧
      (∀ vs, noQueryV.noQueryVs k vs = Bool.true → valuesHaveScaleQuery vs = Bool.false) ∧
      (∀ as, noQueryV.noQueryAs k as = Bool.true → argsHaveScaleQuery as = Bool.false) ∧
      (∀ cs, noQueryV.noQueryIs k cs = Bool.true → indicesHaveScaleQuery cs = Bool.false)
  | 0 => ⟨fun _ h => by simp [noQueryV] at h,
          fun vs h => by cases vs with | nil => simp [valuesHaveScaleQuery] | cons _ _ => simp [noQueryV.noQueryVs] at h,
          fun as h => by cases as with | nil => simp [argsHaveScaleQuery] | cons _ _ => simp [noQueryV.noQueryAs] at h,
          fun cs h => by cases cs with | nil => simp [indicesHaveScaleQuery] | cons _ _ => simp [noQueryV.noQueryIs] at h⟩
  | k + 1 => by
    obtain ⟨ihV, ihVs, ihAs, ihIs⟩ := noQuery_imp_hasScaleQuery k
    refine ⟨?_, ?_, ?_, ?_⟩
    · intro v h
      cases v with
      | integer _ | decimal _ | string _ | boolean _ | ident _ | layout _ _ _ | layoutMap _ _ =>
        simp [hasScaleQuery]
      | index b cs => simp only [hasScaleQuery]; exact ihIs cs h
      | tuple xs => simp only [hasScaleQuery]; exact ihVs xs h
      | list xs => simp only [hasScaleQuery]; exact ihVs xs h
      | neg x => simp only [hasScaleQuery]; exact ihV x h
      | «not» x => simp only [hasScaleQuery]; exact ihV x h
      | binary op x y =>
        simp only [noQueryV, Bool.and_eq_true] at h; simp only [hasScaleQuery, Bool.or_eq_false_iff]
        exact ⟨ihV x h.1, ihV y h.2⟩
      | conditional c y z =>
        simp only [noQueryV, Bool.and_eq_true] at h; simp only [hasScaleQuery, Bool.or_eq_false_iff]
        exact ⟨⟨ihV c h.1.1, ihV y h.1.2⟩, ihV z h.2⟩
      | call fn args =>
        simp only [noQueryV, Bool.and_eq_true, Bool.not_eq_true'] at h
        simp only [hasScaleQuery, Bool.or_eq_false_iff]
        exact ⟨h.1, ihAs args h.2⟩
    · intro vs h
      cases vs with
      | nil => simp [valuesHaveScaleQuery]
      | cons v vs =>
        simp only [noQueryV.noQueryVs, Bool.and_eq_true] at h
        simp only [valuesHaveScaleQuery, Bool.or_eq_false_iff]
        exact ⟨ihV v h.1, ihVs vs h.2⟩
    · intro as h
      cases as with
      | nil => simp [argsHaveScaleQuery]
      | cons a0 as =>
        cases a0 with
        | pos v =>
          simp only [noQueryV.noQueryAs, Bool.and_eq_true] at h
          simp only [argsHaveScaleQuery, Bool.or_eq_false_iff]
          exact ⟨ihV v h.1, ihAs as h.2⟩
        | keyword fn v =>
          simp only [noQueryV.noQueryAs, Bool.and_eq_true] at h
          simp only [argsHaveScaleQuery, Bool.or_eq_false_iff]
          exact ⟨ihV v h.1, ihAs as h.2⟩
    · intro cs h
      cases cs with
      | nil => simp [indicesHaveScaleQuery]
      | cons c0 cs =>
        cases c0 with
        | atIndex v =>
          simp only [noQueryV.noQueryIs, Bool.and_eq_true] at h
          simp only [indicesHaveScaleQuery, Bool.or_eq_false_iff]
          exact ⟨ihV v h.1, ihIs cs h.2⟩
        | slice lo hi =>
          simp only [noQueryV.noQueryIs, Bool.and_eq_true] at h
          cases lo with
          | none =>
            cases hi with
            | none =>
              simp only [indicesHaveScaleQuery, Bool.false_or]
              exact ihIs cs h.2
            | some v =>
              simp only [indicesHaveScaleQuery, Bool.false_or, Bool.or_eq_false_iff]
              exact ⟨ihV v h.1.2, ihIs cs h.2⟩
          | some u =>
            cases hi with
            | none =>
              simp only [indicesHaveScaleQuery, Bool.or_false, Bool.or_eq_false_iff]
              exact ⟨ihV u h.1.1, ihIs cs h.2⟩
            | some v =>
              simp only [indicesHaveScaleQuery, Bool.or_eq_false_iff]
              exact ⟨⟨ihV u h.1.1, ihV v h.1.2⟩, ihIs cs h.2⟩

private theorem lowerScaleQueries_of_noQuery (a : ScaleArgs) (f : Expr.Frame) (v : Value)
    (h : noQueryV 64 v = Bool.true) : lowerScaleQueries a f v = .ok v :=
  lowerScaleQueries_pure a f v ((noQuery_imp_hasScaleQuery 64).1 v h)

private theorem lowerScaleQueriesArgs_of_noQuery (a : ScaleArgs) (f : Expr.Frame) (as : List Argument)
    (h : noQueryV.noQueryAs 64 as = Bool.true) : lowerScaleQueriesArgs a f as = .ok as :=
  lowerScaleQueriesArgs_pure a f as ((noQuery_imp_hasScaleQuery 64).2.2.1 as h)

private theorem lowerScaleQueriesIndices_of_noQuery (a : ScaleArgs) (f : Expr.Frame) (cs : List Index)
    (h : noQueryV.noQueryIs 64 cs = Bool.true) : lowerScaleQueriesIndices a f cs = .ok cs :=
  lowerScaleQueriesIndices_pure a f cs ((noQuery_imp_hasScaleQuery 64).2.2.2 cs h)

open private lowerPlace queryFrame from VeriTile.TileLang.Scale.ThreadLaunch in
private theorem lowerPlace_of_noQuery (a : ScaleArgs) :
    ∀ p, noQueryP p = Bool.true → lowerPlace a p = .ok p
  | .variable _, _ | .unpack _, _ => rfl
  | .index b cs, h => by
    simp only [lowerPlace, lowerScaleQueriesIndices_of_noQuery a queryFrame cs h,
      bind, Except.bind, pure, Except.pure]

open private lowerBody lowerStmt lowerPlace queryFrame from VeriTile.TileLang.Scale.ThreadLaunch in
mutual
private theorem lowerStmt_of_noQuery (a : ScaleArgs) :
    ∀ s, noQueryS s = Bool.true → lowerStmt a s = .ok s
  | .assign p v, h => by
    simp only [noQueryS, Bool.and_eq_true] at h
    simp only [lowerStmt, lowerPlace_of_noQuery a p h.1, lowerScaleQueries_of_noQuery a queryFrame v h.2,
      bind, Except.bind, pure, Except.pure]
  | .update p op v, h => by
    simp only [noQueryS, Bool.and_eq_true] at h
    simp only [lowerStmt, lowerPlace_of_noQuery a p h.1, lowerScaleQueries_of_noQuery a queryFrame v h.2,
      bind, Except.bind, pure, Except.pure]
  | .annotate n s d, h => by
    simp only [noQueryS, Bool.and_eq_true] at h
    simp only [lowerStmt, lowerScaleQueries_of_noQuery a queryFrame s h.1,
      lowerScaleQueries_of_noQuery a queryFrame d h.2, bind, Except.bind, pure, Except.pure]
  | .invoke n args, h => by
    simp only [lowerStmt, lowerScaleQueriesArgs_of_noQuery a queryFrame args h,
      bind, Except.bind, pure, Except.pure]
  | .ret v, h => by
    simp only [lowerStmt, lowerScaleQueries_of_noQuery a queryFrame v h,
      bind, Except.bind, pure, Except.pure]
  | .branch c y n, h => by
    simp only [noQueryS, Bool.and_eq_true] at h
    simp only [lowerStmt, lowerScaleQueries_of_noQuery a queryFrame c h.1.1,
      lowerBody_of_noQuery a y h.1.2, lowerBody_of_noQuery a n h.2,
      bind, Except.bind, pure, Except.pure]
  | .loop bs it args body, h => by
    simp only [noQueryS, Bool.and_eq_true] at h
    simp only [lowerStmt, lowerScaleQueriesArgs_of_noQuery a queryFrame args h.1,
      lowerBody_of_noQuery a body h.2, bind, Except.bind, pure, Except.pure]
  | .kernel .., h => by simp [noQueryS] at h
  | .role n body, h => by
    simp only [noQueryS, Bool.and_eq_true] at h
    simp only [lowerStmt, lowerScaleQueries_of_noQuery a queryFrame n h.1,
      lowerBody_of_noQuery a body h.2, bind, Except.bind, pure, Except.pure]
  | .assertStatic c m, h => by
    simp only [lowerStmt, lowerScaleQueries_of_noQuery a queryFrame c h,
      bind, Except.bind, pure, Except.pure]
  | .whileLoop c body, h => by
    simp only [noQueryS, Bool.and_eq_true] at h
    simp only [lowerStmt, lowerScaleQueries_of_noQuery a queryFrame c h.1,
      lowerBody_of_noQuery a body h.2, bind, Except.bind, pure, Except.pure]
  | .breakLoop, _ | .continueLoop, _ => rfl
private theorem lowerBody_of_noQuery (a : ScaleArgs) :
    ∀ ss, noQueryL ss = Bool.true → lowerBody a ss = .ok ss
  | [], _ => rfl
  | s :: ss, h => by
    simp only [noQueryL, Bool.and_eq_true] at h
    simp only [lowerBody, lowerStmt_of_noQuery a s h.1, lowerBody_of_noQuery a ss h.2,
      bind, Except.bind, pure, Except.pure]
end

open private lowerBody lowerStmt from VeriTile.TileLang.Scale.ThreadLaunch in
private theorem lowerBody_append (a : ScaleArgs) :
    ∀ xs ys, lowerBody a (xs ++ ys) = (do return (← lowerBody a xs) ++ (← lowerBody a ys))
  | [], ys => by
    simp only [List.nil_append, lowerBody, bind, Except.bind, pure, Except.pure]
    cases lowerBody a ys <;> rfl
  | x :: xs, ys => by
    simp only [List.cons_append, lowerBody, lowerBody_append a xs ys]
    cases lowerStmt a x with
    | error e => rfl
    | ok x' =>
      cases lowerBody a xs with
      | error e => rfl
      | ok xs' =>
        cases lowerBody a ys with
        | error e => rfl
        | ok ys' => rfl

open private lowerBody lowerStmt lowerPlace queryFrame from VeriTile.TileLang.Scale.ThreadLaunch in
open private checkedNat from VeriTile.TileLang.Scale.Args in
/-- The generated launch (`Nested.threadLaunchAt`) starts thread 32 of CTA 1 on the eliminated body
`k27StartBodyElim 32` (given `WarpShuffle.check` on the eliminated body, checked above). -/
theorem k27_scan32_generatedStart_110 (env : Launch Unit)
    (hck : WarpShuffle.check 0 [128, 1, 1] 32 k27GenBodyElim110 = .ok (1, [])) :
    (Nested.threadLaunchAt plan0 env σ1 k27Threads110 k27GenBody110 []).start (k27Agent 1 32) =
      some (.ok (Cursor.start (k27FrameW 1 32 σ1) (k27StartBodyElim 32) [])) := by
  have hag : (k27Args110 1 32).threadAgent = k27Agent 1 32 := by
    unfold ScaleArgs.threadAgent ScaleArgs.warpIdx ScaleArgs.linearThreadIdx k27Agent warpSize
    rfl
  have ht : k27Threads110 (k27Args110 1 32).threadAgent = some (k27Args110 1 32) := by
    rw [hag]; simp [k27Threads110, k27Agent]
  rw [← hag, Nested.threadLaunchAt_start_warp ht k27_uniform_110
    (Nested.preLowerBody_id_of_empty _ (by decide +kernel) (by decide +kernel) (by decide +kernel))
    (by decide +kernel)]
  have hgen : ∀ (b : List Statement),
      ThreadReturn.elim k27GenBody110 [] = .ok b →
      (WarpShuffle.rewrite b).2 = 1 →
      (WarpShuffle.rewrite b).1 =
        (k27Fact `num_ranks 1 :: k27Fact `num_channels 1 :: k27Fact `num_recv_tokens 0 ::
        SyncCut.declareThreads 128 ::
        (BlocksCut.declare `barrier_signal 0 128 ++ [tid, .branch bx0 k27Clear k27ScanEW])) →
      WarpShuffle.check 0 [128, 1, 1] 32 b = .ok (1, []) →
      WarpShuffle.generatedStart (k27Args110 1 32) σ1 k27GenBody110 [] =
        .ok (Cursor.start (k27FrameW 1 32 σ1) (k27StartBodyElim 32) []) := by
    intro b helim hrw hst hck'
    unfold WarpShuffle.generatedStart
    rw [helim]
    simp only [bind, Except.bind, hrw, show (1 : Nat) ≠ 0 by decide, ↓reduceIte]
    have hfr : (k27Args110 1 32).toExecFrame σ1 none = .ok (k27Frame0 1 σ1) := by
      have hv : (k27Args110 1 32).valid = Bool.true := by decide +kernel
      unfold ScaleArgs.toExecFrame
      rw [hv]
      simp [k27Args110, σ1, DistState.single, k27Frame0]
    rw [hfr]
    have hel : (k27Frame0 1 σ1).names.lookup Expr.electLaneName = none := rfl
    have hl : (k27Args110 1 32).linearThreadIdx = 32 := by decide +kernel
    have hth : (k27Args110 1 32).threads = [128, 1, 1] := rfl
    simp only [hel, hl, hth, hck', List.isEmpty_nil, ↓reduceIte]
    have hpreL : lowerBody (k27Args110 1 32)
        ([k27Occ0, k27Fact `num_ranks 1, k27Fact `num_channels 1, k27Fact `num_recv_tokens 0,
          SyncCut.declareThreads 128] ++ BlocksCut.declare `barrier_signal 0 128) =
        .ok ([k27Occ0, k27Fact `num_ranks 1, k27Fact `num_channels 1, k27Fact `num_recv_tokens 0,
          SyncCut.declareThreads 128] ++ BlocksCut.declare `barrier_signal 0 128) :=
      lowerBody_of_noQuery _ _ (by decide +kernel)
    have hbrL : lowerStmt (k27Args110 1 32) (.branch bx0 k27Clear k27ScanEW) =
        .ok (.branch bx0 k27Clear k27ScanEW) :=
      lowerStmt_of_noQuery _ _ (by decide +kernel)
    have htidL : lowerStmt (k27Args110 1 32) tid = .ok (k27TidL 32) := by
      have hev : evalQueryNat (k27Args110 1 32) `T.get_thread_binding none = .ok 32 := by
        unfold evalQueryNat checkedNat
        simp [k27Args110, int32Limit]
      simp [tid, k27TidL, lowerStmt, lowerPlace, lowerScaleQueries, isScaleScalarQuery,
        hev, bind, Except.bind, pure, Except.pure]
    have hlow : lowerBody (k27Args110 1 32)
        (k27Occ0 :: k27Fact `num_ranks 1 :: k27Fact `num_channels 1 :: k27Fact `num_recv_tokens 0 ::
          SyncCut.declareThreads 128 ::
          (BlocksCut.declare `barrier_signal 0 128 ++ [tid, .branch bx0 k27Clear k27ScanEW])) =
        .ok (k27StartBodyElim 32) := by
      have hsplit : (k27Occ0 :: k27Fact `num_ranks 1 :: k27Fact `num_channels 1 ::
          k27Fact `num_recv_tokens 0 :: SyncCut.declareThreads 128 ::
          (BlocksCut.declare `barrier_signal 0 128 ++ [tid, .branch bx0 k27Clear k27ScanEW])) =
          ([k27Occ0, k27Fact `num_ranks 1, k27Fact `num_channels 1, k27Fact `num_recv_tokens 0,
            SyncCut.declareThreads 128] ++ BlocksCut.declare `barrier_signal 0 128) ++
          [tid, .branch bx0 k27Clear k27ScanEW] := by simp
      rw [hsplit, lowerBody_append, hpreL]
      simp only [lowerBody, htidL, hbrL, bind, Except.bind, pure, Except.pure]
      simp [k27StartBodyElim]
    have hcur : (k27Args110 1 32).initialCursor σ1
        (k27Occ0 :: k27Fact `num_ranks 1 :: k27Fact `num_channels 1 :: k27Fact `num_recv_tokens 0 ::
          SyncCut.declareThreads 128 ::
          (BlocksCut.declare `barrier_signal 0 128 ++ [tid, .branch bx0 k27Clear k27ScanEW])) [] none =
        .ok (Cursor.start (k27Frame0 1 σ1) (k27StartBodyElim 32) []) := by
      unfold ScaleArgs.initialCursor
      rw [hfr]
      simp only [bind, Except.bind, pure, Except.pure]
      rw [hlow]
    have hpair : WarpShuffle.rewrite b =
        ((k27Fact `num_ranks 1 :: k27Fact `num_channels 1 :: k27Fact `num_recv_tokens 0 ::
          SyncCut.declareThreads 128 ::
          (BlocksCut.declare `barrier_signal 0 128 ++ [tid, .branch bx0 k27Clear k27ScanEW])), 1) :=
      Prod.ext hst hrw
    rw [hpair]
    simp only [List.range_one, List.map_cons, List.map_nil, List.singleton_append]
    change (do
      let p ← (k27Args110 1 32).initialCursor σ1
        (k27Occ0 :: k27Fact `num_ranks 1 :: k27Fact `num_channels 1 :: k27Fact `num_recv_tokens 0 ::
          SyncCut.declareThreads 128 ::
          (BlocksCut.declare `barrier_signal 0 128 ++ [tid, .branch bx0 k27Clear k27ScanEW])) [] none
      let xs := WarpShuffle.bindings (k27Args110 1 32).cta 32 1 WarpShuffle.occurrenceBound
      pure {p with names := xs ++ p.names, fixed := xs.map Prod.fst ++ p.fixed}) = _
    rw [hcur]
    simp only [Cursor.start, k27FrameW, k27BindW, k27Args110, k27Frame0, bind, Except.bind,
      pure, Except.pure]
  have hrw : (WarpShuffle.rewrite k27GenBodyElim110).2 = 1 := by decide +kernel
  have hst : (WarpShuffle.rewrite k27GenBodyElim110).1 =
      (k27Fact `num_ranks 1 :: k27Fact `num_channels 1 :: k27Fact `num_recv_tokens 0 ::
      SyncCut.declareThreads 128 ::
      (BlocksCut.declare `barrier_signal 0 128 ++ [tid, .branch bx0 k27Clear k27ScanEW])) := by rfl
  rw [hgen k27GenBodyElim110 k27_elim_110 hrw hst hck]

set_option maxRecDepth 200000 in
set_option maxHeartbeats 4000000 in
/-- **Control (before F11):** without `ThreadReturn.elim`, thread 32's start walk fails at `DC:45`. -/
theorem scan32_walk_fails_unelim_110 : isWalkErr (walk110 32 (k27StartBodyUnelim 32)) = Bool.true := by
  unfold walk110; decide +kernel

set_option maxRecDepth 200000 in
set_option maxHeartbeats 4000000 in
/-- **K27 `scan32_walk_runs_elim_110` on the generated start body:** with F11 `ThreadReturn.elim`
applied in `Nested.threadLaunchAt` and `WarpShuffle.generatedStart`, the start walk of thread 32
of CTA 1 runs cleanly. -/
theorem scan32_walk_runs_elim_110 : isWalkErr (walk110 32 (k27StartBodyElim 32)) = Bool.false := by
  unfold walk110; decide +kernel

#axiomsClean divergent_return_nested_refused
#axiomsClean loop_return_nested_refused
#axiomsClean loop_return_generatedStart_refused
#axiomsClean k27_elim_110
#axiomsClean k27_uniform_110
#axiomsClean k27_scan32_generatedStart_110
#axiomsClean scan32_walk_fails_unelim_110
#axiomsClean scan32_walk_runs_elim_110

end TileScaleThreadReturnTests
