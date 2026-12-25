import VeriTile.TileLang.Scale.Scoped
import bench.tilelang.deepep_v1.intranode.References.NotifyDispatchPatched
import bench.tilelang.deepep_v1.intranode.References.CachedNotifyCombine
import bench.tilelang.deepep_v1.intranode.NcAdmission
import bench.tilelang.deepep_v1.intranode.References.GetDispatchLayout
import bench.tilelang.deepep_v1.DL85Insertion

/-! #2804 F14: `T.alloc_var` with no immediate store, declared again in the same scope, and
with `init=`. A read of a scalar with no store on every path since its declaration is
refused by name (`Scale.scalarReadBeforeStore`). The sites are the K23 patched lines 71/104
(`barrier_acq`, stored only by `T.ld` under `if tx < num_ranks:`) and K27 DC:51/DC:54
(`last_head = T.alloc_var("int32", init=2 ** 25)`, `current_head` stored in both arms of
DC:55–58). -/
namespace TileLangScaleScopedTests
open Lean VeriTile.TileLang VeriTile.Bench.References

private def z : List Index := [.atIndex (.integer 0)]

private def kernelBody (p : Program) : List Statement :=
  match p.definition with
  | .factory _ _ prim _ => (prim.body.findSome? fun | .kernel _ _ b => some b | _ => none).getD []
  | _ => []

private def lowered (body : List Statement) : Except String Scale.ThreadBody :=
  Scale.scopedBody .tileScale [] body

private def result (body : List Statement) : String :=
  match lowered body with
  | .ok _ => "accepted"
  | .error e => e

private def scalar (n : Name) : Allocation := ⟨n, .var (.string "int32") none⟩

/-! ## K23: the `bx == 0` arm of the patched `notify_dispatch_main` -/

private def k23Arm : List Statement :=
  match kernelBody VeriTile.Bench.References.NotifyDispatchPatched.programP1 with
  | [_, _, .branch _ yes _] => yes
  | _ => []

/-- The arm without its DD:81 statement, whose `sum = T.alloc_local([1], "int32")` sits in a
thread branch (admitted by F14b, below). -/
private def k23Slice : List Statement :=
  k23Arm.filter fun s => !(Params.statementNames s).contains `T.alloc_local

#guard k23Arm.length == k23Slice.length + 1
/- #2804 F14b: the full arm passes the scalar lowering. `sum` (DD:81) is scoped to the
`if tx < num_local_experts:` arm. -/
#guard match lowered k23Arm with
  | .ok b => b.allocs.map (·.name) == [`barrier_acq, `sum] &&
      (b.allocs.find? (·.name == `sum)).any (fun a => !(a.form matches .var ..))
  | .error _ => Bool.false

/-- Mutation: a use of `sum` after its arm, at the second `T.sync_threads()` of the arm. -/
private def k23SumAfter : List Statement := Id.run do
  let mut out := []
  let mut seen := 0
  for s in k23Arm do
    out := out ++ [s]
    if s == .invoke `T.sync_threads [] then
      seen := seen + 1
      if seen == 2 then
        out := out ++ [.assign (.index `moe_recv_counter_mapped z) (.index `sum z)]
  return out

#guard k23SumAfter.length == k23Arm.length + 1
#guard result k23SumAfter == "allocation shadows or escapes its scope"

/- Review 8027041580: the real launch body through `Program.threadBody`. Both `barrier_acq`
declarations (patched lines 71 and 104) sit in the `bx == 0` arm, so they share one cell
under the same-scope rule. -/
#guard match VeriTile.Bench.References.NotifyDispatchPatched.programP1.threadBody with
  | .ok b => b.allocs.map (·.name) == [`barrier_acq, `sum, `cnt]
  | .error _ => Bool.false

private def k23σ : Bindings := [(`barrier_acq, .index `barrier_acq z)]

/- Patched lines 71 and 104 declare `barrier_acq` twice; one cell backs both, and the two
acquire loads (73, 106) write it through the F1 result operand. -/
#guard match lowered k23Slice with
  | .ok b => b.allocs == [scalar `barrier_acq] && b.code == k23Slice.map (Params.statement k23σ) &&
      b.code != k23Slice &&
      (b.code.filter fun
        | .branch _ [.invoke `T.ld (_ :: .pos (.index `barrier_acq [.atIndex (.integer 0)]) :: _)] [] => Bool.true
        | _ => Bool.false).length == 2
  | .error _ => Bool.false

/-- Mutation: a read of `barrier_acq` after the line-74 barrier. Threads with
`tx ≥ num_ranks` never store it. -/
private def k23ReadAfter : List Statement := k23Slice.flatMap fun s =>
  if s == .invoke `T.sync_threads [] then
    [s, .assign (.index `moe_recv_counter_mapped z) (.ident `barrier_acq)]
  else [s]

#guard result k23ReadAfter == s!"{Scale.scalarReadBeforeStore}: barrier_acq"

/-! ## K27: the scan arm (`bx ≠ 0`) of `cached_notify_combine_main` -/

private def k27Arm : List Statement :=
  match kernelBody VeriTile.Bench.References.CachedNotifyCombine.program with
  | [_, .branch _ _ no] => no
  | _ => []

private def pow225 : Value := .binary .pow (.integer 2) (.integer 25)

#guard k27Arm.contains (.assign (.variable `last_head)
  (.call `T.alloc_var [.pos (.string "int32"), .keyword `init pow225]))

/- DC:51 lowers to an initializer-free declaration and a store of the folded literal.
DC:54's `current_head` and the DC:59 `expected_head` are the other two scalars. -/
#guard match lowered k27Arm with
  | .ok b => b.allocs == [scalar `last_head, scalar `current_head, scalar `expected_head] &&
      (b.code.zip b.code.tail).contains
        (.assign (.variable `last_head) (.call `T.alloc_var [.pos (.string "int32")]),
         .assign (.index `last_head z) (.integer 33554432)) &&
      ((toString (repr b.code)).splitOn "pow").length == 1
  | .error _ => Bool.false

/- The source constant is a Python integer, and `Expr.eval` has no `**` on integers. -/
#guard (Params.evalStatic pow225).toOption == some (.int 33554432)
#guard match Expr.eval ⟨.single default, [], [], none⟩ pow225 with
  | .error _ => Bool.true
  | .ok _ => Bool.false
#guard (Scale.staticInit pow225).toOption == some (.integer 33554432)

/-- Mutation: drop the DC:57–58 `else: current_head = -1`. Then the DC:62 shuffle reads
`current_head` on the path where DC:55 is false. -/
private def dropElse : Statement → Statement
  | .loop bs it args body => .loop bs it args (body.map fun
      | .branch c yes [.assign (.variable `current_head) _] => .branch c yes []
      | s => s)
  | s => s

#guard k27Arm.map dropElse != k27Arm
#guard result (k27Arm.map dropElse) == s!"{Scale.scalarReadBeforeStore}: current_head"

/-! ## Small cases -/

private def decl : Statement := .assign (.variable `x) (.call `T.alloc_var [.pos (.string "int32")])
private def declInit (i : Value) : Statement :=
  .assign (.variable `x) (.call `T.alloc_var [.pos (.string "int32"), .keyword `init i])
private def store : Statement := .assign (.variable `x) (.integer 2)
private def use : Statement := .assign (.index `out z) (.ident `x)
private def loop (body : List Statement) : Statement :=
  .loop [`i] `T.serial [.pos (.integer 2)] body
private def cond : Value := .binary .lt (.ident `tx) (.integer 2)

#guard result [decl] == "accepted"
#guard result [decl, store, use] == "accepted"
#guard result [decl, use] == s!"{Scale.scalarReadBeforeStore}: x"
#guard result [decl, .branch cond [store] [store], use] == "accepted"
#guard result [decl, .branch cond [store] [], use] == s!"{Scale.scalarReadBeforeStore}: x"
#guard result [decl, loop [store], use] == s!"{Scale.scalarReadBeforeStore}: x"
#guard result [decl, loop [store, use]] == "accepted"
#guard result [decl, .update (.variable `x) .add (.integer 1)] ==
  s!"{Scale.scalarReadBeforeStore}: x"
-- `T.ld(src, y)` stores `y` but reads `src`: an unstored `x` in the source operand is refused.
private def declY : Statement := .assign (.variable `y) (.call `T.alloc_var [.pos (.string "int32")])
private def ldY (src : Value) : Statement := .invoke `T.ld [.pos src, .pos (.ident `y)]
#guard result [decl, declY, ldY (.index `buf [.atIndex (.ident `x)])] ==
  s!"{Scale.scalarReadBeforeStore}: x"
#guard result [declY, ldY (.ident `buf), .assign (.index `out z) (.ident `y)] == "accepted"
-- Declared again: a new, unstored cell under the same name and the same record.
#guard result [decl, store, decl, use] == s!"{Scale.scalarReadBeforeStore}: x"
#guard (lowered [decl, store, decl, store, use]).toOption.map (·.allocs) == some [scalar `x]
#guard result [loop [decl, store, decl]] == "allocation shadows or escapes its scope"
-- `init=`: folded constants, other initializers stored at the declaration.
#guard result [declInit (.integer 7), use] == "accepted"
#guard (lowered [declInit (.call `T.ceildiv [.pos (.ident `n), .pos (.integer 2)])]).toOption.map (·.code) ==
  some [decl, .assign (.index `x z) (.call `T.ceildiv [.pos (.ident `n), .pos (.integer 2)])]
#guard result [declInit (.ident `x)] == s!"{Scale.scalarReadBeforeStore}: x"
#guard result [loop [declInit (.integer 7)]] == "scalar initializer inside a serial loop"
#guard result [declInit (.binary .pow (.integer 2) (.integer 31))] ==
  "scalar initializer outside non-negative int32"
#guard result [declInit (.boolean Bool.true)] == "expected an integer scalar initializer"
#guard (Scale.scopedBody .tileLang [] [declInit (.integer 7)]).toOption.isNone

-- #2804 F14b: allocations in a branch arm. The shape of K25 DD:311–316 and K26 DD:581–586.
private def elect : Value := .binary .and (.binary .eq (.ident `w) (.integer 0))
  (.call `T.shuffle_elect [.pos (.integer 32)])
private def value : Statement := .assign (.variable `value) (.call `T.alloc_var [.pos (.string "int32")])
private def dd581 : List Statement :=
  [value, .assign (.variable `value) (.index `cpm [.atIndex (.integer 0)]),
   .invoke `T.st [.pos (.index `cso [.atIndex (.integer 0)]),
     .pos (.binary .sub (.neg (.ident `value)) (.integer 1)), .keyword `dst_pe (.ident `r)]]
private def local1 : Statement := .assign (.variable `a)
  (.call `T.alloc_local [.pos (.list [.integer 1]), .pos (.string "int32")])
private def useA : Statement := .assign (.index `out z) (.index `a z)

#guard (lowered [.branch elect dd581 [], .invoke `T.sync_warp []]).toOption.map (·.allocs) ==
  some [scalar `value]
#guard result [.branch elect dd581 [], .assign (.index `out z) (.ident `value)] ==
  "allocation shadows or escapes its scope"
#guard result [.branch elect [value, .assign (.index `out z) (.ident `value)] []] ==
  s!"{Scale.scalarReadBeforeStore}: value"
#guard result [.branch cond [local1, useA] []] == "accepted"
#guard result [.branch cond [local1] [], useA] == "allocation shadows or escapes its scope"
#guard result [.branch cond [local1] [useA]] == "allocation shadows or escapes its scope"
#guard result [.branch (.binary .lt (.index `a z) (.integer 1)) [local1] []] ==
  "allocation shadows or escapes its scope"
#guard result [decl, store, .branch cond [decl] [], use] == "allocation shadows or escapes its scope"
-- Declared again in the arm of its first declaration (K23 lines 71/104): one cell, one record.
#guard (lowered [.branch cond [decl, store, decl, store, use] []]).toOption.map (·.allocs) ==
  some [scalar `x]
#guard result [.branch cond [decl, store, decl, use] []] == s!"{Scale.scalarReadBeforeStore}: x"
#guard result [loop [.branch cond [local1] []]] == "only scalar allocations inside serial loops"
#guard result [loop [.branch cond [decl, store, use] []]] == "accepted"

-- #2804 F14c: one name declared in both arms of one `if`; each arm has its own record.
private def declA : Statement := .assign (.variable `a) (.call `T.alloc_var [.pos (.string "int32")])
#guard result [.branch cond [local1] [local1]] == "accepted"
#guard (lowered [.branch cond [decl, store, use] [decl, store, use]]).toOption.map (·.allocs) ==
  some [scalar `x, scalar `x]
-- Each arm's cell starts unstored.
#guard result [.branch cond [decl, store, use] [decl, use]] == s!"{Scale.scalarReadBeforeStore}: x"
-- Refusals: a use after the `if`, a use in the other arm before its own declaration, two
-- forms under one name, and a declaration below the other arm's top level (not covered).
#guard result [.branch cond [decl, store] [decl, store], use] == "allocation shadows or escapes its scope"
#guard result [.branch cond [decl, store] [use, decl, store]] == "allocation shadows or escapes its scope"
#guard result [.branch cond [local1] [declA]] == "allocation declared in both arms with different forms"
#guard result [.branch cond [decl] [.branch cond [decl] []]] == "allocation shadows or escapes its scope"
-- A block-scoped form in both arms under a `tx` condition: one per-CTA cell in the model, two
-- buffers in the pin, so refused (likewise a block-scoped form under one name with a scalar).
private def shared1 : Statement := .assign (.variable `a)
  (.call `T.alloc_shared [.pos (.list [.integer 1]), .pos (.string "int32")])
#guard result [.branch cond [shared1, .assign (.index `a z) (.integer 1)] [shared1, useA]] ==
  "block-scoped allocation declared in both arms"
#guard result [.branch cond [shared1] [declA]] == "block-scoped allocation declared in both arms"

/-! ## #2804 F14c: K25 `dispatch_main` and K26 `cached_dispatch_main`

`cached_channel_tail_idx = T.alloc_var("int32")` is declared in the sender arm (`bx % 2 == 0`)
and in the receiver arm of the launch body. -/

private def tail : Name := `cached_channel_tail_idx
private def isWhile : Statement → Bool | .whileLoop .. => Bool.true | _ => Bool.false

/-- The two arms of the launch body's last statement, `if bx % 2 == 0:`. -/
private def arms (p : Program) : List Statement × List Statement :=
  match (kernelBody p).getLast? with
  | some (.branch _ yes no) => (yes, no)
  | _ => ([], [])

/-- The launch body with the sender arm up to its `while`, the receiver arm restricted to its two
`cached_channel_tail_idx` statements (`= T.alloc_var("int32")`, `= 0`), then `after`. -/
private def sliced (p : Program) (after : List Statement := []) : List Statement :=
  match (kernelBody p).getLast? with
  | some (.branch c yes no) =>
    (kernelBody p).dropLast ++ [.branch c (yes.takeWhile (!isWhile ·))
      (no.filter fun s => !isWhile s && (Params.statementNames s).contains tail)] ++ after
  | _ => []

private def refusalOf (p : Program) : String :=
  match p.threadBody with
  | .ok _ => "accepted"
  | .error e => e

private def useTail : Statement := .assign (.index `out z) (.ident tail)

/- Both programs get past "allocation shadows or escapes its scope". The next stop, the sender
arm's `while token_idx < token_end_idx:` (K25 `DD:332`, K26 `DD:601`), is admitted by
F7d; `TileLangScaleScopedWhile` pins the stops after it. -/
#guard [NcAdmission.k25Original, NcAdmission.k26Original].all fun p =>
  refusalOf p != "allocation shadows or escapes its scope"
#guard [NcAdmission.k25Original, NcAdmission.k26Original].all fun p =>
  let (yes, no) := arms p
  (yes.filter isWhile).length == 1 && (no.filter isWhile).length ≥ 1 &&
  [yes, no].all (fun arm => arm.contains (.assign (.variable tail) (.call `T.alloc_var [.pos (.string "int32")]))) &&
  -- Up to that `while` the sender arm lowers.
  (lowered (yes.takeWhile (!isWhile ·))).toOption.isSome

/- Each arm has its own `cached_channel_tail_idx` record. -/
#guard [NcAdmission.k25Original, NcAdmission.k26Original].all fun p =>
  match lowered (sliced p) with
  | .ok b => (b.allocs.filter (·.name == tail)).length == 2 &&
      ((arms p).2.filter fun s => !isWhile s && (Params.statementNames s).contains tail).length == 2
  | .error _ => Bool.false
/- Refusal: a use of `cached_channel_tail_idx` after the `if`. -/
#guard [NcAdmission.k25Original, NcAdmission.k26Original].all fun p =>
  result (sliced p [useTail]) == "allocation shadows or escapes its scope"

/-! ## #2804 F17: a scalar declared again in a later sibling `if` (K22)

The `DL:95` arm declares `expert_idx` (`DL:98`) and `sum` (`DL:104`); the `DL:118` arm
declares them again (`DL:132`, `DL:148`). Each declaration has its own record and starts its
own cell unstored; neither name is visible after its arm. -/

private def k22 : Program := VeriTile.Bench.References.GetDispatchLayout.program
private def isAllocLocal (s : Statement) : Bool := (Params.statementNames s).contains `T.alloc_local

/-- `stmts` with `f` applied to the body of every serial loop, nested ones included. -/
private partial def mapLoops (f : List Statement → List Statement) : List Statement → List Statement :=
  List.map fun
    | .loop bs it args body => .loop bs it args (f (mapLoops f body))
    | .branch c a b => .branch c (mapLoops f a) (mapLoops f b)
    | s => s

/-- The K22 launch body without `DL:128` (`is_in_rank = T.alloc_local(...)`, F18). -/
private def k22NoDl128 : List Statement := mapLoops (·.filter (!isAllocLocal ·)) (kernelBody k22)

#guard mapLoops id (kernelBody k22) == kernelBody k22
-- Before F17 this stopped at "allocation shadows or escapes its scope".
#guard match lowered k22NoDl128 with
  | .ok b => [`expert_idx, `sum].all fun n => (b.allocs.filter (·.name == n)).length == 2
  | .error _ => Bool.false
-- Exactly one statement was dropped: the `DL:128` allocation.
#guard (Params.statementsNames (kernelBody k22)).count `T.alloc_local == 1 &&
  !(Params.statementsNames k22NoDl128).contains `T.alloc_local

-- The shape on small bodies: two sibling arms, each declaring `x` below its top level.
private def cond2 : Value := .binary .ge (.ident `tx) (.integer 4)
#guard (lowered [.branch cond [loop [decl, store, use]] [], .branch cond2 [.branch cond [decl, store, use] []] []]).toOption.map
  (·.allocs) == some [scalar `x, scalar `x]
-- Each declaration starts its cell unstored.
#guard result [.branch cond [decl, store] [], .branch cond2 [decl, use] []] == s!"{Scale.scalarReadBeforeStore}: x"
-- Refusals: a use after the later arm, a use in the later arm before its declaration, a use
-- after the loop that declares it, a redeclaration in the arm while the first is in scope.
#guard result [.branch cond [decl, store] [], .branch cond2 [decl, store] [], use] ==
  "allocation shadows or escapes its scope"
#guard result [.branch cond [decl, store] [], .branch cond2 [use, loop [decl, store]] []] ==
  "allocation shadows or escapes its scope"
#guard result [.branch cond [decl, store] [], .branch cond2 [loop [decl, store], use] []] ==
  "allocation shadows or escapes its scope"
#guard result [.branch cond [decl, store] [], .branch cond2 [decl, store, loop [decl, store]] []] ==
  "allocation shadows or escapes its scope"
-- Only `T.alloc_var` scalars: a non-scalar redeclared in a later sibling stays refused, in both orders.
#guard result [.branch cond [local1, useA] [], .branch cond2 [local1, useA] []] ==
  "allocation shadows or escapes its scope"
#guard result [.branch cond [declA] [], .branch cond2 [local1] []] == "allocation shadows or escapes its scope"
-- Two records under one name must agree.
private def declT : Statement := .assign (.variable `x) (.call `T.alloc_var [.pos (.ident `T.int32)])
#guard result [.branch cond [decl, store] [], .branch cond2 [declT, store] []] ==
  "allocation declared twice with different forms"

/-! ## #2804 F18: a `T.alloc_local` per serial-loop iteration (K22 `DL:128` in `DL:127`)

`is_in_rank = T.alloc_local([ranks_per_sm], "int32")` is followed by `T.clear(is_in_rank)`
(`DL:129`), so every element is stored before any read in each iteration. It is not visible
after the loop. -/

#guard match lowered (kernelBody k22) with
  | .ok b => (b.allocs.filter (·.name == `is_in_rank)).length == 1 &&
      [`expert_idx, `sum].all fun n => (b.allocs.filter (·.name == n)).length == 2
  | .error _ => Bool.false

-- `Program.threadBody` admits the quoted program.
#guard refusalOf k22 == "accepted"
-- Review 8037996147: and the DL-85 inserted program, with its 15 allocations.
#guard match VeriTile.Bench.TileScaleDeepEPV1.DL85Insertion.insertedProgram.threadBody with
  | .ok b => b.allocs.map (·.name) == [`tokens_per_expert_per_thread, `expert_begin_idx,
      `expert_end_idx, `expert_idx, `sum, `sm_begin, `rank_begin_idx, `rank_end_idx,
      `tokens_per_rank_per_thread, `expert_begin, `expert_end, `is_in_rank, `expert_idx, `rank_idx, `sum]
  | .error _ => Bool.false

private def isClear (s : Statement) : Bool := s matches .invoke `T.clear [.pos (.ident `is_in_rank)]
private def useInRank : Statement := .assign (.index `out z) (.index `is_in_rank z)

/-- `stmts` with `after` placed after every serial loop whose body allocates at its top level. -/
private partial def afterAllocLoops (after : Statement) : List Statement → List Statement :=
  List.flatMap fun
    | .loop bs it args body =>
      let s := Statement.loop bs it args (afterAllocLoops after body)
      if body.any isAllocLocal then [s, after] else [s]
    | .branch c a b => [.branch c (afterAllocLoops after a) (afterAllocLoops after b)]
    | s => [s]

-- Refusals on K22: `is_in_rank` read after the `DL:127` loop, and `DL:128` without its clear.
#guard result (afterAllocLoops useInRank (kernelBody k22)) == "allocation shadows or escapes its scope"
#guard result (mapLoops (·.filter (!isClear ·)) (kernelBody k22)) == "only scalar allocations inside serial loops"
#guard (mapLoops (·.filter (!isClear ·)) (kernelBody k22)).length == (kernelBody k22).length &&
  (afterAllocLoops useInRank (kernelBody k22)) != kernelBody k22

-- The shape on small bodies.
private def localN : Statement := .assign (.variable `a)
  (.call `T.alloc_local [.pos (.list [.ident `n]), .pos (.string "int32")])
private def clearA : Statement := .invoke `T.clear [.pos (.ident `a)]
#guard (lowered [loop [localN, clearA, useA]]).toOption.map (·.allocs.map (·.name)) == some [`a]
#guard result [loop [localN, clearA, useA], useA] == "allocation shadows or escapes its scope"
#guard result [loop [localN, useA, clearA]] == "only scalar allocations inside serial loops"
#guard result [loop [localN, .invoke `T.clear [.pos (.ident `b)]]] == "only scalar allocations inside serial loops"
-- A block-scoped form per iteration stays refused.
#guard result [loop [shared1, .invoke `T.clear [.pos (.ident `a)]]] == "only scalar allocations inside serial loops"

#print axioms Scale.staticInit_eval

end TileLangScaleScopedTests
