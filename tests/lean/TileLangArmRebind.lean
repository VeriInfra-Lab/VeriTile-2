import VeriTile.TileLang.Scale.LaunchRewrite
import VeriTile.TileLang.Exec.Cta
import VeriTile.Meta.StatementAudit
import bench.tilelang.deepep_v1.intranode.References.GetDispatchLayout
import bench.tilelang.deepep_v1.intranode.References.NotifyDispatchPatched
import bench.tilelang.deepep_v1.intranode.References.CachedNotifyDispatchPatched
import bench.tilelang.deepep_v1.intranode.References.DispatchPatched
import bench.tilelang.deepep_v1.intranode.References.CachedDispatchPatched
import bench.tilelang.deepep_v1.intranode.References.CachedNotifyCombinePatched
import bench.tilelang.deepep_v1.intranode.References.CombinePatched

/-! #2940 (tier-A decision + follow-ups 8071953783):
1. Outer rebind (`Scale.armRebindRefusal`): an `if`/`else` arm may not assign a plain name bound
   before the arm; a `T.alloc_var` cell store and a fresh name inside the arm stay admitted.
2. **G1** (`Scale.armRebindRefusal`): a plain name first bound in an earlier `if`/`else` arm and
   rebound in a later `if`/`else` arm is refused.
3. **G2** (`Scale.armEscapeRefusal`): a fresh plain name bound only inside an `if`/`else` arm and
   read after the `if` before an unconditional outer overwrite is refused; an unconditional outer
   overwrite (`if c: b = 2; b = 3; y = b`) stays admitted.
4. **No-`T.alloc_var` shortcut:** `Program.threadBody` and `Scale.Nested.launchBody` reach
   `Scale.checkArmBindings` even when the body contains no `T.alloc_var`.
5. **TileLang-mode front end:** `Exec.prepare` (`Program.execCta` / `Program.execGrid`) reaches
   `Scale.checkArmBindings` in `.tileLang` mode.
6. **DeepEP K22–K28 inventory:** `Scale.checkArmBindings` returns `.ok ()` on all 7 DeepEP
   kernels. -/
namespace TileLangArmRebindTests
open Lean VeriTile.TileLang

private def result (body : List Statement) : String :=
  match Scale.scopedBody .tileScale [] body with
  | .ok _ => "accepted"
  | .error e => e

private def set (n : Name) (k : Nat) : Statement := .assign (.variable n) (.integer k)
private def setVar (n m : Name) : Statement := .assign (.variable n) (.ident m)
private def cell (n : Name) : Statement :=
  .assign (.variable n) (.call `T.alloc_var [.pos (.string "int32")])
private def onC (yes : List Statement) (no : List Statement := []) : Statement :=
  .branch (.ident `c) yes no
private def onD (yes : List Statement) (no : List Statement := []) : Statement :=
  .branch (.ident `d) yes no

/-! ## Original #2940 tier-A guards -/

/- `a = 1; if c: a = 2` is refused by name. -/
#guard result [set `a 1, onC [set `a 2]] == s!"{Scale.armRebindRefusal}: a"
-- The same in the `else` arm, below a loop in the arm, and as an augmented assignment.
#guard result [set `a 1, onC [] [set `a 2]] == s!"{Scale.armRebindRefusal}: a"
#guard result [set `a 1, onC [.loop [`i] `T.serial [.pos (.integer 2)] [set `a 2]]] ==
  s!"{Scale.armRebindRefusal}: a"
#guard result [set `a 1, onC [.update (.variable `a) .add (.integer 1)]] ==
  s!"{Scale.armRebindRefusal}: a"
-- A tuple unpack in the arm that names an outer name.
#guard result [set `a 1, onC [.assign (.unpack [`b, `a]) (.tuple [.integer 2, .integer 3])]] ==
  s!"{Scale.armRebindRefusal}: a"
-- A name bound in an arm is outer to an arm nested in it.
#guard result [onC [set `b 1, onC [set `b 2]]] == s!"{Scale.armRebindRefusal}: b"
-- A name bound outside the launch body (`outer`) is outer too.
#guard (match Scale.scopedBody .tileScale [`n] [onC [set `n 2]] with
  | .error e => e == s!"{Scale.armRebindRefusal}: n" | .ok _ => Bool.false)

/- A `T.alloc_var` cell store in an arm stays admitted. -/
#guard result [cell `a, set `a 1, onC [set `a 2] [.update (.variable `a) .add (.integer 1)]] ==
  "accepted"

/- A fresh name inside the arm stays admitted, in either arm and again after the `if` when
overwritten before any read. -/
#guard result [onC [set `b 2, set `b 3] [set `b 4]] == "accepted"
#guard result [set `a 1, onC [set `b 2], set `b 3] == "accepted"
-- A loop binder in the arm shadows the outer name.
#guard result [set `i 1, onC [.loop [`i] `T.serial [.pos (.integer 2)] [set `i 2]]] == "accepted"

/- The generated launch reaches the check through the Scoped rewrite. -/
#guard (match Scale.Nested.launchBody [] [cell `x, set `x 0, set `a 1, onC [set `a 2]] with
  | .error e => e == s!"{Scale.armRebindRefusal}: a" | .ok _ => Bool.false)

/-! ## G1: earlier-arm → later-arm rebind -/

-- `if c: b = 2; if d: b = 3` is refused by name.
#guard result [onC [set `b 2], onD [set `b 3]] == s!"{Scale.armRebindRefusal}: b"
-- Earlier `else` arm → later `if` arm.
#guard result [onC [] [set `b 2], onD [set `b 3]] == s!"{Scale.armRebindRefusal}: b"
-- Earlier `if` arm → later `else` arm.
#guard result [onC [set `b 2], onD [] [set `b 3]] == s!"{Scale.armRebindRefusal}: b"
-- Earlier `if` arm → later augmented assignment in an arm.
#guard result [onC [set `b 2], onD [.update (.variable `b) .add (.integer 1)]] ==
  s!"{Scale.armRebindRefusal}: b"
-- Nested earlier arm → later sibling arm.
#guard result [onC [onD [set `b 2]], onD [set `b 3]] == s!"{Scale.armRebindRefusal}: b"
-- An outer `T.alloc_var` cell updated across two separate `if`s stays admitted.
#guard result [cell `b, set `b 0, onC [set `b 2], onD [set `b 3]] == "accepted"

/-! ## G2: fresh arm name read after the branch -/

-- `if c: b = 2; y = b` is refused by name.
#guard result [onC [set `b 2], setVar `y `b] == s!"{Scale.armEscapeRefusal}: b"
-- Fresh name in `else` arm read after `if`.
#guard result [onC [] [set `b 2], setVar `y `b] == s!"{Scale.armEscapeRefusal}: b"
-- Fresh name in both arms read after `if` (runtime pin keeps the last traced arm).
#guard result [onC [set `b 2] [set `b 3], setVar `y `b] == s!"{Scale.armEscapeRefusal}: b"
-- Fresh name updated (`b += 1`) or self-read (`b = b + 1`) after `if`.
#guard result [onC [set `b 2], .update (.variable `b) .add (.integer 1)] ==
  s!"{Scale.armEscapeRefusal}: b"
#guard result [onC [set `b 2], .assign (.variable `b) (.binary .add (.ident `b) (.integer 1))] ==
  s!"{Scale.armEscapeRefusal}: b"
-- Fresh name read in a later branch condition or loop bound.
#guard result [onC [set `b 2], .branch (.ident `b) [set `y 1] []] ==
  s!"{Scale.armEscapeRefusal}: b"
#guard result [onC [set `b 2], .loop [`i] `T.serial [.pos (.ident `b)] []] ==
  s!"{Scale.armEscapeRefusal}: b"
-- Unconditional outer overwrite before a later read stays admitted.
#guard result [onC [set `b 2], set `b 3, setVar `y `b] == "accepted"
-- An outer `T.alloc_var` cell written in an arm and read after stays admitted.
#guard result [cell `b, set `b 0, onC [set `b 2], setVar `y `b] == "accepted"

/-! ## No-`T.alloc_var` shortcut (`Nested.launchBody` and `Program.threadBody`) -/

private def directProgram (mode : Mode) (body : List Statement) : Program :=
  { mode
    layouts := []
    jit := some []
    definition := .direct
      { name := `arm_check_kernel
        params := []
        body :=
          [ .assign (.variable `Y) (.call `T.empty [.pos (.list [.integer 2]), .pos (.ident `T.int32)])
          , .kernel [.pos (.integer 2), .keyword `threads (.integer 1)] [`bx]
              ([ .assign (.variable `c) (.binary .eq (.ident `bx) (.integer 0))
               , .assign (.variable `d) (.binary .eq (.ident `bx) (.integer 1)) ] ++ body)
          , .ret (.ident `Y) ] } }

#guard (directProgram .tileLang [set `a 1, onC [set `a 2]]).accepted
#guard (directProgram .tileLang [onC [set `b 2], set `b 3, setVar `y `b]).accepted

private def threadBodyResult (body : List Statement) : String :=
  match (directProgram .tileScale body).threadBody with
  | .ok _ => "accepted"
  | .error e => e

-- `Nested.launchBody` refuses outer rebind, G1, and G2 even without `T.alloc_var`.
#guard (match Scale.Nested.launchBody [] [set `a 1, onC [set `a 2]] with
  | .error e => e == s!"{Scale.armRebindRefusal}: a" | .ok _ => Bool.false)
#guard (match Scale.Nested.launchBody [] [onC [set `b 2], onD [set `b 3]] with
  | .error e => e == s!"{Scale.armRebindRefusal}: b" | .ok _ => Bool.false)
#guard (match Scale.Nested.launchBody [] [onC [set `b 2], setVar `y `b] with
  | .error e => e == s!"{Scale.armEscapeRefusal}: b" | .ok _ => Bool.false)
#guard (match Scale.Nested.launchBody [] [onC [set `b 2], set `b 3, setVar `y `b] with
  | .ok _ => Bool.true | .error _ => Bool.false)

-- `Program.threadBody` refuses outer rebind, G1, and G2 even without `T.alloc_var`.
#guard threadBodyResult [set `a 1, onC [set `a 2]] == s!"{Scale.armRebindRefusal}: a"
#guard threadBodyResult [onC [set `b 2], onD [set `b 3]] == s!"{Scale.armRebindRefusal}: b"
#guard threadBodyResult [onC [set `b 2], setVar `y `b] == s!"{Scale.armEscapeRefusal}: b"
#guard threadBodyResult [onC [set `b 2], set `b 3, setVar `y `b] == "accepted"

/-! ## TileLang-mode front end (`Exec.prepare`) -/

private def execPrepareResult (body : List Statement) : String :=
  match Exec.prepare (directProgram .tileLang body) 0 with
  | .ok _ => "accepted"
  | .error e => e

#guard execPrepareResult [set `a 1, onC [set `a 2]] == s!"{Scale.armRebindRefusal}: a"
#guard execPrepareResult [onC [set `b 2], onD [set `b 3]] == s!"{Scale.armRebindRefusal}: b"
#guard execPrepareResult [onC [set `b 2], setVar `y `b] == s!"{Scale.armEscapeRefusal}: b"
#guard execPrepareResult [onC [set `b 2], set `b 3, setVar `y `b] == "accepted"

/-! ## F2 regression tests (`while` and `T.ws` role bodies extend enclosing `bound`) -/

private def whileBindB : List Statement :=
  [set `i 0,
   .whileLoop (.binary .lt (.ident `i) (.integer 2)) [set `b 1, .update (.variable `i) .add (.integer 1)],
   .branch (.binary .lt (.ident `tx) (.integer 1)) [set `b 5] [.assign (.index `A [.atIndex (.integer 0)]) (.ident `b)]]

private def whileArmBindB : List Statement :=
  [set `i 0,
   .whileLoop (.binary .lt (.ident `i) (.integer 2)) [onD [set `b 1], .update (.variable `i) .add (.integer 1)],
   .branch (.binary .lt (.ident `tx) (.integer 1)) [set `b 5] [.assign (.index `A [.atIndex (.integer 0)]) (.ident `b)]]

private def roleBindB : List Statement :=
  [.role (.integer 0) [set `b 1],
   .branch (.binary .lt (.ident `tx) (.integer 1)) [set `b 5] [.assign (.index `A [.atIndex (.integer 0)]) (.ident `b)]]

private def forBindB : List Statement :=
  [.loop [`j] `T.serial [.pos (.integer 2)] [set `b 1],
   .branch (.binary .lt (.ident `tx) (.integer 1)) [set `b 5] [.assign (.index `A [.atIndex (.integer 0)]) (.ident `b)]]

private def execPrepareScaleResult (body : List Statement) : String :=
  match Exec.prepare (directProgram .tileScale body) 0 with
  | .ok _ => "accepted"
  | .error e => e

-- Probes 14, 15, 21: plain names bound in `while` or `role` stay bound after the block, so a later
-- branch arm rebinding `b` is refused across `checkArmBindings`, `scopedBody`, `threadBody`, `Exec.prepare`.
#guard (match Scale.checkArmBindings [] whileBindB with | .error e => e | .ok _ => "accepted") ==
  s!"{Scale.armRebindRefusal}: b"
#guard (match Scale.scopedBody .tileScale [] whileBindB with | .error e => e | .ok _ => "accepted") ==
  s!"{Scale.armRebindRefusal}: b"
#guard threadBodyResult whileBindB == s!"{Scale.armRebindRefusal}: b"
#guard execPrepareScaleResult whileBindB == s!"{Scale.armRebindRefusal}: b"
#guard (match Scale.checkArmBindings [] whileArmBindB with | .error e => e | .ok _ => "accepted") ==
  s!"{Scale.armRebindRefusal}: b"
#guard (match Scale.scopedBody .tileScale [] whileArmBindB with | .error e => e | .ok _ => "accepted") ==
  s!"{Scale.armRebindRefusal}: b"
#guard threadBodyResult whileArmBindB == s!"{Scale.armRebindRefusal}: b"
#guard execPrepareScaleResult whileArmBindB == s!"{Scale.armRebindRefusal}: b"
#guard (match Scale.checkArmBindings [] roleBindB with | .error e => e | .ok _ => "accepted") ==
  s!"{Scale.armRebindRefusal}: b"
#guard (match Scale.scopedBody .tileScale [] roleBindB with | .error e => e | .ok _ => "accepted") ==
  s!"{Scale.armRebindRefusal}: b"
#guard execPrepareResult roleBindB == s!"{Scale.armRebindRefusal}: b"
#guard execPrepareScaleResult roleBindB == s!"{Scale.armRebindRefusal}: b"
-- Control (probe 17): `for` drops its iteration scope, so `b` bound inside `for` is not bound after it.
#guard (match Scale.checkArmBindings [] forBindB with | .error e => e | .ok _ => "accepted") == "accepted"

/-! ## F3 regression tests (fresh arm name escaping through `while` or `T.ws` role body) -/

private def storeA0 (n : Name) : Statement :=
  .assign (.index `A [.atIndex (.integer 0)]) (.ident n)

-- Probe 22: `i = 0; while i < 2: {if c: b = tx; i += 1}; A[0] = b`
private def whileArmEscape22 : List Statement :=
  [set `i 0,
   .whileLoop (.binary .lt (.ident `i) (.integer 2))
     [onC [setVar `b `tx], .update (.variable `i) .add (.integer 1)],
   storeA0 `b]

-- Probe 22b: `while e: {if c: b = tx}; A[0] = b`
private def whileArmEscape22b : List Statement :=
  [.whileLoop (.ident `e) [onC [setVar `b `tx]], storeA0 `b]

-- Probe 22c: `for j: {while e: {if c: b = tx}; A[0] = b}`
private def whileArmEscape22c : List Statement :=
  [.loop [`j] `T.serial [.pos (.integer 2)] whileArmEscape22b]

-- Probe 35: `i = 0; while i < 2: {if c: b = tx; i += 1}; while b < 2: {b += 1}`
private def whileArmEscape35 : List Statement :=
  [set `i 0,
   .whileLoop (.binary .lt (.ident `i) (.integer 2))
     [onC [setVar `b `tx], .update (.variable `i) .add (.integer 1)],
   .whileLoop (.binary .lt (.ident `b) (.integer 2))
     [.update (.variable `b) .add (.integer 1)]]

-- Probe 23: `T.ws(0): {if c: b = tx}; A[0] = b`
private def roleArmEscape23 : List Statement :=
  [.role (.integer 0) [onC [setVar `b `tx]], storeA0 `b]

-- Probe 23b: `T.ws(0): {if c: b = tx}; T.ws(1): {A[0] = b}`
private def roleArmEscape23b : List Statement :=
  [.role (.integer 0) [onC [setVar `b `tx]], .role (.integer 1) [storeA0 `b]]

-- Probe 31 (control, accepted): `while e: {if c: b = tx; b = 3}; A[0] = b`
private def whileArmOverwritten31 : List Statement :=
  [.whileLoop (.ident `e) [onC [setVar `b `tx], set `b 3], storeA0 `b]

-- Probe 30 (control, accepted): `cell b; while e: {if c: b = 5}; A[0] = b`
private def whileCellArm30 : List Statement :=
  [cell `b, .whileLoop (.ident `e) [onC [set `b 5]], storeA0 `b]

private def checkArmResult (body : List Statement) : String :=
  match Scale.checkArmBindings [] body with
  | .ok _ => "accepted"
  | .error e => e

-- RED guards: probes 22, 22b, 22c, 35, 23, 23b through checkArmBindings, scopedBody, threadBody, Exec.prepare.
#guard checkArmResult whileArmEscape22 == s!"{Scale.armEscapeRefusal}: b"
#guard result whileArmEscape22 == s!"{Scale.armEscapeRefusal}: b"
#guard threadBodyResult whileArmEscape22 == s!"{Scale.armEscapeRefusal}: b"
#guard execPrepareScaleResult whileArmEscape22 == s!"{Scale.armEscapeRefusal}: b"

#guard checkArmResult whileArmEscape22b == s!"{Scale.armEscapeRefusal}: b"
#guard result whileArmEscape22b == s!"{Scale.armEscapeRefusal}: b"
#guard threadBodyResult whileArmEscape22b == s!"{Scale.armEscapeRefusal}: b"
#guard execPrepareScaleResult whileArmEscape22b == s!"{Scale.armEscapeRefusal}: b"

#guard checkArmResult whileArmEscape22c == s!"{Scale.armEscapeRefusal}: b"
#guard result whileArmEscape22c == s!"{Scale.armEscapeRefusal}: b"
#guard threadBodyResult whileArmEscape22c == s!"{Scale.armEscapeRefusal}: b"
#guard execPrepareScaleResult whileArmEscape22c == s!"{Scale.armEscapeRefusal}: b"

#guard checkArmResult whileArmEscape35 == s!"{Scale.armEscapeRefusal}: b"
#guard result whileArmEscape35 == s!"{Scale.armEscapeRefusal}: b"
#guard threadBodyResult whileArmEscape35 == s!"{Scale.armEscapeRefusal}: b"
#guard execPrepareScaleResult whileArmEscape35 == s!"{Scale.armEscapeRefusal}: b"

#guard checkArmResult roleArmEscape23 == s!"{Scale.armEscapeRefusal}: b"
#guard result roleArmEscape23 == s!"{Scale.armEscapeRefusal}: b"
#guard threadBodyResult roleArmEscape23 == s!"{Scale.armEscapeRefusal}: b"
#guard execPrepareScaleResult roleArmEscape23 == s!"{Scale.armEscapeRefusal}: b"
#guard execPrepareResult roleArmEscape23 == s!"{Scale.armEscapeRefusal}: b"

#guard checkArmResult roleArmEscape23b == s!"{Scale.armEscapeRefusal}: b"
#guard result roleArmEscape23b == s!"{Scale.armEscapeRefusal}: b"
#guard threadBodyResult roleArmEscape23b == s!"{Scale.armEscapeRefusal}: b"
#guard execPrepareScaleResult roleArmEscape23b == s!"{Scale.armEscapeRefusal}: b"
#guard execPrepareResult roleArmEscape23b == s!"{Scale.armEscapeRefusal}: b"

-- GREEN control guards: probes 31 and 30 stay accepted.
#guard checkArmResult whileArmOverwritten31 == "accepted"
#guard result whileArmOverwritten31 == "accepted"
#guard threadBodyResult whileArmOverwritten31 == "accepted"
#guard execPrepareScaleResult whileArmOverwritten31 == "accepted"

#guard checkArmResult whileCellArm30 == "accepted"
#guard result whileCellArm30 == "accepted"
#guard threadBodyResult whileCellArm30 == "accepted"
-- `Exec.prepare` runs the non-scoped `Program.allocations` pass after `checkArmBindings`; reaching its
-- rebind error proves `checkArmBindings` admitted the `T.alloc_var` cell store in the `while` arm.
#guard execPrepareScaleResult whileCellArm30 == "allocated name b is bound more than once"

/-! ## DeepEP K22–K28 inventory check (`checkArmBindings = .ok ()` on all 7 kernels) -/

private def programArmCheckOk (p : Program) : Bool :=
  match Alloc.parts p with
  | .error _ => Bool.false
  | .ok parts =>
    let outer := parts.host ++ parts.binders ++ Macro.stmtsRefs parts.outside
    match Scale.checkArmBindings outer parts.body with
    | .ok () => Bool.true
    | .error _ => Bool.false

#guard programArmCheckOk VeriTile.Bench.References.GetDispatchLayout.program
#guard programArmCheckOk VeriTile.Bench.References.NotifyDispatchPatched.programP1
#guard programArmCheckOk VeriTile.Bench.References.CachedNotifyDispatchPatched.program
#guard programArmCheckOk VeriTile.Bench.References.DispatchPatched.programP1P2
#guard programArmCheckOk VeriTile.Bench.References.CachedDispatchPatched.programP1
#guard programArmCheckOk VeriTile.Bench.References.CachedNotifyCombinePatched.program
#guard programArmCheckOk VeriTile.Bench.References.CombinePatched.programP1

#axiomsClean VeriTile.TileLang.Scale.checkArmBindings_of_noBranchPlainBinds
#axiomsClean VeriTile.TileLang.Scale.Nested.rewrittenLaunchAt_of_preserved

end TileLangArmRebindTests
