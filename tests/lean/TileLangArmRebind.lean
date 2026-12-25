import VeriTile.TileLang.Scale.LaunchRewrite

/-! #2940 (tier-A decision): an `if`/`else` arm may not assign a plain name bound before the
arm (`Scale.armRebindRefusal`). A `T.alloc_var` cell store and a fresh name inside the arm stay
admitted. -/
namespace TileLangArmRebindTests
open Lean VeriTile.TileLang

private def result (body : List Statement) : String :=
  match Scale.scopedBody .tileScale [] body with
  | .ok _ => "accepted"
  | .error e => e

private def set (n : Name) (k : Nat) : Statement := .assign (.variable n) (.integer k)
private def cell (n : Name) : Statement :=
  .assign (.variable n) (.call `T.alloc_var [.pos (.string "int32")])
private def onC (yes : List Statement) (no : List Statement := []) : Statement :=
  .branch (.ident `c) yes no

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

/- A fresh name inside the arm stays admitted, in either arm and again after the `if`. -/
#guard result [onC [set `b 2, set `b 3] [set `b 4]] == "accepted"
#guard result [set `a 1, onC [set `b 2], set `b 3] == "accepted"
-- A loop binder in the arm shadows the outer name.
#guard result [set `i 1, onC [.loop [`i] `T.serial [.pos (.integer 2)] [set `i 2]]] == "accepted"

/- The generated launch reaches the check through the Scoped rewrite. -/
#guard (match Scale.Nested.launchBody [] [cell `x, set `x 0, set `a 1, onC [set `a 2]] with
  | .error e => e == s!"{Scale.armRebindRefusal}: a" | .ok _ => Bool.false)

end TileLangArmRebindTests
