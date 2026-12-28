import VeriTile.TileLang.Scale.Scoped
import bench.tilelang.deepep_v1.intranode.NcAdmission

/-! #2804 F7d: `while` loops in the TileScale thread lowering (`Scale.scopedBody`).

A `while` body is a scope entered once per iteration, as a serial loop body is. A scalar it
declares is fresh in every iteration: it starts unstored in each one, it may not be named in
the condition, and it may not be used after the loop. The targets are the sender loops
K25 `DD:332` and K26 `DD:601` (`while token_idx < token_end_idx:`), whose bodies declare
`chunk_token_idx` and, in the inner loop, `dst_slot_idx`. -/
namespace TileLangScaleScopedWhileTests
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
private def decl : Statement := .assign (.variable `x) (.call `T.alloc_var [.pos (.string "int32")])
private def store : Statement := .assign (.variable `x) (.integer 2)
private def use : Statement := .assign (.index `out z) (.ident `x)
private def cond : Value := .binary .lt (.ident `k) (.ident `n)
private def step : Statement := .update (.variable `k) .add (.integer 1)
private def while_ (body : List Statement) : Statement := .whileLoop cond (body ++ [step])

/-! ## The rule on small loops -/

-- A declaration, its store and a use in one iteration: one record, the uses rewritten to the cell.
#guard (lowered [while_ [decl, store, use]]).toOption.map (·.allocs) == some [scalar `x]
#guard (lowered [while_ [decl, store, use]]).toOption.map (·.code) == some
  [.whileLoop cond [decl, .assign (.index `x z) (.integer 2), .assign (.index `out z) (.index `x z), step]]
-- Each iteration's cell starts unstored, so a read before the store of the same iteration is refused.
#guard result [while_ [decl, use, store]] == s!"{Scale.scalarReadBeforeStore}: x"
-- The body may run zero times: its stores do not count after the loop; #2804 P1: the read
-- after it then gets the pinned 0 of a declaration outside every loop.
#guard result [decl, while_ [store], use] == "accepted"
-- A scalar declared before the loop and stored in it keeps one cell (`token_idx += 1` in DD:332's body).
#guard result [decl, store, while_ [store, use], use] == "accepted"
-- Refusal: a declaration escaping the loop (a use after it).
#guard result [while_ [decl, store], use] == "allocation shadows or escapes its scope"
-- Refusal: the condition, evaluated outside the iteration, names a body declaration.
#guard result [.whileLoop (.binary .lt (.ident `x) (.integer 2)) [decl, store]] ==
  "allocation shadows or escapes its scope"
-- Refusal: a body declaration shadowing a scalar of the enclosing scope.
#guard result [decl, store, while_ [decl, store]] == "allocation shadows or escapes its scope"
-- As in a serial loop, only uninitialized scalars may be declared in the body.
#guard result [while_ [.assign (.variable `x) (.call `T.alloc_var [.pos (.string "int32"),
    .keyword `init (.integer 7)])]] == "scalar initializer inside a serial loop"
#guard result [while_ [.assign (.variable `a) (.call `T.alloc_local [.pos (.list [.integer 1]),
    .pos (.string "int32")])]] == "only scalar allocations inside serial loops"

-- #2804 F17 (DL-161) around a `while`: the pin's `visit_while` (TVM `23bce012` `parser.py:233`)
-- pops the body's frame, so a scalar declared again in a sibling scope is a new binding.
private def cond0 : Value := .binary .lt (.ident `tx) (.integer 2)
#guard (lowered [.branch cond0 [decl, store] [], while_ [decl, store, use]]).toOption.map (·.allocs) ==
  some [scalar `x, scalar `x]
#guard (lowered [while_ [decl, store], while_ [decl, store, use]]).toOption.map (·.allocs) ==
  some [scalar `x, scalar `x]
#guard (lowered [while_ [decl, store, use], decl, store, use]).toOption.map (·.allocs) ==
  some [scalar `x, scalar `x]
-- Each declaration starts unstored, and a use after the `while` that declares it stays refused.
#guard result [while_ [decl, store], while_ [decl, use]] == s!"{Scale.scalarReadBeforeStore}: x"
#guard result [while_ [decl, store], decl, use] == "accepted"
#guard result [while_ [decl, store], while_ [store]] == "allocation shadows or escapes its scope"

-- #2804 F18 (DL-162) in a `while` body: a `T.alloc_local` that the next statement clears is admitted.
private def localA : Statement := .assign (.variable `a) (.call `T.alloc_local [.pos (.list [.integer 8]),
  .pos (.string "int32")])
private def useA : Statement := .assign (.index `out z) (.index `a z)
#guard (lowered [while_ [localA, .invoke `T.clear [.pos (.ident `a)], useA]]).toOption.map
  (·.allocs.map (·.name)) == some [`a]
#guard result [while_ [localA, useA]] == "only scalar allocations inside serial loops"

/- Refusal: a loop with no count bound. The lowering checks scopes only; the executor's
counter rule (`Exec.counterShape`, run first by `Exec.runCounter`) refuses a `while` without a
counter and its final unit increment, so such a loop never runs. -/
private def spin : Statement := .whileLoop (.binary .lt (.integer 1) (.integer 2)) [decl, store]
#guard result [spin] == "accepted"
#guard match spin with
  | .whileLoop c b => (Exec.counterShape c b).toOption.isNone
  | _ => Bool.false
#guard match while_ [decl, store] with
  | .whileLoop c b => (Exec.counterShape c b).toOption == some (`k, .ident `n)
  | _ => Bool.false

/-! ## K25 `dispatch_main` and K26 `cached_dispatch_main` -/

private def isWhile : Statement → Bool | .whileLoop .. => Bool.true | _ => Bool.false

/-- The two arms of the launch body's last statement, `if bx % 2 == 0:`. -/
private def arms (p : Program) : List Statement × List Statement :=
  match (kernelBody p).getLast? with
  | some (.branch _ yes no) => (yes, no)
  | _ => ([], [])

mutual
/-- The `while` loops of a statement, outer loops first. -/
private def whiles : Statement → List Statement
  | s@(.whileLoop _ b) => s :: whilesL b
  | .branch _ yes no => whilesL yes ++ whilesL no
  | .loop _ _ _ b => whilesL b
  | _ => []
private def whilesL : List Statement → List Statement
  | [] => []
  | s :: ss => whiles s ++ whilesL ss
end

mutual
/-- Every `T.alloc_var` declared as int32, to look past the int64 and float32 scalars. -/
private def int32S : Statement → Statement
  | .assign t (.call `T.alloc_var [.pos (.string _)]) =>
    .assign t (.call `T.alloc_var [.pos (.string "int32")])
  | .branch c yes no => .branch c (int32L yes) (int32L no)
  | .whileLoop c b => .whileLoop c (int32L b)
  | .loop bs it args b => .loop bs it args (int32L b)
  | s => s
private def int32L : List Statement → List Statement
  | [] => []
  | s :: ss => int32S s :: int32L ss
end

mutual
/-- The `T.alloc_var` dtypes declared in a statement, at any depth. -/
private def varTypes : Statement → List String
  | .assign _ (.call `T.alloc_var [.pos (.string d)]) => [d]
  | .branch _ yes no => varTypesL yes ++ varTypesL no
  | .whileLoop _ b | .loop _ _ _ b => varTypesL b
  | _ => []
private def varTypesL : List Statement → List String
  | [] => []
  | s :: ss => varTypes s ++ varTypesL ss
end

private def refusalOf (p : Program) : String :=
  match p.threadBody with
  | .ok _ => "accepted"
  | .error e => e

private def senderWhile (p : Program) : List Statement := ((arms p).1.find? isWhile).toList
private def receiverWhile (p : Program) : List Statement := ((arms p).2.find? isWhile).toList

/-- In K25/K26, `token_idx` is a `T.alloc_var("int32")` declared before the sender `while` and
updated inside a branch arm (`if not is_token_in_rank[...]: token_idx += 1`). Supplying that outer
cell declaration lets the isolated fragment pass `#2940`'s branch-arm check just as the whole kernel does. -/
private def tokenIdxDecl : Statement :=
  .assign (.variable `token_idx) (.call `T.alloc_var [.pos (.string "int32")])
private def tokenIdxInit : Statement := .assign (.variable `token_idx) (.integer 0)
private def withTokenIdx (ss : List Statement) : List Statement := tokenIdxDecl :: tokenIdxInit :: ss

/- Each sender arm has one outer `while` (K25 `DD:332`, K26 `DD:601`), and its body declares
`chunk_token_idx` and `dst_slot_idx`. K25's inner loop also declares the int64 `idx_value`
(loaded at `DD:383`) and the float32 `weight_value` (loaded at `DD:395`); K26 has no topk
fields. -/
#guard (senderWhile NcAdmission.k25Original).length == 1 &&
  varTypesL (senderWhile NcAdmission.k25Original) == ["int32", "int32", "int64", "float32"]
#guard (senderWhile NcAdmission.k26Original).length == 1 &&
  varTypesL (senderWhile NcAdmission.k26Original) == ["int32", "int32"]

/- F7d: both programs get past "allocation outside a serial or launch scope" at the sender
`while`. K26's sender loop lowers; K25's stopped inside it at the int64 `idx_value`
declaration until #2804 P1 admitted the int64/float32 cells. The receiver loops lower in
both (`DD:451`, `DD:693`). -/
#guard result (withTokenIdx (senderWhile NcAdmission.k26Original)) == "accepted"
-- #2804 P1: the int64 and float32 scalars are admitted.
#guard result (withTokenIdx (senderWhile NcAdmission.k25Original)) == "accepted"
#guard result (withTokenIdx (int32L (senderWhile NcAdmission.k25Original))) == "accepted"
#guard [NcAdmission.k25Original, NcAdmission.k26Original].all fun p =>
  result (receiverWhile p) == "accepted"
#guard (lowered (withTokenIdx (senderWhile NcAdmission.k26Original))).toOption.map (·.allocs.map (·.name)) ==
  some [`token_idx, `chunk_token_idx, `dst_slot_idx]

/- The whole launch bodies. Before #2804 P1, K25 stopped at the int64 scalar above, and K26
(and K25 with its scalars read as int32) at the receiver arm's `total_offset`, stored only
under `T.shuffle_elect(32)` and then read by every lane through `T.tvm_warp_shuffle` (row F6b).
That read now gets the pinned 0 (`Scale.zeroDecls`). -/
-- #2804 P1: both bodies now lower; `total_offset` gets the pinned 0 on the lanes that skip it.
#guard refusalOf NcAdmission.k25Original == "accepted"
#guard refusalOf NcAdmission.k26Original == "accepted"
#guard result (int32L (kernelBody NcAdmission.k25Original)) == "accepted"

/- The cursor does not unroll these loops yet. None of the four `while` loops of either
kernel (sender `DD:332`/`DD:343`, receiver `DD:451`/`DD:452`; K26 `DD:601`/`DD:612`/`DD:693`/
`DD:694`) has the executor's counter form, so the footprinted executor refuses each one and
a count-bounded unrolling has no source meaning to agree with (DL-122). -/
private def shape : Statement → Option String
  | .whileLoop c b => match Exec.counterShape c b with
    | .ok _ => none
    | .error e => some e
  | _ => none
#guard [NcAdmission.k25Original, NcAdmission.k26Original].all fun p =>
  (whilesL (kernelBody p)).filterMap shape ==
    ["expected a final unit counter increment", "expected a counter while loop",
     "expected a counter while loop", "expected a counter while loop"]

end TileLangScaleScopedWhileTests
