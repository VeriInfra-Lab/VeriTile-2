import VeriTile.TileLang.DSL.Accepted

/-! A3.6 (#88). Tile-operator and annotation calls as typed contract calls.

`Statement.tileOp` binds an admitted call of `T.copy`, `T.gemm`, `T.reduce_*`, `T.cumsum`,
`T.clear`, `T.fill`, `T.atomic_add`/`max`/`min` or `T.finalize_reducer` to the parameters
of its pinned signature (`tileSignature?`). The operands stay source values. A parameter the
source leaves out is `none`: its pinned default is part of the contract, whose meaning the A5
tickets supply. `T.annotate_layout` and `T.use_swizzle` elaborate the same way and are marked
erasable. Erasing `T.annotate_layout` as a skip is A5.8's (#102); what `T.use_swizzle` means is #1551.
`T.alloc_reducer` is an allocation, not a call here: `Program.allocations` reads it (#1323). -/
namespace VeriTile.TileLang
open Lean

structure TileOpCall where
  /-- The pinned export, for example `T.gemm`: the contract A5 gives a meaning to. -/
  contract : Name
  /-- Each admitted parameter in pinned order, with the source operand bound to it. -/
  operands : List (Name × Option Value)
  deriving Repr, BEq, Inhabited

/-- The calls marked for erasure: `T.annotate_layout` (A5.8, #102) and `T.use_swizzle`, whose
meaning is #1551 (it rasterizes the block grid, so it is not known to be a skip). -/
def TileOpCall.erasable (c : TileOpCall) : Bool :=
  [`T.annotate_layout, `T.use_swizzle].contains c.contract

def TileOpCall.operand? (c : TileOpCall) (param : Name) : Option Value :=
  (c.operands.lookup param).join

/-- Bind a TileLang tile-operator statement to its pinned signature. It rejects every operand
list that does not bind; position, mode and helper shadowing are admission's checks. -/
def Statement.tileOp : Statement → Except String TileOpCall
  | .invoke n args => do
    let some sig := tileSignature? n | throw s!"{n} is not a tile operator"
    unless sig.binds args do throw s!"{n}: operands do not bind the admitted parameters"
    let pos := args.filterMap fun | .pos v => some v | _ => none
    let params := sig.params.take sig.admitted
    return ⟨n, params.zipIdx.map fun (p, i) =>
      (p, pos[i]? <|> args.findSome? fun | .keyword k v => if k == p then some v else none | _ => none)⟩
  | _ => throw "not a call statement"

/-- Every tile-operator statement in a statement, in source order. -/
def Statement.tileOps : Statement → List Statement
  | s@(.invoke n _) => if (tileSignature? n).isSome then [s] else []
  | .loop _ _ _ body | .kernel _ _ body | .role _ body | .whileLoop _ body =>
    body.attach.flatMap fun ⟨x, _⟩ => x.tileOps
  | .branch _ a b => a.attach.flatMap (fun ⟨x, _⟩ => x.tileOps) ++ b.attach.flatMap fun ⟨x, _⟩ => x.tileOps
  | _ => []
termination_by s => sizeOf s
decreasing_by all_goals decreasing_tactic

/-- The contract calls of an admitted program, in source order: the outer function,
then each macro, then the `prim_func`. -/
def Program.tileOps (p : Program) : Except String (List TileOpCall) := do
  unless p.mode == .tileLang do throw "tile-operator contracts follow the TileLang pin; TileScale programs are not elaborated"
  unless p.accepted do throw "program outside the admitted TileLang syntax"
  let procs := match p.definition with
    | .direct f => [f]
    | .factory f macros primFunc _ => f :: macros ++ [primFunc]
  (procs.flatMap fun f => f.body.flatMap Statement.tileOps).mapM Statement.tileOp

end VeriTile.TileLang
