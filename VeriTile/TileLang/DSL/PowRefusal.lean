import VeriTile.TileLang.DSL.Ast

/-! #2782, DL-99. The named refusal of `**` (and the builtin `pow`) on a TIR operand in
TileLang device code. Pinned TileLang `35850c06` rejects it at eager IR generation: the eager
`IRGenerator` (`tilelang/language/eager/ast.py`) has no `visit_BinOp`, so Python evaluates
`left**right` itself, and TVM's `ExprOp` (`python/tvm/tirx/expr.py:68-225` at `0215a96c`)
defines no `__pow__` or `__rpow__`. GPU batch `tilelang-nanogpt-sqrt-001` (#2893) observed the
`TypeError` on six project kernels. `**` on two Python numbers, such as `2.0 ** 0.5`, or on
outer parameters and static-prelude names, such as `(1.0 / dim) ** 0.5`, compiles and is not
refused.

The check is separate from `Program.accepted`: admission and the evaluator still admit `**`
(DL-99, declared), so the original `**` kernels and their theorems stand. TileScale mode is
out of scope (DL-99). Unsigned. -/
namespace VeriTile.TileLang
open Lean

/-- The refusal message, after the pin's `TypeError`. -/
def powRefusal : String :=
  "unsupported operand type(s) for ** or pow(): a TIR operand, which pinned TileLang 35850c06 " ++
  "rejects at eager IR generation (DL-99, #2782)"

/-- An operand Python evaluates before TIR sees it: numeric literals and `py` names under
arithmetic. shortcut: a kernel-local name counts as TIR even when it holds a Python number,
so such a `**` is over-refused; track local bindings when a kernel needs one. -/
def Value.pythonNumber (py : List Name) : Value → Bool
  | .integer _ | .decimal _ | .boolean _ => true
  | .ident n => py.contains n
  | .neg x => x.pythonNumber py
  | .binary op x y => [Binary.pow, .mul, .div, .floorDiv, .mod, .add, .sub].contains op &&
      x.pythonNumber py && y.pythonNumber py
  | _ => false

mutual
/-- No `**` or `pow(…)` with a TIR operand anywhere in the value. -/
def Value.powFree (py : List Name) : Value → Bool
  | .binary op x y => (op != .pow || (x.pythonNumber py && y.pythonNumber py)) &&
      x.powFree py && y.powFree py
  | .call n xs => (match n, xs with
      | `pow, [.pos x, .pos y] => x.pythonNumber py && y.pythonNumber py
      | `pow, _ => false
      | _, _ => true) && xs.attach.all fun ⟨a, _⟩ => Argument.powFree py a
  | .list xs | .tuple xs => xs.attach.all fun ⟨x, _⟩ => x.powFree py
  | .index _ xs => xs.attach.all fun ⟨i, _⟩ => Index.powFree py i
  | .neg x | .not x | .layoutMap _ x => x.powFree py
  | .conditional a b c => a.powFree py && b.powFree py && c.powFree py
  | .layout s _ e => s.powFree py && e.powFree py
  | .ident _ | .integer _ | .decimal _ | .string _ | .boolean _ => true
termination_by v => sizeOf v
decreasing_by all_goals decreasing_tactic
def Argument.powFree (py : List Name) : Argument → Bool
  | .pos x | .keyword _ x => x.powFree py
termination_by a => sizeOf a
decreasing_by all_goals decreasing_tactic
def Index.powFree (py : List Name) : Index → Bool
  | .atIndex x | .slice (some x) none | .slice none (some x) => x.powFree py
  | .slice (some a) (some b) => a.powFree py && b.powFree py
  | .slice none none => true
termination_by i => sizeOf i
decreasing_by all_goals decreasing_tactic
end

private def Place.powFree (py : List Name) : Place → Bool
  | .index _ xs => xs.all (Index.powFree py)
  | _ => true

/-- No refused `**` in a device statement, its operands or its nested statements. -/
def Statement.powFree (py : List Name) : Statement → Bool
  | .assign p x => p.powFree py && x.powFree py
  -- `x **= y` on a TIR target is the same binary operator.
  | .update p op x => op != .pow && p.powFree py && x.powFree py
  | .annotate _ s d => s.powFree py && d.powFree py
  | .invoke n xs => (Value.call n xs).powFree py
  | .ret x | .assertStatic x _ => x.powFree py
  | .branch c a b => c.powFree py && a.attach.all (fun ⟨s, _⟩ => s.powFree py) &&
      b.attach.all fun ⟨s, _⟩ => s.powFree py
  | .loop _ _ xs body | .kernel xs _ body => xs.all (Argument.powFree py) &&
      body.attach.all fun ⟨s, _⟩ => s.powFree py
  | .role x body | .whileLoop x body => x.powFree py && body.attach.all fun ⟨s, _⟩ => s.powFree py
  | .breakLoop | .continueLoop => true
termination_by s => sizeOf s
decreasing_by all_goals decreasing_tactic

/-- Python names of a procedure: its parameters that are not tensors and the names its static
prelude binds, an annotated name excepted. -/
private def pythonNames (params : List Parameter) (prelude : List Statement) : List Name :=
  let tensors := prelude.filterMap fun | .annotate n .. => some n | _ => none
  (params.filterMap fun | .required n | .optional n _ => some n | .tensor .. => none).filter
      (!tensors.contains ·) ++
    prelude.flatMap fun
      | .assign (.variable n) _ => [n]
      | .assign (.unpack ns) _ => ns
      | _ => []

/-- A static prelude statement: Python, outside device code. -/
private def preludeStatement : Statement → Bool
  | .assign (.variable _) _ | .assign (.unpack _) _ | .annotate .. | .assertStatic .. => true
  | .branch .. => true
  | _ => false

/-- The named refusal of #2782 (DL-99): `some powRefusal` when TileLang device code applies
`**` or `pow` to a TIR operand, `none` otherwise and in TileScale mode. -/
def Program.powRefusal? (p : Program) : Option String :=
  if p.mode != .tileLang then none else
  let ok := match p.definition with
    | .direct f =>
      let pre := f.body.takeWhile preludeStatement
      (f.body.drop pre.length).all (·.powFree (pythonNames f.params pre))
    | .factory f macros primFunc _ =>
      let outer := pythonNames f.params f.body
      let pre := primFunc.body.takeWhile preludeStatement
      macros.all (·.body.all (·.powFree outer)) &&
        (primFunc.body.drop pre.length).all (·.powFree (outer ++ pythonNames [] pre))
  if ok then none else some powRefusal

end VeriTile.TileLang
