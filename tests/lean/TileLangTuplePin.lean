import VeriTile.TileLang.DSL.Expr

/-! #2804 P7 (K23 `DD:57`): `a, b = x, y` as the pin (TVM `23bce012`). The right side is
evaluated in full before any binding (`tir/parser.py:274`), so the assignment is simultaneous;
duplicate targets are refused (`core/parser.py:562-563`) and the arity must match, as in Python
unpacking (`core/evaluator.py:566–607`). Each name is then bound as a single-name assignment. -/

namespace TileLangTuplePinTests
open VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Expr

private def buf : Region := ⟨⟨.global 0, ⟨"A"⟩, 0⟩, [⟨4, 1⟩], .int, false⟩

private def frame : Frame :=
  ⟨(DistState.single default).putCell buf.base (VeriTile.Triton.MemCell.of .int (9 : Int)), [(`tx, .integer 69), (`p, .integer 1), (`q, .integer 2),
    (`b, .boolean true), (`A, .region buf)], [`A], none⟩

private def unpack (ns : List Lean.Name) (xs : List Value) : Statement :=
  .assign (.unpack ns) (.tuple xs)

/-- The integer bound to each name after the statement; `Scalar` has no decidable equality. -/
private def ints (s : Statement) (ns : List Lean.Name) : Except String (List Int) := do
  let g ← step frame s
  ns.mapM fun n => match g.names.lookup n with
    | some (.integer i) => pure i
    | _ => throw s!"{n} is not an int32"

private def lane : Statement :=
  unpack [`lane_id, `warp_id] [.binary .mod (.ident `tx) (.integer 32),
    .binary .floorDiv (.ident `tx) (.integer 32)]

-- The K23 `DD:57` shape, `lane_id, warp_id = tx % 32, tx // 32`, at `tx = 69`.
#guard decide (ints lane [`lane_id, `warp_id] = .ok [5, 2])
-- Simultaneous: the swap reads both old values; a component reads a target's old value.
#guard decide (ints (unpack [`p, `q] [.ident `q, .ident `p]) [`p, `q] = .ok [2, 1])
#guard decide (ints (unpack [`p, `r] [.integer 7, .ident `p]) [`p, `r] = .ok [7, 1])
-- Three names; a memory read as a component.
#guard decide (ints (unpack [`x, `y, `z] [.integer 1, .integer 2, .index `A [.atIndex (.integer 0)]])
  [`x, `y, `z] = .ok [1, 2, 9])
-- A boolean component binds a boolean.
#guard (match step frame (unpack [`c, `d] [.ident `b, .integer 0]) with
  | .ok g => match g.names.lookup `c with | some (.boolean true) => true | _ => false
  | .error _ => false)

-- Refusals: arity, duplicate targets, nested tuple, buffer component, dtype change, buffer
-- target, a failing component (nothing is bound), and a right side that is not a tuple.
#guard decide (ints (unpack [`x, `y] [.integer 1]) [] = .error "unpacking arity differs from the tuple")
#guard decide (ints (unpack [`x, `y] [.integer 1, .integer 2, .integer 3]) [] =
  .error "unpacking arity differs from the tuple")
#guard decide (ints (unpack [`x, `x] [.integer 1, .integer 2]) [] = .error "duplicate unpacking target")
#guard decide (ints (unpack [`x, `y] [.integer 1, .tuple [.integer 2, .integer 3]]) [] =
  .error "unsupported scalar expression")
#guard decide (ints (unpack [`x, `y] [.integer 1, .ident `A]) [] =
  .error "buffer binding is not a scalar assignment")
#guard decide (ints (unpack [`x, `b] [.integer 1, .integer 2]) [] =
  .error "scalar assignment changes its dtype")
#guard decide (ints (unpack [`x, `A] [.integer 1, .integer 2]) [] =
  .error "assignment shadows buffer or launch binder A")
#guard decide (ints (unpack [`x, `y] [.integer 1, .integer (2^31)]) [] =
  .error "literal outside signed int32")
#guard decide (ints (.assign (.unpack [`x, `y]) (.ident `tx)) [] =
  .error "unpacking is not an element assignment")
#guard decide (ints (.update (.unpack [`x, `y]) .add (.tuple [.integer 1, .integer 2])) [] =
  .error "unpacking is not a scalar update")

end TileLangTuplePinTests
