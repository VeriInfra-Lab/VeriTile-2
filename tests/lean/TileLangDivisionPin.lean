import VeriTile.TileLang.DSL.Expr

/-! #2804 (K23 scalar step, part 1): `T.ceildiv` and `T.truncdiv` evaluate as the pin.
`ceildiv(a, b)` is `FloorDiv(a + b - 1, b)` (pinned TVM `src/tir/op/op.cc:586-592`), so for
`b < 0` it is not the mathematical ceiling; `truncdiv` is `tir::Div` (`op.cc:540-550`),
truncating toward zero. -/

namespace TileLangDivisionPinTests
open VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Expr

private def frame : Frame :=
  ⟨DistState.single default, [(`w, .int64 (-7)), (`m, .integer (-2^31))], [], none⟩

private def call (n : Lean.Name) (a b : Value) : Value := .call n [.pos a, .pos b]

private def lit (i : Int) : Value := if i < 0 then .neg (.integer i.natAbs) else .integer i.natAbs

/-- `(int64?, value)` of an integer result; `Scalar` has no decidable equality. -/
private def ints (v : Value) : Except String (Bool × Int) := do
  match ← eval frame v with
  | .integer i => return (false, i)
  | .int64 i => return (true, i)
  | _ => throw "not an integer"

private def run (n : Lean.Name) (a b : Int) : Except String Int :=
  Prod.snd <$> ints (call n (lit a) (lit b))

-- `T.ceildiv`: positive, zero numerator, negative numerator, negative divisor (pin value).
#guard decide (run `T.ceildiv 7 2 = .ok 4)
#guard decide (run `T.ceildiv 8 2 = .ok 4)
#guard decide (run `T.ceildiv 0 4 = .ok 0)
#guard decide (run `T.ceildiv (-7) 2 = .ok (-3))
-- `floordiv(7 - 2 - 1, -2) = -2`, where the mathematical ceiling of `-3.5` is `-3`.
#guard decide (run `T.ceildiv 7 (-2) = .ok (-2))
#guard decide (run `T.ceildiv (-7) (-2) = .ok 5)
-- Inexact floor steps: `floordiv(-5, 3) = -2`, `floordiv(1, -3) = -1`, `floordiv(-4, -4) = 1`
-- (the last where the mathematical ceiling of `-0.25` is `0`).
#guard decide (run `T.ceildiv (-7) 3 = .ok (-2))
#guard decide (run `T.ceildiv 5 (-3) = .ok (-1))
#guard decide (run `T.ceildiv 1 (-4) = .ok 1)

-- `T.truncdiv`: toward zero on every sign.
#guard decide (run `T.truncdiv 7 2 = .ok 3)
#guard decide (run `T.truncdiv 0 5 = .ok 0)
#guard decide (run `T.truncdiv (-7) 2 = .ok (-3))
#guard decide (run `T.truncdiv 7 (-2) = .ok (-3))
#guard decide (run `T.truncdiv (-7) (-2) = .ok 3)

-- The K23 `DD:103` shape: `T.truncdiv(num_tokens + num_channels - 1, num_channels)`.
#guard decide (run `T.truncdiv (10 + 3 - 1) 3 = .ok 4)

-- An int64 operand promotes the result to int64.
#guard decide (ints (call `T.truncdiv (.ident `w) (.integer 2)) = .ok (true, -3))
#guard decide (ints (call `T.ceildiv (.ident `w) (.integer 2)) = .ok (true, -3))
-- An int64 divisor promotes too.
#guard decide (ints (call `T.truncdiv (.integer 7) (.ident `w)) = .ok (true, -1))

-- Refusals kept: zero divisor, int32 overflow (also of `a + b - 1`), booleans, other arities.
#guard decide (run `T.ceildiv 1 0 = .error "integer division by zero")
#guard decide (run `T.truncdiv 1 0 = .error "integer division by zero")
#guard decide (ints (call `T.truncdiv (.ident `m) (lit (-1))) = .error "signed int32 overflow")
#guard decide (run `T.ceildiv (2^31 - 1) 2 = .error "signed int32 overflow")
-- `a + b = 2^31` overflows at the pin's int32 `Add(a, b)`, before the `- 1`.
#guard decide (run `T.ceildiv (2^31 - 1) 1 = .error "signed int32 overflow")
#guard decide (ints (call `T.truncdiv (.boolean true) (.integer 1)) =
  .error "integer division needs integer operands")
#guard decide (ints (.call `T.ceildiv [.pos (.integer 1)]) = .error "unsupported scalar expression")

end TileLangDivisionPinTests
