import VeriTile.Triton.Semantics.Step

/-! The natural `tl.cdiv` numerator of #1534 (D3 transpose). The core expansion of
`tl.cdiv(a, b)` on natural operands (`expandCdiv` in `VeriTile/Triton/DSL/Expansion/Compute.lean`)
is `((a + b) - 1) / b`. Its subtraction is a natural-number subtraction, which
`SignedIntegers.rejectNaturalSub` refuses in distributed code. For a scalar `a` and a literal
divisor `k ≥ 1` the subtraction never truncates: its value is `a + (k - 1)`, the numerator
Triton's `standard.cdiv` computes. `rejectNaturalSub` accepts exactly `numerator a k` with
`1 ≤ k`; every other natural subtraction keeps the refusal. Triton computes `cdiv` in int32, so the
model agrees with Triton only under the premise `x + k − 1 < 2^31`, where `x` is the value of `a`. -/
namespace VeriTile.Dist.Frontend.TritonDist.CdivNumerator
open VeriTile.Triton

/-- The accepted shape: the scalar `(a + k) - 1`. -/
abbrev numerator (a : Op .nat []) (k : Nat) : Op .nat [] :=
  .sub .nat .nil (.add .nat .nil a (.constNat k)) (.constNat 1)

/-- With `k ≥ 1` the natural subtraction is exact: the value is `a + (k - 1)`. -/
theorem eval_numerator {s : BlockState} {a : Op .nat []} {x k : Nat}
    (ha : evalOp a s = some (Tile.scalar x)) (hk : 1 ≤ k) :
    evalOp (numerator a k) s = some (Tile.scalar (x + (k - 1))) := by
  simp [numerator, ha, Tile.bop, NumericDType.add, NumericDType.sub]
  exact congrArg Tile.scalar (by omega : x + k - 1 = x + (k - 1))

/-- The same value read as an integer: no truncation, `a + k - 1` over `Int`. -/
theorem eval_numerator_int {s : BlockState} {a : Op .nat []} {x k : Nat}
    (ha : evalOp a s = some (Tile.scalar x)) (hk : 1 ≤ k) :
    ∃ y : Nat, evalOp (numerator a k) s = some (Tile.scalar y) ∧ (y : Int) = (x : Int) + k - 1 :=
  ⟨x + (k - 1), eval_numerator ha hk, by omega⟩

end VeriTile.Dist.Frontend.TritonDist.CdivNumerator
