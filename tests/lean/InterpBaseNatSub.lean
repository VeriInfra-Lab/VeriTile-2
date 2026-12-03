import VeriTile.Interp.Reflect
import tests.lean.CastReverseRange
import tests.lean.PointerSubtraction
import bench.examples.RowWiseSum.Kernels

namespace VeriTile.Tests.CheckedBase
open Triton Interp
open Bench.Examples.RowWiseSum.Kernels

-- The two original public builders now require the exact evidence for their source operands.
example (out : RegionName) (n : Nat) (positive : 0 < n) : ComputeKernel :=
  CastReverseRange.explicitCast out n positive
example (a b : Nat) (ordered : b ≤ a) : ComputeKernel :=
  PointerSubtractionTests.naturalArithmetic a b ordered
/-- error: Type mismatch -/
#guard_msgs (error, substring := true) in
example : ComputeKernel := CastReverseRange.explicitCast "out" 0

/-- error: Type mismatch -/
#guard_msgs (error, substring := true) in
example : ComputeKernel := PointerSubtractionTests.naturalArithmetic 2 5

example : ¬ (0 < (0 : Nat)) ∧ ¬ ((5 : Nat) ≤ 2) := by decide

/-- error: checked_base_triton: natural subtraction can truncate a negative result; use signed operands or an exact active-lane rule -/
#guard_msgs in
example (output : RegionName) (count : Nat) : ComputeKernel :=
  checked_base_triton with_triton_signature CastReverseRange.profile in triton {
    for j in range(tl.cast(count - 1, tl.int64), tl.cast(-1, tl.int64), -1):
        tl.store(output + j, 1.0)
  }

/-- error: checked_base_triton: natural subtraction can truncate a negative result; use signed operands or an exact active-lane rule -/
#guard_msgs in
example (a b : Nat) (_unrelated : a ≤ b) : ComputeKernel :=
  checked_base_triton triton { x = $(a) - $(b) }

/-- error: checked_base_triton: natural subtraction can truncate a negative result; use signed operands or an exact active-lane rule -/
#guard_msgs in
example : ComputeKernel := checked_base_triton triton { x = $((2 : Nat)) - $((5 : Nat)) }

section
variable (a b c : Nat) (hab : b ≤ a) (hbc : c ≤ b)

def sectionChecked : ComputeKernel := checked_base_triton triton {
  x = $(a) - $(b)
  y = $(b) - $(c)
}
end

-- Both local proofs used by the elaborator survive section generalization.
example (a b c : Nat) (hab : b ≤ a) (hbc : c ≤ b) :
    (sectionChecked a b c hab hbc).toAlgKernel.body =
      [.assign .nat [] "x" (.sub .nat .nil (.constNat a) (.constNat b)),
       .assign .nat [] "y" (.sub .nat .nil (.constNat b) (.constNat c))] := rfl

/-- error: Type mismatch -/
#guard_msgs (error, substring := true) in
example : ComputeKernel := sectionChecked 2 5 1

def reversed (B : Nat) : ComputeKernel := reversedKernel "x" "y" 16 B
reflect_kernel reversed
example (B : Nat) : (reversed.mirror B).toReal = reversedKernel "x" "y" 16 B := reversed.toReal_mirror B

def signed : ComputeKernel := checked_base_triton triton { x = $((2 : Int)) - $((5 : Int)) }
reflect_kernel signed
example : signed.toAlgKernel.body = [.assign .int [] "x" (.sub .int .nil (.constInt 2) (.constInt 5))] := rfl

private def indexSignature : CallSignature where
  constexpr := ["blockSize"]

-- A nearby expression with a different scalar offset cannot inherit the reversal's proof.
/-- error: checked_base_triton: natural subtraction can truncate a negative result; use signed operands or an exact active-lane rule -/
#guard_msgs in
example (blockSize : Nat) : ComputeKernel :=
  checked_base_triton with_triton_signature indexSignature in triton {
    cols = blockSize - 2 - tl.arange(0, blockSize)
  }

#print axioms Interp.CheckedQuotation.reversedIndices_exact
#print axioms Interp.CheckedQuotation.scalarSub_exact
end VeriTile.Tests.CheckedBase
