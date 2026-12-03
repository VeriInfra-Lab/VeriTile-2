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

private def loadSignature : CallSignature where
  pointers := [("x",.fp32)]
  constexpr := ["blockSize"]

-- #953: `x + blockSize - 3` is a signed offset that `castIntToNat` clamps to 0 at `blockSize = 2`.
-- Natural-offset evidence does not make the signed spelling exact.
/-- error: checked_base_triton: a signed-to-natural conversion or pointer subtraction clamps a negative address to zero; use natural offsets with exact ordering evidence -/
#guard_msgs in
example (x : RegionName) (blockSize : Nat) (_h : 3 ≤ blockSize) : ComputeKernel :=
  checked_base_triton with_triton_signature loadSignature in triton {
    v = tl.load(x + blockSize - 3)
  }

-- The natural spelling of the same address goes through the per-site ordering evidence.
def naturalOffset (x : RegionName) (blockSize : Nat) (h : 3 ≤ blockSize) : ComputeKernel :=
  checked_base_triton with_triton_signature loadSignature in triton {
    v = tl.load(x + (blockSize - 3))
  }
/-- error: Type mismatch -/
#guard_msgs (error, substring := true) in
example : ComputeKernel := naturalOffset "x" 2

-- A signed loop counter used as an address is refused even when the bounds carry their evidence.
/-- error: checked_base_triton: a signed-to-natural conversion or pointer subtraction clamps a negative address to zero; use natural offsets with exact ordering evidence -/
#guard_msgs in
example (output : RegionName) (count : Nat) (_positive : 0 < count) : ComputeKernel :=
  checked_base_triton with_triton_signature CastReverseRange.profile in triton {
    for j in range(tl.cast(count - 1, tl.int64), tl.cast(-1, tl.int64), -1):
        tl.store(output + j, 1.0)
  }

-- Natural pointer subtraction clamps the same way.
/-- error: checked_base_triton: a signed-to-natural conversion or pointer subtraction clamps a negative address to zero; use natural offsets with exact ordering evidence -/
#guard_msgs in
example (x : RegionName) : ComputeKernel :=
  checked_base_triton with_triton_signature { pointers := [("x",.fp32)] : CallSignature } in triton {
    p = x + tl.arange(0, 4)
    v = tl.load(p - 2)
  }

#print axioms Interp.CheckedQuotation.reversedIndices_exact
#print axioms Interp.CheckedQuotation.scalarSub_exact
end VeriTile.Tests.CheckedBase
