import VeriTile.Triton.DSL.CallSignature
import VeriTile.Interp.Reflect
import VeriTile.Interp.Exec
import VeriTile.Interp.Carrier.Float
import tests.lean.CastReverseRange
import tests.lean.PointerSubtraction
import tests.lean.ReverseRange
import tests.lean.TritonSmoke

/-! Numeric and observable-memory checks for the merged base subtraction audit. -/
namespace VeriTile.Audits.BaseNatSub

open VeriTile.Triton VeriTile.Interp

def loop : ComputeKernel := triton {
  for i in range(4) { j = i - 5 }
}

def constexpr (NUM_SMS : Nat) : ComputeKernel := triton { j = NUM_SMS - 8 }

def run (kernel : QKernel) : Option (State Float) :=
  interp Binary64.algebra kernel {
    init := fun _ _ => .mk .real 0
    pids := fun _ => 0
    numPids := fun _ => 1
    undef := fun d _ _ => VeriTile.Triton.FP.Structural.defaultValue d }

reflect_kernel loop
#guard (run loop.mirror).isNone

def four : ComputeKernel := constexpr 4
reflect_kernel four
#guard (run four.mirror).isNone
#guard (3 : Int) - 5 == -2
#guard (4 : Int) - 8 == -4

theorem reversedLane (B : Nat) (lane : Fin B) :
    ((B - 1 - lane.val : Nat) : Int) = (B : Int) - 1 - lane.val := by
  have := lane.isLt
  omega
example : IsEmpty (Fin 0) := by infer_instance
#print axioms reversedLane

-- The same guard covers the augmented assignment on the natural carrier.
def augmented : ComputeKernel := triton {
  for i in range(4) { t = i  t -= 5 }
}
reflect_kernel augmented
#guard (run augmented.mirror).isNone

def signed : ComputeKernel := triton { x = $((2 : Int)) - $((5 : Int)) }
reflect_kernel signed
#guard (do
  let f ← run signed.mirror
  return (← f.getReg .int [] "x") ()) == some (-3 : Int)

-- The fork-owned public calls reject each unproved domain. Replay the audited
-- source separately. Under the port, a negative natural difference fails before use.
/-- error: Type mismatch -/
#guard_msgs (error, substring := true) in
example : ComputeKernel := VeriTile.Tests.CastReverseRange.explicitCast "out" 0
/-- error: Type mismatch -/
#guard_msgs (error, substring := true) in
example : ComputeKernel := PointerSubtractionTests.naturalArithmetic 2 5

def orderedDifference : ComputeKernel := PointerSubtractionTests.naturalArithmetic 5 2 (by decide)
reflect_kernel orderedDifference
#guard (do
  let f ← run orderedDifference.mirror
  return (← f.getReg .nat [] "x") ()) == some 3

def rawCast (output : RegionName) (count : Nat) : ComputeKernel :=
  with_triton_signature VeriTile.Tests.CastReverseRange.profile in triton {
    for j in range(tl.cast(count - 1, tl.int64), tl.cast(-1, tl.int64), -1):
        tl.store(output + j, 1.0)
  }
def castZero : ComputeKernel := rawCast "out" 0
reflect_kernel castZero
def plainZero : ComputeKernel := VeriTile.Tests.ReverseRange.chunks 0 2
reflect_kernel plainZero
def nativeDifference : ComputeKernel := triton { x = $((2 : Nat)) - $((5 : Nat)) }
reflect_kernel nativeDifference
#guard (run nativeDifference.mirror).isNone
-- The cast and pointer offset evaluate 0 - 1 before use. The uncast empty range still succeeds.
#guard (run castZero.mirror).isNone
#guard ((run plainZero.mirror).map fun f => f.regs.contains "marker") == some Bool.false

def smokeZero : ComputeKernel := VeriTile.Bench.Examples.TritonSmoke.reverseRangeKernel ⟨"out"⟩ 0
reflect_kernel smokeZero
#guard (run smokeZero.mirror).isNone

theorem twoProgramIndex (pid : Nat) (inGrid : pid < 2) :
    ((1 - pid : Nat) : Int) = 1 - (pid : Int) := by omega

theorem cdivNumerator (n block : Nat) (valid : 0 < block) :
    ((n + block - 1 : Nat) : Int) = (n : Int) + block - 1 := by omega

theorem contextStart (ctx start : Nat) (live : start < ctx) :
    ((ctx - start : Nat) : Int) = (ctx : Int) - start := by omega

theorem boundsMask (lane ctx start : Nat) :
    (lane < ctx - start) ↔ (lane : Int) < (ctx : Int) - start := by omega
#print axioms boundsMask
#print axioms twoProgramIndex
#print axioms cdivNumerator
#print axioms contextStart

end VeriTile.Audits.BaseNatSub
