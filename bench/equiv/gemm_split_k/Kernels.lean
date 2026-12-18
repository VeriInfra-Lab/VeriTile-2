import VeriTile.Triton.DSL.CallSignature
import VeriTile.Triton.DSL
import VeriTile.Triton.Float.Erasure

/-! V3.3 (#251). FP32 C ← C + A B, row-major M×4 and 4×N.
The launch dimensions are (M*N,1) and (M*N,2). Each split CTA issues
one discarded-result atomic update for its two K lanes. -/
namespace VeriTile.Bench.GemmSplitK
open Triton

def signature : CallSignature where
  pointers := [("A",.fp32), ("B",.fp32), ("C",.fp32)]
  scalars := []
  constexpr := ["N"]
  readPorts := ["A","B","C"]
  writePorts := ["C"]

def gemmKernel (A B C : RegionName) (N : Nat) : ComputeKernel := with_triton_signature signature in triton {
  j = tl.program_id(0)
  a = (j // N) * 4
  b = j % N
  p0 = tl.load(A + a) * tl.load(B + b)
  p1 = tl.load(A + a + 1) * tl.load(B + b + N)
  p2 = tl.load(A + a + 2) * tl.load(B + b + 2 * N)
  p3 = tl.load(A + a + 3) * tl.load(B + b + 3 * N)
  old = tl.load(C + j)
  tl.store(C + j, old + p0 + p1 + p2 + p3)
}

def splitKernel (A B C : RegionName) (N : Nat) : ComputeKernel := with_triton_signature signature in triton {
  j = tl.program_id(0)
  k = tl.program_id(1) * 2
  a = (j // N) * 4 + k
  b = j % N + k * N
  p0 = tl.load(A + a) * tl.load(B + b)
  p1 = tl.load(A + a + 1) * tl.load(B + b + N)
  tl.atomic_add(C + j, p0 + p1)
}

/-- Change just the final RMW into a load followed by a dependent store. -/
def nonAtomicKernel (A B C : RegionName) (N : Nat) : ComputeKernel := with_triton_signature signature in triton {
  j = tl.program_id(0)
  k = tl.program_id(1) * 2
  a = (j // N) * 4 + k
  b = j % N + k * N
  p0 = tl.load(A + a) * tl.load(B + b)
  p1 = tl.load(A + a + 1) * tl.load(B + b + N)
  old = tl.load(C + j)
  tl.store(C + j, old + (p0 + p1))
}

def whole (N : Nat) := gemmKernel "A" "B" "C" N
def splitK (N : Nat) := splitKernel "A" "B" "C" N
def nonAtomic (N : Nat) := nonAtomicKernel "A" "B" "C" N

end VeriTile.Bench.GemmSplitK
