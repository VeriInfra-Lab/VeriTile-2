/- Control for the temporary DL-72 deviation in
`VeriTile/Triton/DSL/Expansion/Compute.lean` (#1752, #2262).

The deviation lets `expandCmp` compare a typed FP32 tensor (here a reduction)
with a value on the real carrier at explicit FP32 compute precision, in either
order: the upstream port refused that TopK comparison, which the pinned
Triton 3.7.1 accepts. This file checks that the widening stays that narrow.

* Accepted (positive control): the TopK pattern `tl.sum(...) < x` and its
  reverse, with `x` an FP32 value on the real carrier.
* Refused: a pointer compared with an FP32 value on the real carrier, or a
  typed FP32 reduction compared with a pointer in either order (Triton 3.7.1
  rejects these too); a typed FP32 or FP16 reduction compared with an FP64
  value on the real carrier, in either order. Triton would promote the FP64
  case; the model keeps refusing it because the deviation covers FP32 compute
  precision only.

Mutation (12-20): dropping the `computeDType? == some .fp32` conjuncts from the
deviation makes the FP64 refusals below elaborate, so their `#guard_msgs` fail.
Widening `.fp32` in the deviation to also allow `.fp16` or `.bf16` is an
equivalent mutant, because the earlier narrow-cast path in `expandCmp` returns
before those operands reach the branch. -/
import VeriTile.Triton.DSL.CallSignature

namespace VeriTile.Tests.Dist.TopKComparisonControl

open VeriTile.Triton

def accepted (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32
  offs = tl.arange(0, 4)
  above = tl.sum(tl.where(offs < 2, 1.0, 0.0), axis=0)
  x = tl.load(X)
  k = above < x
}

/-- The typed FP32 reduction widens to the real carrier and the comparison is real. -/
example (X : RegionName) : (accepted X).surfaceBody[3]? = some (.assign .bool [] "k" (.alg
    (.lt .real .nil (.castFloat .fp32 .real (.ref .fp32 [] "above")) (.ref .real [] "x")))) := rfl

def acceptedReversed (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32
  offs = tl.arange(0, 4)
  above = tl.sum(tl.where(offs < 2, 1.0, 0.0), axis=0)
  x = tl.load(X)
  k = x > above
}

/-- The reversed comparison also widens the typed FP32 reduction to the real carrier. -/
example (X : RegionName) : (acceptedReversed X).surfaceBody[3]? = some (.assign .bool [] "k" (.alg
    (.gt .real .nil (.ref .real [] "x") (.castFloat .fp32 .real (.ref .fp32 [] "above"))))) := rfl

/-- error: comparison: dtype mismatch -/
#guard_msgs (error) in
example (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32
  offs = tl.arange(0, 4)
  x = tl.load(X)
  k = (X + offs) < x
}

/-- error: comparison: dtype mismatch -/
#guard_msgs (error) in
example (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32
  offs = tl.arange(0, 4)
  above = tl.sum(tl.where(offs < 2, 1.0, 0.0), axis=0)
  k = above < (X + offs)
}

/-- error: comparison: dtype mismatch -/
#guard_msgs (error) in
example (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32
  offs = tl.arange(0, 4)
  above = tl.sum(tl.where(offs < 2, 1.0, 0.0), axis=0)
  k = (X + offs) > above
}

/-- error: comparison: dtype mismatch -/
#guard_msgs (error) in
example (D : RegionName) : ComputeKernel := triton {
  tl.region D = tl.float64
  offs = tl.arange(0, 4)
  above = tl.sum(tl.where(offs < 2, 1.0, 0.0), axis=0)
  d = tl.load(D)
  k = above < d
}

/-- error: comparison: dtype mismatch -/
#guard_msgs (error) in
example (D : RegionName) : ComputeKernel := triton {
  tl.region D = tl.float64
  offs = tl.arange(0, 4)
  above = tl.sum(tl.where(offs < 2, 1.0, 0.0), axis=0)
  d = tl.load(D)
  k = d > above
}

/-- error: comparison: dtype mismatch -/
#guard_msgs (error) in
example (H D : RegionName) : ComputeKernel := triton {
  tl.region H = tl.float16, D = tl.float64
  offs = tl.arange(0, 4)
  h = tl.sum(tl.load(H + offs), axis=0)
  d = tl.load(D)
  k = h < d
}

end VeriTile.Tests.Dist.TopKComparisonControl
