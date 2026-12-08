import VeriTile.Dist.Frontend.TritonExt.PayloadForms
import VeriTile.Dist.Frontend.TritonExt.Range

/-! Acceptance and refusal tests for the Tutorial 04 K8/K9 forms of #1290
(`VeriTile/Dist/Frontend/TritonExt/PayloadForms.lean`). Each accepted shape is
compared with the spelling the upstream expander already reads; every other use
of the four forms is refused with the module's reason. Without the `open`, the
#993 refusals of `TritonExtPointerOperands.lean` stand. -/
namespace VeriTile.Tests.Dist.TritonExtPayloadForms
open VeriTile Triton
open VeriTile.Dist.Frontend.TritonExt.PayloadForms
-- Tuple shapes in `tl.reshape` are read by the Range source hook, as in T04.
open VeriTile.Dist.Frontend.TritonExt.Range
set_option linter.unusedVariables false

private def sig : CallSignature where
  pointers := [("x", .bf16), ("y", .bf16)]
  scalars := [("m", .integer)]
  constexpr := ["N", "U"]

private def sigFp8 : CallSignature where
  pointers := [("x", .f8e4), ("y", .bf16)]
  scalars := [("m", .integer)]
  constexpr := ["N", "U"]

/-! ## Accepted shapes -/

-- T04:350, 387: the cast parameter's region holds FP8 cells; the address is unchanged.
private def cast (x y : RegionName) (N U : Nat) : ComputeKernel := with_triton_signature sig in triton {
    p = tl.cast(x, tl.pointer_type(tl.float8e4nv)) + tl.arange(0, N)
    tl.store(y + tl.arange(0, N), tl.load(p).to(tl.bfloat16))
  }
private def castSpelled (x y : RegionName) (N U : Nat) : ComputeKernel := with_triton_signature sigFp8 in triton {
    p = x + tl.arange(0, N)
    tl.store(y + tl.arange(0, N), tl.load(p).to(tl.bfloat16))
  }
theorem cast_is_fp8_region (x y : RegionName) (N U : Nat) : cast x y N U = castSpelled x y N U := rfl

-- T04:344: a literal `tl.constexpr` binding is an ordinary scalar binding.
private def constexpr (x y : RegionName) (N U : Nat) : ComputeKernel := with_triton_signature sig in triton {
    c = tl.constexpr(1 / 448.)
    tl.store(y + tl.arange(0, N), tl.load(x + tl.arange(0, N)) * c)
  }
private def constexprSpelled (x y : RegionName) (N U : Nat) : ComputeKernel := with_triton_signature sig in triton {
    c = 1 / 448.
    tl.store(y + tl.arange(0, N), tl.load(x + tl.arange(0, N)) * c)
  }
theorem constexpr_is_binding (x y : RegionName) (N U : Nat) : constexpr x y N U = constexprSpelled x y N U := rfl

-- T04:354, 392: three-argument `tl.static_range` over natural constexprs is `range(a, b, c)`.
private def staticRange (x y : RegionName) (N U : Nat) : ComputeKernel := with_triton_signature sig in triton {
    G: tl.constexpr = N // U
    for i in tl.static_range(0, G, U):
        tl.store(y + i, tl.load(x + i))
  }
private def rangeSpelled (x y : RegionName) (N U : Nat) : ComputeKernel := with_triton_signature sig in triton {
    G: tl.constexpr = N // U
    for i in range(0, G, U):
        tl.store(y + i, tl.load(x + i))
  }
theorem staticRange_is_range (x y : RegionName) (N U : Nat) : staticRange x y N U = rangeSpelled x y N U := rfl

-- T04:358, 397, 399: a positional numeral `other` is the keyword `other`.
private def positional (x y : RegionName) (N U : Nat) : ComputeKernel := with_triton_signature sig in triton {
    o = tl.arange(0, N)
    tl.store(y + o, tl.load(x + o, o < m, 0.))
  }
private def keyword (x y : RegionName) (N U : Nat) : ComputeKernel := with_triton_signature sig in triton {
    o = tl.arange(0, N)
    tl.store(y + o, tl.load(x + o, mask=o < m, other=0.))
  }
theorem positional_is_keyword (x y : RegionName) (N U : Nat) : positional x y N U = keyword x y N U := rfl

-- T04:348, 359: a product of natural constexprs at a shape position is the natural it denotes.
private def product (x y : RegionName) (N U : Nat) : ComputeKernel := with_triton_signature sig in triton {
    R: tl.constexpr = 4
    v = tl.reshape(tl.load(x + tl.arange(0, R * N)), (R * N, 1))
    tl.store(y + tl.arange(0, R)[:, None] * N + tl.arange(0, N)[None, :], tl.reshape(v, (R, N)))
  }
private def productSpelled (x y : RegionName) (N U : Nat) : ComputeKernel := with_triton_signature sig in triton {
    R: tl.constexpr = 4
    v = tl.reshape(tl.load(x + tl.arange(0, $((R * N : Nat)))), ($((R * N : Nat)), 1))
    tl.store(y + tl.arange(0, R)[:, None] * N + tl.arange(0, N)[None, :], tl.reshape(v, (R, N)))
  }
theorem product_is_natural (x y : RegionName) (N U : Nat) : product x y N U = productSpelled x y N U := rfl

/-! ## Refused uses, each with its reason -/

/-- error: TritonExt PayloadForms: `tl.constexpr(...)` is accepted only as a statement `NAME = tl.constexpr(e)` -/
#guard_msgs in
example (x y : RegionName) (N U : Nat) : ComputeKernel := with_triton_signature sig in triton {
    tl.store(y, tl.load(x) * tl.constexpr(2.))
  }

/-- error: TritonExt PayloadForms: `tl.constexpr(e)` requires `e` built from numerals with + - * / -/
#guard_msgs in
example (x y : RegionName) (N U : Nat) : ComputeKernel := with_triton_signature sig in triton {
    c = tl.constexpr(N / 2.)
    tl.store(y, tl.load(x) * c)
  }

/-- error: TritonExt PayloadForms: a pointer cast is accepted only to `tl.pointer_type(tl.float8e4nv)` -/
#guard_msgs in
example (x y : RegionName) (N U : Nat) : ComputeKernel := with_triton_signature sig in triton {
    p = tl.cast(x, tl.pointer_type(tl.float16))
    tl.store(y, tl.load(p))
  }

/-- error: TritonExt PayloadForms: a pointer cast is accepted only of a pointer parameter -/
#guard_msgs in
example (x y : RegionName) (N U : Nat) : ComputeKernel := with_triton_signature sig in triton {
    p = tl.cast(x + 1, tl.pointer_type(tl.float8e4nv))
    tl.store(y, tl.load(p))
  }

/-- error: TritonExt PayloadForms: the cast pointer parameter `x` must not be used or rebound elsewhere in the body: its region holds one cell type -/
#guard_msgs in
example (x y : RegionName) (N U : Nat) : ComputeKernel := with_triton_signature sig in triton {
    p = tl.cast(x, tl.pointer_type(tl.float8e4nv))
    tl.store(y, tl.load(p) + tl.load(x))
  }

/-- error: TritonExt PayloadForms: three-argument `tl.static_range` requires numerals or natural constexpr names -/
#guard_msgs in
example (x y : RegionName) (N U : Nat) : ComputeKernel := with_triton_signature sig in triton {
    for i in tl.static_range(0, m, U):
        tl.store(y + i, tl.load(x + i))
  }

/-- error: TritonExt PayloadForms: a positional `other` of `tl.load` is accepted only as a numeral -/
#guard_msgs in
example (x y : RegionName) (N U : Nat) : ComputeKernel := with_triton_signature sig in triton {
    o = tl.arange(0, N)
    tl.store(y + o, tl.load(x + o, o < m, m))
  }

-- A runtime name in a shape product stays refused by the upstream expander.
/-- error: tl.arange(start, end) end: each entry must be a numeric literal or `$(t)` antiquote -/
#guard_msgs in
example (x y : RegionName) (N U : Nat) : ComputeKernel := with_triton_signature sig in triton {
    tl.store(y + tl.arange(0, m * N), tl.load(x + tl.arange(0, m * N)))
  }

end VeriTile.Tests.Dist.TritonExtPayloadForms

/-! ## Imported but not opened: the elaborator is scoped, so nothing changes -/

namespace VeriTile.Tests.Dist.TritonExtPayloadFormsClosed
open VeriTile Triton

private def sig : CallSignature where
  pointers := [("x", .bf16), ("y", .bf16)]
  constexpr := ["N", "U"]

-- The natural-constexpr product form applies only after `open … PayloadForms`.
/-- error: tl.arange(start, end) end: each entry must be a numeric literal or `$(t)` antiquote -/
#guard_msgs in
example (x y : RegionName) (N U : Nat) : ComputeKernel := with_triton_signature sig in triton {
    tl.store(y + tl.arange(0, U * N), tl.load(x + tl.arange(0, U * N)))
  }

end VeriTile.Tests.Dist.TritonExtPayloadFormsClosed
