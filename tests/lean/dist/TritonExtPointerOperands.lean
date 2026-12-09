import VeriTile.Dist.Frontend.TritonExt.PointerOperands

/-! Regressions and negative tests for the two operand forms of #993
(`VeriTile/Dist/Frontend/TritonExt/PointerOperands.lean`). -/
namespace VeriTile.Tests.Dist.TritonExtPointerOperands
open VeriTile Triton

private def sig : CallSignature where
  pointers := [("dst", .i32)]
  scalars := [("act_pos", .integer)]
  constexpr := ["A", "B"]

-- T04:157 shape: a constexpr sum is an integer factor of a runtime integer.
private def product (dst : RegionName) (A B : Nat) : ComputeKernel :=
  with_triton_signature sig in triton {
    C: tl.constexpr = A // B
    x = act_pos * (A + B) + (C + 1) * 4
    tl.store(dst, x)
  }

example (dst : RegionName) (A B : Nat) : (product dst A B).surfaceBody =
    [.assign .int [] "x" (.alg (.add .int .nil
      (.mul .int .nil (.ref .int [] "act_pos") (Op.castNatToInt (.add .nat .nil (.constNat A) (.constNat B))))
      (Op.castNatToInt (.mul .nat .nil (.add .nat .nil (.constNat (A / B)) (.constNat 1)) (.constNat 4))))),
     .store .int [] (.region (.cast dst) (.constNat 0)) (.alg (.intToSigned 32 (.ref .int [] "x"))) .none] := rfl

-- A sum led by a pointer parameter stays pointer arithmetic, so the product is still refused.
/-- error: arithmetic: dtype mismatch -/
#guard_msgs in
example (dst : RegionName) (A B : Nat) : ComputeKernel :=
  with_triton_signature sig in triton {
    x = act_pos * (dst + 1)
    tl.store(dst, x)
  }

private def gatherSig : CallSignature where
  pointers := [("idx", .i32), ("out", .i32)]
  scalars := [("start", .integer)]

-- T04:311 shape: pointer + offset - scalar addresses the same element as pointer + (offset - scalar).
private def minus (idx out : RegionName) (N : Nat) : ComputeKernel :=
  with_triton_signature gatherSig in triton {
    i = tl.load(idx + tl.arange(0, N))
    tl.store(out + i - start, i)
  }
private def grouped (idx out : RegionName) (N : Nat) : ComputeKernel :=
  with_triton_signature gatherSig in triton {
    i = tl.load(idx + tl.arange(0, N))
    tl.store(out + (i - start), i)
  }
theorem minus_is_grouped (idx out : RegionName) (N : Nat) : minus idx out N = grouped idx out N := rfl

private def natSig : CallSignature where
  pointers := [("out", .i32)]
  constexpr := ["N", "B"]

-- A natural offset subtraction would truncate at 0 after regrouping
-- (`out + o - B` with `o = tl.arange(0, N)` addresses below `out + o`): refused.
/-- error: TritonExt: `p + a - b` regroups as `p + (a - b)` only on signed operands; this subtraction is natural and would truncate at 0 -/
#guard_msgs in
example (out : RegionName) (N B : Nat) : ComputeKernel :=
  with_triton_signature natSig in triton {
    o = tl.arange(0, N)
    tl.store(out + o - B, o)
  }

-- A rebound pointer name is not regrouped (here `out = out + 10`), so the form stays refused.
/-- error: cannot determine tl.store destination dtype from the call signature -/
#guard_msgs in
example (idx out : RegionName) (start : Int) (N : Nat) : ComputeKernel :=
  with_triton_signature gatherSig in triton {
    i = tl.load(idx + tl.arange(0, N))
    out = out + 10
    tl.store(out + i - start, i)
  }

-- Only a sum rooted at a signature pointer is regrouped: `start + i - start` keeps `(start + i) - start`.
private def unrooted (idx out : RegionName) (N : Nat) : ComputeKernel :=
  with_triton_signature gatherSig in triton {
    i = tl.load(idx + tl.arange(0, N))
    y = start + i - start
    tl.store(out + tl.arange(0, N), y)
  }
private def unrootedLeft (idx out : RegionName) (N : Nat) : ComputeKernel :=
  with_triton_signature gatherSig in triton {
    i = tl.load(idx + tl.arange(0, N))
    y = (start + i) - start
    tl.store(out + tl.arange(0, N), y)
  }
theorem unrooted_keeps_grouping (idx out : RegionName) (N : Nat) :
    (unrooted idx out N).surfaceBody = (unrootedLeft idx out N).surfaceBody := rfl

-- A pointer minus a scalar with no offset sum before it is outside this form and stays refused.
/-- error: cannot determine tl.store destination dtype from the call signature -/
#guard_msgs in
example (idx out : RegionName) (N : Nat) : ComputeKernel :=
  with_triton_signature gatherSig in triton {
    i = tl.load(idx + tl.arange(0, N))
    tl.store(out - start, i)
  }

/-! Tutorial 04 forms that stay refused without the opt-in `PayloadForms` module (#993, #1290;
reasons and the accepted K8/K9 shapes in `documents/dist/TritonDistSubset.md`). -/
private def fp8Sig : CallSignature where
  pointers := [("x", .bf16), ("y", .bf16)]
  scalars := [("m", .integer)]
  constexpr := ["N", "U"]

-- T04:192, 350, 387: FP8 pointer cast of a BF16 buffer.
/-- error: <input>:2:15: expected tritonDType -/
#guard_msgs in
example (x y : RegionName) (N U : Nat) : ComputeKernel := with_triton_signature fp8Sig in triton {
    p = tl.cast(x, tl.pointer_type(tl.float8e4nv))
    tl.store(y, tl.load(p))
  }

-- T04:344: `tl.constexpr(...)` as a call.
/-- error: <input>:2:4: expected 'tl.max(' or tritonExpr -/
#guard_msgs in
example (x y : RegionName) (N U : Nat) : ComputeKernel := with_triton_signature fp8Sig in triton {
    c = tl.constexpr(1 / 448.)
    tl.store(y, tl.load(x) * c)
  }

-- T04:200, 354, 392: three-argument `tl.static_range`.
/-- error: <input>:2:26: expected ')' -/
#guard_msgs in
example (x y : RegionName) (N U : Nat) : ComputeKernel := with_triton_signature fp8Sig in triton {
    for i in tl.static_range(0, N, U):
        tl.store(y + i, tl.load(x + i))
  }

-- T04:358, 397, 399: positional `other` in `tl.load`.
/-- error: <input>:3:38: expected tritonMemKwarg -/
#guard_msgs in
example (x y : RegionName) (N U : Nat) : ComputeKernel := with_triton_signature fp8Sig in triton {
    o = tl.arange(0, N)
    tl.store(y + o, tl.load(x + o, o < m, 0.))
  }

end VeriTile.Tests.Dist.TritonExtPointerOperands
