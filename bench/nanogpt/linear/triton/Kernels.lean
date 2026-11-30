import VeriTile.Triton.DSL.CallSignature
import VeriTile.Triton.Float.Erasure

/-! Original Triton kernels for nanoGPT Linear. Each dot program owns one
output element; its two independent strides specialize the same reduction
to forward, input gradient, or weight gradient. -/
namespace VeriTile.NanoGPT.Linear.Triton
open VeriTile.Triton

private def signature (precision : FloatDType) : CallSignature where
  floatingPointers := [("lhs", precision), ("rhs", precision), ("bias", precision), ("out", precision)]
  constexpr := ["size", "block", "aRow", "aK", "bCol", "bK", "width"]
  scalars := []

def sourceDot (precision : FloatDType) (lhs rhs bias out : RegionName) (size block aRow aK bCol bK width : Nat)
    (addBias : Bool) : ComputeKernel :=
  if addBias then
    with_triton_signature (signature precision) in triton {
      r = tl.program_id(0).to(tl.int64)
      c = tl.program_id(1).to(tl.int64)
      k = tl.arange(0, block).to(tl.int64)
      x = tl.load(lhs + r * aRow + k * aK, mask=k < size, other=0.0).to(tl.float32)
      w = tl.load(rhs + c * bCol + k * bK, mask=k < size, other=0.0).to(tl.float32)
      v = tl.sum(x * w, axis=0)
      b = tl.load(bias + c).to(tl.float32)
      tl.store(out + r * width + c, v + b)
    }
  else
    with_triton_signature (signature precision) in triton {
      r = tl.program_id(0).to(tl.int64)
      c = tl.program_id(1).to(tl.int64)
      k = tl.arange(0, block).to(tl.int64)
      x = tl.load(lhs + r * aRow + k * aK, mask=k < size, other=0.0).to(tl.float32)
      w = tl.load(rhs + c * bCol + k * bK, mask=k < size, other=0.0).to(tl.float32)
      v = tl.sum(x * w, axis=0)
      tl.store(out + r * width + c, v)
    }

private def dbSignature (precision : FloatDType) : CallSignature where
  floatingPointers := [("lhs", precision), ("out", precision)]
  constexpr := ["rows", "block", "outputs"]
  scalars := []

def sourceDb (precision : FloatDType) (lhs out : RegionName) (block rows outputs : Nat) : ComputeKernel :=
  with_triton_signature (dbSignature precision) in triton {
    c = tl.program_id(0).to(tl.int64)
    k = tl.arange(0, block).to(tl.int64)
    dy = tl.load(lhs + c + k * outputs, mask=k < rows, other=0.0).to(tl.float32)
    total = tl.sum(dy, axis=0)
    tl.store(out + c, total)
  }

def dot (lhs rhs bias out : RegionName) (size block aRow aK bCol bK width : Nat)
    (addBias : Bool) : ComputeKernel :=
  (sourceDot .fp32 lhs rhs bias out size block aRow aK bCol bK width addBias).eraseDType

def db (lhs out : RegionName) (block rows outputs : Nat) : ComputeKernel :=
  (sourceDb .fp32 lhs out block rows outputs).eraseDType

namespace Kernel

def forward (inputs outputs block : Nat) (bias : Bool) : ComputeKernel :=
  dot ⟨"x"⟩ ⟨"w"⟩ ⟨"b"⟩ ⟨"y"⟩ inputs block inputs 1 inputs 1 outputs bias

def gradX (inputs outputs block : Nat) : ComputeKernel :=
  dot ⟨"dy"⟩ ⟨"w"⟩ ⟨"b"⟩ ⟨"dx"⟩ outputs block outputs 1 1 inputs inputs Bool.false

def gradW (rows inputs outputs block : Nat) : ComputeKernel :=
  dot ⟨"dy"⟩ ⟨"x"⟩ ⟨"b"⟩ ⟨"dw"⟩ rows block 1 outputs 1 inputs inputs Bool.false

def gradB (rows outputs block : Nat) : ComputeKernel :=
  db ⟨"dy"⟩ ⟨"db"⟩ block rows outputs

end Kernel

end VeriTile.NanoGPT.Linear.Triton
