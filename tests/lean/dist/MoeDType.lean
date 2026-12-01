import VeriTile.Dist.Frontend.TritonExt.MoeControls
import VeriTile.Interp.Reflect
import VeriTile.Interp.Exec
import VeriTile.Interp.Carrier.Float
import VeriTile.Meta.StatementAudit

namespace VeriTile.Tests.MoeDType
open VeriTile VeriTile.Triton
open VeriTile.Dist.Frontend.TritonExt.MoeControls
open VeriTile.Dist.Frontend.TritonExt.SourceHelpers
private def fp : CallSignature where pointers := [("A_ptr", .fp16)]
private def i8 : CallSignature where pointers := [("A_ptr", .i8)]
private def fp8 : CallSignature where pointers := [("A_ptr", .f8e4)]
private def u8 : CallSignature where pointers := [("A_ptr", .u8)]
private def dtypeTest : ComputeKernel :=
  with_moe_controls in with_local_jit_helpers in with_triton_signature fp in triton {
  if A_ptr.dtype.element_ty == tl.int8:
      x = 1
  else:
      x = 2
}
private def expect2 : ComputeKernel := with_local_jit_helpers in with_triton_signature fp in triton {
  x = 2
}
private def dtypei8 : ComputeKernel :=
  with_moe_controls in with_local_jit_helpers in with_triton_signature i8 in triton {
  if A_ptr.dtype.element_ty == tl.int8:
      x = 1
  else:
      x = 2
}

private def dtypeu8 : ComputeKernel :=
  with_moe_controls in with_local_jit_helpers in with_triton_signature u8 in triton {
  if A_ptr.dtype.element_ty == tl.int8:
      x = 1
  else:
      x = 2
}
private def dtypefp8 : ComputeKernel :=
  with_moe_controls in with_local_jit_helpers in with_triton_signature fp8 in triton {
  if A_ptr.dtype.element_ty == tl.int8:
      x = 1
  else:
      x = 2
}
theorem sourceDtypes :
    dtypeTest = expect2 ∧ dtypeu8 = expect2 ∧ dtypefp8 = expect2 ∧
    dtypei8 = (with_triton_signature i8 in triton { x = 1 } : ComputeKernel) :=
  ⟨rfl, rfl, rfl, rfl⟩

#axiomsClean sourceDtypes

/-- error: static assertion failed: int8 is not supported in this kernel -/
#guard_msgs in
example : ComputeKernel := with_moe_controls in with_local_jit_helpers in with_triton_signature i8 in triton {
    if A_ptr.dtype.element_ty == tl.int8:
        tl.static_assert(False, "int8 is not supported in this kernel")
    else:
        x = 2
}

/-- error: rebound dtype guard pointer A_ptr -/
#guard_msgs in
example : ComputeKernel := with_moe_controls in with_local_jit_helpers in with_triton_signature fp in triton {
    A_ptr = other
    if A_ptr.dtype.element_ty == tl.int8:
        x = 1
    else:
        x = 2
}

/-- error: MoE control requires exactly one pointer named 'missing' -/
#guard_msgs in
example : ComputeKernel := with_moe_controls in with_local_jit_helpers in with_triton_signature fp in triton {
    if missing.dtype.element_ty == tl.int8:
        x = 1
    else:
        x = 2
}

open VeriTile.Interp

private def sig : CallSignature where pointers := [("A_scale_ptr", .i32), ("out", .i32)]
private noncomputable def maskedScale (A_scale_ptr out : RegionName) (addressOf : RegionName → UInt64) : ComputeKernel :=
  with_moe_controls pointer_words [A_scale_ptr] from addressOf in
  with_local_jit_helpers in with_triton_signature sig in triton {
    if A_scale_ptr:
        x = tl.load(A_scale_ptr)
        tl.store(out, x)
  }

/-- error: duplicate pointer word -/
#guard_msgs in
example (A_scale_ptr : RegionName) (addressOf : RegionName → UInt64) : ComputeKernel :=
  with_moe_controls pointer_words [A_scale_ptr, A_scale_ptr] from addressOf in
  with_local_jit_helpers in with_triton_signature sig in triton {
    if A_scale_ptr:
        x = tl.load(A_scale_ptr)
  }

/-- error: cannot test a rebound pointer word -/
#guard_msgs in
example (A_scale_ptr : RegionName) (addressOf : RegionName → UInt64) : ComputeKernel :=
  with_moe_controls pointer_words [A_scale_ptr] from addressOf in
  with_local_jit_helpers in with_triton_signature sig in triton {
    A_scale_ptr = 0
    if A_scale_ptr:
        x = tl.load(A_scale_ptr)
  }

reflect_kernel maskedScale

private def scaleResult (word : UInt64) : Option Int := do
  let initial : State Float := {
    init := fun r _ => .mk .int (if r == "weights" then 7 else 3)
    pids := fun _ => 0, numPids := fun _ => 1
    undef := fun d _ _ => VeriTile.Triton.FP.Structural.defaultValue d }
  let addressOf := fun (r : RegionName) => if r == "weights" then word else 4096
  let s ← interp Binary64.algebra (maskedScale.mirror "weights" "output" addressOf) initial
  let ⟨.int, value⟩ := s.read "output" 0 | none
  return value

#guard scaleResult 0 == some 3
#guard scaleResult (2^63) == some 7

end VeriTile.Tests.MoeDType
