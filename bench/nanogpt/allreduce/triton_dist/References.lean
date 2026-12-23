import bench.nanogpt.allreduce.triton_dist.References.OneShot
import bench.nanogpt.allreduce.triton_dist.References.OneShotTMA
import bench.nanogpt.allreduce.triton_dist.References.OneShotRepaired
import bench.nanogpt.allreduce.triton_dist.References.OneShotTMARepaired

/-! #2582. Source references only. No execution or equivalence claim.
Both original and repaired pushes exercise the front end with Constexpr enabled.
The BF16 width expression is supported. All four quotations stop at a nonliteral
pointer cast destination before reaching the wait. See DL-88 in documents/LimitsRegister.md.
-/

namespace VeriTile.Bench.NanoGPT.Allreduce.Reference
open VeriTile.Triton
open VeriTile.Dist.Frontend.TritonExt.Constexpr

-- The signature elaborator resolves the three constexpr names from the local context.
set_option linter.unusedVariables false in
/-- The plain push's element width reduces to two bytes under the actual signature. -/
example (world_size BLOCK_SIZE use_cooperative : Nat) : (with_triton_signature OneShot.signature in triton {
    elem_size = tl.constexpr(input_ptr.dtype.element_ty.primitive_bitwidth) // 8
  } : ComputeKernel) = (with_triton_signature OneShot.signature in triton {
    elem_size = tl.cast(2, tl.int32)
  } : ComputeKernel) := rfl

-- Isolate the cast destination from the pointer operand and every communication call.
/-- error: <input>:2:19: expected tritonDType -/
#guard_msgs in
def nonliteralCastDestination (world_size BLOCK_SIZE use_cooperative : Nat) : ComputeKernel := with_triton_signature OneShot.signature in triton {
    value = tl.cast(1, input_ptr.dtype)
  }

set_option linter.unusedVariables false in
def literalCastDestination (world_size BLOCK_SIZE use_cooperative : Nat) : ComputeKernel := with_triton_signature OneShot.signature in triton {
    value = tl.cast(1, tl.bfloat16)
  }

end VeriTile.Bench.NanoGPT.Allreduce.Reference
