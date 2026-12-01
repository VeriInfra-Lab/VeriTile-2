-- Source: ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a python/triton_dist/kernels/nvidia/moe_reduce_rs.py:195-197,279-281,356-358,428-430
-- Licence: MIT
-- Changes: transcribed to Lean, one scalar read and its quotient through the public frontend and interpreter
import VeriTile.Dist.Frontend.TritonExt.MoeControls
import VeriTile.Interp.Reflect
import VeriTile.Interp.Exec
import VeriTile.Interp.Carrier.Float
import VeriTile.Meta.StatementAudit
namespace VeriTile.Tests.MoeCdiv
open VeriTile VeriTile.Triton
open VeriTile.Dist.Frontend.TritonExt.MoeControls VeriTile.Dist.Frontend.TritonExt.SourceHelpers
private def sig : CallSignature where
  pointers := [("M_ptr", .i32)]
  constexpr := ["BLOCK_SIZE_M"]
private noncomputable def tiles (M_ptr : RegionName) : ComputeKernel :=
  let BLOCK_SIZE_M : Nat := 64
  with_moe_controls in with_local_jit_helpers in with_triton_signature sig in triton {
    M = tl.load(M_ptr)
    num_block_m = tl.cdiv(M, BLOCK_SIZE_M)
  }
/-- The public frontend retains the source read and both signed operation boundaries. -/
theorem lowers (M_ptr : RegionName) : tiles M_ptr =
    (let BLOCK_SIZE_M : Nat := 64
     with_triton_signature sig in triton {
       M = tl.load(M_ptr)
       num_block_m = tl.cast(tl.cast(M + BLOCK_SIZE_M - 1, tl.int32) // tl.cast(BLOCK_SIZE_M, tl.int32), tl.int32)
     } : ComputeKernel) := rfl

#axiomsClean lowers

open VeriTile.Interp
reflect_kernel tiles

private def result (m : Int) : Option Int := do
  let initial : State Float := {
    init := fun _ _ => .mk .int m
    pids := fun _ => 0
    numPids := fun _ => 1
    undef := fun d _ _ => VeriTile.Triton.FP.Structural.defaultValue d }
  let final ← interp Binary64.algebra (tiles.mirror "count") initial
  return (← final.getReg .int [] "num_block_m") ()

-- A positive count, a negative nonmultiple, and a numerator that overflows int32.
#guard result 65 == some 2
#guard result (-130) == some (-1)
#guard result 2147483647 == some (-33554431)

/-- error: signed int32 cdiv requires a concrete divisor in 1..2147483647 -/
#guard_msgs in
private def zeroDivisor (M_ptr : RegionName) : ComputeKernel :=
  let BLOCK_SIZE_M : Nat := 0
  with_moe_controls in with_local_jit_helpers in with_triton_signature sig in triton {
    M = tl.load(M_ptr)
    num_block_m = tl.cdiv(M, BLOCK_SIZE_M)
  }

/-- error: tl.cdiv: compute-only expressions such as runtime tl.bitcast must be assigned or stored directly before algorithm-layer composition -/
#guard_msgs in
private def changedType (M_ptr : RegionName) : ComputeKernel :=
  let BLOCK_SIZE_M : Nat := 64
  with_moe_controls in with_local_jit_helpers in with_triton_signature sig in triton {
    M = tl.load(M_ptr)
    M = tl.cast(M, tl.float32)
    num_block_m = tl.cdiv(M, BLOCK_SIZE_M)
  }

end VeriTile.Tests.MoeCdiv
