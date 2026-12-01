-- Source: ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a tutorials/07-overlapping-allgather-gemm.py:133-149; ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a tutorials/08-overlapping-gemm-reduce-scatter.py:193-212
-- Licence: MIT
-- Changes: transcribed to Lean, extracting the signed sentinel and tile cursor with a four-program stride
import VeriTile.Dist.Frontend.TritonDist.Segments
import VeriTile.Triton.DSL.CallSignature
import VeriTile.Interp.Reflect
import VeriTile.Interp.Exec
import VeriTile.Interp.Carrier.Float
namespace VeriTile.Tests.TritonDistSignedIntegers
open VeriTile.Triton VeriTile.Dist.Frontend.TritonDist VeriTile.Interp
open scoped VeriTile.Dist.Frontend.TritonDist

private def sig : CallSignature where
  constexpr := ["NUM_SMS"]
private def source : Body :=
  let NUM_SMS : Nat := 4
  with_triton_signature sig in triton {
    start_pid = tl.program_id(axis=0)
    tile_id = start_pid - NUM_SMS
    before = tile_id
    tile_id += NUM_SMS
    ki = -1
    sentinel = ki
    k_tiles = tl.cast(start_pid, tl.int32)
    equal = ki == k_tiles - 1
    ki = tl.where(ki == k_tiles - 1, 0, ki + 1)
    r = dl.rank()
  }

private def expected : ComputeKernel := triton {
  start_pid = tl.program_id(axis=0)
  tile_id = tl.cast(tl.cast(start_pid, tl.int32) - $((4 : Int)), tl.int32)
  before = tile_id
  tile_id = tl.cast(tl.cast(tile_id, tl.int32) + $((4 : Int)), tl.int32)
  ki = $((Int.negOfNat 1 : Int))
  sentinel = ki
  k_tiles = tl.cast(start_pid, tl.int32)
  equal = ki == k_tiles - 1
  ki = tl.where(ki == k_tiles - 1, 0, ki + 1)
}
/-- Read the actual first code segment produced at the distributed quotation. -/
theorem compiled : (source.nodes.head?.bind fun
    | .code ss => some ss
    | _ => none) = some expected.toAlgKernel.body := rfl
reflect_kernel expected

private def result (pid : Nat) : Option (Int × Int × Int × Bool × Int) := do
  let initial : State Float := {
    init := fun _ _ => .mk .int 0
    pids := fun _ => pid
    numPids := fun _ => 8
    undef := fun d _ _ => VeriTile.Triton.FP.Structural.defaultValue d }
  let final ← interp Binary64.algebra expected.mirror initial
  return ((← final.getReg .int [] "before") (), (← final.getReg .int [] "tile_id") (),
    (← final.getReg .int [] "sentinel") (), (← final.getReg .bool [] "equal") (),
    (← final.getReg .int [] "ki") ())

#guard result 0 == some (-4, 0, -1, Bool.true, 0)
#guard result 7 == some (3, 7, -1, Bool.false, 0)
#print axioms compiled

-- Both original roots use a runtime K to compute the signed comparison operand.
private def kSignature : CallSignature where
  scalars := [("K", .integer)]
  constexpr := ["BLOCK_SIZE_K"]

example (BLOCK_SIZE_K : Nat) : Body :=
  with_triton_signature kSignature in triton {
    k_tiles = tl.cdiv(K, BLOCK_SIZE_K)
    ki = -1
    ki = tl.where(ki == k_tiles - 1, 0, ki + 1)
    r = dl.rank()
  }

/-- error: TritonDist: negative Python integer is outside signed int64 -/
#guard_msgs in
example : Body := triton { ki = -9223372036854775809 r = dl.rank() }

/-- error: TritonDist: program-index arithmetic requires a known nonnegative int32 offset -/
#guard_msgs in
example (NUM_SMS : Nat) : Body :=
  with_triton_signature sig in triton {
    start_pid = tl.program_id(axis=0)
    tile_id = start_pid - NUM_SMS
    r = dl.rank()
  }

/-- error: TritonDist: program-index arithmetic requires a known nonnegative int32 offset -/
#guard_msgs in
example : Body := triton { tile_id = tl.program_id(0) - 2147483648 r = dl.rank() }

/-- error: TritonDist: control flow leaves the signed program-index type undetermined -/
#guard_msgs in
example : Body := triton {
  p = tl.program_id(0)
  if p == 0 { p = tl.cast(1, tl.float32) }
  tile_id = p - 4
  r = dl.rank()
}

/-- error: TritonDist: compound program-index subtraction requires an explicit signed cast -/
#guard_msgs in
example : Body := triton {
  p = tl.program_id(0)
  tile_id = (p + 1) - 4
  r = dl.rank()
}

end VeriTile.Tests.TritonDistSignedIntegers
