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

/-- error: TritonDist: signed program-index type is undetermined after arithmetic or rebinding -/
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

-- Index on right.
/-- error: TritonDist: natural-number subtraction in distributed code can truncate negative results; use explicit signed operands -/
#guard_msgs in
example : Body := triton {
  p = tl.program_id(0)
  t = 4 - p
  r = dl.rank()
}

-- Division.
/-- error: TritonDist: natural-number subtraction in distributed code can truncate negative results; use explicit signed operands -/
#guard_msgs in
example : Body := triton {
  p = tl.program_id(0)
  t = (p // 2) - 4
  r = dl.rank()
}

-- Division through alias.
/-- error: TritonDist: natural-number subtraction in distributed code can truncate negative results; use explicit signed operands -/
#guard_msgs in
example : Body := triton {
  p = tl.program_id(0)
  a = p // 2
  t = a - 4
  r = dl.rank()
}

-- Remainder through alias.
/-- error: TritonDist: natural-number subtraction in distributed code can truncate negative results; use explicit signed operands -/
#guard_msgs in
example : Body := triton {
  p = tl.program_id(0)
  a = p % 4
  t = a - 4
  r = dl.rank()
}

-- Minimum.
/-- error: TritonDist: natural-number subtraction in distributed code can truncate negative results; use explicit signed operands -/
#guard_msgs in
example : Body := triton {
  p = tl.program_id(0)
  t = min(p, 4) - 5
  r = dl.rank()
}

-- Index-dependent range.
/-- error: TritonDist: natural-number subtraction in distributed code can truncate negative results; use explicit signed operands -/
#guard_msgs in
example : Body := triton {
  p = tl.program_id(0)
  for i in range(p, 8, 4) { t = i - 5 }
  r = dl.rank()
}

-- Index-independent range.
/-- error: TritonDist: natural-number subtraction in distributed code can truncate negative results; use explicit signed operands -/
#guard_msgs in
example : Body := triton {
  for i in range(4) { t = i - 5 }
  r = dl.rank()
}

-- Constexpr subtraction.
/-- error: TritonDist: natural-number subtraction in distributed code can truncate negative results; use explicit signed operands -/
#guard_msgs in
example : Body :=
  let NUM_SMS : Nat := 4
  with_triton_signature sig in triton {
    t = NUM_SMS - 8
    r = dl.rank()
  }

-- Augmented constexpr.
/-- error: TritonDist: program-index -= requires an explicit signed subtraction -/
#guard_msgs in
example : Body :=
  let NUM_SMS : Nat := 4
  with_triton_signature sig in triton {
    p = tl.program_id(0)
    t = p
    t -= NUM_SMS
    r = dl.rank()
  }

-- Augmented literal.
/-- error: TritonDist: program-index -= requires an explicit signed subtraction -/
#guard_msgs in
example : Body := triton {
  p = tl.program_id(0)
  t = p
  t -= 4
  r = dl.rank()
}

-- The same diagnostic applies to a straight-line arithmetic alias.
/-- error: TritonDist: signed program-index type is undetermined after arithmetic or rebinding -/
#guard_msgs in
example : Body := triton {
  p = tl.program_id(0)
  a = p * 2
  t = a - 4
  r = dl.rank()
}

-- An address offset can contain the same truncating operation.
/-- error: TritonDist: natural-number subtraction in distributed code can truncate negative results; use explicit signed operands -/
#guard_msgs in
example (ptr : RegionName) : Body := triton {
  p = tl.program_id(0)
  x = tl.load(ptr + (4 - p))
  r = dl.rank()
}

-- A signed runtime product as in the MoE swizzle helper retains its inferred dtype.
private def swizzleProfile : CallSignature where
  scalars := [("groups", .integer), ("stride", .integer)]
private def swizzleRemainder : Body := with_triton_signature swizzleProfile in triton {
  p = tl.program_id(0)
  rem = p - groups * stride
  r = dl.rank()
}
example : ((swizzleRemainder.nodes.head?.bind fun
  | .code ss => ss.filterMap (fun s => match s with
      | .assign d _ n _ => some (n,d)
      | _ => none) |> some
  | _ => none)).getD [] = [("p", .nat), ("rem", .int)] := rfl

/-- error: TritonDist: signed program-index type is undetermined after arithmetic or rebinding -/
#guard_msgs in
example : Body := triton {
  p = tl.program_id(0)
  a = p - tl.cast(p, tl.float32) * 2
  t = a - 4
  r = dl.rank()
}

-- The signed int64 limit is inclusive.
private def minInt : Body := triton { ki = -9223372036854775808 r = dl.rank() }
example : (minInt.nodes.head?.bind fun
    | .code ss => some ss
    | _ => none) = some [.assign .int [] "ki" (.constInt (-9223372036854775808))] := rfl

end VeriTile.Tests.TritonDistSignedIntegers
