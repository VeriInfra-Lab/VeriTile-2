-- Source: ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a tutorials/01-distributed-notify-wait.py:64-148; ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a tutorials/07-overlapping-allgather-gemm.py:133-149; ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a tutorials/08-overlapping-gemm-reduce-scatter.py:193-212
-- Licence: MIT
-- Changes: transcribed to Lean, extracting the signed sentinel and tile cursor with a four-program stride; T01 kernel copied with its guarded subtraction written as signed int32
import VeriTile.Dist.Frontend.TritonDist.Segments
import VeriTile.Triton.DSL.CallSignature
import VeriTile.Interp.Reflect
import VeriTile.Interp.Exec
import VeriTile.Interp.Carrier.Float
import bench.dist.tutorials.T01.Kernels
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

-- T01 lines 79-121: the consumer branch subtracts a symbolic constexpr on the
-- false side of `pid < NUM_PRODUCER_SMS`, so NUM_PRODUCER_SMS ≤ pid < 2^31.
-- The pinned kernel equals this copy with that one subtraction written as signed int32.
open scoped VeriTile.Dist.Frontend.TritonExt.Range in
private def t01Lowered (rank num_ranks queue_size BLOCK_SIZE NUM_PRODUCER_SMS NUM_CONSUMER_SMS : Nat)
    (input_ptr output_ptr queue_ptr signal_ptr : RegionName) : Body := with_triton_signature VeriTile.Bench.T01.callSignature in triton {
  pid = tl.program_id(0)
  if pid < NUM_PRODUCER_SMS:
      peer_rank = (rank + 1) % num_ranks
      offs = tl.arange(0, BLOCK_SIZE)
      for i in range(pid, num_inputs, NUM_PRODUCER_SMS):
          queue_offset = i % queue_size
          queue_repeat = i // queue_size
          token = dl.wait(dl.symm_at(signal_ptr, peer_rank) + queue_offset, 1, "gpu", "acquire", waitValue=queue_repeat * 2)
          input_ptr = dl.consume_token(input_ptr, token)
          data = tl.load(input_ptr + i * BLOCK_SIZE + offs)
          tl.store(dl.symm_at(queue_ptr, peer_rank) + queue_offset * BLOCK_SIZE + offs, data)
          __syncthreads()
          libshmem_device.fence()
          dl.notify(signal_ptr + queue_offset, peer_rank, signal=queue_repeat * 2 + 1, sig_op="set", comm_scope="intra_node")
  elif pid < NUM_PRODUCER_SMS + NUM_CONSUMER_SMS:
      pid = tl.cast(tl.cast(pid, tl.int32) - $((NUM_PRODUCER_SMS : Int)), tl.int32)
      offs = tl.arange(0, BLOCK_SIZE)
      for i in range(pid, num_inputs, NUM_CONSUMER_SMS):
          queue_offset = i % queue_size
          queue_repeat = i // queue_size
          token = dl.wait(signal_ptr + queue_offset, 1, "gpu", "acquire", waitValue=queue_repeat * 2 + 1)
          queue_ptr = dl.consume_token(queue_ptr, token)
          data = tl.load(queue_ptr + queue_offset * BLOCK_SIZE + offs)
          tl.store(output_ptr + i * BLOCK_SIZE + offs, data)
          __syncthreads()
          libshmem_device.fence()
          dl.notify(signal_ptr + queue_offset, rank, signal=queue_repeat * 2 + 2, sig_op="set", comm_scope="intra_node")
  else:
      pass
}

example (a b c d e f : Nat) (w x y z : RegionName) :
    VeriTile.Bench.T01.producer_consumer_kernel a b c d e f w x y z = t01Lowered a b c d e f w x y z := rfl

/-- The host checks the unchanged SM budget before admitting the persistent
kernel. The same symbolic operand drives the signed subtraction and increment. -/
private def budgetCursor (NUM_SMS : Nat) (_fits : NUM_SMS < 2^31) : Body :=
  with_triton_signature sig in triton {
    start_pid = tl.program_id(axis=0)
    tile_id = start_pid - NUM_SMS
    tile_id += NUM_SMS
    r = dl.rank()
  }

private def signedCursor (sms : Nat) : ComputeKernel := triton {
  start_pid = tl.program_id(axis=0)
  tile_id = tl.cast(tl.cast(start_pid, tl.int32) - $((sms : Int)), tl.int32)
  tile_id = tl.cast(tl.cast(tile_id, tl.int32) + $((sms : Int)), tl.int32)
}

theorem budgetCursorCode (sms : Nat) (fits : sms < 2^31) :
    ((budgetCursor sms fits).nodes.head?.bind fun
      | .code ss => some ss
      | _ => none) = some (signedCursor sms).toAlgKernel.body := rfl

#print axioms budgetCursorCode

private def zeroSwizzleProfile : CallSignature where
  constexpr := ["rank"]

private def swizzleZero (rank : Nat) : Body :=
  with_triton_signature zeroSwizzleProfile in triton {
    x = tl.program_id(axis=0)
    if x == 0 {
      alpha = 0
      beta = 0
      target = (rank ^ alpha) + beta
    }
    r = dl.rank()
  }

private def swizzleIdentity (rank : Nat) : Body :=
  with_triton_signature zeroSwizzleProfile in triton {
    x = tl.program_id(axis=0)
    if x == 0 {
      alpha = 0
      beta = 0
      target = rank
    }
    r = dl.rank()
  }

/-- K17's immutable host rank and both dominated zero assignments resolve
to the same integer. This concerns the quoted expression on the taken branch. -/
theorem zeroRankSwizzle (rank : Nat) : swizzleZero rank = swizzleIdentity rank := rfl

-- A nonzero reassignment must still take part in the XOR.
private def reboundSwizzle (rank : Nat) : Body :=
  with_triton_signature zeroSwizzleProfile in triton {
    alpha = 0
    alpha = $((1 : Nat))
    target = rank ^ alpha
    r = dl.rank()
  }
private def reboundExpected (rank : Nat) : Body :=
  with_triton_signature zeroSwizzleProfile in triton {
    alpha = 0
    alpha = $((1 : Nat))
    target = rank
    r = dl.rank()
  }
example : reboundSwizzle 3 ≠ reboundExpected 3 := by
  intro h
  have bad := congrArg (fun (b : Body) => b.nodes.head?.bind fun
    | .code xs => xs.getLast?
    | _ => none) h
  cases bad

-- An augmented assignment invalidates an earlier zero.
/-- error: `^`: dtype mismatch -/
#guard_msgs in
example (rank : Nat) : Body :=
  with_triton_signature zeroSwizzleProfile in triton {
    alpha = 0
    alpha += 1
    target = rank ^ alpha
    r = dl.rank()
  }

-- A zero assigned by one branch need not hold after that branch.
/-- error: `^`: dtype mismatch -/
#guard_msgs in
example (rank : Nat) : Body :=
  with_triton_signature zeroSwizzleProfile in triton {
    x = tl.program_id(axis=0)
    if x == 0 { alpha = 0 }
    target = rank ^ alpha
    r = dl.rank()
  }

-- A later loop assignment can reach the next iteration.
/-- error: `^`: dtype mismatch -/
#guard_msgs in
example (rank : Nat) : Body :=
  with_triton_signature zeroSwizzleProfile in triton {
    alpha = 0
    for k in range(4) {
      target = rank ^ alpha
      alpha = 1
    }
    r = dl.rank()
  }

-- An augmented loop assignment also reaches the next iteration.
/-- error: `^`: dtype mismatch -/
#guard_msgs in
example (rank : Nat) : Body :=
  with_triton_signature zeroSwizzleProfile in triton {
    alpha = 0
    for k in range(4) {
      target = rank ^ alpha
      alpha += 1
    }
    r = dl.rank()
  }

-- Rebinding the left operand hides the host rank.
/-- error: `^`: dtype mismatch -/
#guard_msgs in
example (rank : Nat) : Body :=
  triton {
    alpha = 0
    rank = tl.program_id(axis=0)
    target = rank ^ alpha
    r = dl.rank()
  }

-- M6: the normal expansion retains the natural quotient's augmented update.
open Lean Elab Command Term VeriTile.Triton.DSL in
run_cmd liftTermElabM <| liftMacroM do
  let sig ← `(tritonStmt| tl.call_signature)
  let quotient ← `(tritonStmt| q = $((8 : Nat)) // $((3 : Nat)))
  let update ← `(tritonStmt| if q == 2 { q += 1 })
  let input := #[sig, quotient, update]
  unless (← SignedIntegers.prepareQuotientUpdates input) == input do
    Macro.throwError "a natural quotient must retain the ordinary update rule"

#print axioms zeroRankSwizzle

-- The source uses NUM_SMS, so a proof about a different budget is insufficient.
/-- error: TritonDist: program-index arithmetic requires a known nonnegative int32 offset -/
#guard_msgs in
example (NUM_SMS other : Nat) (_fits : other < 2^31) : Body :=
  with_triton_signature sig in triton {
    p = tl.program_id(axis=0)
    t = p - NUM_SMS
    r = dl.rank()
  }

-- A signed runtime register shadows a same-named, bounded host parameter.
/-- error: TritonDist: program-index arithmetic requires a known nonnegative int32 offset -/
#guard_msgs in
example (NUM_SMS : Nat) (_fits : NUM_SMS < 2^31) : Body :=
  with_triton_signature ({ scalars := [("NUM_SMS", .integer)] } : CallSignature) in triton {
    p = tl.program_id(axis=0)
    t = p - NUM_SMS
    r = dl.rank()
  }

-- The then-branch has pid < NUM_SMS, so the difference can be negative.
/-- error: TritonDist: program-index arithmetic requires a known nonnegative int32 offset -/
#guard_msgs in
example (NUM_SMS : Nat) : Body :=
  with_triton_signature sig in triton {
    p = tl.program_id(axis=0)
    if p < NUM_SMS { t = p - NUM_SMS }
    r = dl.rank()
  }

-- A guard on another constexpr bounds nothing here.
private def twoSig : CallSignature where
  constexpr := ["A", "B"]
/-- error: TritonDist: program-index arithmetic requires a known nonnegative int32 offset -/
#guard_msgs in
example (A B : Nat) : Body :=
  with_triton_signature twoSig in triton {
    p = tl.program_id(axis=0)
    if p < A { r0 = dl.rank() } else { t = p - B }
    r = dl.rank()
  }

-- Rebinding the index after the guard drops the bound.
/-- error: TritonDist: program-index arithmetic requires a known nonnegative int32 offset -/
#guard_msgs in
example (NUM_SMS : Nat) : Body :=
  with_triton_signature sig in triton {
    p = tl.program_id(axis=0)
    if p < NUM_SMS { r0 = dl.rank() } else {
      p = tl.program_id(axis=1)
      t = p - NUM_SMS
    }
    r = dl.rank()
  }

-- Rebinding the constexpr name drops the bound.
/-- error: TritonDist: program-index arithmetic requires a known nonnegative int32 offset -/
#guard_msgs in
example (C : Nat) : Body := triton {
    p = tl.program_id(axis=0)
    if p < C { r0 = dl.rank() } else {
      C = 8
      t = p - C
    }
    r = dl.rank()
  }

-- A loop that rebinds the constexpr name drops the bound in every iteration.
/-- error: TritonDist: program-index arithmetic requires a known nonnegative int32 offset -/
#guard_msgs in
example (C : Nat) : Body := triton {
    p = tl.program_id(axis=0)
    if p < C { r0 = dl.rank() } else {
      for i in range(4) {
        t = p - C
        C = 8
      }
    }
    r = dl.rank()
  }

-- A write in a nested branch drops the bound after that branch.
/-- error: TritonDist: program-index arithmetic requires a known nonnegative int32 offset -/
#guard_msgs in
example (C : Nat) : Body := triton {
    p = tl.program_id(axis=0)
    if p < C { r0 = dl.rank() } else {
      if p == 0 { C = 8 }
      t = p - C
    }
    r = dl.rank()
  }

-- A loop that increments the bound drops it in every iteration.
/-- error: TritonDist: program-index arithmetic requires a known nonnegative int32 offset -/
#guard_msgs in
example (C : Nat) : Body := triton {
    p = tl.program_id(axis=0)
    if p < C { r0 = dl.rank() } else {
      for i in range(4) {
        t = p - C
        C += 1
      }
    }
    r = dl.rank()
  }

-- A signed runtime scalar bound is a register, not a constexpr.
private def scalarSig : CallSignature where
  scalars := [("S", .integer)]
/-- error: TritonDist: program-index arithmetic requires a known nonnegative int32 offset -/
#guard_msgs in
example : Body := with_triton_signature scalarSig in triton {
  p = tl.program_id(axis=0)
  if p < S { r0 = dl.rank() } else { t = p - S }
  r = dl.rank()
}

-- The same holds when a Lean binder of that name is in scope.
/-- error: TritonDist: program-index arithmetic requires a known nonnegative int32 offset -/
#guard_msgs in
example (S : Nat) : Body := with_triton_signature scalarSig in triton {
  p = tl.program_id(axis=0)
  if p < S { r0 = dl.rank() } else { t = p - S }
  r = dl.rank()
}

-- Unguarded, a runtime scalar does not take the value of a Lean constant of that name.
/-- error: TritonDist: program-index arithmetic requires a known nonnegative int32 offset -/
#guard_msgs in
example : Body :=
  let S : Nat := 4
  with_triton_signature scalarSig in triton {
  p = tl.program_id(axis=0)
  t = p - S
  r = dl.rank()
}

-- A loop that rewrites the index drops the bound inside its body.
/-- error: TritonDist: signed program-index type is undetermined after arithmetic or rebinding -/
#guard_msgs in
example (NUM_SMS : Nat) : Body :=
  with_triton_signature sig in triton {
    p = tl.program_id(axis=0)
    if p < NUM_SMS { r0 = dl.rank() } else {
      for i in range(4) { p = p - NUM_SMS }
    }
    r = dl.rank()
  }

-- An unguarded symbolic range start can be negative.
/-- error: TritonDist: program-index arithmetic requires a known nonnegative int32 offset -/
#guard_msgs in
example (NUM_SMS : Nat) : Body :=
  with_triton_signature sig in triton {
    p = tl.program_id(axis=0)
    for i in range(p - NUM_SMS, 8, NUM_SMS) { t = i }
    r = dl.rank()
  }

-- A guard opened inside a loop that later increments the bound is not recorded.
/-- error: TritonDist: program-index arithmetic requires a known nonnegative int32 offset -/
#guard_msgs in
example (C : Nat) : Body := triton {
    p = tl.program_id(axis=0)
    for i in range(4) {
      if p < C { r0 = dl.rank() } else { t = p - C }
      C += 1
    }
    r = dl.rank()
  }

-- The caller proof refers to the initial host value, including below an outer guard.
/-- error: TritonDist: program-index arithmetic requires a known nonnegative int32 offset -/
#guard_msgs in
example (C : Nat) (_fits : C < 2^31) : Body := triton {
    p = tl.program_id(axis=0)
    if p < C { r0 = dl.rank() } else {
      for i in range(4) {
        t = p - C
        C += 1
      }
    }
    r = dl.rank()
  }

-- Even a matching host proof cannot justify a register written later in this loop.
/-- error: TritonDist: program-index arithmetic requires a known nonnegative int32 offset -/
#guard_msgs in
example (C : Nat) (_fits : C < 2^31) : Body := triton {
    p = tl.program_id(axis=0)
    for i in range(4) {
      if p < C { r0 = dl.rank() } else { t = p - C }
      C += 1
    }
    r = dl.rank()
  }

-- A Lean Int binder is rejected by the guarded Nat check, not spliced as a signed offset.
/-- error: TritonDist: program-index arithmetic requires a known nonnegative int32 offset -/
#guard_msgs in
example (C : Int) : Body := triton {
    p = tl.program_id(axis=0)
    if p < C { r0 = dl.rank() } else { t = p - C }
    r = dl.rank()
  }

-- Positive controls (#976 Item A-1): a guard inside a loop that never writes the
-- guarded bound `C` is accepted, including when the loop increments `p` afterwards.
example (C : Nat) : Body := triton {
    p = tl.program_id(axis=0)
    for i in range(4) {
      if p < C { r0 = dl.rank() } else { t = p - C }
    }
    r = dl.rank()
  }

example (C : Nat) : Body := triton {
    p = tl.program_id(axis=0)
    for i in range(4) {
      if p < C { r0 = dl.rank() } else { t = p - C }
      p += 1
    }
    r = dl.rank()
  }

-- #993 (T04:177, 179, 222, 229): a name bound to pointer arithmetic on a signature pointer is an
-- address. A program-index product in its offset does not make a later `+=` undetermined.
private def pointerSig : CallSignature where
  pointers := [("src", .i32), ("dst", .i32)]
  constexpr := ["MAX_M", "STEP"]
example (src dst : RegionName) (MAX_M STEP : Nat) : Body := with_triton_signature pointerSig in triton {
    pid = tl.program_id(0)
    off = pid * MAX_M
    p = src + off * STEP
    q = p + tl.arange(0, STEP)
    for i in range(4):
        tl.store(q, tl.load(dst + tl.arange(0, STEP)))
        q += STEP
    r = dl.rank()
  }

-- The same product bound to a non-pointer name stays undetermined.
/-- error: TritonDist: signed program-index type is undetermined after arithmetic or rebinding -/
#guard_msgs in
example (src dst : RegionName) (MAX_M STEP : Nat) : Body := with_triton_signature pointerSig in triton {
    pid = tl.program_id(0)
    off = pid * MAX_M
    for i in range(4):
        off += STEP
    r = dl.rank()
  }

-- A signature pointer name rebound to an index product is no longer a pointer root.
/-- error: TritonDist: signed program-index type is undetermined after arithmetic or rebinding -/
#guard_msgs in
example (src dst : RegionName) (MAX_M STEP : Nat) : Body := with_triton_signature pointerSig in triton {
    pid = tl.program_id(0)
    src = pid * MAX_M
    q = src + 1
    for i in range(4):
        q += STEP
    r = dl.rank()
  }

-- A repeated region declaration does not keep a pointer root alive after one rebinding.
/-- error: TritonDist: signed program-index type is undetermined after arithmetic or rebinding -/
#guard_msgs in
example (src : RegionName) (MAX_M STEP : Nat) : Body := triton {
  tl.region src = tl.int32
  tl.region src = tl.int32
  pid = tl.program_id(0)
  src = pid * MAX_M
  q = src + 1
  for i in range(4) { q += STEP }
  r = dl.rank()
}

end VeriTile.Tests.TritonDistSignedIntegers
