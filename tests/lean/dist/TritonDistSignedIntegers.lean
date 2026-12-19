-- Source: ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a tutorials/01-distributed-notify-wait.py:64-148; ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a tutorials/07-overlapping-allgather-gemm.py:133-149; ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a tutorials/08-overlapping-gemm-reduce-scatter.py:193-212
-- Licence: MIT
-- Changes: transcribed to Lean, extracting the signed sentinel and tile cursor with a four-program stride; T01 kernel copied with its guarded subtraction written as signed int32
import VeriTile.Dist.Frontend.TritonDist.Segments
import VeriTile.Dist.Frontend.TritonDist.GridStep
import VeriTile.Dist.Frontend.TritonDist.CdivNumerator
import VeriTile.Triton.DSL.CallSignature
import VeriTile.Interp.Reflect
import VeriTile.Interp.Exec
import VeriTile.Interp.Carrier.Float
import bench.dist.tutorials.T01.Kernels
import bench.dist.moe.all_to_all_single_2d.Kernels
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
-- Keep the signed expression explicit and independent of the source rewrite.
-- Restore the consumer's local name after checking the two branch types.
private def restoreConsumerPid (b : Body) : Option Body :=
  match b.nodes with
  | [pro, .branch outer yes [pre, .branch inner
      [.code [.assign .int [] "test_consumer_pid" rhs, offs,
        .assign .int [] start (.ref .int [] "test_consumer_pid"), stop, stride], loop] []]] =>
    some { b with nodes := [pro, .branch outer yes [pre, .branch inner
      [.code [.assign .int [] "pid" rhs, offs,
        .assign .int [] start (.ref .int [] "pid"), stop, stride], loop] []]] }
  | _ => none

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
      test_consumer_pid = tl.cast(tl.cast(pid, tl.int32) - $((NUM_PRODUCER_SMS : Int)), tl.int32)
      offs = tl.arange(0, BLOCK_SIZE)
      for i in range(test_consumer_pid, num_inputs, NUM_CONSUMER_SMS):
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
    some (VeriTile.Bench.T01.producer_consumer_kernel a b c d e f w x y z) =
      restoreConsumerPid (t01Lowered a b c d e f w x y z) := rfl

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

-- A name assigned by only one branch is not available after that branch.
/-- error: Unknown identifier `alpha` -/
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

-- Give the incremented index its loop-carried int32 type on entry.
example (C : Nat) : Body := triton {
    p = tl.cast(tl.program_id(axis=0), tl.int32)
    for i in range(4) {
      if p < C { r0 = dl.rank() } else { t = p - C }
      p = tl.cast(p + $((1 : Int)), tl.int32)
    }
    r = dl.rank()
  }

-- Without that conversion, the original loop changes the index type.
/-- error: loop: `p` enters the loop with one type or shape and is assigned another in the body; Triton rejects that in a `range` loop, and a `tl.static_range` loop that does it is expanded only when its count is a literal. Give it one type before the loop -/
#guard_msgs in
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

/-! ## #1094: Guarded predecessor subtraction on strided loop induction variables (MoE D1:59–62) -/

/-- Structural check on the compiled verbatim `all_to_all_single_2d_kernel`:
preserves the `range(pid, WORLD_SIZE, npid)` loop (`tgt_rank`, `.natRange`),
computes `tgt_rank - 1` under `if tgt_rank > 0` without any `Op.sub .nat`,
and retains the `putmem_nbi_block` site inside the loop. -/
theorem d1_sender_compiled_shape :
    match (VeriTile.Bench.MoeAllToAllSingle2D.all_to_all_single_2d_kernel
        "src" "dst" "in_splits" "out_splits" 0 4 4 1 1).nodes with
    | [.code pre, .loop "tgt_rank" (.natRange _ _ _) [.code step, .site s]] =>
      pre.length == 11 && step.length == 13 &&
        (match s.call with | .shmem (.copy (.put Bool.true) ..) => Bool.true | _ => Bool.false)
    | _ => Bool.false = Bool.true := rfl

#print axioms d1_sender_compiled_shape

-- Executable stride-2 client for `#1094` (WORLD_SIZE = 4, npid = 2, start = pid):
-- goes through the exact distributed `Body` pipeline (`with_local_jit_helpers` →
-- `SignedSum` → `SignedIntegers.prepare` → `Segments` → `rejectNaturalSub`) and
-- records `(input_row_start, input_row_end, data_size)` written on each loop trip.
private def d1Stride2ExecSig : CallSignature where
  pointers := [
    ("input_split_ptr", .i32), ("starts_out", .i32),
    ("ends_out", .i32), ("sizes_out", .i32)]
  constexpr := ["WORLD_SIZE", "HIDDEN_DIM", "ELEMENT_SIZE"]

open VeriTile.Dist.Frontend.TritonExt.SourceHelpers VeriTile.Dist.Frontend.TritonExt.Range in
private def d1Stride2Body
    (input_split_ptr starts_out ends_out sizes_out : RegionName)
    (WORLD_SIZE HIDDEN_DIM ELEMENT_SIZE : Nat) : Body :=
  with_local_jit_helpers in with_triton_call d1Stride2ExecSig call_args [] in triton {
    pid = tl.program_id(0)
    npid = tl.num_programs(0)
    offset_pos = tl.arange(0, WORLD_SIZE)
    input_splits = tl.load(input_split_ptr + offset_pos)
    input_splits_cumsum = tl.cumsum(input_splits, axis=0)
    for tgt_rank in range(pid, WORLD_SIZE, npid):
        input_row_start = 0
        if tgt_rank > 0:
            input_row_start = get_element_at(input_splits_cumsum, tgt_rank - 1)
        input_row_end = get_element_at(input_splits_cumsum, tgt_rank)
        data_size = (input_row_end - input_row_start) * HIDDEN_DIM * ELEMENT_SIZE
        tl.store(starts_out + tgt_rank, input_row_start)
        tl.store(ends_out + tgt_rank, input_row_end)
        tl.store(sizes_out + tgt_rank, data_size)
    r = dl.rank()
  }

open VeriTile.Dist.Frontend.TritonExt.SourceHelpers VeriTile.Dist.Frontend.TritonExt.Range in
private def d1Stride2Kernel : ComputeKernel :=
  let input_split_ptr : RegionName := "in_splits"
  let starts_out : RegionName := "starts"
  let ends_out : RegionName := "ends"
  let sizes_out : RegionName := "sizes"
  let WORLD_SIZE : Nat := 4
  let HIDDEN_DIM : Nat := 1
  let ELEMENT_SIZE : Nat := 1
  with_local_jit_helpers in with_triton_call d1Stride2ExecSig call_args [] in triton {
    pid = tl.program_id(0)
    npid = tl.num_programs(0)
    offset_pos = tl.arange(0, WORLD_SIZE)
    input_splits = tl.load(input_split_ptr + offset_pos)
    input_splits_cumsum = tl.cumsum(input_splits, axis=0)
    for tgt_rank in range(pid, WORLD_SIZE, npid):
        input_row_start = tl.full([], 0, dtype=tl.int32)
        if tgt_rank > 0:
            vt_sum_input1 = tl.where(
              tl.arange(0, WORLD_SIZE) == tl.cast(tl.cast(tgt_rank, tl.int32) - $((1 : Int)), tl.int32),
              input_splits_cumsum,
              0)
            vt_sum_offsets1 = tl.arange(0, WORLD_SIZE)
            input_row_start = tl.full([], 0, dtype=tl.int32)
            for vt_sum_lane1 in range(0, WORLD_SIZE):
                vt_sum_value1 = tl.max(tl.where(vt_sum_offsets1 == vt_sum_lane1, vt_sum_input1, -2147483648), axis=0)
                input_row_start = tl.cast(tl.cast(input_row_start + vt_sum_value1, tl.int32), tl.int64)
        input_row_end = get_element_at(input_splits_cumsum, tgt_rank)
        data_size = (input_row_end - input_row_start) * HIDDEN_DIM * ELEMENT_SIZE
        tl.store(starts_out + tgt_rank, input_row_start)
        tl.store(ends_out + tgt_rank, input_row_end)
        tl.store(sizes_out + tgt_rank, data_size)
  }

/-- Check that `d1Stride2Body`'s lowered code segment matches `d1Stride2Kernel` exactly. -/
theorem d1_stride2_compiled :
    (d1Stride2Body "in_splits" "starts" "ends" "sizes" 4 1 1).nodes.head? =
      some (.code d1Stride2Kernel.toAlgKernel.body) := rfl

/-- Check that `d1Stride2Body` lowers identically to `all_to_all_single_2d_kernel` on the
loop body prefix up to `data_size` (including the guarded `tgt_rank - 1` subtraction and
both `get_element_at` reductions). -/
theorem d1_stride2_shares_sender_lowering :
    (match (VeriTile.Bench.MoeAllToAllSingle2D.all_to_all_single_2d_kernel
        "src" "dst" "in_splits" "out_splits" 0 4 4 1 1).nodes with
     | [.code _, .loop "tgt_rank" _ [.code step1, _]] => some (step1.take 7)
     | _ => none) =
    (match (d1Stride2Body "in_splits" "starts" "ends" "sizes" 4 1 1).nodes with
     | [.code all2, .site _, .code _] =>
       match all2.getLast? with
       | some (.forRangeDyn "tgt_rank" _ _ _ body2) => some (body2.take 7)
       | _ => none
     | _ => none) := rfl

#print axioms d1_stride2_compiled
#print axioms d1_stride2_shares_sender_lowering

reflect_kernel d1Stride2Kernel

private def d1Stride2Run (pid : Nat) : Option (List (Int × Int × Int)) := do
  let initial : State Float := {
    init := fun r off =>
      if r == "in_splits" then
        match off with
        | 0 => .mk .int 1
        | 1 => .mk .int 2
        | 2 => .mk .int 4
        | 3 => .mk .int 8
        | _ => .mk .int 0
      else .mk .int (-99)
    pids := fun ax => if ax = 0 then pid else 0
    numPids := fun ax => if ax = 0 then 2 else 1
    undef := fun d _ _ => VeriTile.Triton.FP.Structural.defaultValue d }
  let final ← interp Binary64.algebra d1Stride2Kernel.mirror initial
  let readInt (r : RegionName) (off : Nat) : Option Int :=
    match final.read r off with
    | .mk .int v => some v
    | _ => none
  let row (k : Nat) : Option (Int × Int × Int) := do
    return (← readInt "starts" k, ← readInt "ends" k, ← readInt "sizes" k)
  return [← row 0, ← row 1, ← row 2, ← row 3]

-- Stride-2 starting at pid = 0: rank 0 skips predecessor read (start = 0, end = 1, size = 1);
-- rank 2 reads cumsum[1] = 3 (start = 3, end = 7, size = 4); ranks 1 and 3 stay sentinel -99.
#guard d1Stride2Run 0 == some [(0, 1, 1), (-99, -99, -99), (3, 7, 4), (-99, -99, -99)]
-- Stride-2 starting at pid = 1: rank 1 reads cumsum[0] = 1 (start = 1, end = 3, size = 2);
-- rank 3 reads cumsum[2] = 7 (start = 7, end = 15, size = 8); ranks 0 and 2 stay sentinel -99.
#guard d1Stride2Run 1 == some [(-99, -99, -99), (1, 3, 2), (-99, -99, -99), (7, 15, 8)]

-- Rejection control 1 (#1094): removing the `if tgt_rank > 0` guard is rejected.
/-- error: TritonDist: natural-number subtraction in distributed code can truncate negative results; use explicit signed operands -/
#guard_msgs in
example (WORLD_SIZE : Nat) : Body := triton {
  pid = tl.program_id(0)
  npid = tl.num_programs(0)
  for tgt_rank in range(pid, WORLD_SIZE, npid) {
    prev = tgt_rank - 1
  }
  r = dl.rank()
}

-- Rejection control 2 (#1094): inverting the guard (`== 0`, `<= 0`, `< 1`) is rejected.
/-- error: TritonDist: natural-number subtraction in distributed code can truncate negative results; use explicit signed operands -/
#guard_msgs in
example (WORLD_SIZE : Nat) : Body := triton {
  pid = tl.program_id(0)
  npid = tl.num_programs(0)
  for tgt_rank in range(pid, WORLD_SIZE, npid) {
    if tgt_rank == 0 { prev = tgt_rank - 1 }
  }
  r = dl.rank()
}

/-- error: TritonDist: natural-number subtraction in distributed code can truncate negative results; use explicit signed operands -/
#guard_msgs in
example (WORLD_SIZE : Nat) : Body := triton {
  pid = tl.program_id(0)
  npid = tl.num_programs(0)
  for tgt_rank in range(pid, WORLD_SIZE, npid) {
    if tgt_rank <= 0 { prev = tgt_rank - 1 }
  }
  r = dl.rank()
}

-- Rejection control 3 (#1094): `else` branch of `if tgt_rank > 0` is rejected.
/-- error: TritonDist: natural-number subtraction in distributed code can truncate negative results; use explicit signed operands -/
#guard_msgs in
example (WORLD_SIZE : Nat) : Body := triton {
  pid = tl.program_id(0)
  npid = tl.num_programs(0)
  for tgt_rank in range(pid, WORLD_SIZE, npid) {
    if tgt_rank > 0 { x = 1 } else { prev = tgt_rank - 1 }
  }
  r = dl.rank()
}

-- Rejection control 4 (#1094): subtraction after branch exit is rejected.
/-- error: TritonDist: natural-number subtraction in distributed code can truncate negative results; use explicit signed operands -/
#guard_msgs in
example (WORLD_SIZE : Nat) : Body := triton {
  pid = tl.program_id(0)
  npid = tl.num_programs(0)
  for tgt_rank in range(pid, WORLD_SIZE, npid) {
    if tgt_rank > 0 { ok = tgt_rank - 1 }
    bad = tgt_rank - 1
  }
  r = dl.rank()
}

-- Rejection control 5 (#1094): rebinding `tgt_rank` after the guard invalidates the fact.
/-- error: TritonDist: natural-number subtraction in distributed code can truncate negative results; use explicit signed operands -/
#guard_msgs in
example (WORLD_SIZE : Nat) : Body := triton {
  pid = tl.program_id(0)
  npid = tl.num_programs(0)
  for tgt_rank in range(pid, WORLD_SIZE, npid) {
    if tgt_rank > 0 {
      tgt_rank = pid % 2
      bad = tgt_rank - 1
    }
  }
  r = dl.rank()
}

-- Rejection control 6 (#1094): conditional rebinding after the guard invalidates the fact.
/-- error: TritonDist: natural-number subtraction in distributed code can truncate negative results; use explicit signed operands -/
#guard_msgs in
example (WORLD_SIZE : Nat) : Body := triton {
  pid = tl.program_id(0)
  npid = tl.num_programs(0)
  for tgt_rank in range(pid, WORLD_SIZE, npid) {
    if tgt_rank > 0 {
      if pid == 0 { tgt_rank = pid % 2 }
      bad = tgt_rank - 1
    }
  }
  r = dl.rank()
}

-- Rejection control 7 (#1094): subtracting more than the guard justifies (`- 2` under `> 0`) is rejected.
/-- error: TritonDist: natural-number subtraction in distributed code can truncate negative results; use explicit signed operands -/
#guard_msgs in
example (WORLD_SIZE : Nat) : Body := triton {
  pid = tl.program_id(0)
  npid = tl.num_programs(0)
  for tgt_rank in range(pid, WORLD_SIZE, npid) {
    if tgt_rank > 0 { bad = tgt_rank - 2 }
  }
  r = dl.rank()
}

-- Rejection control 8a (#1094): adding -1 changes the loop-carried type before
-- the subtraction check runs.
/-- error: loop: `tgt_rank` enters the loop with one type or shape and is assigned another in the body; Triton rejects that in a `range` loop, and a `tl.static_range` loop that does it is expanded only when its count is a literal. Give it one type before the loop -/
#guard_msgs in
example (WORLD_SIZE : Nat) : Body := triton {
  pid = tl.program_id(0)
  npid = tl.num_programs(0)
  for tgt_rank in range(pid, WORLD_SIZE, npid) {
    if tgt_rank > 0 {
      for j in range(2) {
        bad = tgt_rank - 1
        tgt_rank += -1
      }
    }
  }
  r = dl.rank()
}

-- Rejection control 8b (#1094): halving preserves the type but can take 1 to 0.
-- The outer bound no longer justifies subtraction on the second iteration.
/-- error: TritonDist: natural-number subtraction in distributed code can truncate negative results; use explicit signed operands -/
#guard_msgs in
example (WORLD_SIZE : Nat) : Body := triton {
  pid = tl.program_id(0)
  npid = tl.num_programs(0)
  for tgt_rank in range(pid, WORLD_SIZE, npid) {
    if tgt_rank > 0 {
      for j in range(2) {
        bad = tgt_rank - 1
        tgt_rank = tgt_rank // 2
      }
    }
  }
  r = dl.rank()
}

/-! ## #1534: Guarded grid step (D3 L220, repaired DeepEP dispatch)

`for idx in range(pid - 1, splits_per_node, num_pid - 1)` runs only in the `pid != 0` arm.
The step is Triton's int32 `num_pid - 1`. The front end emits `if num_pid > 1:` around this
loop only and reads the step as uint32; `GridStep.guard_of_branch` derives the guard from the
branch condition and `pid < num_pid`, so no launch is excluded and no premise is added. -/

private def gridSource : Body := triton {
  pid = tl.program_id(0)
  num_pid = tl.num_programs(0)
  c = 0
  if pid == 0 { c = 100 } else {
    for node in range(2) {
      for idx in range(pid - 1, 8, num_pid - 1) {
        c = c + 1
        last = idx
      }
    }
  }
  r = dl.rank()
}

private def gridExpected : ComputeKernel := triton {
  pid = tl.program_id(0)
  num_pid = tl.num_programs(0)
  c = 0
  if pid == 0 { c = 100 } else {
    for node in range(2) {
      if num_pid > 1 {
        for idx in range(tl.cast(tl.cast(pid, tl.int32) - $((1 : Int)), tl.int32), 8,
            tl.cast(tl.cast(tl.cast(num_pid, tl.int32) - $((1 : Int)), tl.int32), tl.uint32)) {
          c = c + 1
          last = idx
        }
      }
    }
  }
}

/-- The actual first code segment of the distributed quotation. -/
theorem grid_step_compiled : (gridSource.nodes.head?.bind fun
    | .code ss => some ss
    | _ => none) = some gridExpected.toAlgKernel.body := rfl

/-- The generated guard and step are the ones `GridStep.guarded_eq` and `GridStep.step_eq` describe. -/
theorem grid_step_terms :
    (match gridSource.nodes with
     | .code [_, _, _, .ifThenElse _ _ [.forRangeDyn _ _ _ _ [.ifThen g [.forRangeInt _ _ _ st _]]]] :: _ =>
       some (g, st)
     | _ => none) = some (GridStep.guard "num_pid", GridStep.step "num_pid") := rfl

#print axioms grid_step_compiled
#print axioms grid_step_terms
reflect_kernel gridExpected

private def gridRun (pid num : Nat) : Option (Int × Option Int) := do
  let initial : State Float := {
    init := fun _ _ => .mk .int 0
    pids := fun ax => if ax = 0 then pid else 0
    numPids := fun ax => if ax = 0 then num else 1
    undef := fun d _ _ => VeriTile.Triton.FP.Structural.defaultValue d }
  let final ← interp Binary64.algebra gridExpected.mirror initial
  return ((← final.getReg .int [] "c") (), (final.getReg .int [] "last").map (· ()))

-- Three CTAs: CTA 1 pushes 0, 2, 4, 6 and CTA 2 pushes 1, 3, 5, 7, on each of the two nodes.
#guard gridRun 1 3 == some (8, some 6)
#guard gridRun 2 3 == some (8, some 7)
-- Two CTAs: CTA 1 pushes every index.
#guard gridRun 1 2 == some (16, some 7)
-- One CTA: only `pid == 0` runs, so no index is pushed (the D3 1-CTA finding).
#guard gridRun 0 1 == some (100, none)

-- Reverse control 1: a signed step outside a `pid != 0` arm keeps the base refusal.
/-- error: nat expression: dtype mismatch -/
#guard_msgs in
example : Body := triton {
  pid = tl.program_id(0)
  num_pid = tl.num_programs(0)
  for idx in range(pid, 8, num_pid - 1) { t = idx }
  r = dl.rank()
}

-- Reverse control 2: the first arm of `if pid == 0` does not give `pid != 0`.
/-- error: nat expression: dtype mismatch -/
#guard_msgs in
example : Body := triton {
  pid = tl.program_id(0)
  num_pid = tl.num_programs(0)
  if pid == 0 {
    for idx in range(pid, 8, num_pid - 1) { t = idx }
  } else { t = 0 }
  r = dl.rank()
}

-- Reverse control 3: a step that `pid != 0` does not make positive (`num_pid - 2`).
/-- error: nat expression: dtype mismatch -/
#guard_msgs in
example : Body := triton {
  pid = tl.program_id(0)
  num_pid = tl.num_programs(0)
  if pid == 0 { t = 0 } else {
    for idx in range(pid, 8, num_pid - 2) { t = idx }
  }
  r = dl.rank()
}

-- Reverse control 4: `pid != 1` does not give `num_pid > 1`.
/-- error: nat expression: dtype mismatch -/
#guard_msgs in
example : Body := triton {
  pid = tl.program_id(0)
  num_pid = tl.num_programs(0)
  if pid == 1 { t = 0 } else {
    for idx in range(pid, 8, num_pid - 1) { t = idx }
  }
  r = dl.rank()
}

-- Reverse control 5: a program id of another axis.
/-- error: nat expression: dtype mismatch -/
#guard_msgs in
example : Body := triton {
  pid = tl.program_id(1)
  num_pid = tl.num_programs(0)
  if pid == 0 { t = 0 } else {
    for idx in range(pid, 8, num_pid - 1) { t = idx }
  }
  r = dl.rank()
}

-- Reverse control 6: `num_pid` rebound in the arm to a program id is no longer the grid size.
/-- error: nat expression: dtype mismatch -/
#guard_msgs in
example : Body := triton {
  pid = tl.program_id(0)
  num_pid = tl.num_programs(0)
  if pid == 0 { t = 0 } else {
    num_pid = tl.program_id(0)
    for idx in range(pid, 8, num_pid - 1) { t = idx }
  }
  r = dl.rank()
}

-- Reverse control 7: `pid` recorded nonzero twice (nested arms), then rebound; no copy of the
-- fact may survive the rebinding (#1584 review).
/-- error: nat expression: dtype mismatch -/
#guard_msgs in
example : Body := triton {
  pid = tl.program_id(0)
  n1 = tl.num_programs(1)
  if pid != 0 {
    if pid != 0 {
      pid = tl.program_id(1)
      for idx in range(pid, 8, n1 - 1) { t = idx }
    }
  }
  r = dl.rank()
}

-- The first arm of `if pid != 0` is accepted with the same guard.
example : Body := triton {
  pid = tl.program_id(0)
  num_pid = tl.num_programs(0)
  if pid != 0 {
    for idx in range(pid - 1, 8, num_pid - 1) { t = idx }
  }
  r = dl.rank()
}

#print axioms GridStep.guard_of_branch
#print axioms GridStep.guarded_eq
#print axioms GridStep.step_eq

/-! ## #1534: Natural cdiv numerator (D3 transpose, L155–162 and L254–261)

The pinned `transpose_kernel` computes `tl.cdiv(M, BLOCK_M)` and `tl.cdiv(N, BLOCK_N)` with
literal block sizes 16 and 32, and D3 passes `world_size = dl.num_ranks()` as `M` or `N`. On a
natural runtime operand the core expansion is `((M + BLOCK_M) - 1) / BLOCK_M`. The front end
accepts that natural subtraction only as the scalar `(a + k) - 1` with a literal `k ≥ 1`
(`CdivNumerator.eval_numerator`: its value is `a + (k - 1)`). Every other natural subtraction
keeps the refusal. -/

private def cdivSource : Body := triton {
  w = dl.num_ranks()
  n = tl.cdiv(w, 16)
  r = dl.rank()
}

/-- The front end's output for `tl.cdiv(w, 16)` is `CdivNumerator.numerator w 16` divided by 16,
the term `CdivNumerator.eval_numerator` is about. -/
theorem cdiv_numerator_terms :
    (match cdivSource.nodes with
     | _ :: .code [_, st] :: _ => some st
     | _ => none) =
      some (.assign .nat [] "n" (.div .nat .nil (CdivNumerator.numerator (.ref .nat [] "w") 16) (.constNat 16))) :=
  rfl

#print axioms cdiv_numerator_terms

-- Reverse control 1: a literal divisor 0, so `(w + 0) - 1` truncates at `w = 0`.
/-- error: TritonDist: natural-number subtraction in distributed code can truncate negative results; use explicit signed operands -/
#guard_msgs in
example : Body := triton {
  w = dl.num_ranks()
  n = tl.cdiv(w, 0)
  r = dl.rank()
}

-- Reverse control 2: a runtime divisor (`(w + w) - 1` truncates at `w = 0`).
/-- error: TritonDist: natural-number subtraction in distributed code can truncate negative results; use explicit signed operands -/
#guard_msgs in
example : Body := triton {
  w = dl.num_ranks()
  n = tl.cdiv(w, w)
  r = dl.rank()
}

-- Reverse control 3: a tile operand is outside the scalar shape.
/-- error: TritonDist: natural-number subtraction in distributed code can truncate negative results; use explicit signed operands -/
#guard_msgs in
example : Body := triton {
  w = dl.num_ranks()
  t = tl.arange(0, 16) + w
  n = tl.cdiv(t, 16)
  r = dl.rank()
}

-- #1584 re-review: `uncertain` can hold `x` twice (the arm and the join). A plain
-- rebinding to a program id drops every copy, so `x - 1` is a known index again.
#guard_msgs in
example : Body := triton {
  x = tl.program_id(0)
  z = tl.program_id(1)
  if z == 0 { x = x * 2 }
  x = tl.program_id(0)
  y = x - 1
  r = dl.rank()
}

#print axioms CdivNumerator.eval_numerator
#print axioms CdivNumerator.eval_numerator_int

end VeriTile.Tests.TritonDistSignedIntegers
