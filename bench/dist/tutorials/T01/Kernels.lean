-- Source: ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a tutorials/01-distributed-notify-wait.py:64-148
-- Licence: MIT
-- Changes: transcribed to Lean; both original and Appendix A source bodies
import VeriTile.Dist.Frontend.TritonDist.TypedPointers
import VeriTile.Dist.Frontend.TritonDist.Segments
import VeriTile.Dist.Frontend.TritonExt.Range

/-! Complete typed quotations of the pinned T01 kernel and Appendix A variant. -/
namespace VeriTile.Bench.T01
open VeriTile VeriTile.Triton VeriTile.Dist.Frontend.TritonDist
open scoped VeriTile.Dist.Frontend.TritonDist VeriTile.Dist.Frontend.TritonExt.Range

def callSignature : CallSignature where
  pointers := [("input_ptr", .fp32), ("output_ptr", .fp32), ("queue_ptr", .fp32), ("signal_ptr", .i64)]
  scalars := [("num_inputs", .integer)]
  constexpr := ["rank", "num_ranks", "queue_size", "BLOCK_SIZE", "NUM_PRODUCER_SMS", "NUM_CONSUMER_SMS"]

-- The consumer shadows the natural program id with an int32 offset. The
-- rebinding has a single use and no live-out. Give it a fresh name during
-- type checking, then restore the source register in the typed quotation.
-- Reject other shapes instead of relaxing joins in the general frontend.
open Lean Elab Term in
local elab "t01_consumer_scope " call:term : term => do
  let stx := call.raw
  unless stx.isOfKind ``VeriTile.Triton.DSL.CallSignature.withSignature do
    throwError "expected the T01 signature"
  let raw := stx.getArgs.back!
  let src := raw.getAtomVal
  let binder := "pid = pid - NUM_PRODUCER_SMS"
  let use := "range(pid, num_inputs, NUM_CONSUMER_SMS)"
  let [before, after] := src.splitOn binder | throwError "expected one consumer offset"
  let [mid, tail] := after.splitOn use | throwError "expected one consumer loop"
  let fresh := "t01_consumer_pid"
  unless !src.contains fresh && !mid.contains "pid" && !tail.contains "pid" &&
      tail.trimAscii.toString.endsWith "else:\n      pass\n}" do
    throwError "unexpected use of the T01 consumer register"
  let text := before ++ fresh ++ " = pid - NUM_PRODUCER_SMS" ++ mid ++
    "range(" ++ fresh ++ ", num_inputs, NUM_CONSUMER_SMS)" ++ tail
  let arg := Syntax.atom raw.getHeadInfo text
  let body ← elabTermAndSynthesize (stx.setArg (stx.getArgs.size - 1) arg) (some (mkConst ``Body))
  return body.replace fun e => if e == mkStrLit fresh then some (mkStrLit "pid") else none

def producer_consumer_kernel (rank num_ranks queue_size BLOCK_SIZE NUM_PRODUCER_SMS NUM_CONSUMER_SMS : Nat)
    (input_ptr output_ptr queue_ptr signal_ptr : RegionName) : Body := t01_consumer_scope with_triton_signature callSignature in triton {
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
      pid = pid - NUM_PRODUCER_SMS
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

def producer_consumer_kernel_fixed (rank num_ranks queue_size BLOCK_SIZE NUM_PRODUCER_SMS NUM_CONSUMER_SMS : Nat)
    (input_ptr output_ptr queue_ptr signal_ptr : RegionName) : Body := t01_consumer_scope with_triton_signature callSignature in triton {
  pid = tl.program_id(0)
  if pid < NUM_PRODUCER_SMS:
      peer_rank = (rank + 1) % num_ranks
      offs = tl.arange(0, BLOCK_SIZE)
      for i in range(pid, num_inputs, NUM_PRODUCER_SMS):
          queue_offset = i % queue_size
          queue_repeat = i // queue_size
          token = dl.wait(dl.symm_at(signal_ptr, peer_rank) + queue_offset, 1, "sys", "acquire", waitValue=queue_repeat * 2)
          input_ptr = dl.consume_token(input_ptr, token)
          remote_queue_ptr = dl.consume_token(dl.symm_at(queue_ptr, peer_rank), token)
          data = tl.load(input_ptr + i * BLOCK_SIZE + offs)
          tl.store(remote_queue_ptr + queue_offset * BLOCK_SIZE + offs, data)
          __syncthreads()
          libshmem_device.fence()
          __fence("acq_rel", "sys")
          dl.notify(signal_ptr + queue_offset, peer_rank, signal=queue_repeat * 2 + 1, sig_op="set", comm_scope="intra_node")
  elif pid < NUM_PRODUCER_SMS + NUM_CONSUMER_SMS:
      pid = pid - NUM_PRODUCER_SMS
      offs = tl.arange(0, BLOCK_SIZE)
      for i in range(pid, num_inputs, NUM_CONSUMER_SMS):
          queue_offset = i % queue_size
          queue_repeat = i // queue_size
          token = dl.wait(signal_ptr + queue_offset, 1, "sys", "acquire", waitValue=queue_repeat * 2 + 1)
          queue_ptr = dl.consume_token(queue_ptr, token)
          data = tl.load(queue_ptr + queue_offset * BLOCK_SIZE + offs)
          tl.store(output_ptr + i * BLOCK_SIZE + offs, data)
          __syncthreads()
          libshmem_device.fence()
          __fence("acq_rel", "sys")
          dl.notify(signal_ptr + queue_offset, rank, signal=queue_repeat * 2 + 2, sig_op="set", comm_scope="intra_node")
  else:
      pass
}

end VeriTile.Bench.T01
