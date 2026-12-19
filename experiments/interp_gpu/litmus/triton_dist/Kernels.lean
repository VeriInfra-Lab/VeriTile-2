-- Source: ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a docs/python-api/triton-dist.semantics.rst:20-85; ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a tutorials/01-distributed-notify-wait.py:109-133
-- Licence: MIT
-- Changes: transcribed to Lean, from the two minimal examples in tests/dist_litmus (b01 and b02)
import VeriTile.Dist.Frontend.TritonDist.TypedPointers
import VeriTile.Dist.Frontend.TritonDist.Segments
import tests.lean.Dist.Litmus

namespace VeriTile.Tests.GpuLitmus
open VeriTile VeriTile.Triton VeriTile.Dist.Frontend.TritonDist
open scoped VeriTile.Dist.Frontend.TritonDist
open VeriTile.Dist VeriTile.Dist.Explore VeriTile.Tests.Dist.Litmus

def signature : CallSignature where
  pointers := [("queue_ptr", .i32), ("signal_ptr", .i64), ("out_ptr", .i32)]
  scalars := []
  constexpr := []

def notify_wait_system (queue_ptr signal_ptr out_ptr : RegionName) :
    Body := with_triton_signature signature in triton {
  rank = dl.rank()
  if rank == 0:
      tl.store(dl.symm_at(queue_ptr, 1), 42)
      dl.notify(signal_ptr, 1, signal=1, sig_op="set", comm_scope="intra_node")
  elif rank == 1:
      token = dl.wait(signal_ptr, 1, "sys", "acquire", waitValue=1)
      queue_ptr = dl.consume_token(queue_ptr, token)
      tl.store(out_ptr, tl.load(queue_ptr))
}

def notify_wait_device_scope_two_ranks (queue_ptr signal_ptr out_ptr : RegionName) :
    Body := with_triton_signature signature in triton {
  rank = dl.rank()
  if rank == 0:
      tl.store(dl.symm_at(queue_ptr, 1), 42)
      dl.notify(signal_ptr, 1, signal=1, sig_op="set", comm_scope="intra_node")
  elif rank == 1:
      token = dl.wait(signal_ptr, 1, "gpu", "acquire", waitValue=1)
      queue_ptr = dl.consume_token(queue_ptr, token)
      tl.store(out_ptr, tl.load(queue_ptr))
}


-- The raw explorer projects only rank 1. S8 additionally checks the racing rank.
def finalValues (scope : Scope) : Bool := Id.run do
  let t := notify scope
  let r := explore (explorer t) (init t) [("out",out 1)] 48 Bool.false
  return !r.truncated && r.deadlocks.isEmpty && r.schedules > 0 &&
    r.finals == [[("out",some 42)]]

#guard finalValues .sys && check (notify .sys) 1 [⟨[42],[]⟩]
#guard finalValues .gpu && check (notify .gpu) 1 [⟨[42],[1]⟩]

end VeriTile.Tests.GpuLitmus
