-- Source: ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a tutorials/02-intra-node-allgather.py:107-131
-- Licence: MIT
-- Changes: transcribed to Lean; both launch variants use the same kernel body.
import VeriTile.Meta.StatementAudit
import VeriTile.Triton.DSL.CallSignature
import VeriTile.Dist.Frontend.TritonDist.Segments

namespace VeriTile.Bench.T02
open VeriTile VeriTile.Triton VeriTile.Dist.Frontend.TritonDist
open scoped VeriTile.Dist.Frontend.TritonDist

def signature : CallSignature where
  pointers := [("remote_tensor_ptr", .fp16), ("signal_buffer_ptr", .i64)]
  scalars := [("elem_per_rank", .integer), ("size_per_elem", .integer), ("signal_target", .integer),
    ("local_rank", .integer), ("world_size", .integer)]
  constexpr := ["DISPATCH_BLOCK_NUM"]

def nvshmem_device_producer_all_gather_2d_put_block_kernel
    (remote_tensor_ptr signal_buffer_ptr : RegionName)
    (DISPATCH_BLOCK_NUM : Nat) :
    Body := with_triton_signature signature in triton {
  pid = tl.program_id(axis=0)
  if pid < DISPATCH_BLOCK_NUM:
      peer = (local_rank + pid + 1) % world_size
      segment = local_rank
      libshmem_device.putmem_signal_block(
          remote_tensor_ptr + segment * elem_per_rank,
          remote_tensor_ptr + segment * elem_per_rank,
          elem_per_rank * size_per_elem,
          signal_buffer_ptr + segment,
          signal_target, libshmem_device.NVSHMEM_SIGNAL_SET, peer)
}

/-- The original last active CTA addresses its own PE. -/
theorem original_last_peer (r n : Nat) (hr : r < n) :
    (r + (n - 1) + 1) % n = r := by
  have h : r + (n - 1) + 1 = r + n := by omega
  rw [h, Nat.add_mod_right, Nat.mod_eq_of_lt hr]

#axiomsClean original_last_peer

end VeriTile.Bench.T02
