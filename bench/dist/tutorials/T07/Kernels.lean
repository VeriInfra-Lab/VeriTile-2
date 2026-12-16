-- Source: ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a tutorials/07-overlapping-allgather-gemm.py:178-186,269-301
-- Licence: MIT
-- Changes: transcribed to Lean; the shared inter-node producer and the original GEMM wait slice.
import bench.dist.tutorials.T07.K17
import VeriTile.Triton.DSL.CallSignature
import VeriTile.Dist.Frontend.TritonDist.Segments

namespace VeriTile.Bench.T07
open VeriTile VeriTile.Triton VeriTile.Dist.Frontend.TritonDist
open scoped VeriTile.Dist.Frontend.TritonDist

def producerSignature : CallSignature where
  pointers := [("ag_buffer_ptr", .fp16), ("signal_buffer_ptr", .i64)]
  scalars := [("elem_per_rank", .integer), ("size_per_elem", .integer), ("signal_target", .integer),
    ("rank", .integer), ("local_world_size", .integer), ("world_size", .integer)]
  constexpr := []

def nvshmem_device_producer_p2p_put_block_kernel (ag_buffer_ptr signal_buffer_ptr : RegionName) :
    Body := with_triton_signature producerSignature in triton {
  pid = tl.program_id(axis=0)
  num_pid = tl.num_programs(axis=0)
  n_nodes = world_size // local_world_size
  local_rank = rank % local_world_size
  node_rank = rank // local_world_size
  for i in range(pid, n_nodes - 1, num_pid):
      peer = local_rank + (node_rank + i + 1) % n_nodes * local_world_size
      libshmem_device.putmem_signal_block(
          ag_buffer_ptr + rank * elem_per_rank,
          ag_buffer_ptr + rank * elem_per_rank,
          elem_per_rank * size_per_elem,
          signal_buffer_ptr + rank,
          signal_target, libshmem_device.NVSHMEM_SIGNAL_SET, peer)
}

def awaitSignature : CallSignature where
  pointers := [("word", .i64)]
  scalars := [("value", .integer)]
  constexpr := []

def await_forward (word : RegionName) : Body :=
    with_triton_signature awaitSignature in triton {
  libshmem_device.signal_wait_until(word, libshmem_device.NVSHMEM_CMP_EQ, value)
}

def putSegmentSignature : CallSignature where
  pointers := [("ag_buffer_ptr", .fp16), ("signal_buffer_ptr", .i64)]
  scalars := [("src_rank", .integer), ("elem_per_rank", .integer), ("size_per_elem", .integer),
    ("signal_target", .integer), ("peer", .integer)]
  constexpr := []

def put_segment_signal (ag_buffer_ptr signal_buffer_ptr : RegionName) : Body :=
    with_triton_signature putSegmentSignature in triton {
  libshmem_device.putmem_signal_block(
      ag_buffer_ptr + src_rank * elem_per_rank,
      ag_buffer_ptr + src_rank * elem_per_rank,
      elem_per_rank * size_per_elem,
      signal_buffer_ptr + src_rank,
      signal_target, libshmem_device.NVSHMEM_SIGNAL_SET, peer)
}

/-- K17 computes the rank interval at runtime, before issuing this source wait. -/
def waitSignature : CallSignature where
  pointers := [("ready_ptr", .i64)]
  scalars := [("rank_beg", .integer), ("rank_end", .integer)]
  constexpr := ["ready_value"]

def originalReady (ready_ptr : RegionName) (ready_value : Nat) : Body :=
    with_triton_signature waitSignature in triton {
  token = dl.wait(ready_ptr + rank_beg, rank_end - rank_beg + 1,
                  "gpu", "acquire", waitValue=ready_value)
}

/-- Repaired K17's initialization and first loop iteration at a runtime `source_pe`.
The T07 checker compares these statements with the loop and its immediately preceding
initialization. The full loop, which carries `tile_ready` across PEs, is in K17.lean. -/
def repairedReady (ready_ptr : RegionName) (ready_value : Nat) : Body :=
  with_triton_signature ({pointers := [("ready_ptr", .i64)], scalars := [("source_pe", .integer)], constexpr := ["ready_value"]} : CallSignature) in triton {
  tile_ready = True
  observed = libshmem_device.signal_wait_until(
      ready_ptr + source_pe, libshmem_device.NVSHMEM_CMP_EQ, ready_value)
  tile_ready = tile_ready & (observed == ready_value)
}

end VeriTile.Bench.T07
