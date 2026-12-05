-- Source: ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a tutorials/03-inter-node-allgather.py:61-95,111-177
-- Licence: MIT
-- Changes: transcribed to Lean; verbatim complete K3 and K4 bodies wrapped in `with_triton_signature` for the public distributed frontend.
import VeriTile.Triton.DSL.CallSignature
import VeriTile.Dist.Frontend.TritonDist.Segments

/-! Verbatim typed source of the T03 push kernels at the pin above.
Runtime integer arguments are carried in the input block state. -/

namespace VeriTile.Bench.T03.SourceCases
open VeriTile VeriTile.Triton VeriTile.Dist.Frontend.TritonDist
open scoped VeriTile.Dist.Frontend.TritonDist

def push1dSignature : CallSignature where
  pointers := [("symm_ptr", .i8), ("symm_flag", .i64)]
  scalars := [("bytes_per_rank", .integer), ("rank", .integer), ("signal_value", .integer)]
  constexpr := ["WORLD_SIZE"]

def push2dSignature : CallSignature where
  pointers := [("symm_ptr", .i8), ("symm_flag", .i64)]
  scalars := [("bytes_per_rank", .integer), ("rank", .integer), ("signal_value", .integer)]
  constexpr := ["NNODES", "WORLD_SIZE"]

def all_gather_push_1d_kernel
    (symm_ptr symm_flag : RegionName)
    (WORLD_SIZE : Nat) :
    Body := with_triton_signature push1dSignature in triton {
  pid = tl.program_id(0)
  thread_idx = tid(0)
  # there are WORLD_SIZE programs processing different data.
  if pid == rank:  # 1 program waitings for all other peers putmem done
      peer = thread_idx
      if peer < WORLD_SIZE and peer != rank:
          # rank `peer` is responsible for putmem segment `peer`.
          # wait for rank `peer` putmem done, then quit the kernel
          libshmem_device.signal_wait_until(
              symm_flag + peer,
              libshmem_device.NVSHMEM_CMP_EQ,
              signal_value,
          )
      # wait for all peers done
      __syncthreads()
  else:  # other `WORLD_SIZE - 1` programs putmem with signals to other peers
      peer = pid
      segment = rank
      # libshmem_device.putmem_signal_block calls NVSHMEM API `nvshmemx_putmem_signal_block`, which
      # sends `segment` at `rank` to `segment` at `peer` and set `flag[segment]` at `peer` to `signal_value`
      # NVSHMEM takes care of memory barrier semantic, so don't worry.
      libshmem_device.putmem_signal_block(
          tl.cast(symm_ptr, tl.pointer_type(tl.int8)) +
          segment * bytes_per_rank,
          tl.cast(symm_ptr, tl.pointer_type(tl.int8)) +
          segment * bytes_per_rank,
          bytes_per_rank,
          symm_flag + segment,
          signal_value,
          libshmem_device.NVSHMEM_SIGNAL_SET,
          peer,
      )  # write and tell peer remote that remote copy is done
}

def all_gather_push_2d_kernel
    (symm_ptr symm_flag : RegionName)
    (NNODES WORLD_SIZE : Nat) :
    Body := with_triton_signature push2dSignature in triton {
  pid = tl.program_id(0)
  thread_idx = tid(0)
  # Here we represent rank or segment in 2d fashion:
  #  (node_id, local_rank) => node_id * local_world_size + local_rank = rank
  LOCAL_WORLD_SIZE = WORLD_SIZE // NNODES
  node_id = rank // LOCAL_WORLD_SIZE
  local_rank = rank % LOCAL_WORLD_SIZE

  peer_rank = pid
  peer_node_id = peer_rank // LOCAL_WORLD_SIZE
  peer_local_rank = peer_rank % LOCAL_WORLD_SIZE
  symm_ptr = tl.cast(symm_ptr, tl.pointer_type(tl.int8))

  if peer_local_rank == local_rank:
      if peer_rank != rank:  # cross NODE communication
          # send segment `(node_id, local_rank)` at rank `(node_id, local_rank)` to segment `(node_id, local_rank)` at rank `(peer_node_id, local_rank)`
          peer = peer_node_id * LOCAL_WORLD_SIZE + local_rank
          segment = rank
          libshmem_device.putmem_signal_nbi_block(
              symm_ptr + segment * bytes_per_rank,
              symm_ptr + segment * bytes_per_rank,
              bytes_per_rank,
              symm_flag + segment,
              signal_value,
              libshmem_device.NVSHMEM_SIGNAL_SET,
              peer,
          )
      else:  # wait for all peers done done
          if thread_idx < WORLD_SIZE and thread_idx != rank:
              libshmem_device.signal_wait_until(
                  symm_flag + thread_idx,
                  libshmem_device.NVSHMEM_CMP_EQ,
                  signal_value,
              )
          __syncthreads()
  else:  # intra-NODE communication
      peer = node_id * LOCAL_WORLD_SIZE + peer_local_rank
      segment = peer_node_id * LOCAL_WORLD_SIZE + local_rank
      # wait for inter-NODE putmem_signal done from other nodes
      if peer_node_id != node_id:
          if thread_idx == 0:
              libshmem_device.signal_wait_until(
                  symm_flag + segment,
                  libshmem_device.NVSHMEM_CMP_EQ,
                  signal_value,
              )
          __syncthreads()
      # send segment (i, local_rank) to (i, peer_local_rank) for all i and local_rank != peer_rank
      libshmem_device.putmem_signal_block(
          symm_ptr + segment * bytes_per_rank,
          symm_ptr + segment * bytes_per_rank,
          bytes_per_rank,
          symm_flag + segment,
          signal_value,
          libshmem_device.NVSHMEM_SIGNAL_SET,
          peer,
      )
}

end VeriTile.Bench.T03.SourceCases
