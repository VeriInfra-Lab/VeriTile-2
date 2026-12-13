# Source: ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a python/triton_dist/kernels/nvidia/all_to_all_vdev_2d_offset_inter_node.py:215-304
# Licence: MIT
# Changes: rewritten as a minimal example; Rank 0 puts to relay rank 1 on another node, quiets and signals it; rank 1 waits on its own signal and passes the intra-node compare-and-swap barrier with rank 2, which then gets the destination from rank 1
# LIT-c10. Rank 0 puts to the relay rank 1, quiets, and signals rank 1;
# rank 1 waits on its own signal, then passes the intra-node compare-and-swap
# barrier with rank 2, which then gets the destination from rank 1.
# Context: the D3 kernel at lines 215-231 (push), 272 (intra-node barrier)
# and 299-304 (pull), with the repairs C2, C4 and C6 of PR #1451; NVSHMEM
# 3.6.5, "Memory Ordering" (nvshmem_quiet), "Point-To-Point Synchronization"
# (nvshmem_signal_wait_until), "Memory Model", "Visibility Guarantees".
# Table: documents/dist/LitmusTable.md. Front end: Triton-distributed 7908e4e.
# A source for later tickets: not run here, and nothing imports it.
# Launch: ranks 0, 1 and 2, grid 1. Rank 0 is on one node; ranks 1 and 2 are
# on another node with local ranks 0 and 1 (local_world_size 2), joined by
# NVLink; the put from rank 0 to rank 1 goes over InfiniBand. buf has NBYTES
# symmetric bytes (rank 0 holds the payload, the others zeros); signal is a
# symmetric uint64 signal word, initially 0; flag is a symmetric array of
# local_world_size int32 words, initially 0; out has NBYTES local bytes.
import triton.language as tl
import triton_dist
import triton_dist.language as dl
from triton_dist.language.extra import libshmem_device
from triton_dist.language.extra.language_extra import tid
from triton_dist.kernels.nvidia.common_ops import barrier_all_intra_node_atomic_cas_block


@triton_dist.jit
def put_quiet_relay_wait_cas_barrier_third_rank(buf_ptr, signal_ptr, flag_ptr, out_ptr, local_rank,
                                                local_world_size, NBYTES: tl.constexpr):
    rank = dl.rank()
    if rank == 0:
        libshmem_device.putmem_nbi_block(buf_ptr, buf_ptr, NBYTES, 1)
        libshmem_device.quiet()
        if tid(0) == 0:
            libshmem_device.signal_op(signal_ptr, 1, libshmem_device.NVSHMEM_SIGNAL_SET, 1)
    elif rank == 1:
        libshmem_device.signal_wait_until(signal_ptr, libshmem_device.NVSHMEM_CMP_EQ, 1)
        barrier_all_intra_node_atomic_cas_block(local_rank, rank, local_world_size, flag_ptr)
    else:
        barrier_all_intra_node_atomic_cas_block(local_rank, rank, local_world_size, flag_ptr)
        libshmem_device.getmem_block(out_ptr, buf_ptr, NBYTES, 1)
