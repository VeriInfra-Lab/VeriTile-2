-- Source: ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a python/triton_dist/kernels/nvidia/moe_reduce_rs.py:243-246,324-327,723-726
-- Licence: MIT
-- Changes: reproduce the elected branch bodies of the fixed D4 variant after the acq_rel repairs and ring last-arriver libshmem_device.fence().
import bench.dist.moe.moe_reduce_rs.Kernels

namespace VeriTile.Bench.MoeReduceRS.CounterRepair
open VeriTile.Triton VeriTile.Dist.Frontend.TritonDist
open scoped VeriTile.Dist.Frontend.TritonDist

/-- Body of the ordinary producer's elected thread, including its last-arriver reset. -/
def ordinary (counter_ptr barrier_ptr : RegionName) : Body :=
  with_triton_signature producerSig in triton {
    count = atomic_add(counter_ptr + group_id, 1, semantic="acq_rel", scope="gpu")
    if count == num_block_m * tiles_n_this_group - 1:
        st(barrier_ptr + group_id, 1, semantic="release", scope="gpu")
        tl.store(counter_ptr + group_id, 0)
}

/-- Body of the persistent producer's elected thread at the end of a tile iteration. -/
def persistent (counter_ptr barrier_ptr : RegionName) : Body :=
  with_triton_signature producerSig in triton {
    count = atomic_add(counter_ptr + group_id, 1, semantic="acq_rel", scope="gpu")
    if count == num_block_m * tiles_n_this_group - 1:
        st(barrier_ptr + group_id, 1, semantic="release", scope="sys")
        tl.store(counter_ptr + group_id, 0)
}

/-- The six-CTA ring's elected thread increments its local counter, then only
the last return issues `libshmem_device.fence()` directly before sending the
separate NVSHMEM SET to the peer. -/
def ring (symm_signal_this_chunk_ptr counter_this_chunk_ptr : RegionName) : Body :=
  with_triton_signature ringSig in triton {
    value = atomic_add(counter_this_chunk_ptr + segment, 1, scope="sys", semantic="acq_rel")
    if value == npid - 1:
        libshmem_device.fence()
        libshmem_device.signal_op(symm_signal_this_chunk_ptr + segment, 1,
                                  libshmem_device.NVSHMEM_SIGNAL_SET, peer)
}
end VeriTile.Bench.MoeReduceRS.CounterRepair
