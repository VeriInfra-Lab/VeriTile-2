-- Source: ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a python/triton_dist/kernels/nvidia/moe_reduce_ar.py:1-692
-- Licence: MIT
-- Changes: transcribed to Lean; producer publication slice and schedule negative control
import VeriTile.Dist.Frontend.TritonDist.Segments
import VeriTile.Triton.DSL.CallSignature
namespace VeriTile.Bench.MoeReduceAR
open VeriTile VeriTile.Triton VeriTile.Dist.Frontend.TritonDist
open scoped VeriTile.Dist.Frontend.TritonDist

def producerSig : CallSignature where
  pointers := [("counter_ptr", .i32), ("barrier_ptr", .i32)]
  scalars := [("group_id", .integer), ("num_block_m", .integer), ("tiles_n_this_group", .integer)]

def publish (counter_ptr barrier_ptr : RegionName) : Body :=
  with_triton_signature producerSig in triton {
    thread_idx = tid(axis=0)
    __syncthreads()
    if thread_idx == 0:
        count = atomic_add(counter_ptr + group_id, 1, semantic="release", scope="gpu")
        if count == num_block_m * tiles_n_this_group - 1:
            atomic_add(barrier_ptr + group_id, 1, semantic="release", scope="sys")
            tl.store(counter_ptr + group_id, 0)  # reset counter
}

/-- Event positions in a two-rank schedule. Both local barriers occur
    after the flag exchange. Rank A's second CTA can still be delayed. -/
example : ∃ (publishA acquireA barrierB readA writeA barrierA : Nat),
    publishA < acquireA ∧ acquireA < barrierB ∧ barrierB < readA ∧
    writeA < barrierA ∧ publishA < barrierA ∧ readA < writeA :=
  ⟨0, 1, 2, 3, 4, 5, by decide⟩

end VeriTile.Bench.MoeReduceAR
