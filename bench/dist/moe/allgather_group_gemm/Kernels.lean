-- Source: ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a python/triton_dist/kernels/nvidia/allgather_group_gemm.py:57-82,534-541,600-601
-- Licence: MIT
-- Changes: transcribed to Lean; complete swizzle and two-rank bootstrap, with the original GEMM wait
/- The offline source check compares the quotations and the specialized call signatures.
It also checks the fixed Python collective's synchronous mode and rank/size guard.
The writer-path check needs a pinned checkout. These declarations do not prove the repair. -/
import VeriTile.Dist.Frontend.TritonExt.Constexpr
import VeriTile.Dist.Frontend.TritonDist.Segments
import VeriTile.Dist.Frontend.TritonExt.SourceHelpers
import VeriTile.Triton.DSL.CallSignature

namespace VeriTile.Bench.MoeAGGroupGemm
open VeriTile VeriTile.Triton VeriTile.Dist.Frontend.TritonDist
open VeriTile.Dist.Frontend.TritonExt.Constexpr
open scoped VeriTile.Dist.Frontend.TritonDist

abbrev swizzle_2d := VeriTile.Dist.Frontend.TritonExt.SourceHelpers.swizzleM

def waitSig : CallSignature where
  pointers := [("block_barrier_ptr", .i64)]
  scalars := [("segment_start", .integer), ("segment_end", .integer)]
  constexpr := []

def awaitSegments (block_barrier_ptr : RegionName) : Body :=
  with_triton_signature waitSig in triton {
  token = dl.wait(block_barrier_ptr + segment_start, segment_end - segment_start + 1, "gpu", "acquire")
  __syncthreads()
}

def fullBootstrapSig : CallSignature where
  pointers := [("local_data_ptr", .fp16), ("out_data_ptr", .fp16), ("barrier_ptr", .i64), ("grid_barrier_ptr", .i32)]
  scalars := [("N", .integer), ("rank", .integer)]
  constexpr := ["NUM_RANKS", "BLOCK_SIZE", "use_cooperative"]

def bootstrapTwoRanks (local_data_ptr out_data_ptr barrier_ptr grid_barrier_ptr : RegionName) : Body :=
  let NUM_RANKS : Nat := 2
  let BLOCK_SIZE : Nat := 8192
  let use_cooperative : Nat := 1
  with_triton_signature fullBootstrapSig in triton {
  pid = tl.program_id(0)
  npid = tl.num_programs(0)
  # barrier_all
  if pid == 0:
      libshmem_device.barrier_all_block()
  barrier_on_this_grid(grid_barrier_ptr, use_cooperative)

  # copy data
  num_blocks = tl.cdiv(N, BLOCK_SIZE)
  for n in range(pid, num_blocks, npid):
      off = n * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
      mask = off < N
      local_data = tl.load(local_data_ptr + off, mask=mask)
      tl.store(out_data_ptr + off, local_data, mask=mask)

  # reset barrier
  if pid == 0:
      NUM_RANKS_NEXT_POW_OF_2: tl.constexpr = next_power_of_2(NUM_RANKS)
      offs_by_rank = tl.arange(0, NUM_RANKS_NEXT_POW_OF_2)
      mask_by_rank = offs_by_rank < NUM_RANKS
      tl.store(barrier_ptr + offs_by_rank, tl.where(offs_by_rank == rank, 1, 0), mask_by_rank)

  # barrier_all
  if pid == 0:
      libshmem_device.barrier_all_block()
  barrier_on_this_grid(grid_barrier_ptr, use_cooperative)
}

end VeriTile.Bench.MoeAGGroupGemm
