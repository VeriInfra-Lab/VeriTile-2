-- Source: ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a python/triton_dist/kernels/nvidia/moe_reduce_ar.py:47-56,395-401,476-482,563-642
-- Licence: MIT
-- Changes: transcribed to Lean; complete swizzle helper, typed launch signatures, source synchronization slices, and BF16/cooperative-specialized `reduce_topk_allreduce_kernel` body
-- The excerpt signatures expose enclosing locals as scalar inputs. The offline audit traces
-- both producer pointer signatures (`counter_ptr`, `barrier_ptr`) to `torch.int32` host
-- allocations and traces `gemm_done_flag_ptr`, `grid_barrier_ptr`, and `topk_done_ptr`
-- through `MoEReduceARContext.__post_init__` and `run_moe_reduce_ar`. `NVSHMEM_SIGNAL_DTYPE`
-- is `torch.int64` in `triton_dist/utils.py:572` (transcribed manually as `.i64`).
-- The swizzle binding omits Python's leading docstring and retains its six computational statements.
-- `reduceTopkAllreduceBody` specializes `reduce_topk_allreduce_kernel` (`D5:563-642`) at the two
-- host-fixed sites: `dtype=tl.bfloat16` (for `symm_reduce_buffer.dtype.element_ty`, `D5:637`) and
-- `use_cooperative=True` (matching `run_moe_reduce_ar`, `D5:687`).
import VeriTile.Dist.Frontend.TritonDist.Segments
import VeriTile.Dist.Frontend.TritonDist.TypedPointers
import VeriTile.Dist.Frontend.TritonExt.SourceHelpers
import VeriTile.Dist.Frontend.TritonExt.Range
import VeriTile.Triton.DSL.CallSignature

/-! Typed launch signatures and elaborable Lean synchronization excerpts for
MoE D5 (`moe_reduce_ar.py`).

`check_sources.py` verifies:
- `swizzle_2d_by_group_n` against `VeriTile.Dist.Frontend.TritonExt.SourceHelpers.swizzleN`
  (omitting only the leading Python docstring);
- the four synchronization slices below against the pinned Python AST of
  `moe_reduce_ar.py`;
- all five complete verbatim kernel bodies and typed `CallSignature` contracts in
  `SourceCases.lean.in` together with their exact frontend rejection diagnostics. -/

namespace VeriTile.Bench.MoeReduceAR
open VeriTile VeriTile.Triton VeriTile.Dist.Frontend.TritonDist
open VeriTile.Dist.Frontend.TritonExt.Range
open scoped VeriTile.Dist.Frontend.TritonDist

set_option linter.unusedVariables false

/-- The pinned three-result helper already has an upstream DSL definition. -/
abbrev swizzle_2d_by_group_n := VeriTile.Dist.Frontend.TritonExt.SourceHelpers.swizzleN

/-- Typed call signature for `moe_grouped_gemm_kernel` (`D5:60-83`), specialized to
the `bf16` payload path (`MoEReduceARContext.__post_init__` allows `bf16` or `fp16`). -/
def gemmSignature : CallSignature where
  pointers := [
    ("A_ptr", .bf16), ("B_ptr", .bf16), ("C_ptr", .bf16), ("A_scale_ptr", .fp32),
    ("gather_index_ptr", .i32), ("expert_index_ptr", .i32), ("M_ptr", .i32)]
  scalars := [
    ("N", .integer), ("K", .integer), ("E", .integer),
    ("stride_am", .integer), ("stride_ak", .integer),
    ("stride_be", .integer), ("stride_bk", .integer), ("stride_bn", .integer),
    ("stride_cm", .integer), ("stride_cn", .integer)]
  constexpr := ["TOPK", "BLOCK_SIZE_M", "BLOCK_SIZE_N", "BLOCK_SIZE_K", "GROUP_SIZE_N"]

/-- Typed call signature for `moe_grouped_gemm_persistent_kernel` (`D5:130-154`). -/
def gemmPersistentSignature : CallSignature where
  pointers := gemmSignature.pointers
  scalars := gemmSignature.scalars
  constexpr := gemmSignature.constexpr ++ ["NUM_SMS"]

/-- Typed call signature for `moe_gather_ar_grouped_gemm_kernel` (`D5:323-348`). -/
def gatherArGemmSignature : CallSignature where
  pointers := gemmSignature.pointers ++ [("counter_ptr", .i32), ("barrier_ptr", .i32)]
  scalars := gemmSignature.scalars
  constexpr := gemmSignature.constexpr

/-- Typed call signature for `moe_gather_ar_grouped_gemm_persistent_kernel` (`D5:405-431`). -/
def gatherArGemmPersistentSignature : CallSignature where
  pointers := gatherArGemmSignature.pointers
  scalars := gatherArGemmSignature.scalars
  constexpr := gatherArGemmSignature.constexpr ++ ["NUM_SMS"]

/-- Typed call signature for `reduce_topk_allreduce_kernel` (`D5:563-581`), specialized
to `bf16` payload buffers. `gemm_done_flag_ptr` and `grid_barrier_ptr` are `torch.int32`;
`topk_done_ptr` uses `NVSHMEM_SIGNAL_DTYPE` (`torch.int64`). -/
def reduceTopkAllreduceSignature : CallSignature where
  pointers := [
    ("grouped_gemm_out_ptr", .bf16), ("symm_reduce_buffer", .bf16), ("symm_output_buffer", .bf16),
    ("gemm_done_flag_ptr", .i32), ("topk_done_ptr", .i64), ("grid_barrier_ptr", .i32)]
  scalars := [
    ("ntokens", .integer), ("N", .integer), ("stride_m", .integer), ("stride_n", .integer),
    ("rank", .integer), ("num_ranks", .integer), ("N_CHUNKS", .integer)]
  constexpr := ["TOPK", "BLOCK_SIZE_M", "BLOCK_SIZE_N", "use_cooperative"]

/-- Excerpt signature for the terminal tile-completion counter publication in both
overlapped grouped-GEMM producers (`D5:395-401`, `D5:476-482`). -/
def producerPublishSig : CallSignature where
  pointers := [("counter_ptr", .i32), ("barrier_ptr", .i32)]
  scalars := [("group_id", .integer), ("num_block_m", .integer), ("tiles_n_this_group", .integer)]

-- Counter-publication excerpts with no closing `__syncthreads()`: `nonPersistentPublish`
-- ends its kernel (`D5:395-401`, A14 exception E3 extended on E5-style `counterCut`-only
-- conditions under `#1273`), while `persistentPublish` (`D5:476-482`, A14 exception E4)
-- closes the persistent loop body (`D5:438`) so only the excerpt is terminal; E4 remains
-- source correspondence only and a proof over the persistent loop must not reuse it.
set_option tritonDist.inferImplicitRegions false in
def nonPersistentPublish (counter_ptr barrier_ptr : RegionName) : Body :=
  with_triton_signature producerPublishSig in triton {
  thread_idx = tid(axis=0)
  __syncthreads()
  if thread_idx == 0:
      count = atomic_add(counter_ptr + group_id, 1, semantic="release", scope="gpu")
      if count == num_block_m * tiles_n_this_group - 1:
          atomic_add(barrier_ptr + group_id, 1, semantic="release", scope="sys")
          tl.store(counter_ptr + group_id, 0)  # reset counter
}

set_option tritonDist.inferImplicitRegions false in
def persistentPublish (counter_ptr barrier_ptr : RegionName) : Body :=
  with_triton_signature producerPublishSig in triton {
  thread_idx = tid(axis=0)
  __syncthreads()
  if thread_idx == 0:
      count = atomic_add(counter_ptr + group_id, 1, semantic="release", scope="gpu")
      if count == num_block_m * tiles_n_this_group - 1:
          atomic_add(barrier_ptr + group_id, 1, semantic="release", scope="sys")
          tl.store(counter_ptr + group_id, 0)
}

/-- Excerpt signature for chunk-ready wait and token consumption in
`reduce_topk_allreduce_kernel` (`D5:591-594`). -/
def arReadySig : CallSignature where
  pointers := [("gemm_done_flag_ptr", .i32), ("grouped_gemm_out_ptr", .bf16), ("symm_reduce_buffer", .bf16)]
  scalars := [("n_chunk", .integer), ("N_per_chunk", .integer), ("stride_n", .integer)]

def arReady (gemm_done_flag_ptr grouped_gemm_out_ptr symm_reduce_buffer : RegionName) : Body :=
  with_triton_signature arReadySig in triton {
  token = dl.wait(gemm_done_flag_ptr + n_chunk, 1, scope="gpu", semantic="acquire", waitValue=1)
  offs_n_chunk = n_chunk * N_per_chunk * stride_n
  input_this_chunk_ptr = dl.consume_token(grouped_gemm_out_ptr + offs_n_chunk, token)
  reduced_topk_this_chunk_ptr = dl.consume_token(symm_reduce_buffer + offs_n_chunk, token)
}

/-- Excerpt signature for cross-PE top-k completion publication, peer polling, and
post-poll cooperative grid barrier in `reduce_topk_allreduce_kernel` (`D5:616-624`). -/
def arSyncSig : CallSignature where
  pointers := [("topk_done_ptr", .i64), ("grid_barrier_ptr", .i32)]
  scalars := [("pid", .integer), ("n_chunk", .integer), ("num_ranks", .integer)]
  constexpr := ["use_cooperative"]

def arPublishWaitBarrier (topk_done_ptr grid_barrier_ptr : RegionName) (use_cooperative : Nat := 1) : Body :=
  with_triton_signature arSyncSig in triton {
  if pid == 0:
      st(topk_done_ptr + n_chunk, 1, scope="sys", semantic="release")

      for peer in range(num_ranks):
          peer_topk_done_ptr = dl.symm_at(topk_done_ptr, peer)
          while ld(peer_topk_done_ptr + n_chunk, scope="sys", semantic="acquire") != 1:
              pass

  barrier_on_this_grid(grid_barrier_ptr, use_cooperative=use_cooperative)
}

/-- Call signature for `reduceTopkAllreduceBody`, fixing `use_cooperative=True` as
passed by `run_moe_reduce_ar` (`D5:687`) while retaining `reduceTopkAllreduceSignature`'s
pointer and scalar ABI. -/
def reduceTopkAllreduceCoopSig : CallSignature where
  pointers := reduceTopkAllreduceSignature.pointers
  scalars := reduceTopkAllreduceSignature.scalars
  constexpr := ["TOPK", "BLOCK_SIZE_M", "BLOCK_SIZE_N"]

/-- Complete `reduce_topk_allreduce_kernel` body (`D5:563-642`) with the two
host-fixed specializations verified by `check_sources.py`:
`dtype=tl.bfloat16` (for `symm_reduce_buffer.dtype.element_ty`, `D5:637`) and
`use_cooperative=True` (matching `run_moe_reduce_ar`, `D5:687`). -/
def reduceTopkAllreduceBody
    (grouped_gemm_out_ptr symm_reduce_buffer symm_output_buffer
     gemm_done_flag_ptr topk_done_ptr grid_barrier_ptr : RegionName)
    (TOPK BLOCK_SIZE_M BLOCK_SIZE_N : Nat) : Body :=
  with_triton_signature reduceTopkAllreduceCoopSig in triton {
  pid = tl.program_id(axis=0)
  npid = tl.num_programs(axis=0)
  N_per_chunk = N // N_CHUNKS
  N_per_chunk = tl.multiple_of(N_per_chunk, 16)
  blocks_n_per_chunk = tl.cdiv(N_per_chunk, BLOCK_SIZE_N)
  blocks_m = tl.cdiv(ntokens, BLOCK_SIZE_M)

  for n_chunk in tl.range(0, N_CHUNKS, step=1, loop_unroll_factor=1):
      # Wait for GEMM completion of this chunk
      token = dl.wait(gemm_done_flag_ptr + n_chunk, 1, scope="gpu", semantic="acquire", waitValue=1)
      offs_n_chunk = n_chunk * N_per_chunk * stride_n
      input_this_chunk_ptr = dl.consume_token(grouped_gemm_out_ptr + offs_n_chunk, token)
      reduced_topk_this_chunk_ptr = dl.consume_token(symm_reduce_buffer + offs_n_chunk, token)

      # Local topk reduction for this chunk
      for tile_id in range(pid, blocks_m * blocks_n_per_chunk, npid):
          tid_m = tile_id // blocks_n_per_chunk
          tid_n = tile_id % blocks_n_per_chunk

          offs_m = tid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
          offs_n = tid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)

          mask_m = offs_m < ntokens
          mask_n = offs_n < N_per_chunk

          reduced_vals = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
          for k in range(TOPK):
              expert_offset = offs_m * TOPK + k
              expert_vals = tl.load(input_this_chunk_ptr + expert_offset[:, None] * N + offs_n[None, :],
                                    mask=mask_m[:, None] & mask_n[None, :])
              reduced_vals += expert_vals
          local_offset = offs_m[:, None] * N + offs_n[None, :]
          tl.store(reduced_topk_this_chunk_ptr + local_offset, reduced_vals, mask=mask_m[:, None] & mask_n[None, :])

      if pid == 0:
          st(topk_done_ptr + n_chunk, 1, scope="sys", semantic="release")

          for peer in range(num_ranks):
              peer_topk_done_ptr = dl.symm_at(topk_done_ptr, peer)
              while ld(peer_topk_done_ptr + n_chunk, scope="sys", semantic="acquire") != 1:
                  pass

      barrier_on_this_grid(grid_barrier_ptr, use_cooperative=True)
      for tile_id in range(pid, blocks_m * blocks_n_per_chunk, npid):
          tid_m = tile_id // blocks_n_per_chunk
          tid_n = tile_id % blocks_n_per_chunk

          offs_m = tid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
          offs_n = tid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
          mask_m = offs_m < ntokens
          mask_n = offs_n < N_per_chunk
          mask = mask_m[:, None] & mask_n[None, :]

          offset = offs_m[:, None] * N + n_chunk * N_per_chunk + offs_n[None, :]

          final_vals = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.bfloat16)
          for r in range(num_ranks):
              peer_ptr = dl.symm_at(symm_reduce_buffer, r)
              peer_vals = tl.load(peer_ptr + offset, mask=mask, other=0.0)
              final_vals += peer_vals
          tl.store(symm_output_buffer + offset, final_vals, mask=mask)
}

end VeriTile.Bench.MoeReduceAR
