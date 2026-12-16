-- Source: ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a python/triton_dist/kernels/nvidia/moe_reduce_rs.py:124-134,240-246,549-619,583-586,617,664-667,685-688,721-727
-- Licence: MIT
-- Changes: transcribed to Lean; complete swizzle helper, source synchronization slices, complete a2a consumer body, and no-bias/bias specializations of `reduce_topk_non_tma_kernel` (from `moe_utils.py:396-435` at the same pin)
-- Line numbers refer to the upstream Triton-distributed pin `7908e4e` (3 lower than the vendored files with their 3-line header).
-- The excerpt signatures expose enclosing locals as scalar inputs. The offline audit traces
-- the two producer pointers to their int32 host allocations. The other pointer types,
-- scalar types and values, and host constexpr specialization are hand-supplied for elaboration.
-- The swizzle binding omits Python's leading docstring and retains its computational statements.
-- `a2aConsumerBody` omits the kernel's leading docstring (pin 570-572) and the pointer hint at pin 596.
import VeriTile.Dist.Frontend.TritonDist.Segments
import VeriTile.Dist.Frontend.TritonDist.TypedPointers
import VeriTile.Dist.Frontend.TritonExt.Range
import VeriTile.Dist.Frontend.TritonExt.SourceHelpers
import VeriTile.Triton.DSL.CallSignature

namespace VeriTile.Bench.MoeReduceRS
open VeriTile VeriTile.Triton VeriTile.Dist.Frontend.TritonDist
open scoped VeriTile.Dist.Frontend.TritonDist

/-- The pinned three-result helper already has an upstream DSL definition. -/
abbrev swizzle_2d_by_group_n := VeriTile.Dist.Frontend.TritonExt.SourceHelpers.swizzleN

def producerSig : CallSignature where
  pointers := [("counter_ptr", .i32), ("barrier_ptr", .i32)]
  scalars := [("group_id", .integer), ("num_block_m", .integer), ("tiles_n_this_group", .integer)]

-- This terminal counter publication has no closing barrier. Retain the
-- ordinary source IR used by the full D4 producer.
set_option tritonDist.inferImplicitRegions false in
def nonPersistentPublish (counter_ptr barrier_ptr : RegionName) : Body :=
  with_triton_signature producerSig in triton {
  thread_idx = tid(axis=0)
  __syncthreads()
  if thread_idx == 0:
      count = atomic_add(counter_ptr + group_id, 1, semantic="release", scope="gpu")
      if count == num_block_m * tiles_n_this_group - 1:
          st(barrier_ptr + group_id, 1, semantic="release", scope="gpu")
          tl.store(counter_ptr + group_id, 0)  # reset counter
}

def consumerSig : CallSignature where
  pointers := [("gemm_done_flag_ptr", .i32), ("input_ptr", .fp16), ("symm_reduced_topk_ptr", .fp16)]
  scalars := [("n_chunk", .integer), ("N_per_chunk", .integer), ("stride_n", .integer)]

def a2aReady (gemm_done_flag_ptr input_ptr symm_reduced_topk_ptr : RegionName) : Body :=
  with_triton_signature consumerSig in triton {
  token = dl.wait(gemm_done_flag_ptr + n_chunk, 1, scope="gpu", semantic="acquire", waitValue=1)
  offs_n_chunk = n_chunk * N_per_chunk * stride_n
  input_this_chunk_ptr = dl.consume_token(input_ptr + offs_n_chunk, token)
  reduced_topk_this_chunk_ptr = dl.consume_token(symm_reduced_topk_ptr + offs_n_chunk, token)
}

def ringSig : CallSignature where
  pointers := [("symm_signal_this_chunk_ptr", .i64), ("counter_this_chunk_ptr", .i32)]
  scalars := [("segment", .integer), ("thread_idx", .integer), ("npid", .integer), ("peer", .integer)]

def ringReceive (symm_signal_this_chunk_ptr : RegionName) : Body :=
  with_triton_signature ringSig in triton {
  if thread_idx == 0:
      libshmem_device.signal_wait_until(symm_signal_this_chunk_ptr + segment,
                                        libshmem_device.NVSHMEM_CMP_EQ, 1)
  __syncthreads()
}

def ringPublish (symm_signal_this_chunk_ptr counter_this_chunk_ptr : RegionName) : Body :=
  with_triton_signature ringSig in triton {
  __syncthreads()
  if thread_idx == 0:
      value = atomic_add(counter_this_chunk_ptr + segment, 1, scope="sys", semantic="release")
      if value == npid - 1:  # all done.
          libshmem_device.signal_op(symm_signal_this_chunk_ptr + segment, 1,
                                    libshmem_device.NVSHMEM_SIGNAL_SET, peer)
  __syncthreads()
}

def finishSig : CallSignature where
  pointers := [("grid_barrier_ptr", .i32), ("symm_barrier_ptr", .i64)]
  scalars := [("pid", .integer), ("rank", .integer), ("num_ranks", .integer)]
  constexpr := ["use_cooperative"]

def a2aGridBarrier (grid_barrier_ptr : RegionName) (use_cooperative : Nat := 1) : Body :=
  with_triton_signature finishSig in triton {
  barrier_on_this_grid(grid_barrier_ptr, use_cooperative)
}

def ringReadySig : CallSignature where
  pointers := [("gemm_done_signal_ptr", .i32), ("counter_ptr", .i32), ("symm_signal_ptr", .i64),
               ("input_ptr", .fp16), ("symm_reduced_topk_ptr", .fp16)]
  scalars := [("n_chunk", .integer), ("num_ranks", .integer), ("N_per_chunk", .integer), ("stride_n", .integer)]

def ringReady (gemm_done_signal_ptr counter_ptr symm_signal_ptr : RegionName) : Body :=
  with_triton_signature ringReadySig in triton {
  gemm_done_signal_this_chunk_ptr = gemm_done_signal_ptr + n_chunk
  counter_this_chunk_ptr = counter_ptr + num_ranks * n_chunk
  symm_signal_this_chunk_ptr = symm_signal_ptr + num_ranks * n_chunk
  token = dl.wait(gemm_done_signal_this_chunk_ptr, 1, scope="gpu", semantic="acquire", waitValue=1)

}

/-- Typed call signature for the complete `reduce_topk_reduce_scatter_a2a_intra_node_kernel`
(pin 549-568). Payload pointers carry the FP16 element type of the pinned FP16 path; the flag
pointers carry the host allocations (`gemm_done_flag` and `grid_barrier` are `torch.int32`,
`symm_barrier` is `NVSHMEM_SIGNAL_DTYPE`, `torch.int64`). `use_cooperative` is specialized
in the body. -/
def a2aConsumerSig : CallSignature where
  pointers := [("input_ptr", .fp16), ("symm_reduced_topk_ptr", .fp16),
    ("gemm_done_flag_ptr", .i32), ("grid_barrier_ptr", .i32), ("symm_barrier_ptr", .i64)]
  scalars := [("ntokens", .integer), ("N", .integer), ("stride_m", .integer), ("stride_n", .integer),
    ("rank", .integer), ("N_CHUNKS", .integer)]
  constexpr := ["num_ranks", "TOPK", "BLOCK_SIZE_M", "BLOCK_SIZE_N"]

open VeriTile.Dist.Frontend.TritonExt.Range in
/-- Complete `reduce_topk_reduce_scatter_a2a_intra_node_kernel` body (pin 573-619), verbatim
apart from the omitted docstring and two documented edits: the pointer alignment hint
`out_ptr = tl.multiple_of(out_ptr, 16)` (pin 596) is dropped, because the expander erases
`tl.multiple_of` and the typed distributed-pointer adapter does not track a pointer through
it; and the constexpr `use_cooperative` of the grid barrier (pin 617) is the `True` that
`reduce_topk_reduce_scatter_a2a_intra_node` passes (pin 754). The repaired `moe_reduce_rs_fixed.py` leaves this kernel unchanged.
`check_sources.py` compares it with the pinned AST. -/
def a2aConsumerBody
    (input_ptr symm_reduced_topk_ptr gemm_done_flag_ptr grid_barrier_ptr symm_barrier_ptr : RegionName)
    (num_ranks TOPK BLOCK_SIZE_M BLOCK_SIZE_N : Nat) : Body :=
  with_triton_signature a2aConsumerSig in triton {
  pid = tl.program_id(axis=0)
  npid = tl.num_programs(axis=0)
  N_per_chunk = N // N_CHUNKS
  N_per_chunk = tl.multiple_of(N_per_chunk, 16)
  ntokens_per_rank = ntokens // num_ranks
  n_blocks_per_chunk = tl.cdiv(N_per_chunk, BLOCK_SIZE_N)
  m_blocks_per_rank = tl.cdiv(ntokens_per_rank, BLOCK_SIZE_M)
  blocks_per_chunk_per_rank = m_blocks_per_rank * n_blocks_per_chunk

  for n_chunk in tl.range(0, N_CHUNKS, step=1, loop_unroll_factor=1):
      token = dl.wait(gemm_done_flag_ptr + n_chunk, 1, scope="gpu", semantic="acquire", waitValue=1)
      offs_n_chunk = n_chunk * N_per_chunk * stride_n
      input_this_chunk_ptr = dl.consume_token(input_ptr + offs_n_chunk, token)
      reduced_topk_this_chunk_ptr = dl.consume_token(symm_reduced_topk_ptr + offs_n_chunk, token)

      for i in range(pid, blocks_per_chunk_per_rank * num_ranks, npid):
          peer = i // blocks_per_chunk_per_rank
          src_segment = peer
          dst_segment = rank
          bid = i % blocks_per_chunk_per_rank

          # TODO(houqi.1993) symm_at calls ld.const.b64. maybe we can put symm_at in shared memory
          out_ptr = dl.symm_at(reduced_topk_this_chunk_ptr, peer)

          m_bid = bid // n_blocks_per_chunk
          n_bid = bid % n_blocks_per_chunk
          offs_m = m_bid * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
          mask_m = offs_m < ntokens_per_rank
          offs_n = n_bid * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
          mask_n = offs_n < N_per_chunk
          mask = mask_m[:, None] & mask_n[None, :]
          offs_in = offs_m[:, None] * stride_m * TOPK + offs_n[None, :] * stride_n
          offs_out = offs_m[:, None] * stride_m + offs_n[None, :] * stride_n

          input_ptrs = input_this_chunk_ptr + src_segment * ntokens_per_rank * TOPK * stride_m + offs_in
          output_ptrs = out_ptr + dst_segment * ntokens_per_rank * stride_m + offs_out

          reduced_topk = tl.load(input_ptrs, mask=mask)
          for j in range(1, TOPK):
              reduced_topk += tl.load(input_ptrs + j * stride_m, mask=mask)

          tl.store(output_ptrs, reduced_topk, mask=mask)

  barrier_on_this_grid(grid_barrier_ptr, True)
  if pid == 0:
      barrier_all_intra_node_atomic_cas_block(rank, rank, num_ranks, symm_barrier_ptr)
}

/-- Typed call signature for the `rid == 0` (no-bias) specialization of
`reduce_topk_non_tma_kernel` (`moe_utils.py:396-409`, called with `bias_ptr = 0` at
`moe_reduce_rs.py:691-702`). Payload pointers carry the FP16 element type of the pinned
FP16 path; `bias_ptr` is omitted because the `rid == 0` caller passes literal `0`.
Line numbers refer to the upstream Triton-distributed pin `7908e4e` (3 lower than the
vendored files with their 3-line header). -/
def reduceTopkNoBiasSig : CallSignature where
  pointers := [("input_ptr", .fp16), ("output_ptr", .fp16)]
  scalars := [("M", .integer), ("N", .integer), ("stride_m", .integer), ("stride_n", .integer)]
  constexpr := ["TOPK", "BLOCK_SIZE_M", "BLOCK_SIZE_N"]

/-- Typed call signature for the `rid != 0` (with-bias) specialization of
`reduce_topk_non_tma_kernel` (`moe_utils.py:396-409`, called with non-null `bias_ptr` at
`moe_reduce_rs.py:707-718`). Payload pointers carry the FP16 element type of the pinned
FP16 path. Line numbers refer to the upstream Triton-distributed pin `7908e4e` (3 lower
than the vendored files with their 3-line header). -/
def reduceTopkBiasSig : CallSignature where
  pointers := [("input_ptr", .fp16), ("bias_ptr", .fp16), ("output_ptr", .fp16)]
  scalars := [("M", .integer), ("N", .integer), ("stride_m", .integer), ("stride_n", .integer)]
  constexpr := ["TOPK", "BLOCK_SIZE_M", "BLOCK_SIZE_N"]

/-- `reduce_topk_non_tma_kernel` (`moe_utils.py:396-435`) specialized for the ring
consumer's `rid == 0` call (`moe_reduce_rs.py:691-702`), where `bias_ptr = 0` omits the
`if bias_ptr:` branch (`moe_utils.py:431-433`). `check_sources.py` AST-compares this
body and `reduceTopkNoBiasSig` against the pinned `moe_utils.py`. Line numbers refer to
the upstream Triton-distributed pin `7908e4e` (3 lower than the vendored files with their
3-line header). -/
def reduceTopkNoBiasBody
    (input_ptr output_ptr : RegionName)
    (TOPK BLOCK_SIZE_M BLOCK_SIZE_N : Nat) : Body :=
  let k : ComputeKernel :=
    with_triton_signature reduceTopkNoBiasSig in triton {
  pid = tl.program_id(axis=0)
  npid = tl.num_programs(axis=0)
  nblocks_n = tl.cdiv(N, BLOCK_SIZE_N)
  nblocks_m = tl.cdiv(M, BLOCK_SIZE_M)
  nblocks = nblocks_m * nblocks_n
  for n in range(pid, nblocks, npid):
      pid_m = n // nblocks_n
      pid_n = n % nblocks_n
      offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
      mask_m = offs_m < M
      offs_n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
      mask_n = offs_n < N
      offs_in = offs_m[:, None] * stride_m * TOPK + offs_n[None, :] * stride_n
      offs_out = offs_m[:, None] * stride_m + offs_n[None, :] * stride_n
      inptrs = input_ptr + offs_in
      mask = mask_m[:, None] & mask_n[None, :]
      reduced_topk = tl.load(inptrs, mask=mask)
      for i in range(1, TOPK):
          val = tl.load(inptrs + i * stride_m, mask=mask)
          reduced_topk += val

      tl.store(output_ptr + offs_out, reduced_topk, mask=mask)
}
  Body.ofKernel ((k.toAlgorithm?).toOption.getD ⟨[], [], []⟩)

/-- `reduce_topk_non_tma_kernel` (`moe_utils.py:396-435`) specialized for the ring
consumer's `rid != 0` call (`moe_reduce_rs.py:707-718`), where `bias_ptr` is non-null
(`reduced_topk_this_chunk_ptr + offs_m_by_segment`), keeping the `if bias_ptr:` body
(`moe_utils.py:432-433`) unconditionally. `check_sources.py` AST-compares this body and
`reduceTopkBiasSig` against the pinned `moe_utils.py`. Line numbers refer to the upstream
Triton-distributed pin `7908e4e` (3 lower than the vendored files with their 3-line
header). -/
def reduceTopkBiasBody
    (input_ptr bias_ptr output_ptr : RegionName)
    (TOPK BLOCK_SIZE_M BLOCK_SIZE_N : Nat) : Body :=
  let k : ComputeKernel :=
    with_triton_signature reduceTopkBiasSig in triton {
  pid = tl.program_id(axis=0)
  npid = tl.num_programs(axis=0)
  nblocks_n = tl.cdiv(N, BLOCK_SIZE_N)
  nblocks_m = tl.cdiv(M, BLOCK_SIZE_M)
  nblocks = nblocks_m * nblocks_n
  for n in range(pid, nblocks, npid):
      pid_m = n // nblocks_n
      pid_n = n % nblocks_n
      offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
      mask_m = offs_m < M
      offs_n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
      mask_n = offs_n < N
      offs_in = offs_m[:, None] * stride_m * TOPK + offs_n[None, :] * stride_n
      offs_out = offs_m[:, None] * stride_m + offs_n[None, :] * stride_n
      inptrs = input_ptr + offs_in
      mask = mask_m[:, None] & mask_n[None, :]
      reduced_topk = tl.load(inptrs, mask=mask)
      for i in range(1, TOPK):
          val = tl.load(inptrs + i * stride_m, mask=mask)
          reduced_topk += val

      bias = tl.load(bias_ptr + offs_out, mask=mask)
      reduced_topk += bias

      tl.store(output_ptr + offs_out, reduced_topk, mask=mask)
}
  Body.ofKernel ((k.toAlgorithm?).toOption.getD ⟨[], [], []⟩)

end VeriTile.Bench.MoeReduceRS
