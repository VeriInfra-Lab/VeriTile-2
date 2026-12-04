-- Source: ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a tutorials/04-deepseek-infer-all2all.py:78-79,94-276,296-313
-- Licence: MIT
-- Changes: transcribed to Lean; ceil_div complete; all_to_all_kernel with its constexpr branches folded for the two default launches, repaired with two __syncthreads(), one before the first block put and one before the thread-0 release; calc_gather_index._kernel complete
import VeriTile.Dist.Frontend.TritonDist.Segments
import VeriTile.Dist.Frontend.TritonExt.Range
import VeriTile.Dist.Frontend.TritonExt.SourceHelpers
import VeriTile.Dist.Frontend.TritonExt.PointerOperands
import VeriTile.Meta.StatementAudit

/-! Typed quotations of T04 kernels that the current frontend elaborates: K5 and K7
verbatim, and K6's two folded default launches in their repaired form (see below).
`check_sources.py` derives each body from the pinned tutorial. The complete
bodies of all four device kernels, the verbatim folded K6 launches and their
frontend diagnostics are in `SourceCases.lean.in`; REPORT.md lists the
rejected forms by pinned line. -/
namespace VeriTile.Bench.T04
open VeriTile VeriTile.Triton VeriTile.Dist.Frontend.TritonDist
open VeriTile.Dist.Frontend.TritonExt.Range VeriTile.Dist.Frontend.TritonExt.SourceHelpers
open scoped VeriTile.Dist.Frontend.TritonDist
-- The folded launches keep MODE and ONLINE_QUANT_FP8 as ABI binders without reading them.
set_option linter.unusedVariables false

/-- K5, complete (T04:78–79). -/
def ceil_div : StatementJitFunction := triton_function (a, b) constexpr_args [] {
    return (a + b - 1) // b
}

/-- The helper that `with_local_jit_helpers` expands at K6's loop bound is this K5 body. -/
theorem ceil_div_is_local_helper : ceil_div = VeriTile.Dist.Frontend.TritonExt.SourceHelpers.ceilDiv := rfl

#axiomsClean ceil_div_is_local_helper

def a2aSignature : CallSignature where
  pointers := [("send_tensor", .bf16), ("data_src", .bf16), ("data_dst", .bf16), ("scale_src", .fp32),
    ("scale_dst", .fp32), ("splits_src", .i32), ("splits_dst", .i32), ("signal", .i64),
    ("send_splits_cumsum", .i32), ("recv_offset", .i32)]
  scalars := [("rank", .integer), ("call_count", .integer), ("act_pos", .integer)]
  constexpr := ["MODE", "ONLINE_QUANT_FP8", "FP8_GSIZE", "WORLD_SIZE", "HIDDEN", "MAX_M", "NUM_TOT_EXPERTS", "BM", "BN"]

/-! ## K6 proof target: the repaired variant

Decision list bm, option (B) (user, 2026-12-04): T04's two block-put exit sites,
dispatch and combine, are rejected source programs. "At the pinned
implementation this site is correct, but the documentation does not guarantee
it; the NVIDIA manual's form has one more `__syncthreads()`." The verbatim
folded launches are in `SourceCases.lean.in`. The definitions below are those
launches with exactly two added statements, each a CTA `__syncthreads()`:
- at the exit, between the fence (T04:261) and thread 0's release (T04:262–270),
  so that D8 orders every thread's put and fence before the signal (option (B));
- at the entry, between the copy loop (T04:223–229) and the first block put
  (T04:233), so that every thread's stores to the put's source precede the put,
  which the signed mapping of `putmem_nbi_block` does not join (option (b) of the
  put-entry question, user, 2026-12-04).
`check_sources.py` derives them from the pinned body. They are K6's proof target
(#156); they are not pinned source. -/

/-- Repaired K6 dispatch launch (`MODE=0`, `ONLINE_QUANT_FP8=False`), complete. One
`__syncthreads()` precedes the block put at T04:233 and one follows the fence at T04:261. -/
def all_to_all_dispatch_repaired (send_tensor data_src data_dst scale_src scale_dst splits_src splits_dst signal
    send_splits_cumsum recv_offset : RegionName)
    (MODE ONLINE_QUANT_FP8 FP8_GSIZE WORLD_SIZE HIDDEN MAX_M NUM_TOT_EXPERTS BM BN : Nat) : Body :=
  with_local_jit_helpers in with_triton_signature a2aSignature in triton {
    """
        All-to-All kernel for the Dispatch and Combine phases.

        - send_tensor: The tokens to be sent.
        - data/scale/splits_src/dst: The source and destination symmetric buffers for communication.
        - signal: signal buffer for communication.
        - send_splits_cumsum: Cumulative sum of the token splits (expert-level) for the current rank.
        - recv_offset: only used in combine mode, the base offset of the received tokens.
        - call_count: as the unique ID used for signal operation.
        - act_pos: The position of the active buffer (0 or 1) for double buffering.

        - MODE: Determines whether the operation is Dispatch (0) or Combine (1).
        - ONLINE_QUANT_FP8: A flag indicating whether FP8 quantization is used.
        - FP8_GSIZE: The group size for FP8 quantization.
        - WORLD_SIZE: number of EP ranks.
        - HIDDEN: The hidden size for each token.
        - MAX_M: The maximum number of tokens that can be processed per rank.
        - EXPERTS_PER_RANK: The number of experts handled by each rank.
        - NUM_TOT_EXPERTS: The total number of experts.
        - BM, BN: Block size used to copy data to send buffer
        """
    pid = tl.program_id(0)
    threadidx = tid(axis=0)
    NUM_GROUPS: tl.constexpr = HIDDEN // FP8_GSIZE
    EXPERTS_PER_RANK: tl.constexpr = NUM_TOT_EXPERTS // WORLD_SIZE
    exp_st = pid * EXPERTS_PER_RANK
    exp_ed = exp_st + EXPERTS_PER_RANK
    m_st = tl.load(send_splits_cumsum + exp_st)
    m_ed = tl.load(send_splits_cumsum + exp_ed)
    num_rows_cur_block = m_ed - m_st
    signal_ptr = signal + act_pos * WORLD_SIZE + rank
    split_src_ptr = splits_src + (exp_st + pid)
    split_dst_ptr = splits_dst + act_pos * (NUM_TOT_EXPERTS + WORLD_SIZE) + rank * (EXPERTS_PER_RANK + 1)
    off0 = exp_st + tl.arange(0, EXPERTS_PER_RANK)
    off1 = exp_st + tl.arange(0, EXPERTS_PER_RANK) + 1
    cumsum_sts = tl.load(send_splits_cumsum + off0)
    cumsum_eds = tl.load(send_splits_cumsum + off1)
    tl.store(split_src_ptr + tl.arange(0, EXPERTS_PER_RANK), cumsum_eds - cumsum_sts)
    tl.store(split_src_ptr + EXPERTS_PER_RANK, m_st)
    src_off = m_st
    dst_off = rank * MAX_M
    data_src_ptr = data_src + src_off * HIDDEN
    data_dst_ptr = data_dst + act_pos * WORLD_SIZE * MAX_M * HIDDEN + dst_off * HIDDEN
    scale_src_ptr = scale_src + src_off * NUM_GROUPS
    scale_dst_ptr = scale_dst + act_pos * WORLD_SIZE * MAX_M * NUM_GROUPS + dst_off * NUM_GROUPS
    off_m = tl.arange(0, BM)
    off_n = tl.arange(0, BN)
    send_tensor_ptrs = send_tensor + m_st * HIDDEN + off_m[:, None] * HIDDEN + off_n[None, :]
    data_src_ptrs = data_src_ptr + off_m[:, None] * HIDDEN + off_n[None, :]
    for i in tl.range(ceil_div(num_rows_cur_block, BM)):
        data_mask = (off_m[:, None] < num_rows_cur_block - i * BM) & (off_n[None, :] < HIDDEN)
        tl.store(data_src_ptrs, tl.load(send_tensor_ptrs, data_mask), data_mask)
        send_tensor_ptrs += BM * HIDDEN
        data_src_ptrs += BM * HIDDEN
    __syncthreads()
    libshmem_device.putmem_nbi_block(data_dst_ptr, data_src_ptr, num_rows_cur_block * HIDDEN * 2, pid)
    libshmem_device.putmem_nbi_block(split_dst_ptr, split_src_ptr, (EXPERTS_PER_RANK + 1) * 4, pid)
    libshmem_device.fence()
    __syncthreads()
    if threadidx == 0:
        libshmem_device.signal_op(signal_ptr, call_count, libshmem_device.NVSHMEM_SIGNAL_SET, pid)
        libshmem_device.signal_wait_until(signal + act_pos * WORLD_SIZE + pid, libshmem_device.NVSHMEM_CMP_EQ, call_count)
}

/-- Repaired K6 combine launch (`MODE=1`, `ONLINE_QUANT_FP8=False`), complete. One
`__syncthreads()` precedes the block put at T04:233 and one follows the fence at T04:261. -/
def all_to_all_combine_repaired (send_tensor data_src data_dst scale_src scale_dst splits_src splits_dst signal
    send_splits_cumsum recv_offset : RegionName)
    (MODE ONLINE_QUANT_FP8 FP8_GSIZE WORLD_SIZE HIDDEN MAX_M NUM_TOT_EXPERTS BM BN : Nat) : Body :=
  with_local_jit_helpers in with_triton_signature a2aSignature in triton {
    """
        All-to-All kernel for the Dispatch and Combine phases.

        - send_tensor: The tokens to be sent.
        - data/scale/splits_src/dst: The source and destination symmetric buffers for communication.
        - signal: signal buffer for communication.
        - send_splits_cumsum: Cumulative sum of the token splits (expert-level) for the current rank.
        - recv_offset: only used in combine mode, the base offset of the received tokens.
        - call_count: as the unique ID used for signal operation.
        - act_pos: The position of the active buffer (0 or 1) for double buffering.

        - MODE: Determines whether the operation is Dispatch (0) or Combine (1).
        - ONLINE_QUANT_FP8: A flag indicating whether FP8 quantization is used.
        - FP8_GSIZE: The group size for FP8 quantization.
        - WORLD_SIZE: number of EP ranks.
        - HIDDEN: The hidden size for each token.
        - MAX_M: The maximum number of tokens that can be processed per rank.
        - EXPERTS_PER_RANK: The number of experts handled by each rank.
        - NUM_TOT_EXPERTS: The total number of experts.
        - BM, BN: Block size used to copy data to send buffer
        """
    pid = tl.program_id(0)
    threadidx = tid(axis=0)
    NUM_GROUPS: tl.constexpr = HIDDEN // FP8_GSIZE
    EXPERTS_PER_RANK: tl.constexpr = NUM_TOT_EXPERTS // WORLD_SIZE
    exp_st = pid * EXPERTS_PER_RANK
    exp_ed = exp_st + EXPERTS_PER_RANK
    m_st = tl.load(send_splits_cumsum + exp_st)
    m_ed = tl.load(send_splits_cumsum + exp_ed)
    num_rows_cur_block = m_ed - m_st
    signal_ptr = signal + act_pos * WORLD_SIZE + rank
    src_off = pid * MAX_M
    dst_off = tl.load(recv_offset + pid)
    data_src_ptr = data_src + act_pos * WORLD_SIZE * MAX_M * HIDDEN + src_off * HIDDEN
    data_dst_ptr = data_dst + dst_off * HIDDEN
    scale_src_ptr = scale_src + act_pos * WORLD_SIZE * MAX_M * NUM_GROUPS + src_off * NUM_GROUPS
    scale_dst_ptr = scale_dst + dst_off * NUM_GROUPS
    off_m = tl.arange(0, BM)
    off_n = tl.arange(0, BN)
    send_tensor_ptrs = send_tensor + m_st * HIDDEN + off_m[:, None] * HIDDEN + off_n[None, :]
    data_src_ptrs = data_src_ptr + off_m[:, None] * HIDDEN + off_n[None, :]
    for i in tl.range(ceil_div(num_rows_cur_block, BM)):
        data_mask = (off_m[:, None] < num_rows_cur_block - i * BM) & (off_n[None, :] < HIDDEN)
        tl.store(data_src_ptrs, tl.load(send_tensor_ptrs, data_mask), data_mask)
        send_tensor_ptrs += BM * HIDDEN
        data_src_ptrs += BM * HIDDEN
    __syncthreads()
    libshmem_device.putmem_nbi_block(data_dst_ptr, data_src_ptr, num_rows_cur_block * HIDDEN * 2, pid)
    libshmem_device.fence()
    __syncthreads()
    if threadidx == 0:
        libshmem_device.signal_op(signal_ptr, call_count, libshmem_device.NVSHMEM_SIGNAL_SET, pid)
        libshmem_device.signal_wait_until(signal + act_pos * WORLD_SIZE + pid, libshmem_device.NVSHMEM_CMP_EQ, call_count)
}

def gatherSignature : CallSignature where
  pointers := [("scatter_index", .i32), ("gather_index", .i32)]
  scalars := [("ntokens", .integer), ("topk", .integer), ("row_start", .integer), ("row_end", .integer)]
  constexpr := ["BLOCK_SIZE"]

/-- K7 `calc_gather_index._kernel`, complete (T04:296–313). The store address at T04:311
subtracts `row_start` from a pointer (`PointerOperands`, #993). -/
def _kernel (scatter_index gather_index : RegionName) (BLOCK_SIZE : Nat) : ComputeKernel :=
  with_triton_signature gatherSignature in triton {
        pid = tl.program_id(axis=0)
        offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offset < ntokens * topk
        scatter_idx = tl.load(scatter_index + offset, mask=mask, other=-1)
        token_idx = offset // topk
        token_idx_mask = (scatter_idx >= row_start) & (scatter_idx < row_end)
        tl.store(gather_index + scatter_idx - row_start,
                 token_idx,
                 mask=token_idx_mask)
}

end VeriTile.Bench.T04
