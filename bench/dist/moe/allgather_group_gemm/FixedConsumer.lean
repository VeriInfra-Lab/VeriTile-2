-- Source: ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a python/triton_dist/kernels/nvidia/allgather_group_gemm.py:545-618
-- Licence: MIT
-- Changes: transcribed to Lean; the fixed consumer of allgather_group_gemm_fixed.py:532-599 (original without the range loads, the ready wait, its CTA barrier and consume_token), with the block sizes as parameters
import VeriTile.Dist.Frontend.TritonDist.Segments
import VeriTile.Dist.Frontend.TritonExt.MoeControls
import VeriTile.Dist.Frontend.TritonExt.Range
import VeriTile.Dist.Frontend.TritonExt.Constexpr
import VeriTile.Triton.DSL.PythonTensorTuples

/-! The complete fixed consumer `kernel_consumer_m_parallel_scatter_group_gemm`
(`allgather_group_gemm_fixed.py`, body 559–599), FP16 payload. `check_sources.py` compares the
quoted text with the fixed source line by line. -/

namespace VeriTile.Bench.MoeAGGroupGemm.Fixed
open VeriTile.Triton VeriTile.Dist.Frontend.TritonDist
open VeriTile.Dist.Frontend.TritonExt.MoeControls VeriTile.Dist.Frontend.TritonExt.MoeDType
open VeriTile.Dist.Frontend.TritonExt.SourceHelpers VeriTile.Dist.Frontend.TritonExt.Range
open VeriTile.Dist.Frontend.TritonExt.Constexpr
open scoped VeriTile.Dist.Frontend.TritonDist

/-- Launch signature of the fixed consumer (fixed listing 532–557). -/
def profile : CallSignature where
  pointers := [
    ("a_ptr", .fp16), ("b_ptr", .fp16), ("c_ptr", .fp16),
    ("block_barrier_ptr", .i64), ("sorted_token_ids_ptr", .i32), ("expert_ids_ptr", .i32),
    ("tiled_m_ptr", .i32), ("segment_start_ptr", .i32), ("segment_end_ptr", .i32),
    ("ntiles_pad_ptr", .i32)]
  scalars := [
    ("M", .i32), ("N", .i32), ("K", .i32),
    ("stride_am", .i32), ("stride_ak", .i32), ("stride_be", .i32),
    ("stride_bk", .i32), ("stride_bn", .i32), ("stride_cm", .i32),
    ("stride_cn", .i32)]
  constexpr := ["BLOCK_SIZE_M", "BLOCK_SIZE_N", "BLOCK_SIZE_K", "GROUP_SIZE_M", "TOP_K"]

/-- The fixed consumer body. The ready pointer and the two range pointers stay in the
signature, as in the fixed launch ABI, and are not read. -/
def kernel
    (a_ptr b_ptr c_ptr block_barrier_ptr sorted_token_ids_ptr
     expert_ids_ptr tiled_m_ptr segment_start_ptr segment_end_ptr ntiles_pad_ptr : RegionName)
    (BLOCK_SIZE_M BLOCK_SIZE_N BLOCK_SIZE_K GROUP_SIZE_M TOP_K : Nat)
    (M N K stride_am stride_ak stride_be stride_bk stride_bn stride_cm stride_cn : Int)
    : Body :=
  with_moe_controls in with_local_jit_helpers in
  with_triton_call profile call_args [
    M := M, N := N, K := K, stride_am := stride_am,
    stride_ak := stride_ak, stride_be := stride_be, stride_bk := stride_bk, stride_bn := stride_bn,
    stride_cm := stride_cm, stride_cn := stride_cn] in triton {
    pid = tl.program_id(axis=0)
    ntiles_pad = tl.load(ntiles_pad_ptr)
    num_block_n = tl.cdiv(N, BLOCK_SIZE_N)
    # num_block_m = tl.cdiv(M, BLOCK_SIZE_M)
    npid = tl.num_programs(axis=0)
    num_block_m = npid // num_block_n

    pid_m, pid_n = swizzle_2d(pid, num_block_m, num_block_n, GROUP_SIZE_M)

    if pid_m >= ntiles_pad:
        return

    tiled_m = tl.load(tiled_m_ptr + pid_m)
    offs_token_id = tiled_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_token = tl.load(sorted_token_ids_ptr + offs_token_id)
    token_mask = (offs_token < M) & (offs_token >= 0)

    offs_k = tl.arange(0, BLOCK_SIZE_K)
    a_ptrs = (a_ptr + offs_token[:, None] // TOP_K * stride_am + offs_k[None, :] * stride_ak)

    offs_bn = (pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)) % N
    offs_be = tl.load(expert_ids_ptr + pid_m)
    __syncthreads()

    b_ptrs = (b_ptr + offs_be * stride_be + offs_k[:, None] * stride_bk + offs_bn[None, :] * stride_bn)

    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
        a = tl.load(a_ptrs, mask=token_mask[:, None] & (offs_k[None, :] < K - k * BLOCK_SIZE_K))
        b = tl.load(b_ptrs, mask=(offs_k[:, None] < K - k * BLOCK_SIZE_K))

        accumulator += tl.dot(a, b)
        a_ptrs += BLOCK_SIZE_K * stride_ak
        b_ptrs += BLOCK_SIZE_K * stride_bk

    accumulator = accumulator.to(c_ptr.dtype.element_ty)

    offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    c_ptrs = (c_ptr + offs_token[:, None] * stride_cm + offs_cn[None, :] * stride_cn)
    c_mask = token_mask[:, None] & (offs_cn[None, :] < N)
    tl.store(c_ptrs, accumulator, mask=c_mask)
}

end VeriTile.Bench.MoeAGGroupGemm.Fixed
