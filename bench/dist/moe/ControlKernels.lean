-- Source: ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a python/triton_dist/kernels/nvidia/moe_reduce_rs.py:168-246,250-327,331-397,401-468; ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a python/triton_dist/kernels/nvidia/allgather_group_gemm.py:545-618,622-682,775-841
-- Licence: MIT
-- Changes: transcribed to Lean, full function bodies inside Lean quotations, with explicit invocation profiles.
import VeriTile.Dist.Frontend.TritonDist.Segments
import VeriTile.Dist.Frontend.TritonExt.MoeControls
import VeriTile.Dist.Frontend.TritonExt.Range
import VeriTile.Dist.Frontend.TritonExt.Constexpr
import VeriTile.Triton.DSL.PythonTensorTuples

/-! Complete FP16 specializations of the four D4 and three D6 source kernels using
a loaded tile count, an int8 dtype guard or a top-level early return. D4 takes
the caller's address map so its optional scaling load tests the actual word
for the same region received by the load. -/

namespace VeriTile.Bench.MoE
open VeriTile.Triton VeriTile.Dist.Frontend.TritonDist
open VeriTile.Dist.Frontend.TritonExt.MoeControls VeriTile.Dist.Frontend.TritonExt.MoeDType
open VeriTile.Dist.Frontend.TritonExt.SourceHelpers VeriTile.Dist.Frontend.TritonExt.Range
open VeriTile.Dist.Frontend.TritonExt.Constexpr
open scoped VeriTile.Dist.Frontend.TritonDist

private def payloadType : SourceDType := .fp16

namespace D4

namespace moe_gather_rs_grouped_gemm_kernel

private def profile : CallSignature where
  pointers := [
    ("A_ptr", payloadType), ("B_ptr", payloadType), ("C_ptr", payloadType),
    ("A_scale_ptr", payloadType), ("gather_index_ptr", .i32), ("expert_index_ptr", .i32),
    ("M_ptr", .i32), ("counter_ptr", .i32), ("barrier_ptr", .i32)]
  scalars := [
    ("N", .i32), ("K", .i32), ("E", .i32),
    ("stride_am", .i32), ("stride_ak", .i32), ("stride_be", .i32),
    ("stride_bk", .i32), ("stride_bn", .i32), ("stride_cm", .i32),
    ("stride_cn", .i32)]
  constexpr := ["TOPK", "BLOCK_SIZE_M", "BLOCK_SIZE_N", "BLOCK_SIZE_K", "GROUP_SIZE_N"]

private def TOPK : Nat := 2
private def BLOCK_SIZE_M : Nat := 64
private def BLOCK_SIZE_N : Nat := 128
private def BLOCK_SIZE_K : Nat := 64
private def GROUP_SIZE_N : Nat := 4

-- The early return depends on M loaded from device memory. Keep this D4
-- producer as ordinary source IR; its final counter publication has no closing barrier.
set_option tritonDist.inferImplicitRegions false in
def kernel
    (A_ptr B_ptr C_ptr A_scale_ptr gather_index_ptr
     expert_index_ptr M_ptr counter_ptr barrier_ptr : RegionName)
    (N K _E stride_am stride_ak stride_be stride_bk stride_bn stride_cm stride_cn : Int)
    (addressOf : RegionName → UInt64)
    : Body :=
  with_moe_controls pointer_words [A_scale_ptr] from addressOf in with_local_jit_helpers in
  with_triton_call profile call_args [
    N := N, K := K, E := _E, stride_am := stride_am,
    stride_ak := stride_ak, stride_be := stride_be, stride_bk := stride_bk, stride_bn := stride_bn,
    stride_cm := stride_cm, stride_cn := stride_cn] in triton {
    pid = tl.program_id(axis=0)
    M = tl.load(M_ptr)

    num_block_m = tl.cdiv(M, BLOCK_SIZE_M)
    thread_idx = tid(0)
    num_block_n = tl.cdiv(N, BLOCK_SIZE_N)
    if pid >= num_block_m * num_block_n:
        return

    pid_m, pid_n, group_id = swizzle_2d_by_group_n(pid, num_block_m, num_block_n, GROUP_SIZE_N)
    tiles_n_this_group = min(GROUP_SIZE_N, num_block_n - group_id * GROUP_SIZE_N)

    offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_gather_a = tl.load(gather_index_ptr + offs_m)
    token_mask = offs_gather_a < M

    offs_k = tl.arange(0, BLOCK_SIZE_K)
    a_ptrs = A_ptr + offs_gather_a[:, None] * stride_am + offs_k[None, :] * stride_ak

    offs_bn = (pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)) % N
    offs_be = tl.load(expert_index_ptr + pid_m)
    b_ptrs = B_ptr + offs_be * stride_be + offs_k[:, None] * stride_bk + offs_bn[None, :] * stride_bn

    if A_ptr.dtype.element_ty == tl.int8:
        accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.int32)
        tl.static_assert(False, "int8 is not supported in this kernel, please use float16 or bfloat16")
    else:
        accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)

    for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
        a = tl.load(a_ptrs, mask=token_mask[:, None] & (offs_k[None, :] < K - k * BLOCK_SIZE_K))
        b = tl.load(b_ptrs, mask=(offs_k[:, None] < K - k * BLOCK_SIZE_K))

        accumulator += tl.dot(a, b)
        a_ptrs += BLOCK_SIZE_K * stride_ak
        b_ptrs += BLOCK_SIZE_K * stride_bk

    offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    c_ptrs = C_ptr + offs_gather_a[:, None] * stride_cm + offs_cn[None, :] * stride_cn
    c_mask = token_mask[:, None] & (offs_cn[None, :] < N)

    if A_scale_ptr:
        accumulator = accumulator * tl.load(A_scale_ptr + offs_gather_a[:, None], mask=token_mask[:, None])
    accumulator = accumulator.to(A_ptr.dtype.element_ty)
    tl.store(c_ptrs, accumulator, mask=c_mask)

    thread_idx = tid(axis=0)
    __syncthreads()
    if thread_idx == 0:
        count = atomic_add(counter_ptr + group_id, 1, semantic="release", scope="gpu")
        if count == num_block_m * tiles_n_this_group - 1:
            st(barrier_ptr + group_id, 1, semantic="release", scope="gpu")
            tl.store(counter_ptr + group_id, 0)  # reset counter
}

end moe_gather_rs_grouped_gemm_kernel

namespace moe_gather_rs_grouped_gemm_persistent_kernel

private def profile : CallSignature where
  pointers := [
    ("A_ptr", payloadType), ("B_ptr", payloadType), ("C_ptr", payloadType),
    ("A_scale_ptr", payloadType), ("gather_index_ptr", .i32), ("expert_index_ptr", .i32),
    ("M_ptr", .i32), ("counter_ptr", .i32), ("barrier_ptr", .i32)]
  scalars := [
    ("N", .i32), ("K", .i32), ("E", .i32),
    ("stride_am", .i32), ("stride_ak", .i32), ("stride_be", .i32),
    ("stride_bk", .i32), ("stride_bn", .i32), ("stride_cm", .i32),
    ("stride_cn", .i32)]
  constexpr := ["TOPK", "BLOCK_SIZE_M", "BLOCK_SIZE_N", "BLOCK_SIZE_K", "GROUP_SIZE_N", "NUM_SMS"]

private def TOPK : Nat := 2
private def BLOCK_SIZE_M : Nat := 128
private def BLOCK_SIZE_N : Nat := 128
private def BLOCK_SIZE_K : Nat := 64
private def GROUP_SIZE_N : Nat := 4
private def NUM_SMS : Nat := 64

-- A14 exception E5 (owner decision list ec, 2026-12-07; E1's conditions): the
-- persistent loop body ends in `if tid(0) == 0:` without a closing barrier.
-- Retained in ordinary source IR solely for `counterCut` in `Producer.lean`;
-- `scripts/check_implicit_region_exceptions.py` checks nothing else references it.
set_option tritonDist.inferImplicitRegions false in
def kernel
    (A_ptr B_ptr C_ptr A_scale_ptr gather_index_ptr
     expert_index_ptr M_ptr counter_ptr barrier_ptr : RegionName)
    (N K _E stride_am stride_ak stride_be stride_bk stride_bn stride_cm stride_cn : Int)
    (addressOf : RegionName → UInt64)
    : Body :=
  with_moe_controls pointer_words [A_scale_ptr] from addressOf in with_local_jit_helpers in
  with_triton_call profile call_args [
    N := N, K := K, E := _E, stride_am := stride_am,
    stride_ak := stride_ak, stride_be := stride_be, stride_bk := stride_bk, stride_bn := stride_bn,
    stride_cm := stride_cm, stride_cn := stride_cn] in triton {
    sm_id = tl.program_id(axis=0)
    M = tl.load(M_ptr)

    num_block_m = tl.cdiv(M, BLOCK_SIZE_M)
    num_block_n = tl.cdiv(N, BLOCK_SIZE_N)
    total_blocks = num_block_m * num_block_n
    for pid in range(sm_id, total_blocks, NUM_SMS):
        pid_m, pid_n, group_id = swizzle_2d_by_group_n(pid, num_block_m, num_block_n, GROUP_SIZE_N)
        tiles_n_this_group = min(GROUP_SIZE_N, num_block_n - group_id * GROUP_SIZE_N)

        offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
        offs_gather_a = tl.load(gather_index_ptr + offs_m, mask=offs_m < M, other=0)
        token_mask = offs_gather_a < M

        offs_be = tl.load(expert_index_ptr + pid_m)

        accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
        for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
            offs_k = k * BLOCK_SIZE_K + tl.arange(0, BLOCK_SIZE_K)
            a_ptrs = A_ptr + offs_gather_a[:, None] * stride_am + offs_k[None, :] * stride_ak

            offs_bn = (pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N))
            b_ptrs = B_ptr + offs_be * stride_be + offs_k[:, None] * stride_bk + offs_bn[None, :] * stride_bn

            k_mask = (offs_k < K)
            a_mask = token_mask[:, None] & k_mask[None, :]
            b_mask = k_mask[:, None]

            a = tl.load(a_ptrs, mask=a_mask, other=0.0)
            b = tl.load(b_ptrs, mask=b_mask, other=0.0)

            accumulator += tl.dot(a, b)

        if A_scale_ptr:
            scale = tl.load(A_scale_ptr + offs_gather_a[:, None], mask=token_mask[:, None], other=0.0)
            accumulator = accumulator * scale

        accumulator = accumulator.to(A_ptr.dtype.element_ty)

        offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
        c_ptrs = C_ptr + offs_gather_a[:, None] * stride_cm + offs_cn[None, :] * stride_cn
        c_mask = token_mask[:, None] & (offs_cn[None, :] < N)
        tl.store(c_ptrs, accumulator, mask=c_mask)

        __syncthreads()
        if tid(0) == 0:
            count = atomic_add(counter_ptr + group_id, 1, semantic="release", scope="gpu")
            if count == num_block_m * tiles_n_this_group - 1:
                st(barrier_ptr + group_id, 1, semantic="release", scope="sys")
                tl.store(counter_ptr + group_id, 0)
}

end moe_gather_rs_grouped_gemm_persistent_kernel

namespace moe_grouped_gemm_kernel

private def profile : CallSignature where
  pointers := [
    ("A_ptr", payloadType), ("B_ptr", payloadType), ("C_ptr", payloadType),
    ("A_scale_ptr", payloadType), ("gather_index_ptr", .i32), ("expert_index_ptr", .i32),
    ("M_ptr", .i32)]
  scalars := [
    ("N", .i32), ("K", .i32), ("E", .i32),
    ("stride_am", .i32), ("stride_ak", .i32), ("stride_be", .i32),
    ("stride_bk", .i32), ("stride_bn", .i32), ("stride_cm", .i32),
    ("stride_cn", .i32)]
  constexpr := ["TOPK", "BLOCK_SIZE_M", "BLOCK_SIZE_N", "BLOCK_SIZE_K", "GROUP_SIZE_N"]

private def TOPK : Nat := 2
private def BLOCK_SIZE_M : Nat := 64
private def BLOCK_SIZE_N : Nat := 128
private def BLOCK_SIZE_K : Nat := 64
private def GROUP_SIZE_N : Nat := 4

def kernel
    (A_ptr B_ptr C_ptr A_scale_ptr gather_index_ptr
     expert_index_ptr M_ptr : RegionName)
    (N K _E stride_am stride_ak stride_be stride_bk stride_bn stride_cm stride_cn : Int)
    (addressOf : RegionName → UInt64)
    : ComputeKernel :=
  with_moe_controls pointer_words [A_scale_ptr] from addressOf in with_local_jit_helpers in
  with_triton_call profile call_args [
    N := N, K := K, E := _E, stride_am := stride_am,
    stride_ak := stride_ak, stride_be := stride_be, stride_bk := stride_bk, stride_bn := stride_bn,
    stride_cm := stride_cm, stride_cn := stride_cn] in triton {
    pid = tl.program_id(axis=0)
    M = tl.load(M_ptr)

    num_block_m = tl.cdiv(M, BLOCK_SIZE_M)
    num_block_n = tl.cdiv(N, BLOCK_SIZE_N)
    if pid >= num_block_m * num_block_n:
        return

    pid_m, pid_n, group_id = swizzle_2d_by_group_n(pid, num_block_m, num_block_n, GROUP_SIZE_N)

    offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_gather_a = tl.load(gather_index_ptr + offs_m)
    token_mask = offs_gather_a < M

    offs_k = tl.arange(0, BLOCK_SIZE_K)
    a_ptrs = A_ptr + offs_gather_a[:, None] * stride_am + offs_k[None, :] * stride_ak

    offs_bn = (pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)) % N
    offs_be = tl.load(expert_index_ptr + pid_m)
    b_ptrs = B_ptr + offs_be * stride_be + offs_k[:, None] * stride_bk + offs_bn[None, :] * stride_bn

    if A_ptr.dtype.element_ty == tl.int8:
        accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.int32)
        tl.static_assert(False, "int8 is not supported in this kernel, please use float16 or bfloat16")
    else:
        accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)

    for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
        a = tl.load(a_ptrs, mask=token_mask[:, None] & (offs_k[None, :] < K - k * BLOCK_SIZE_K))
        b = tl.load(b_ptrs, mask=(offs_k[:, None] < K - k * BLOCK_SIZE_K))

        accumulator += tl.dot(a, b)
        a_ptrs += BLOCK_SIZE_K * stride_ak
        b_ptrs += BLOCK_SIZE_K * stride_bk

    offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    c_ptrs = C_ptr + offs_gather_a[:, None] * stride_cm + offs_cn[None, :] * stride_cn
    c_mask = token_mask[:, None] & (offs_cn[None, :] < N)

    if A_scale_ptr:
        accumulator = accumulator * tl.load(A_scale_ptr + offs_gather_a[:, None], mask=token_mask[:, None])
    accumulator = accumulator.to(A_ptr.dtype.element_ty)
    tl.store(c_ptrs, accumulator, mask=c_mask)
}

end moe_grouped_gemm_kernel

namespace moe_grouped_gemm_persistent_kernel

private def profile : CallSignature where
  pointers := [
    ("A_ptr", payloadType), ("B_ptr", payloadType), ("C_ptr", payloadType),
    ("A_scale_ptr", payloadType), ("gather_index_ptr", .i32), ("expert_index_ptr", .i32),
    ("M_ptr", .i32)]
  scalars := [
    ("N", .i32), ("K", .i32), ("E", .i32),
    ("stride_am", .i32), ("stride_ak", .i32), ("stride_be", .i32),
    ("stride_bk", .i32), ("stride_bn", .i32), ("stride_cm", .i32),
    ("stride_cn", .i32)]
  constexpr := ["TOPK", "BLOCK_SIZE_M", "BLOCK_SIZE_N", "BLOCK_SIZE_K", "GROUP_SIZE_N", "NUM_SMS"]

private def TOPK : Nat := 2
private def BLOCK_SIZE_M : Nat := 128
private def BLOCK_SIZE_N : Nat := 128
private def BLOCK_SIZE_K : Nat := 64
private def GROUP_SIZE_N : Nat := 4
private def NUM_SMS : Nat := 64

def kernel
    (A_ptr B_ptr C_ptr A_scale_ptr gather_index_ptr
     expert_index_ptr M_ptr : RegionName)
    (N K _E stride_am stride_ak stride_be stride_bk stride_bn stride_cm stride_cn : Int)
    (addressOf : RegionName → UInt64)
    : ComputeKernel :=
  with_moe_controls pointer_words [A_scale_ptr] from addressOf in with_local_jit_helpers in
  with_triton_call profile call_args [
    N := N, K := K, E := _E, stride_am := stride_am,
    stride_ak := stride_ak, stride_be := stride_be, stride_bk := stride_bk, stride_bn := stride_bn,
    stride_cm := stride_cm, stride_cn := stride_cn] in triton {
    sm_id = tl.program_id(axis=0)
    M = tl.load(M_ptr)

    num_block_m = tl.cdiv(M, BLOCK_SIZE_M)
    num_block_n = tl.cdiv(N, BLOCK_SIZE_N)
    total_blocks = num_block_m * num_block_n
    for pid in range(sm_id, total_blocks, NUM_SMS):
        pid_m, pid_n, group_id = swizzle_2d_by_group_n(pid, num_block_m, num_block_n, GROUP_SIZE_N)

        offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
        offs_gather_a = tl.load(gather_index_ptr + offs_m, mask=offs_m < M, other=0)
        token_mask = offs_gather_a < M

        offs_be = tl.load(expert_index_ptr + pid_m)

        accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
        for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
            offs_k = k * BLOCK_SIZE_K + tl.arange(0, BLOCK_SIZE_K)
            a_ptrs = A_ptr + offs_gather_a[:, None] * stride_am + offs_k[None, :] * stride_ak

            offs_bn = (pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N))
            b_ptrs = B_ptr + offs_be * stride_be + offs_k[:, None] * stride_bk + offs_bn[None, :] * stride_bn

            k_mask = (offs_k < K)
            a_mask = token_mask[:, None] & k_mask[None, :]
            b_mask = k_mask[:, None]

            a = tl.load(a_ptrs, mask=a_mask, other=0.0)
            b = tl.load(b_ptrs, mask=b_mask, other=0.0)

            accumulator += tl.dot(a, b)

        if A_scale_ptr:
            scale = tl.load(A_scale_ptr + offs_gather_a[:, None], mask=token_mask[:, None], other=0.0)
            accumulator = accumulator * scale

        accumulator = accumulator.to(A_ptr.dtype.element_ty)

        offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
        c_ptrs = C_ptr + offs_gather_a[:, None] * stride_cm + offs_cn[None, :] * stride_cn
        c_mask = token_mask[:, None] & (offs_cn[None, :] < N)
        tl.store(c_ptrs, accumulator, mask=c_mask)
}

end moe_grouped_gemm_persistent_kernel

end D4

namespace D6

namespace kernel_consumer_m_parallel_scatter_group_gemm

private def profile : CallSignature where
  pointers := [
    ("a_ptr", payloadType), ("b_ptr", payloadType), ("c_ptr", payloadType),
    ("block_barrier_ptr", .i64), ("sorted_token_ids_ptr", .i32), ("expert_ids_ptr", .i32),
    ("tiled_m_ptr", .i32), ("segment_start_ptr", .i32), ("segment_end_ptr", .i32),
    ("ntiles_pad_ptr", .i32)]
  scalars := [
    ("M", .i32), ("N", .i32), ("K", .i32),
    ("stride_am", .i32), ("stride_ak", .i32), ("stride_be", .i32),
    ("stride_bk", .i32), ("stride_bn", .i32), ("stride_cm", .i32),
    ("stride_cn", .i32)]
  constexpr := ["BLOCK_SIZE_M", "BLOCK_SIZE_N", "BLOCK_SIZE_K", "GROUP_SIZE_M", "TOP_K"]

private def BLOCK_SIZE_M : Nat := 128
private def BLOCK_SIZE_N : Nat := 256
private def BLOCK_SIZE_K : Nat := 64
private def GROUP_SIZE_M : Nat := 8
private def TOP_K : Nat := 2

def kernel
    (a_ptr b_ptr c_ptr block_barrier_ptr sorted_token_ids_ptr
     expert_ids_ptr tiled_m_ptr segment_start_ptr segment_end_ptr ntiles_pad_ptr : RegionName)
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
    segment_start = tl.load(segment_start_ptr + pid_m)
    segment_end = tl.load(segment_end_ptr + pid_m)
    __syncthreads()

    b_ptrs = (b_ptr + offs_be * stride_be + offs_k[:, None] * stride_bk + offs_bn[None, :] * stride_bn)

    token = dl.wait(block_barrier_ptr + segment_start, segment_end - segment_start + 1, "gpu", "acquire")
    __syncthreads()
    a_ptrs = dl.consume_token(a_ptrs, token)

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

end kernel_consumer_m_parallel_scatter_group_gemm

namespace moe_grouped_gemm_kernel

private def profile : CallSignature where
  pointers := [
    ("a_ptr", payloadType), ("b_ptr", payloadType), ("c_ptr", payloadType),
    ("sorted_token_ids_ptr", .i32), ("expert_ids_ptr", .i32), ("tiled_m_ptr", .i32),
    ("ntiles_pad_ptr", .i32)]
  scalars := [
    ("M", .i32), ("N", .i32), ("K", .i32),
    ("stride_am", .i32), ("stride_ak", .i32), ("stride_be", .i32),
    ("stride_bk", .i32), ("stride_bn", .i32), ("stride_cm", .i32),
    ("stride_cn", .i32)]
  constexpr := ["BLOCK_SIZE_M", "BLOCK_SIZE_N", "BLOCK_SIZE_K", "GROUP_SIZE_M", "TOP_K"]

private def BLOCK_SIZE_M : Nat := 128
private def BLOCK_SIZE_N : Nat := 256
private def BLOCK_SIZE_K : Nat := 64
private def GROUP_SIZE_M : Nat := 8
private def TOP_K : Nat := 2

def kernel
    (a_ptr b_ptr c_ptr sorted_token_ids_ptr expert_ids_ptr
     tiled_m_ptr ntiles_pad_ptr : RegionName)
    (M N K stride_am stride_ak stride_be stride_bk stride_bn stride_cm stride_cn : Int)
    : ComputeKernel :=
  with_moe_controls in with_local_jit_helpers in
  with_triton_call profile call_args [
    M := M, N := N, K := K, stride_am := stride_am,
    stride_ak := stride_ak, stride_be := stride_be, stride_bk := stride_bk, stride_bn := stride_bn,
    stride_cm := stride_cm, stride_cn := stride_cn] in triton {
    pid = tl.program_id(axis=0)
    ntiles_pad = tl.load(ntiles_pad_ptr)
    num_block_n = tl.cdiv(N, BLOCK_SIZE_N)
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

end moe_grouped_gemm_kernel

namespace moe_grouped_gemm_persistent_kernel

private def profile : CallSignature where
  pointers := [
    ("a_ptr", payloadType), ("b_ptr", payloadType), ("c_ptr", payloadType),
    ("sorted_token_ids_ptr", .i32), ("expert_ids_ptr", .i32), ("tiled_m_ptr", .i32),
    ("ntiles_pad_ptr", .i32)]
  scalars := [
    ("M", .i32), ("N", .i32), ("K", .i32),
    ("stride_am", .i32), ("stride_ak", .i32), ("stride_be", .i32),
    ("stride_bk", .i32), ("stride_bn", .i32), ("stride_cm", .i32),
    ("stride_cn", .i32)]
  constexpr := ["BLOCK_SIZE_M", "BLOCK_SIZE_N", "BLOCK_SIZE_K", "GROUP_SIZE_M", "TOP_K", "NUM_SMS"]

private def BLOCK_SIZE_M : Nat := 128
private def BLOCK_SIZE_N : Nat := 256
private def BLOCK_SIZE_K : Nat := 64
private def GROUP_SIZE_M : Nat := 8
private def TOP_K : Nat := 2
private def NUM_SMS : Nat := 64

def kernel
    (a_ptr b_ptr c_ptr sorted_token_ids_ptr expert_ids_ptr
     tiled_m_ptr ntiles_pad_ptr : RegionName)
    (M N K stride_am stride_ak stride_be stride_bk stride_bn stride_cm stride_cn : Int)
    : ComputeKernel :=
  with_moe_controls in with_local_jit_helpers in
  with_triton_call profile call_args [
    M := M, N := N, K := K, stride_am := stride_am,
    stride_ak := stride_ak, stride_be := stride_be, stride_bk := stride_bk, stride_bn := stride_bn,
    stride_cm := stride_cm, stride_cn := stride_cn] in triton {
    sm_id = tl.program_id(axis=0)
    num_pid_m = tl.load(ntiles_pad_ptr)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    tiles_m_per_sm = tl.cdiv(num_pid_m, NUM_SMS)
    m_start = sm_id * tiles_m_per_sm
    m_end = tl.minimum((sm_id + 1) * tiles_m_per_sm, num_pid_m)

    for pid_m in range(m_start, m_end):
        offs_be = tl.load(expert_ids_ptr + pid_m)

        b_ptrs_expert_base = b_ptr + offs_be * stride_be

        tiled_m = tl.load(tiled_m_ptr + pid_m)
        offs_token_id = tiled_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
        offs_token = tl.load(sorted_token_ids_ptr + offs_token_id)
        token_mask = (offs_token < M) & (offs_token >= 0)

        a_ptrs_base = a_ptr + (offs_token[:, None] // TOP_K * stride_am)

        for pid_n in range(0, num_pid_n):
            accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)

            offs_bn = (pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)) % N

            b_ptrs_base_with_n = b_ptrs_expert_base + offs_bn[None, :] * stride_bn

            for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
                offs_k = k * BLOCK_SIZE_K + tl.arange(0, BLOCK_SIZE_K)
                k_mask = offs_k < K

                a_ptrs = a_ptrs_base + offs_k[None, :] * stride_ak
                b_ptrs = b_ptrs_base_with_n + offs_k[:, None] * stride_bk

                a = tl.load(a_ptrs, mask=token_mask[:, None] & k_mask[None, :], other=0.0)
                b = tl.load(b_ptrs, mask=k_mask[:, None], other=0.0)

                accumulator = tl.dot(a, b, accumulator)

            offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
            c_ptrs = c_ptr + offs_token[:, None] * stride_cm + offs_cn[None, :] * stride_cn
            c_mask = token_mask[:, None] & (offs_cn[None, :] < N)
            tl.store(c_ptrs, accumulator.to(c_ptr.dtype.element_ty), mask=c_mask)
}

end moe_grouped_gemm_persistent_kernel

end D6

end VeriTile.Bench.MoE
