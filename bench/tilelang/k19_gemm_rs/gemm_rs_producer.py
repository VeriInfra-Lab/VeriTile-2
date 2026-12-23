from __future__ import annotations

import tilelang
import tilelang.language as T


@tilelang.jit(compile_once=True)
def gemm_kernel(M, N, K, num_local_rank, block_M, block_N, block_K, threads, persistent=False, dtype=T.float16, accum_dtype=T.float32):
    M_per_rank = T.ceildiv(M, num_local_rank)
    GROUP_SIZE_M = 8

    def swizzle_2d(tile_id, num_pid_m, num_pid_n):
        num_pid_in_group = GROUP_SIZE_M * num_pid_n
        group_id = tile_id // num_pid_in_group
        first_pid_m = group_id * GROUP_SIZE_M
        group_size_m = T.min(num_pid_m - first_pid_m, GROUP_SIZE_M)
        pid_m = first_pid_m + (tile_id % group_size_m)
        pid_n = (tile_id % num_pid_in_group) // group_size_m
        return pid_m, pid_n

    @T.prim_func
    def main(
        A: T.Tensor((M, K // num_local_rank), dtype),
        B: T.Tensor((K // num_local_rank, N), dtype),
        scatter_signal_buf: T.Tensor((num_local_rank), T.uint32),
        counter_signal_buf: T.Tensor((num_local_rank), T.uint32),
        C: T.Tensor((M, N), dtype),
    ):
        with T.Kernel(T.ceildiv(M, block_M) * T.ceildiv(N, block_N), threads=threads) as (bid):
            local_rank = T.get_rank()
            A_shared = T.alloc_shared((block_M, block_K), dtype)
            B_shared = T.alloc_shared((block_K, block_N), dtype)
            C_shared = T.alloc_shared((block_M, block_N), dtype)
            C_local = T.alloc_fragment((block_M, block_N), accum_dtype)
            val = T.alloc_local((1,), T.uint32)

            num_pid_m = T.ceildiv(M, block_M)
            num_pid_n = T.ceildiv(N, block_N)

            pid_m_, pid_n = swizzle_2d(bid, num_pid_m, num_pid_n)
            pid_m_offset = (local_rank + 1) * M_per_rank // block_M
            pid_m = (pid_m_ + pid_m_offset) % num_pid_m

            tid = T.get_thread_binding(0)
            T.clear(C_local)
            for k in T.Pipelined(T.ceildiv(K // num_local_rank, block_K), num_stages=3):
                T.copy(A[pid_m * block_M, k * block_K], A_shared)
                T.copy(B[k * block_K, pid_n * block_N], B_shared)
                T.gemm(A_shared, B_shared, C_local)
            T.copy(C_local, C_shared)
            T.copy(C_shared, C[pid_m * block_M, pid_n * block_N])

            # inc barrier
            segment_start = pid_m * block_M // M_per_rank
            segment_end = (T.min((pid_m + 1) * block_M, M) - 1) // M_per_rank
            segment = segment_start + tid
            if segment <= segment_end:
                m_start = M_per_rank * segment
                m_end = M_per_rank * (segment + 1) - 1
                tiled_m_start = m_start // block_M
                tiled_m_end = m_end // block_M
                tiled_m_size = tiled_m_end - tiled_m_start + 1
                val[0] = T.atom_add(counter_signal_buf[segment], 1, scope="gpu", sem="release")
                if T.Cast(T.int32, val[0]) == num_pid_n * tiled_m_size - 1:
                    T.st(scatter_signal_buf[segment], 1, scope="gpu", sem="release")

    return main
