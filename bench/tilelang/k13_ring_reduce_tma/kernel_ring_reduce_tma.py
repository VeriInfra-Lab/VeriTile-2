import tilelang
import tilelang.language as T


@tilelang.jit(compile_once=True)
def kernel_ring_reduce_tma(
    M_per_rank, N, block_M, block_N, begin_idx, num_splits, threads, persistent=False, dtype=T.float16, accum_dtype=T.float32
):
    @T.prim_func
    def _kernel_ring_reduce_tma(
        C: T.Tensor((M_per_rank * num_splits, N), dtype),
        output: T.Tensor((M_per_rank, N), dtype),
    ):
        with T.Kernel(T.ceildiv(M_per_rank, block_M), T.ceildiv(N, block_N), threads=threads) as (bx, by):
            data_shared = T.alloc_shared((block_M, block_N), dtype)
            init_shared = T.alloc_shared((block_M, block_N), dtype)
            data_local = T.alloc_fragment((block_M, block_N), dtype)
            accum = T.alloc_fragment((block_M, block_N), accum_dtype)

            cur_rank = (begin_idx + 1) % num_splits
            T.copy(C[cur_rank * M_per_rank + bx * block_M, by * block_N], init_shared)
            T.copy(init_shared, accum)
            for i in T.Pipelined(num_splits - 1, num_stages=0):
                cur_rank = (i + 1 + begin_idx + 1) % num_splits
                T.copy(C[cur_rank * M_per_rank + bx * block_M, by * block_N], data_shared)
                T.copy(data_shared, data_local)
                for i, j in T.Parallel(block_M, block_N):
                    accum[i, j] += data_local[i, j]
            T.copy(accum, output[bx * block_M, by * block_N])

    return _kernel_ring_reduce_tma
