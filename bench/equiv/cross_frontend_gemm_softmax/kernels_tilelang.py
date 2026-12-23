"""Full, aligned tiles for the two independent V3.6 pairs. Fast math disabled."""
import tilelang
import tilelang.language as T


@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})
def gemm(A, B, M, N, K, block_M, block_N, block_K, num_stages):
    A: T.Tensor([M, K], T.float16)
    B: T.Tensor([K, N], T.float16)
    C = T.empty([M, N], T.float16)
    with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=128) as (bx, by):
        A_shared = T.alloc_shared([block_M, block_K], T.float16)
        B_shared = T.alloc_shared([block_K, block_N], T.float16)
        C_local = T.alloc_fragment([block_M, block_N], T.float32)
        T.clear(C_local)
        for k in T.Pipelined(T.ceildiv(K, block_K), num_stages=num_stages):
            T.copy(A[by * block_M, k * block_K], A_shared)
            T.copy(B[k * block_K, bx * block_N], B_shared)
            T.gemm(A_shared, B_shared, C_local)
        T.copy(C_local, C[by * block_M, bx * block_N])
    return C


@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})
def stable_softmax(X, Scale, M, B):
    X: T.Tensor([M, B], T.bfloat16)
    Scale: T.Tensor([1], T.bfloat16)
    Y = T.empty([M, B], T.bfloat16)
    with T.Kernel(M, threads=128) as row:
        x_shared = T.alloc_shared([B], T.float32)
        s_shared = T.alloc_shared([1], T.float32)
        e_frag = T.alloc_fragment([B], T.float32)
        m_frag = T.alloc_fragment([1], T.float32)
        sum_frag = T.alloc_fragment([1], T.float32)
        T.copy(X[row, :], x_shared)
        T.copy(Scale[0:1], s_shared)
        T.reduce_max(x_shared, m_frag, dim=0, clear=True)
        m = m_frag[0]
        s_log2e = s_shared[0]
        for j in T.Parallel(B):
            e_frag[j] = T.exp2((x_shared[j] - m) * s_log2e)
        T.reduce_sum(e_frag, sum_frag, dim=0, clear=True)
        denom = sum_frag[0]
        for j in T.Parallel(B):
            Y[row, j] = e_frag[j] / denom
    return Y
