"""K-L.3. Complete FP32 row tiles with stride N, 0 < B <= N, and one CTA per row.

Project-authored counterparts of RowWiseSum and RowWiseMax. The [1, B]
fragment makes the reduction axis explicit. The final kernel is a refusal
control for B > 1. See REPORT.md for the exact-real interpretation.
"""
import tilelang
import tilelang.language as T


@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})
def row_wise_sum(X, M, N, B):
    X: T.Tensor([M, N], T.float32)
    Out = T.empty([M], T.float32)
    with T.Kernel(M, threads=1) as i:
        Row = T.alloc_fragment([1, B], T.float32)
        Acc = T.alloc_fragment([1], T.float32)
        for j in T.serial(B):
            Row[0, j] = X[i, j]
        T.reduce_sum(Row, Acc, dim=1, clear=True)
        Out[i] = Acc[0]
    return Out


@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})
def row_wise_sum_reversed(X, M, N, B):
    X: T.Tensor([M, N], T.float32)
    Out = T.empty([M], T.float32)
    with T.Kernel(M, threads=1) as i:
        Row = T.alloc_fragment([1, B], T.float32)
        Acc = T.alloc_fragment([1], T.float32)
        for j in T.serial(B):
            Row[0, j] = X[i, B - 1 - j]
        T.reduce_sum(Row, Acc, dim=1, clear=True)
        Out[i] = Acc[0]
    return Out


@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})
def row_wise_max(X, M, N, B):
    X: T.Tensor([M, N], T.float32)
    Out = T.empty([M], T.float32)
    with T.Kernel(M, threads=1) as i:
        Row = T.alloc_fragment([1, B], T.float32)
        Acc = T.alloc_fragment([1], T.float32)
        for j in T.serial(B):
            Row[0, j] = X[i, j]
        T.reduce_max(Row, Acc, dim=1, clear=True)
        result = Acc[0]
        Out[i] = result
    return Out


@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})
def row_wise_max_inlined(X, M, N, B):
    X: T.Tensor([M, N], T.float32)
    Out = T.empty([M], T.float32)
    with T.Kernel(M, threads=1) as i:
        Row = T.alloc_fragment([1, B], T.float32)
        Acc = T.alloc_fragment([1], T.float32)
        for j in T.serial(B):
            Row[0, j] = X[i, j]
        T.reduce_max(Row, Acc, dim=1, clear=True)
        Out[i] = Acc[0]
    return Out


@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})
def row_wise_sum_wrong_axis(X, M, N, B):
    X: T.Tensor([M, N], T.float32)
    Out = T.empty([M], T.float32)
    with T.Kernel(M, threads=1) as i:
        Row = T.alloc_fragment([1, B], T.float32)
        Acc = T.alloc_fragment([1], T.float32)
        for j in T.serial(B):
            Row[0, j] = X[i, j]
        T.reduce_sum(Row, Acc, dim=0, clear=True)
        Out[i] = Acc[0]
    return Out
