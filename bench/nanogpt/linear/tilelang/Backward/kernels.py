"""TileLang Linear backward kernels for nanoGPT (K-N.8, #205).

Reference implementation of nanoGPT `nn.Linear` backward matching the shared
specification `bench/nanogpt/linear/Spec.lean` (`Y = X @ W^T + bias`,
output-by-input weight layout `W : [N, K]`):
- `linear_bwd_dx`: `dX = dY @ W` (`[M, N] @ [N, K] -> [M, K]`), pipelined `ss`
  tiled GEMM with `transpose_A=False`, `transpose_B=False`, parametric in
  `(M, N, K, block_M, block_N, block_K, num_stages, dtype)`.
- `linear_bwd_dw`: `dW = dY^T @ X` (`[N, M] @ [M, K] -> [N, K]`), pipelined `ss`
  tiled GEMM with `transpose_A=True`, `transpose_B=False`, parametric in
  `(M, N, K, block_M, block_N, block_K, num_stages, dtype)`. Uses `ss` operands
  (`A_shared`, `B_shared`) because `supportConservative` rejects `rs` with
  `transpose_A=True`.
- `linear_bwd_db`: `dB[o] = sum_r dY[r, o]` (`[M, N] -> [N]`), tiled column
  reduction using `T.clear`, `T.Serial` over `M`-tiles, `T.copy` to shared
  memory, `T.reduce_sum(dY_shared, db_local, dim=0, clear=False)`, and epilogue
  `T.copy(db_local, dB[...])`.
- `linear_bwd_dx_wrong_trans`: required negative control kernel identical to
  `linear_bwd_dx` except flipping `transpose_B=True` on `T.gemm`.

All `@tilelang.jit` kernels disable fast math (`TL_ENABLE_FAST_MATH: False`).
No IEEE-754 rounding error bound or GPU execution is claimed here.
"""
from __future__ import annotations

import tilelang
import tilelang.language as T
import torch


@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})
def linear_bwd_dx(
    dY,
    W,
    M,
    N,
    K,
    block_M,
    block_N,
    block_K,
    num_stages,
    dtype=T.float16,
    accum_dtype=T.float32,
):
    dY: T.Tensor([M, N], dtype)
    W: T.Tensor([N, K], dtype)
    dX = T.empty([M, K], dtype)
    with T.Kernel(T.ceildiv(K, block_K), T.ceildiv(M, block_M), threads=128) as (bx, by):
        A_shared = T.alloc_shared([block_M, block_N], dtype)
        B_shared = T.alloc_shared([block_N, block_K], dtype)
        C_local = T.alloc_fragment([block_M, block_K], accum_dtype)
        T.clear(C_local)
        for ko in T.Pipelined(T.ceildiv(N, block_N), num_stages=num_stages):
            T.copy(dY[by * block_M : (by + 1) * block_M, ko * block_N : (ko + 1) * block_N], A_shared)
            T.copy(W[ko * block_N : (ko + 1) * block_N, bx * block_K : (bx + 1) * block_K], B_shared)
            T.gemm(A_shared, B_shared, C_local)
        T.copy(C_local, dX[by * block_M : (by + 1) * block_M, bx * block_K : (bx + 1) * block_K])
    return dX


@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})
def linear_bwd_dw(
    dY,
    X,
    M,
    N,
    K,
    block_M,
    block_N,
    block_K,
    num_stages,
    dtype=T.float16,
    accum_dtype=T.float32,
):
    dY: T.Tensor([M, N], dtype)
    X: T.Tensor([M, K], dtype)
    dW = T.empty([N, K], dtype)
    with T.Kernel(T.ceildiv(K, block_K), T.ceildiv(N, block_N), threads=128) as (bx, by):
        A_shared = T.alloc_shared([block_M, block_N], dtype)
        B_shared = T.alloc_shared([block_M, block_K], dtype)
        C_local = T.alloc_fragment([block_N, block_K], accum_dtype)
        T.clear(C_local)
        for km in T.Pipelined(T.ceildiv(M, block_M), num_stages=num_stages):
            T.copy(dY[km * block_M : (km + 1) * block_M, by * block_N : (by + 1) * block_N], A_shared)
            T.copy(X[km * block_M : (km + 1) * block_M, bx * block_K : (bx + 1) * block_K], B_shared)
            T.gemm(A_shared, B_shared, C_local, transpose_A=True)
        T.copy(C_local, dW[by * block_N : (by + 1) * block_N, bx * block_K : (bx + 1) * block_K])
    return dW


@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})
def linear_bwd_db(
    dY,
    M,
    N,
    block_M,
    block_N,
    dtype=T.float16,
    accum_dtype=T.float32,
):
    dY: T.Tensor([M, N], dtype)
    dB = T.empty([N], dtype)
    with T.Kernel(T.ceildiv(N, block_N), threads=128) as bx:
        dY_shared = T.alloc_shared([block_M, block_N], dtype)
        db_local = T.alloc_fragment([block_N], accum_dtype)
        T.clear(db_local)
        for km in T.Serial(T.ceildiv(M, block_M)):
            T.copy(dY[km * block_M : (km + 1) * block_M, bx * block_N : (bx + 1) * block_N], dY_shared)
            T.reduce_sum(dY_shared, db_local, dim=0, clear=False)
        T.copy(db_local, dB[bx * block_N : (bx + 1) * block_N])
    return dB


@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})
def linear_bwd_dx_wrong_trans(
    dY,
    W,
    M,
    N,
    K,
    block_M,
    block_N,
    block_K,
    num_stages,
    dtype=T.float16,
    accum_dtype=T.float32,
):
    dY: T.Tensor([M, N], dtype)
    W: T.Tensor([N, K], dtype)
    dX = T.empty([M, K], dtype)
    with T.Kernel(T.ceildiv(K, block_K), T.ceildiv(M, block_M), threads=128) as (bx, by):
        A_shared = T.alloc_shared([block_M, block_N], dtype)
        B_shared = T.alloc_shared([block_N, block_K], dtype)
        C_local = T.alloc_fragment([block_M, block_K], accum_dtype)
        T.clear(C_local)
        for ko in T.Pipelined(T.ceildiv(N, block_N), num_stages=num_stages):
            T.copy(dY[by * block_M : (by + 1) * block_M, ko * block_N : (ko + 1) * block_N], A_shared)
            T.copy(W[ko * block_N : (ko + 1) * block_N, bx * block_K : (bx + 1) * block_K], B_shared)
            T.gemm(A_shared, B_shared, C_local, transpose_B=True)
        T.copy(C_local, dX[by * block_M : (by + 1) * block_M, bx * block_K : (bx + 1) * block_K])
    return dX


_DTYPE_MAP = {
    torch.float16: T.float16,
    torch.bfloat16: T.bfloat16,
    torch.float32: T.float32,
}


def _check_tensor(
    t: torch.Tensor,
    dtype: torch.dtype,
    device: torch.device,
    name: str,
) -> None:
    if t.dtype != dtype or t.device != device or not t.is_contiguous():
        raise ValueError(f"{name} must be a contiguous {dtype} tensor on {device}")


def backward(
    dy: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    has_bias: bool = True,
    block_M: int = 64,
    block_N: int = 64,
    block_K: int = 32,
    num_stages: int = 3,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Compute `(dX, dW, dB?)` for `Y = X @ W^T + bias` using TileLang backward kernels."""
    if x.ndim == 0 or dy.ndim != x.ndim or weight.ndim != 2:
        raise ValueError("Linear backward expects dy[..., N], x[..., K], weight[N, K]")
    if x.dtype not in _DTYPE_MAP:
        raise ValueError(f"unsupported dtype {x.dtype}; expected float16, bfloat16, or float32")
    _check_tensor(dy, x.dtype, x.device, "dy")
    _check_tensor(x, x.dtype, x.device, "x")
    _check_tensor(weight, x.dtype, x.device, "weight")
    n, k = weight.shape
    if x.shape[:-1] != dy.shape[:-1] or x.shape[-1] != k or dy.shape[-1] != n:
        raise ValueError("shape mismatch between dy, x, and weight")
    m = x.numel() // k if k > 0 else 0
    if block_M <= 0 or block_N <= 0 or block_K <= 0:
        raise ValueError("block sizes must be positive")
    if num_stages < 0:
        raise ValueError("num_stages must be non-negative")
    if m % block_M != 0 or n % block_N != 0 or k % block_K != 0:
        raise ValueError("dimensions (M, N, K) must be divisible by (block_M, block_N, block_K)")
    tl_dtype = _DTYPE_MAP[x.dtype]
    dy2d = dy.view(m, n)
    x2d = x.view(m, k)
    dx2d = linear_bwd_dx(
        dy2d, weight, m, n, k, block_M, block_N, block_K, num_stages, dtype=tl_dtype
    )
    dw = linear_bwd_dw(
        dy2d, x2d, m, n, k, block_M, block_N, block_K, num_stages, dtype=tl_dtype
    )
    db = linear_bwd_db(dy2d, m, n, block_M, block_N, dtype=tl_dtype) if has_bias else None
    return dx2d.view(*x.shape), dw, db
