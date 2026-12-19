"""TileLang Linear forward kernels for nanoGPT (K-N.7, #204).

Reference implementation of nanoGPT `nn.Linear` (`Y = X @ W^T + bias`, optional
bias, output-by-input weight layout `W : [N, K]` matching `bench/nanogpt/linear/Spec.lean`):
- `linear_forward_nobias`: TileLang `examples/gemm`-style pipelined tiled GEMM
  with `ss` operands (`A_shared`, `B_shared`, `C_local`, `transpose_B=True`),
  parametric in `block_M`, `block_N`, `block_K`, `num_stages`, and `dtype`.
- `linear_forward_bias`: Same pipelined `ss` GEMM followed by a `T.Parallel`
  register-fragment bias addition (`C_local[i, j] = C_local[i, j] + B[bx * block_N + j]`)
  and epilogue `T.copy(C_local, Y[...])`.
- `linear_forward_rs_nobias`: Register-shared (`rs`, `transpose_A=False`,
  `transpose_B=True`) tiled GEMM variant (`A_local` fragment, `B_shared` shared,
  `C_local` fragment), illustrating the second operand combination admitted by
  `VeriTile.TileLang.Ops.supportConservative`.

All three `@tilelang.jit` kernels disable fast math (`TL_ENABLE_FAST_MATH: False`)
and use only `ss` and `rs` (`transpose_A=False`) operand combinations.
The Lean proofs in `Kernels.lean`, `Correct.lean`, and `Check.lean` prove:
- exact real-arithmetic agreement with `VeriTile.NanoGPT.Linear.forward`
  (`bench/nanogpt/linear/Spec.lean`) for all `num_stages : Nat`, all positive
  tile sizes `block_M, block_N, block_K`, all tile grid counts, both bias modes,
  and all supported dtypes (`float16`, `bfloat16`, `float32`) with `float32`
  accumulation;
- explicit `supportConservative` satisfaction at every `T.gemm` site plus
  negative controls rejecting `sr`, `rr`, and `rs` with `transpose_A=True`.

No IEEE-754 rounding error bound or GPU execution is claimed here.
"""
from __future__ import annotations

import tilelang
import tilelang.language as T
import torch


@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})
def linear_forward_nobias(
    X,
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
    X: T.Tensor([M, K], dtype)
    W: T.Tensor([N, K], dtype)
    Y = T.empty([M, N], dtype)
    with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=128) as (bx, by):
        A_shared = T.alloc_shared([block_M, block_K], dtype)
        B_shared = T.alloc_shared([block_N, block_K], dtype)
        C_local = T.alloc_fragment([block_M, block_N], accum_dtype)
        T.clear(C_local)
        for k in T.Pipelined(T.ceildiv(K, block_K), num_stages=num_stages):
            T.copy(X[by * block_M : (by + 1) * block_M, k * block_K : (k + 1) * block_K], A_shared)
            T.copy(W[bx * block_N : (bx + 1) * block_N, k * block_K : (k + 1) * block_K], B_shared)
            T.gemm(A_shared, B_shared, C_local, transpose_B=True)
        T.copy(C_local, Y[by * block_M : (by + 1) * block_M, bx * block_N : (bx + 1) * block_N])
    return Y


@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})
def linear_forward_bias(
    X,
    W,
    B,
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
    X: T.Tensor([M, K], dtype)
    W: T.Tensor([N, K], dtype)
    B: T.Tensor([N], dtype)
    Y = T.empty([M, N], dtype)
    with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=128) as (bx, by):
        A_shared = T.alloc_shared([block_M, block_K], dtype)
        B_shared = T.alloc_shared([block_N, block_K], dtype)
        C_local = T.alloc_fragment([block_M, block_N], accum_dtype)
        T.clear(C_local)
        for k in T.Pipelined(T.ceildiv(K, block_K), num_stages=num_stages):
            T.copy(X[by * block_M : (by + 1) * block_M, k * block_K : (k + 1) * block_K], A_shared)
            T.copy(W[bx * block_N : (bx + 1) * block_N, k * block_K : (k + 1) * block_K], B_shared)
            T.gemm(A_shared, B_shared, C_local, transpose_B=True)
        for i, j in T.Parallel(block_M, block_N):
            C_local[i, j] = C_local[i, j] + B[bx * block_N + j]
        T.copy(C_local, Y[by * block_M : (by + 1) * block_M, bx * block_N : (bx + 1) * block_N])
    return Y


@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})
def linear_forward_rs_nobias(
    X,
    W,
    M,
    N,
    K,
    block_M,
    block_N,
    block_K,
    dtype=T.float16,
    accum_dtype=T.float32,
):
    X: T.Tensor([M, K], dtype)
    W: T.Tensor([N, K], dtype)
    Y = T.empty([M, N], dtype)
    with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=128) as (bx, by):
        A_local = T.alloc_fragment([block_M, block_K], dtype)
        B_shared = T.alloc_shared([block_N, block_K], dtype)
        C_local = T.alloc_fragment([block_M, block_N], accum_dtype)
        T.clear(C_local)
        for k in T.Serial(T.ceildiv(K, block_K)):
            T.copy(X[by * block_M : (by + 1) * block_M, k * block_K : (k + 1) * block_K], A_local)
            T.copy(W[bx * block_N : (bx + 1) * block_N, k * block_K : (k + 1) * block_K], B_shared)
            T.gemm(A_local, B_shared, C_local, transpose_B=True)
        T.copy(C_local, Y[by * block_M : (by + 1) * block_M, bx * block_N : (bx + 1) * block_N])
    return Y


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


def forward(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    block_M: int = 64,
    block_N: int = 64,
    block_K: int = 32,
    num_stages: int = 3,
    mode: str = "ss",
) -> torch.Tensor:
    """Compute `x @ weight.T` (optionally `+ bias`) using TileLang Linear forward kernels."""
    if x.ndim == 0 or weight.ndim != 2:
        raise ValueError("Linear forward expects x[..., K] and weight[N, K]")
    if x.dtype not in _DTYPE_MAP:
        raise ValueError(f"unsupported dtype {x.dtype}; expected float16, bfloat16, or float32")
    _check_tensor(x, x.dtype, x.device, "x")
    _check_tensor(weight, x.dtype, x.device, "weight")
    n, k = weight.shape
    if x.shape[-1] != k:
        raise ValueError(f"feature mismatch: x.shape[-1]={x.shape[-1]} != weight.shape[1]={k}")
    if bias is not None:
        _check_tensor(bias, x.dtype, x.device, "bias")
        if tuple(bias.shape) != (n,):
            raise ValueError(f"bias must have shape ({n},), got {tuple(bias.shape)}")
    m = x.numel() // k if k > 0 else 0
    if block_M <= 0 or block_N <= 0 or block_K <= 0:
        raise ValueError("block sizes must be positive")
    if num_stages < 0:
        raise ValueError("num_stages must be non-negative")
    if m % block_M != 0 or n % block_N != 0 or k % block_K != 0:
        raise ValueError("dimensions (M, N, K) must be divisible by (block_M, block_N, block_K)")
    if m == 0 or n == 0:
        return x.new_empty((*x.shape[:-1], n))
    tl_dtype = _DTYPE_MAP[x.dtype]
    x2d = x.view(m, k)
    if bias is not None:
        if mode != "ss":
            raise ValueError("biased TileLang Linear forward supports mode='ss'")
        y2d = linear_forward_bias(
            x2d, weight, bias, m, n, k, block_M, block_N, block_K, num_stages, dtype=tl_dtype
        )
    elif mode == "rs":
        y2d = linear_forward_rs_nobias(
            x2d, weight, m, n, k, block_M, block_N, block_K, dtype=tl_dtype
        )
    elif mode == "ss":
        y2d = linear_forward_nobias(
            x2d, weight, m, n, k, block_M, block_N, block_K, num_stages, dtype=tl_dtype
        )
    else:
        raise ValueError(f"unsupported GEMM operand mode {mode!r}; expected 'ss' or 'rs'")
    return y2d.view(*x.shape[:-1], n)
