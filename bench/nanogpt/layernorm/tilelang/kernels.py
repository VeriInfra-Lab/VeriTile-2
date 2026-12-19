"""TileLang LayerNorm forward and backward kernels for nanoGPT (K-N.5, #202).

Reference implementation of nanoGPT `model.py` LayerNorm (3adf61e):
- Population variance along the last feature dimension `N` with `epsilon = 1.0e-5`.
- Optional learnable bias (`bias is not None` vs `bias is None`), with separate
  bias and no-bias kernels so the no-bias path performs no dummy bias read/write.
- Forward saves per-row `Mean` and `Rstd` for reuse by backward (`dx`, `dgamma`,
  and optional `dbeta`).

All five `@tilelang.jit` kernels disable fast math (`TL_ENABLE_FAST_MATH: False`)
and use TileLang fragments (`T.alloc_fragment`), `T.copy`, `T.reduce_sum`, and
`T.Parallel` loops. The Lean proofs in `Kernels.lean`, `Correct.lean`, and
`Check.lean` execute the quoted ASTs through the signed A5.2 `T.copy` contract,
the signed A5.5 `T.reduce_sum` contract (`reduceLibrary`), the signed A5.7
`T.Parallel` non-interference/order-independence theorem, and the A3.4-f scalar
evaluator (`Expr.step`), under real-arithmetic semantics with rounding abstracted
at store via `RoundingModel`. No IEEE-754 rounding error bound or GPU execution
is claimed here.
"""
import tilelang
import tilelang.language as T
import torch


@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})
def layernorm_forward_bias(X, W, B, Mean, Rstd, M, N):
    X: T.Tensor([M, N], T.float32)
    W: T.Tensor([N], T.float32)
    B: T.Tensor([N], T.float32)
    Mean: T.Tensor([M], T.float32)
    Rstd: T.Tensor([M], T.float32)
    Y = T.empty([M, N], T.float32)
    with T.Kernel(M, threads=128) as row:
        x_frag = T.alloc_fragment([N], T.float32)
        diff_sq = T.alloc_fragment([N], T.float32)
        sum_x = T.alloc_fragment([1], T.float32)
        sum_sq = T.alloc_fragment([1], T.float32)
        T.copy(X[row, :], x_frag)
        T.reduce_sum(x_frag, sum_x, dim=0, clear=True)
        mu = sum_x[0] / N
        Mean[row] = mu
        for j in T.Parallel(N):
            diff_sq[j] = (x_frag[j] - mu) * (x_frag[j] - mu)
        T.reduce_sum(diff_sq, sum_sq, dim=0, clear=True)
        var = sum_sq[0] / N
        rstd = 1.0 / ((var + 1.0e-5) ** 0.5)
        Rstd[row] = rstd
        for j in T.Parallel(N):
            Y[row, j] = (x_frag[j] - mu) * rstd * W[j] + B[j]
    return Y


@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})
def layernorm_forward_nobias(X, W, Mean, Rstd, M, N):
    X: T.Tensor([M, N], T.float32)
    W: T.Tensor([N], T.float32)
    Mean: T.Tensor([M], T.float32)
    Rstd: T.Tensor([M], T.float32)
    Y = T.empty([M, N], T.float32)
    with T.Kernel(M, threads=128) as row:
        x_frag = T.alloc_fragment([N], T.float32)
        diff_sq = T.alloc_fragment([N], T.float32)
        sum_x = T.alloc_fragment([1], T.float32)
        sum_sq = T.alloc_fragment([1], T.float32)
        T.copy(X[row, :], x_frag)
        T.reduce_sum(x_frag, sum_x, dim=0, clear=True)
        mu = sum_x[0] / N
        Mean[row] = mu
        for j in T.Parallel(N):
            diff_sq[j] = (x_frag[j] - mu) * (x_frag[j] - mu)
        T.reduce_sum(diff_sq, sum_sq, dim=0, clear=True)
        var = sum_sq[0] / N
        rstd = 1.0 / ((var + 1.0e-5) ** 0.5)
        Rstd[row] = rstd
        for j in T.Parallel(N):
            Y[row, j] = (x_frag[j] - mu) * rstd * W[j]
    return Y


@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})
def layernorm_backward_x(DY, X, W, Mean, Rstd, M, N):
    DY: T.Tensor([M, N], T.float32)
    X: T.Tensor([M, N], T.float32)
    W: T.Tensor([N], T.float32)
    Mean: T.Tensor([M], T.float32)
    Rstd: T.Tensor([M], T.float32)
    DX = T.empty([M, N], T.float32)
    with T.Kernel(M, threads=128) as row:
        x_frag = T.alloc_fragment([N], T.float32)
        dy_frag = T.alloc_fragment([N], T.float32)
        g_frag = T.alloc_fragment([N], T.float32)
        z_frag = T.alloc_fragment([N], T.float32)
        gz_frag = T.alloc_fragment([N], T.float32)
        sum_g = T.alloc_fragment([1], T.float32)
        sum_gz = T.alloc_fragment([1], T.float32)
        T.copy(X[row, :], x_frag)
        T.copy(DY[row, :], dy_frag)
        mu = Mean[row]
        rstd = Rstd[row]
        for j in T.Parallel(N):
            z_frag[j] = (x_frag[j] - mu) * rstd
            g_frag[j] = dy_frag[j] * W[j]
            gz_frag[j] = g_frag[j] * z_frag[j]
        T.reduce_sum(g_frag, sum_g, dim=0, clear=True)
        T.reduce_sum(gz_frag, sum_gz, dim=0, clear=True)
        mean_g = sum_g[0] / N
        mean_gz = sum_gz[0] / N
        for j in T.Parallel(N):
            DX[row, j] = (g_frag[j] - mean_g - z_frag[j] * mean_gz) * rstd
    return DX


@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})
def layernorm_backward_affine_bias(DY, X, Mean, Rstd, DB, M, N):
    DY: T.Tensor([M, N], T.float32)
    X: T.Tensor([M, N], T.float32)
    Mean: T.Tensor([M], T.float32)
    Rstd: T.Tensor([M], T.float32)
    DB: T.Tensor([N], T.float32)
    DW = T.empty([N], T.float32)
    with T.Kernel(N, threads=128) as col:
        dw_terms = T.alloc_fragment([M], T.float32)
        db_terms = T.alloc_fragment([M], T.float32)
        sum_dw = T.alloc_fragment([1], T.float32)
        sum_db = T.alloc_fragment([1], T.float32)
        for r in T.Parallel(M):
            dw_terms[r] = DY[r, col] * ((X[r, col] - Mean[r]) * Rstd[r])
            db_terms[r] = DY[r, col]
        T.reduce_sum(dw_terms, sum_dw, dim=0, clear=True)
        T.reduce_sum(db_terms, sum_db, dim=0, clear=True)
        DW[col] = sum_dw[0]
        DB[col] = sum_db[0]
    return DW


@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})
def layernorm_backward_affine_nobias(DY, X, Mean, Rstd, M, N):
    DY: T.Tensor([M, N], T.float32)
    X: T.Tensor([M, N], T.float32)
    Mean: T.Tensor([M], T.float32)
    Rstd: T.Tensor([M], T.float32)
    DW = T.empty([N], T.float32)
    with T.Kernel(N, threads=128) as col:
        dw_terms = T.alloc_fragment([M], T.float32)
        sum_dw = T.alloc_fragment([1], T.float32)
        for r in T.Parallel(M):
            dw_terms[r] = DY[r, col] * ((X[r, col] - Mean[r]) * Rstd[r])
        T.reduce_sum(dw_terms, sum_dw, dim=0, clear=True)
        DW[col] = sum_dw[0]
    return DW


def _check_tensor(t: torch.Tensor, shape: tuple[int, ...], device: torch.device, name: str) -> None:
    if t.shape != shape or t.device != device or t.dtype != torch.float32 or not t.is_contiguous():
        raise ValueError(f"{name} must be a contiguous FP32 tensor of shape {shape} on {device}")


def _dimensions(x: torch.Tensor, weight: torch.Tensor) -> tuple[int, int]:
    if x.ndim == 0 or x.shape[-1] == 0:
        raise ValueError("final feature dimension N must be positive")
    n = x.shape[-1]
    rows = x.numel() // n
    if rows > (1 << 31) or n > (1 << 31):
        raise ValueError("dimensions exceed TileLang int32 grid limit 2**31")
    _check_tensor(x, x.shape, x.device, "x")
    _check_tensor(weight, (n,), x.device, "weight")
    return rows, n


def forward(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run TileLang LayerNorm forward and return `(y, mean, rstd)`."""
    rows, n = _dimensions(x, weight)
    if bias is not None:
        _check_tensor(bias, (n,), x.device, "bias")
    if rows == 0:
        return torch.empty_like(x), x.new_empty(0), x.new_empty(0)
    x2d = x.view(rows, n)
    mean = x.new_empty(rows)
    rstd = x.new_empty(rows)
    if bias is not None:
        y2d = layernorm_forward_bias(x2d, weight, bias, mean, rstd, rows, n)
    else:
        y2d = layernorm_forward_nobias(x2d, weight, mean, rstd, rows, n)
    return y2d.view(x.shape), mean, rstd


def backward(
    dy: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    mean: torch.Tensor,
    rstd: torch.Tensor,
    has_bias: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Run TileLang LayerNorm backward and return `(dx, dweight, dbias)`."""
    rows, n = _dimensions(x, weight)
    _check_tensor(dy, x.shape, x.device, "dy")
    _check_tensor(mean, (rows,), x.device, "mean")
    _check_tensor(rstd, (rows,), x.device, "rstd")
    if rows == 0:
        db = torch.zeros_like(weight) if has_bias else None
        return torch.empty_like(x), torch.zeros_like(weight), db
    dy2d = dy.view(rows, n)
    x2d = x.view(rows, n)
    dx2d = layernorm_backward_x(dy2d, x2d, weight, mean, rstd, rows, n)
    if has_bias:
        db = torch.empty_like(weight)
        dw = layernorm_backward_affine_bias(dy2d, x2d, mean, rstd, db, rows, n)
    else:
        dw = layernorm_backward_affine_nobias(dy2d, x2d, mean, rstd, rows, n)
        db = None
    return dx2d.view(x.shape), dw, db
