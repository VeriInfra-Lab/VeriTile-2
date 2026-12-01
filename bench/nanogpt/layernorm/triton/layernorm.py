"""nanoGPT's affine population LayerNorm on contiguous FP32 tensors."""
import torch
import triton
import triton.language as tl


@triton.jit
def _forward(X, W, B, Y, Mean, Rstd, N: tl.constexpr, BLOCK: tl.constexpr,
             HAS_BIAS: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, BLOCK)
    live = col < N
    x = tl.load(X + row * N + col, live, other=0.)
    mu = tl.sum(x, 0) / N
    centered = tl.where(live, x - mu, 0.)
    var = tl.sum(centered * centered, 0) / N
    rstd = 1. / tl.sqrt(var + 1.e-5)
    w = tl.load(W + col, live, other=0.)
    y = centered * rstd * w
    if HAS_BIAS:
        y += tl.load(B + col, live, other=0.)
    tl.store(Y + row * N + col, y, live)
    tl.store(Mean + row, mu)
    tl.store(Rstd + row, rstd)


@triton.jit
def _backward_x(DY, X, W, Mean, Rstd, DX, N: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, BLOCK)
    live = col < N
    mu = tl.load(Mean + row)
    rstd = tl.load(Rstd + row)
    x = tl.load(X + row * N + col, live, other=0.)
    z = (x - mu) * rstd
    dy = tl.load(DY + row * N + col, live, other=0.)
    w = tl.load(W + col, live, other=0.)
    g = dy * w
    mean_g = tl.sum(g, 0) / N
    mean_gz = tl.sum(tl.where(live, g * z, 0.), 0) / N
    dx = (g - mean_g - z * mean_gz) * rstd
    tl.store(DX + row * N + col, dx, live)


@triton.jit
def _backward_affine(DY, X, Mean, Rstd, DW, DB, rows, N: tl.constexpr,
                     TILE: tl.constexpr, CHUNKS: tl.constexpr, HAS_BIAS: tl.constexpr):
    # Each program owns one parameter. Fixed-height chunks bound private memory.
    col = tl.program_id(0)
    lanes = tl.arange(0, TILE)
    dw = tl.full([TILE], 0., dtype=tl.float32)
    db = tl.full([TILE], 0., dtype=tl.float32)
    for chunk in range(CHUNKS):
        rr = lanes.to(tl.int64) + chunk * TILE
        live = rr < rows
        idx = rr * N + col
        x = tl.load(X + idx, live, other=0.)
        dy = tl.load(DY + idx, live, other=0.)
        mu = tl.load(Mean + rr, live, other=0.)
        rstd = tl.load(Rstd + rr, live, other=0.)
        dw += dy * ((x - mu) * rstd)
        if HAS_BIAS:
            db += dy
    tl.store(DW + col, tl.sum(dw, 0))
    if HAS_BIAS:
        tl.store(DB + col, tl.sum(db, 0))


def _check(t, shape, device, name):
    if t.shape != shape or t.device != device or t.dtype != torch.float32 or not t.is_contiguous():
        raise ValueError(f"{name} must be a contiguous FP32 tensor of shape {shape} on {device}")


def _dimensions(x, weight):
    if not x.ndim or not x.shape[-1] or x.shape[-1] > 65536:
        raise ValueError("the final feature dimension must be in [1, 65536]")
    n = x.shape[-1]
    _check(x, x.shape, x.device, "x")
    _check(weight, (n,), x.device, "weight")
    return x.numel() // n, n


def forward(x, weight, bias=None):
    """Return the affine output and per-row statistics used by backward."""
    rows, n = _dimensions(x, weight)
    if bias is not None:
        _check(bias, (n,), x.device, "bias")
    y = torch.empty_like(x)
    mean = x.new_empty(rows)
    rstd = x.new_empty(rows)
    if rows:
        _forward[(rows,)](x, weight, weight if bias is None else bias, y, mean, rstd,
                          n, triton.next_power_of_2(n), bias is not None, enable_fp_fusion=False)
    return y, mean, rstd


def backward(dy, x, weight, mean, rstd, has_bias):
    """Return dx, dweight and dbias. An absent bias has no gradient."""
    rows, n = _dimensions(x, weight)
    _check(dy, x.shape, x.device, "dy")
    _check(mean, (rows,), x.device, "mean")
    _check(rstd, (rows,), x.device, "rstd")
    dx = torch.empty_like(x)
    dw = torch.zeros_like(weight)
    db = torch.zeros_like(weight) if has_bias else None
    if rows:
        _backward_x[(rows,)](dy, x, weight, mean, rstd, dx, n, triton.next_power_of_2(n),
                             enable_fp_fusion=False)
        _backward_affine[(n,)](dy, x, mean, rstd, dw, dw if db is None else db, rows, n,
                               32, triton.cdiv(rows, 32), has_bias, enable_fp_fusion=False)
    return dx, dw, db
