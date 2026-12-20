"""Deterministic input-mask dropout forward, backward, and shifted-mask negative
control in TileLang for nanoGPT (K-N.28, #225).

Fallback reason (authorized in #225):
Checked at pinned TileLang `35850c06` (`tilelang/cuda/language/random.py`),
TileLang exposes `T.rng_init(seed, seq, off, generator="curandStatePhilox4_32_10_t")`,
`T.rng_rand()`, and `T.rng_rand_float(bit, dist)`. That cuRAND stream differs
from Triton's `tl.rand(seed, offsets)`, so the Triton and TileLang keep masks
are not equal for the same seed. In addition, `rng_init`, `rng_rand`, and
`rng_rand_float` appear in `VeriTile/TileLang/DSL/Exports.lean` (L567-569) only
and are outside the admitted/evaluated `VeriTile/TileLang/DSL` subset
(`Accepted.lean`, `Expr.lean`). Passing the keep mask as an input tensor `Mask`
(`Mask[i] > 0.0` keeps lane `i`, e.g. `1.0` for keep and `0.0` for drop) keeps
the device kernels inside the admitted subset with zero new axioms and lets us
prove exact `Triton ≡ TileLang` equivalence given the same mask.

The Lean proofs in `Kernels.lean`, `Correct.lean`, and `Check.lean` cover all
three device kernels (`dropout_forward`, `dropout_backward`, and the negative
control `dropout_backward_shifted` reading `Mask[i + 1]`) for any 1D length
`N <= 2**31` (`N < 2**31` and `N < M` for shifted) and any CTA execution order
under `Program.evalFloatThread` with `TL_ENABLE_FAST_MATH=False`, against the
shared specification `bench/nanogpt/dropout/Spec.lean` and the Triton grid
theorems in `bench/nanogpt/dropout/triton/Grid.lean`.

Explicit non-claims:
1. Does NOT claim equality with PyTorch's `torch.nn.Dropout` random stream.
2. Makes NO probabilistic or distributional claim.
3. Exact real arithmetic inside CTAs with abstract store rounding
   (`RoundingModel R`); no IEEE-754 floating-point or GPU claim.
"""
import tilelang
import tilelang.language as T
import torch


@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})
def dropout_forward(X, Mask, Cfg, N):
    X: T.Tensor([N], T.float32)
    Mask: T.Tensor([N], T.float32)
    Cfg: T.Tensor([1], T.float32)
    Out = T.empty([N], T.float32)
    with T.Kernel(N, threads=1) as i:
        x = X[i]
        m = Mask[i]
        p = Cfg[0]
        Out[i] = T.if_then_else(m > 0.0, x / (1.0 - p), 0.0)
    return Out


@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})
def dropout_backward(DY, Mask, Cfg, N):
    DY: T.Tensor([N], T.float32)
    Mask: T.Tensor([N], T.float32)
    Cfg: T.Tensor([1], T.float32)
    DX = T.empty([N], T.float32)
    with T.Kernel(N, threads=1) as i:
        dy = DY[i]
        m = Mask[i]
        p = Cfg[0]
        DX[i] = T.if_then_else(m > 0.0, dy / (1.0 - p), 0.0)
    return DX


@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})
def dropout_backward_shifted(DY, Mask, Cfg, N, M):
    DY: T.Tensor([N], T.float32)
    Mask: T.Tensor([M], T.float32)
    Cfg: T.Tensor([1], T.float32)
    DX = T.empty([N], T.float32)
    with T.Kernel(N, threads=1) as i:
        dy = DY[i]
        m = Mask[i + 1]
        p = Cfg[0]
        DX[i] = T.if_then_else(m > 0.0, dy / (1.0 - p), 0.0)
    return DX


def _validate_host_args(tensor: torch.Tensor, mask: torch.Tensor, p: float, name: str) -> None:
    if not isinstance(tensor, torch.Tensor) or not isinstance(mask, torch.Tensor):
        raise TypeError(f"{name} and mask must be tensors")
    if tensor.ndim != 1 or mask.ndim != 1 or tensor.shape != mask.shape:
        raise ValueError(f"{name} and mask must be matching 1D tensors")
    if tensor.dtype != torch.float32 or mask.dtype != torch.float32:
        raise TypeError(f"{name} and mask must have dtype torch.float32")
    if tensor.numel() == 0 or tensor.numel() > (1 << 31):
        raise ValueError("N must lie in 1..2**31")
    if not isinstance(p, (int, float)) or isinstance(p, bool):
        raise TypeError("p must be a real number")
    if not 0.0 <= float(p) < 1.0:
        raise ValueError("p must satisfy 0 <= p < 1")


def dropout_forward_host(x: torch.Tensor, mask: torch.Tensor, p: float) -> torch.Tensor:
    """Host wrapper applying `dropout_forward` with an explicit 0/1 FP32 keep mask.

    Uses the input-mask fallback recorded in #225 (cuRAND `T.rng_init`/`T.rng_rand_float`
    at `35850c06` uses a different stream from Triton's `tl.rand` and is outside the
    admitted `VeriTile/TileLang/DSL` subset).
    """
    _validate_host_args(x, mask, p, "x")
    cfg = x.new_tensor([float(p)], dtype=torch.float32)
    return dropout_forward(x, mask, cfg, x.numel())


def dropout_backward_host(dy: torch.Tensor, mask: torch.Tensor, p: float) -> torch.Tensor:
    """Host wrapper applying `dropout_backward` with the same 0/1 FP32 keep mask."""
    _validate_host_args(dy, mask, p, "dy")
    cfg = dy.new_tensor([float(p)], dtype=torch.float32)
    return dropout_backward(dy, mask, cfg, dy.numel())
