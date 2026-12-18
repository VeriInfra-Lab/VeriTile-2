"""TileLang residual addition for nanoGPT (K-N.15, #212).

Reference implementation of nanoGPT `model.py` L104-L105 (3adf61e):
    x = x + self.attn(self.ln_1(x))
    x = x + self.mlp(self.ln_2(x))

with `train.py` L55 default `dropout = 0.0`, where `nn.Dropout(0.0)` is the
identity in both training and evaluation modes.

The Lean proofs in `Kernels.lean` and `Correct.lean` cover the device kernel
`residual_add` across all 1D grid lengths `N <= 2**31` under real-arithmetic
semantics (rounding abstracted at store via `RoundingModel`). They make no
claim about IEEE-754 rounding error (tracked under #1677-#1691) or GPU runtime
execution.
"""
import tilelang
import tilelang.language as T
import torch


@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})
def residual_add(X, Y, N):
    X: T.Tensor([N], T.float32)
    Y: T.Tensor([N], T.float32)
    Out = T.empty([N], T.float32)
    with T.Kernel(N, threads=1) as b:
        Out[b] = X[b] + Y[b]
    return Out


def dropout_p0(x: torch.Tensor, p: float = 0.0) -> torch.Tensor:
    """Identity path for nanoGPT's `train.py` default `dropout = 0.0`."""
    if p != 0.0:
        raise ValueError("dropout_p0 only covers p == 0.0 (see K-N.16 / #213 for p > 0)")
    return x


def residual_add_forward(x: torch.Tensor, y: torch.Tensor, dropout_p: float = 0.0) -> torch.Tensor:
    """Contiguous FP32 residual addition `x + dropout(y, p=0.0)` via `residual_add`."""
    if dropout_p != 0.0:
        raise ValueError("residual_add_forward only covers dropout_p == 0.0")
    if x.dtype != torch.float32 or y.dtype != torch.float32:
        raise ValueError("expected FP32 tensors")
    if x.shape != y.shape:
        raise ValueError("expected matching shapes")
    n = x.numel()
    if n == 0:
        return torch.empty_like(x)
    if n > (1 << 31):
        raise ValueError("numel exceeds TileLang int32 grid limit 2**31")
    y_eff = dropout_p0(y, p=dropout_p)
    out_flat = residual_add(x.contiguous().view(-1), y_eff.contiguous().view(-1), n)
    return out_flat.view(x.shape)
