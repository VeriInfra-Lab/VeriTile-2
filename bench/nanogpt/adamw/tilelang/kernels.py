"""One nanoGPT grouped AdamW update in TileLang (and coupled-L2 negative control).

Reference implementation of nanoGPT's decoupled AdamW parameter update
(`model.py` / `bench/nanogpt/adamw/Spec.lean`, #217).

The Lean proofs in `Kernels.lean`, `Correct.lean`, and `Check.lean` cover both
device kernels (`adamw_step` for decoupled AdamW and `adamw_coupled_l2_step`
for the coupled-L2 negative control) for any 1D length `N <= 2**31` and any
CTA execution order under `Program.evalFloatThread` with
`TL_ENABLE_FAST_MATH=False` against the shared specification
`bench/nanogpt/adamw/Spec.lean`.

`Cfg` packs the seven runtime FP32 optimizer scalars in order:
`[lr, decay, beta1, beta2, corr1, corr2, eps]`, where `decay` is the group's
weight decay (`weight_decay` when `theta.ndim >= 2`, else `0.0`) and
`corr1 = 1 - beta1 ** step`, `corr2 = 1 - beta2 ** step`. Square root is
written as `(v1 / Cfg[5]) ** 0.5` because the admitted TileLang floating
expression layer models `**` rather than `T.sqrt`.
No claim is made about IEEE-754 rounding of host scalars or GPU execution.
"""
import math
import operator

import tilelang
import tilelang.language as T
import torch


@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})
def adamw_step(P_in, G, M, V, Cfg, N):
    P_in: T.Tensor([N], T.float32)
    G: T.Tensor([N], T.float32)
    M: T.Tensor([N], T.float32)
    V: T.Tensor([N], T.float32)
    Cfg: T.Tensor([7], T.float32)
    P = T.empty([N], T.float32)
    with T.Kernel(N, threads=1) as i:
        p = P_in[i]
        g = G[i]
        m = M[i]
        v = V[i]
        m1 = Cfg[2] * m + (1.0 - Cfg[2]) * g
        v1 = Cfg[3] * v + (1.0 - Cfg[3]) * (g * g)
        p1 = p * (1.0 - Cfg[0] * Cfg[1]) - Cfg[0] * (m1 / Cfg[4]) / ((v1 / Cfg[5]) ** 0.5 + Cfg[6])
        P[i] = p1
        M[i] = m1
        V[i] = v1
    return P


@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})
def adamw_coupled_l2_step(P_in, G, M, V, Cfg, N):
    P_in: T.Tensor([N], T.float32)
    G: T.Tensor([N], T.float32)
    M: T.Tensor([N], T.float32)
    V: T.Tensor([N], T.float32)
    Cfg: T.Tensor([7], T.float32)
    P = T.empty([N], T.float32)
    with T.Kernel(N, threads=1) as i:
        p = P_in[i]
        g_eff = G[i] + Cfg[1] * p
        m = M[i]
        v = V[i]
        m1 = Cfg[2] * m + (1.0 - Cfg[2]) * g_eff
        v1 = Cfg[3] * v + (1.0 - Cfg[3]) * (g_eff * g_eff)
        p1 = p - Cfg[0] * (m1 / Cfg[4]) / ((v1 / Cfg[5]) ** 0.5 + Cfg[6])
        P[i] = p1
        M[i] = m1
        V[i] = v1
    return P


def step_(theta, gradient, first, second, *, step, lr, betas, eps, weight_decay):
    """Update theta, first, and second in-place via `adamw_step`. Step counts from one.

    nanoGPT groups parameters by tensor rank (`theta.ndim >= 2` uses `weight_decay`,
    lower-rank tensors use `0.0`). `adamw_step` returns the updated parameter buffer
    `P` and updates `M` and `V` in-place; the host wrapper copies `P` back into `theta`.
    """
    step = operator.index(step)
    beta1, beta2 = betas
    if step < 1 or not all(math.isfinite(value) for value in (lr, weight_decay, beta1, beta2, eps)):
        raise ValueError("expected a positive step and finite optimizer options")
    if lr < 0 or weight_decay < 0 or eps < 0 or not (0 <= beta1 < 1 and 0 <= beta2 < 1):
        raise ValueError("invalid AdamW learning rate, weight decay, betas or epsilon")
    tensors = (theta, gradient, first, second)
    if any(
        t.shape != theta.shape
        or t.device != theta.device
        or t.dtype != torch.float32
        or not t.is_contiguous()
        for t in tensors
    ):
        raise ValueError("expected equally shaped contiguous FP32 tensors on one device")
    n = theta.numel()
    if n == 0:
        return
    if n > (1 << 31):
        raise ValueError("N exceeds int32 grid limit")
    starts = sorted(t.data_ptr() for t in tensors)
    size = n * theta.element_size()
    if any(left + size > right for left, right in zip(starts, starts[1:])):
        raise ValueError("expected disjoint parameter, gradient and moment buffers")
    decay = weight_decay if theta.ndim >= 2 else 0.0
    cfg = theta.new_tensor(
        [lr, decay, beta1, beta2, 1.0 - beta1 ** step, 1.0 - beta2 ** step, eps],
        dtype=torch.float32,
    )
    p_out = adamw_step(
        theta.view(-1),
        gradient.view(-1),
        first.view(-1),
        second.view(-1),
        cfg,
        n,
    )
    theta.copy_(p_out.view_as(theta))
