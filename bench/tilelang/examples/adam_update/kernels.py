"""TileLang AdamUpdateGridLaunch (Lion update) worked example (#2585, Part A).

Project-authored TileLang counterpart to `bench/examples/AdamUpdateGridLaunch/AdamUpdateGridLaunch.py`
(the source-named Adam / Lion optimizer update):
- `adam_update`: active lanes `i < N` update `P[i]` and `ExpAvg[i]` in place via
  decoupled weight decay and Lion sign step (`p * (1 - lr * wd) - lr * sign(beta1 * m + (1 - beta1) * g)`
  and `beta2 * m + (1 - beta2) * g`), and mirror updated `P[i]` into returned `POut[i]`;
  inactive tail lanes `N <= i < M` preserve `P[i]` and `ExpAvg[i]` via explicit
  short-circuiting `T.if_then_else(i < N, ...)` guards (and copy preserved `P[i]` to `POut[i]`).
- `adam_update_commuted`: commutes only the final momentum addition to `grad + diff * beta2`,
  matching Triton's `commuted_update`.
- Negative controls:
  1. `adam_update_wrong_sign`: flips `-lr` and `lr` in the sign step (`update > 0 -> +lr`),
     disagreeing with `TiledOptimizer.lionParam` whenever `lr != 0` and `update != 0`.
  2. `adam_update_unmasked`: drops the `i < N` store guard, overwriting inactive tail lanes
     `N <= i < M` in `P`, `ExpAvg`, and `POut` instead of preserving them.

Model boundaries:
- Hyperparameters `[lr, wd, beta1, beta2]` are passed via `Params: T.Tensor([4], T.float32)`.
- Because the admitted scalar/expression DSL has no float-by-boolean multiplication, Triton's
  `can_update = update != 0; update_sign = tl.where(update > 0, -lr, lr); p = p + update_sign * can_update`
  is expressed directly as `step = T.if_then_else(update != 0.0, T.if_then_else(update > 0.0, -lr, lr), 0.0)`.
- Tail lanes `N <= i < M` use short-circuiting `T.if_then_else(i < N, ...)` guards (same
  tail-handling contract difference vs Triton's masked load/store as `FlatVectorAdd`: inactive
  tail cells of `P` and `ExpAvg` are read back and rewritten, requiring readable `.fp32` cells).
- Every kernel disables fast math (`TL_ENABLE_FAST_MATH: False`). Real-number semantics with
  abstract rounding (`RoundingModel`) only; no IEEE-754 or GPU runtime claim is made here.
"""
from __future__ import annotations

from typing import Sequence

try:
    import tilelang
    import tilelang.language as T
except ImportError:
    class _PassConfigKey:
        TL_ENABLE_FAST_MATH = "tl.enable_fast_math"

    class _TileLangStub:
        PassConfigKey = _PassConfigKey

        @staticmethod
        def jit(*_args, **_kwargs):
            def _wrap(fn):
                return fn
            return _wrap

    tilelang = _TileLangStub()
    T = None


@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})
def adam_update(P, Grad, ExpAvg, Params, M, N):
    P: T.Tensor([M], T.float32)
    Grad: T.Tensor([N], T.float32)
    ExpAvg: T.Tensor([M], T.float32)
    Params: T.Tensor([4], T.float32)
    POut = T.empty([M], T.float32)
    with T.Kernel(M, threads=1) as i:
        lr = Params[0]
        wd = Params[1]
        beta1 = Params[2]
        beta2 = Params[3]
        p = T.if_then_else(i < N, P[i], 0.0)
        grad = T.if_then_else(i < N, Grad[i], 0.0)
        exp_avg = T.if_then_else(i < N, ExpAvg[i], 0.0)
        p_decayed = p * (1.0 - lr * wd)
        diff = exp_avg - grad
        update = diff * beta1 + grad
        step = T.if_then_else(update != 0.0, T.if_then_else(update > 0.0, -lr, lr), 0.0)
        p_new = p_decayed + step
        exp_avg_new = diff * beta2 + grad
        p_out = T.if_then_else(i < N, p_new, P[i])
        exp_avg_out = T.if_then_else(i < N, exp_avg_new, ExpAvg[i])
        P[i] = p_out
        ExpAvg[i] = exp_avg_out
        POut[i] = p_out
    return POut


@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})
def adam_update_commuted(P, Grad, ExpAvg, Params, M, N):
    P: T.Tensor([M], T.float32)
    Grad: T.Tensor([N], T.float32)
    ExpAvg: T.Tensor([M], T.float32)
    Params: T.Tensor([4], T.float32)
    POut = T.empty([M], T.float32)
    with T.Kernel(M, threads=1) as i:
        lr = Params[0]
        wd = Params[1]
        beta1 = Params[2]
        beta2 = Params[3]
        p = T.if_then_else(i < N, P[i], 0.0)
        grad = T.if_then_else(i < N, Grad[i], 0.0)
        exp_avg = T.if_then_else(i < N, ExpAvg[i], 0.0)
        p_decayed = p * (1.0 - lr * wd)
        diff = exp_avg - grad
        update = diff * beta1 + grad
        step = T.if_then_else(update != 0.0, T.if_then_else(update > 0.0, -lr, lr), 0.0)
        p_new = p_decayed + step
        exp_avg_new = grad + diff * beta2
        p_out = T.if_then_else(i < N, p_new, P[i])
        exp_avg_out = T.if_then_else(i < N, exp_avg_new, ExpAvg[i])
        P[i] = p_out
        ExpAvg[i] = exp_avg_out
        POut[i] = p_out
    return POut


@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})
def adam_update_wrong_sign(P, Grad, ExpAvg, Params, M, N):
    P: T.Tensor([M], T.float32)
    Grad: T.Tensor([N], T.float32)
    ExpAvg: T.Tensor([M], T.float32)
    Params: T.Tensor([4], T.float32)
    POut = T.empty([M], T.float32)
    with T.Kernel(M, threads=1) as i:
        lr = Params[0]
        wd = Params[1]
        beta1 = Params[2]
        beta2 = Params[3]
        p = T.if_then_else(i < N, P[i], 0.0)
        grad = T.if_then_else(i < N, Grad[i], 0.0)
        exp_avg = T.if_then_else(i < N, ExpAvg[i], 0.0)
        p_decayed = p * (1.0 - lr * wd)
        diff = exp_avg - grad
        update = diff * beta1 + grad
        step = T.if_then_else(update != 0.0, T.if_then_else(update > 0.0, lr, -lr), 0.0)
        p_new = p_decayed + step
        exp_avg_new = diff * beta2 + grad
        p_out = T.if_then_else(i < N, p_new, P[i])
        exp_avg_out = T.if_then_else(i < N, exp_avg_new, ExpAvg[i])
        P[i] = p_out
        ExpAvg[i] = exp_avg_out
        POut[i] = p_out
    return POut


@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})
def adam_update_unmasked(P, Grad, ExpAvg, Params, M, N):
    P: T.Tensor([M], T.float32)
    Grad: T.Tensor([N], T.float32)
    ExpAvg: T.Tensor([M], T.float32)
    Params: T.Tensor([4], T.float32)
    POut = T.empty([M], T.float32)
    with T.Kernel(M, threads=1) as i:
        lr = Params[0]
        wd = Params[1]
        beta1 = Params[2]
        beta2 = Params[3]
        p = T.if_then_else(i < N, P[i], 0.0)
        grad = T.if_then_else(i < N, Grad[i], 0.0)
        exp_avg = T.if_then_else(i < N, ExpAvg[i], 0.0)
        p_decayed = p * (1.0 - lr * wd)
        diff = exp_avg - grad
        update = diff * beta1 + grad
        step = T.if_then_else(update != 0.0, T.if_then_else(update > 0.0, -lr, lr), 0.0)
        p_new = p_decayed + step
        exp_avg_new = diff * beta2 + grad
        P[i] = p_new
        ExpAvg[i] = exp_avg_new
        POut[i] = p_new
    return POut


# ---------------------------------------------------------------------------
# Pure-Python stdlib reference wrappers (no TVM/TileLang/PyTorch required)
# ---------------------------------------------------------------------------

def lion_param_spec(p: float, m: float, g: float, lr: float, wd: float, beta1: float) -> float:
    d = beta1 * m + (1.0 - beta1) * g
    sign_d = 1.0 if d > 0.0 else (-1.0 if d < 0.0 else 0.0)
    return (1.0 - lr * wd) * p - lr * sign_d


def lion_momentum_spec(m: float, g: float, beta2: float) -> float:
    return beta2 * m + (1.0 - beta2) * g


def _run_adam_ref(
    p_init: Sequence[float],
    grads: Sequence[float],
    exp_avg_init: Sequence[float],
    lr: float,
    wd: float,
    beta1: float,
    beta2: float,
    *,
    commuted: bool = False,
    wrong_sign: bool = False,
    unmasked: bool = False,
) -> tuple[list[float], list[float]]:
    n = len(grads)
    m = len(p_init)
    if len(exp_avg_init) != m or m < n:
        raise ValueError("P and ExpAvg must have equal length M >= N")
    p_buf = [float(v) for v in p_init]
    ea_buf = [float(v) for v in exp_avg_init]
    for i in range(m):
        p = float(p_init[i]) if i < n else 0.0
        g = float(grads[i]) if i < n else 0.0
        ea = float(exp_avg_init[i]) if i < n else 0.0
        p_decayed = p * (1.0 - lr * wd)
        diff = ea - g
        update = diff * beta1 + g
        if update != 0.0:
            if wrong_sign:
                step = lr if update > 0.0 else -lr
            else:
                step = -lr if update > 0.0 else lr
        else:
            step = 0.0
        p_new = p_decayed + step
        ea_new = (g + diff * beta2) if commuted else (diff * beta2 + g)
        if unmasked or i < n:
            p_buf[i] = p_new
            ea_buf[i] = ea_new
    return p_buf, ea_buf


def run_adam_update_ref(
    p_init: Sequence[float],
    grads: Sequence[float],
    exp_avg_init: Sequence[float],
    lr: float,
    wd: float,
    beta1: float,
    beta2: float,
) -> tuple[list[float], list[float]]:
    return _run_adam_ref(p_init, grads, exp_avg_init, lr, wd, beta1, beta2)


def run_adam_update_commuted_ref(
    p_init: Sequence[float],
    grads: Sequence[float],
    exp_avg_init: Sequence[float],
    lr: float,
    wd: float,
    beta1: float,
    beta2: float,
) -> tuple[list[float], list[float]]:
    return _run_adam_ref(p_init, grads, exp_avg_init, lr, wd, beta1, beta2, commuted=True)


def run_adam_update_wrong_sign_ref(
    p_init: Sequence[float],
    grads: Sequence[float],
    exp_avg_init: Sequence[float],
    lr: float,
    wd: float,
    beta1: float,
    beta2: float,
) -> tuple[list[float], list[float]]:
    return _run_adam_ref(p_init, grads, exp_avg_init, lr, wd, beta1, beta2, wrong_sign=True)


def run_adam_update_unmasked_ref(
    p_init: Sequence[float],
    grads: Sequence[float],
    exp_avg_init: Sequence[float],
    lr: float,
    wd: float,
    beta1: float,
    beta2: float,
) -> tuple[list[float], list[float]]:
    return _run_adam_ref(p_init, grads, exp_avg_init, lr, wd, beta1, beta2, unmasked=True)
