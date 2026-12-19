"""TileLang element-wise worked examples: VectorAdd, FusedSiLU, and FusedSwiglu (#229).

Project-authored TileLang counterparts matching `bench/tilelang/examples/SELECTION.md`
and the existing Triton specifications under `bench/examples/{VectorAdd,FusedSiLU,FusedSwiglu}`:

1. VectorAdd (1-D FP32, unmasked):
   - `vector_add` (`x + y`) and comparison variant `vector_add_commuted` (`y + x`),
     executed per-CTA and across arbitrary covering CTA schedules via `Program.evalFloatThread`.
   - `vector_add_tiled` and `vector_add_tiled_commuted`: 1-D tiled shared/fragment staging
     (`T.alloc_shared` A/B/C, `T.alloc_fragment` C_local, four `T.copy` calls, `T.Parallel` loop)
     adapted from the pinned TileLang elementwise-add pattern and verified via A3.6 `tileOps`,
     signed A5.2 `copyContract`, and signed A5.7 `ParallelObligation`.
   - Negative control: `vector_sub` (`x - y`).

2. FusedSiLU (`residual + (x * gate) * sigmoid(x * gate)`, BF16 output):
   - `fused_silu` (single-launch fused kernel) and 3-launch unfused comparison pipeline
     `silu_gate` -> `silu_activation` -> `silu_residual`.
   - Negative control: `fused_silu_no_residual` (drops `+ residual`).
   - Model boundary: the admitted TileLang DSL supports six tensor dtypes (`float16`,
     `float32`, `bfloat16`, `int32`, `int64`, `bool`; `T.float64` is outside the admitted
     subset), so inputs and intermediate scratch use `T.float32` while `Out` uses `T.bfloat16`.
     `Consts: T.Tensor([1], T.float32)` supplies `[log2(e)]` so that
     `1.0 / (1.0 + T.exp2((-z) * Consts[0]))` equals `Real.sigmoid z` in exact real arithmetic.

3. FusedSwiglu (`(x * sigmoid(x)) * y` with `i < N` boundary mask, FP32 inputs, BF16 scratch/output):
   - `fused_swiglu` (single-launch fused kernel with `T.alloc_fragment([1], T.bfloat16)`
     intermediate rounding and `i < N` boundary mask) and 2-launch unfused comparison pipeline
     `swiglu_silu_step` -> `swiglu_mul_step` (with BF16 global scratch `S`).
   - Negative control: `fused_swiglu_unmasked` (drops the `i < N` store mask, overwriting tail cells).

Every kernel disables fast math (`TL_ENABLE_FAST_MATH: False`). Pure-Python reference wrappers
at the bottom run with stdlib Python 3 on CPU hosts without `tvm`/`tilelang` installed.
No claim is made about IEEE-754 rounding of host constants or GPU runtime execution.
"""
from __future__ import annotations

import math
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


# ---------------------------------------------------------------------------
# Family 1: VectorAdd (original, commuted, 1-D tiled shared/fragment, negative)
# ---------------------------------------------------------------------------

@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})
def vector_add(X, Y, N):
    X: T.Tensor([N], T.float32)
    Y: T.Tensor([N], T.float32)
    Out = T.empty([N], T.float32)
    with T.Kernel(N, threads=1) as i:
        x = X[i]
        y = Y[i]
        Out[i] = x + y
    return Out


@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})
def vector_add_commuted(X, Y, N):
    X: T.Tensor([N], T.float32)
    Y: T.Tensor([N], T.float32)
    Out = T.empty([N], T.float32)
    with T.Kernel(N, threads=1) as i:
        x = X[i]
        y = Y[i]
        Out[i] = y + x
    return Out


@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})
def vector_add_tiled(X, Y, N, BLOCK):
    X: T.Tensor([N], T.float32)
    Y: T.Tensor([N], T.float32)
    Out = T.empty([N], T.float32)
    with T.Kernel(T.ceildiv(N, BLOCK), threads=128) as bx:
        A_shared = T.alloc_shared([BLOCK], T.float32)
        B_shared = T.alloc_shared([BLOCK], T.float32)
        C_local = T.alloc_fragment([BLOCK], T.float32)
        C_shared = T.alloc_shared([BLOCK], T.float32)
        T.copy(X[bx * BLOCK:(bx + 1) * BLOCK], A_shared)
        T.copy(Y[bx * BLOCK:(bx + 1) * BLOCK], B_shared)
        for j in T.Parallel(BLOCK):
            C_local[j] = A_shared[j] + B_shared[j]
        T.copy(C_local, C_shared)
        T.copy(C_shared, Out[bx * BLOCK:(bx + 1) * BLOCK])
    return Out


@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})
def vector_add_tiled_commuted(X, Y, N, BLOCK):
    X: T.Tensor([N], T.float32)
    Y: T.Tensor([N], T.float32)
    Out = T.empty([N], T.float32)
    with T.Kernel(T.ceildiv(N, BLOCK), threads=128) as bx:
        A_shared = T.alloc_shared([BLOCK], T.float32)
        B_shared = T.alloc_shared([BLOCK], T.float32)
        C_local = T.alloc_fragment([BLOCK], T.float32)
        C_shared = T.alloc_shared([BLOCK], T.float32)
        T.copy(X[bx * BLOCK:(bx + 1) * BLOCK], A_shared)
        T.copy(Y[bx * BLOCK:(bx + 1) * BLOCK], B_shared)
        for j in T.Parallel(BLOCK):
            C_local[j] = B_shared[j] + A_shared[j]
        T.copy(C_local, C_shared)
        T.copy(C_shared, Out[bx * BLOCK:(bx + 1) * BLOCK])
    return Out


@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})
def vector_sub(X, Y, N):
    X: T.Tensor([N], T.float32)
    Y: T.Tensor([N], T.float32)
    Out = T.empty([N], T.float32)
    with T.Kernel(N, threads=1) as i:
        x = X[i]
        y = Y[i]
        Out[i] = x - y
    return Out


# ---------------------------------------------------------------------------
# Family 2: FusedSiLU (fused, 3-launch unfused pipeline, negative control)
# ---------------------------------------------------------------------------

@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})
def fused_silu(X, Gate, Residual, Consts, N):
    X: T.Tensor([N], T.float32)
    Gate: T.Tensor([N], T.float32)
    Residual: T.Tensor([N], T.float32)
    Consts: T.Tensor([1], T.float32)
    Out = T.empty([N], T.bfloat16)
    with T.Kernel(N, threads=1) as i:
        x = X[i]
        gate = Gate[i]
        residual = Residual[i]
        z = x * gate
        sig = 1.0 / (1.0 + T.exp2((-z) * Consts[0]))
        silu = z * sig
        Out[i] = residual + silu
    return Out


@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})
def silu_gate(X, Gate, N):
    X: T.Tensor([N], T.float32)
    Gate: T.Tensor([N], T.float32)
    Z = T.empty([N], T.float32)
    with T.Kernel(N, threads=1) as i:
        x = X[i]
        gate = Gate[i]
        Z[i] = x * gate
    return Z


@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})
def silu_activation(Z, Consts, N):
    Z: T.Tensor([N], T.float32)
    Consts: T.Tensor([1], T.float32)
    Silu = T.empty([N], T.float32)
    with T.Kernel(N, threads=1) as i:
        z = Z[i]
        sig = 1.0 / (1.0 + T.exp2((-z) * Consts[0]))
        Silu[i] = z * sig
    return Silu


@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})
def silu_residual(Silu, Residual, N):
    Silu: T.Tensor([N], T.float32)
    Residual: T.Tensor([N], T.float32)
    Out = T.empty([N], T.bfloat16)
    with T.Kernel(N, threads=1) as i:
        silu = Silu[i]
        residual = Residual[i]
        Out[i] = residual + silu
    return Out


@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})
def fused_silu_no_residual(X, Gate, Residual, Consts, N):
    X: T.Tensor([N], T.float32)
    Gate: T.Tensor([N], T.float32)
    Residual: T.Tensor([N], T.float32)
    Consts: T.Tensor([1], T.float32)
    Out = T.empty([N], T.bfloat16)
    with T.Kernel(N, threads=1) as i:
        x = X[i]
        gate = Gate[i]
        residual = Residual[i]
        z = x * gate
        sig = 1.0 / (1.0 + T.exp2((-z) * Consts[0]))
        silu = z * sig
        Out[i] = silu
    return Out


# ---------------------------------------------------------------------------
# Family 3: FusedSwiglu (fused masked, 2-launch unfused masked, negative)
# ---------------------------------------------------------------------------

@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})
def fused_swiglu(X, Y, Consts, M, N):
    X: T.Tensor([N], T.float32)
    Y: T.Tensor([N], T.float32)
    Consts: T.Tensor([1], T.float32)
    Out = T.empty([M], T.bfloat16)
    with T.Kernel(M, threads=1) as i:
        sil_bf16 = T.alloc_fragment([1], T.bfloat16)
        x = T.if_then_else(i < N, X[i], 0.0)
        y = T.if_then_else(i < N, Y[i], 0.0)
        sig = 1.0 / (1.0 + T.exp2((-x) * Consts[0]))
        sil_bf16[0] = x * sig
        Out[i] = T.if_then_else(i < N, sil_bf16[0] * y, Out[i])
    return Out


@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})
def swiglu_silu_step(X, Consts, M, N):
    X: T.Tensor([N], T.float32)
    Consts: T.Tensor([1], T.float32)
    S = T.empty([M], T.bfloat16)
    with T.Kernel(M, threads=1) as i:
        x = T.if_then_else(i < N, X[i], 0.0)
        sig = 1.0 / (1.0 + T.exp2((-x) * Consts[0]))
        S[i] = T.if_then_else(i < N, x * sig, S[i])
    return S


@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})
def swiglu_mul_step(S, Y, M, N):
    S: T.Tensor([M], T.bfloat16)
    Y: T.Tensor([N], T.float32)
    Out = T.empty([M], T.bfloat16)
    with T.Kernel(M, threads=1) as i:
        z = T.if_then_else(i < N, S[i], 0.0)
        y = T.if_then_else(i < N, Y[i], 0.0)
        Out[i] = T.if_then_else(i < N, z * y, Out[i])
    return Out


@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})
def fused_swiglu_unmasked(X, Y, Consts, M, N):
    X: T.Tensor([N], T.float32)
    Y: T.Tensor([N], T.float32)
    Consts: T.Tensor([1], T.float32)
    Out = T.empty([M], T.bfloat16)
    with T.Kernel(M, threads=1) as i:
        sil_bf16 = T.alloc_fragment([1], T.bfloat16)
        x = T.if_then_else(i < N, X[i], 0.0)
        y = T.if_then_else(i < N, Y[i], 0.0)
        sig = 1.0 / (1.0 + T.exp2((-x) * Consts[0]))
        sil_bf16[0] = x * sig
        Out[i] = sil_bf16[0] * y
    return Out


# ---------------------------------------------------------------------------
# Pure-Python stdlib reference wrappers (no TVM/TileLang/PyTorch required)
# ---------------------------------------------------------------------------

LOG2_E = math.log2(math.e)


def _sigmoid_exp2(z: float) -> float:
    return 1.0 / (1.0 + (2.0 ** ((-z) * LOG2_E)))


def run_vector_add_ref(xs: Sequence[float], ys: Sequence[float]) -> list[float]:
    if len(xs) != len(ys):
        raise ValueError("expected equal-length vectors")
    return [float(x) + float(y) for x, y in zip(xs, ys)]


def run_vector_add_commuted_ref(xs: Sequence[float], ys: Sequence[float]) -> list[float]:
    if len(xs) != len(ys):
        raise ValueError("expected equal-length vectors")
    return [float(y) + float(x) for x, y in zip(xs, ys)]


def run_vector_add_tiled_ref(
    xs: Sequence[float], ys: Sequence[float], block: int, *, commuted: bool = False
) -> list[float]:
    if len(xs) != len(ys):
        raise ValueError("expected equal-length vectors")
    if block <= 0 or len(xs) % block != 0:
        raise ValueError("complete 1-D tile requires positive block dividing N")
    n = len(xs)
    out = [0.0] * n
    for bx in range(n // block):
        lo = bx * block
        a_shared = [float(xs[lo + j]) for j in range(block)]
        b_shared = [float(ys[lo + j]) for j in range(block)]
        c_local = [
            (b_shared[j] + a_shared[j]) if commuted else (a_shared[j] + b_shared[j])
            for j in range(block)
        ]
        c_shared = list(c_local)
        for j in range(block):
            out[lo + j] = c_shared[j]
    return out


def run_vector_sub_ref(xs: Sequence[float], ys: Sequence[float]) -> list[float]:
    if len(xs) != len(ys):
        raise ValueError("expected equal-length vectors")
    return [float(x) - float(y) for x, y in zip(xs, ys)]


def run_fused_silu_ref(
    xs: Sequence[float], gates: Sequence[float], residuals: Sequence[float]
) -> list[float]:
    if not (len(xs) == len(gates) == len(residuals)):
        raise ValueError("expected equal-length vectors")
    out: list[float] = []
    for x, g, r in zip(xs, gates, residuals):
        z = float(x) * float(g)
        sig = _sigmoid_exp2(z)
        out.append(float(r) + z * sig)
    return out


def run_unfused_silu_ref(
    xs: Sequence[float], gates: Sequence[float], residuals: Sequence[float]
) -> list[float]:
    if not (len(xs) == len(gates) == len(residuals)):
        raise ValueError("expected equal-length vectors")
    z_buf = [float(x) * float(g) for x, g in zip(xs, gates)]
    silu_buf = [z * _sigmoid_exp2(z) for z in z_buf]
    return [float(r) + s for s, r in zip(silu_buf, residuals)]


def run_fused_silu_no_residual_ref(
    xs: Sequence[float], gates: Sequence[float], residuals: Sequence[float]
) -> list[float]:
    if not (len(xs) == len(gates) == len(residuals)):
        raise ValueError("expected equal-length vectors")
    out: list[float] = []
    for x, g in zip(xs, gates):
        z = float(x) * float(g)
        out.append(z * _sigmoid_exp2(z))
    return out


def run_fused_swiglu_ref(
    xs: Sequence[float], ys: Sequence[float], out_init: Sequence[float]
) -> list[float]:
    n = len(xs)
    if len(ys) != n:
        raise ValueError("expected equal-length X and Y")
    m = len(out_init)
    if m < n:
        raise ValueError("padded output buffer length M must be >= N")
    out = [float(v) for v in out_init]
    for i in range(m):
        x = float(xs[i]) if i < n else 0.0
        y = float(ys[i]) if i < n else 0.0
        sig = _sigmoid_exp2(x)
        sil = x * sig
        if i < n:
            out[i] = sil * y
    return out


def run_unfused_swiglu_ref(
    xs: Sequence[float],
    ys: Sequence[float],
    s_init: Sequence[float],
    out_init: Sequence[float],
) -> tuple[list[float], list[float]]:
    n = len(xs)
    if len(ys) != n:
        raise ValueError("expected equal-length X and Y")
    m = len(out_init)
    if len(s_init) != m or m < n:
        raise ValueError("scratch and output buffers must have equal length M >= N")
    s_buf = [float(v) for v in s_init]
    for i in range(m):
        x = float(xs[i]) if i < n else 0.0
        sig = _sigmoid_exp2(x)
        if i < n:
            s_buf[i] = x * sig
    out = [float(v) for v in out_init]
    for i in range(m):
        z = s_buf[i] if i < n else 0.0
        y = float(ys[i]) if i < n else 0.0
        if i < n:
            out[i] = z * y
    return s_buf, out


def run_fused_swiglu_unmasked_ref(
    xs: Sequence[float], ys: Sequence[float], out_init: Sequence[float]
) -> list[float]:
    n = len(xs)
    if len(ys) != n:
        raise ValueError("expected equal-length X and Y")
    m = len(out_init)
    if m < n:
        raise ValueError("padded output buffer length M must be >= N")
    out = [float(v) for v in out_init]
    for i in range(m):
        x = float(xs[i]) if i < n else 0.0
        y = float(ys[i]) if i < n else 0.0
        sig = _sigmoid_exp2(x)
        out[i] = (x * sig) * y
    return out
