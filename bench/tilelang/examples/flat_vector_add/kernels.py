"""TileLang FlatVectorAdd worked example (#2585, Part A): masked 1-D FP32 addition.

Project-authored TileLang counterpart to `bench/examples/FlatVectorAdd/FlatVectorAdd.py`:
- `flat_vector_add`: active lanes `i < N` write `X[i] + Y[i]`; inactive tail lanes
  `N <= i < M` preserve `Out[i]`.
- `flat_vector_add_commuted`: commutes the sum to `Y[i] + X[i]` on active lanes `i < N`,
  preserving `Out[i]` on inactive tail lanes `N <= i < M`.
- Negative controls:
  1. `flat_vector_add_unmasked`: drops the `i < N` store guard (`Out[i] = x + y`),
     overwriting inactive tail lanes `N <= i < M` with `0.0` instead of preserving `Out[i]`.
  2. `flat_vector_sub`: replaces `x + y` with `x - y` on active lanes `i < N`.

Tail-handling contract difference vs Triton (`bench/examples/FlatVectorAdd/FlatVectorAdd.py`):
- Triton executes hardware-masked vector loads (`tl.load(ptr + offsets, mask=mask)`) across
  all `blockSize` lanes, producing undefined/masked values on inactive tail lanes
  `i >= nElements`, and executes a masked vector store (`tl.store(outReg + offsets, output,
  mask=mask)`) that skips the store entirely on inactive tail lanes (neither reading nor
  writing `out[i]`).
- TileLang's admitted scalar/expression DSL has no hardware-masked vector load/store
  primitive; instead, tail lanes `N <= i < M` are handled by explicit short-circuiting
  `T.if_then_else(i < N, ...)` guards:
  1. Loads `x = T.if_then_else(i < N, X[i], 0.0)` and `y = T.if_then_else(i < N, Y[i], 0.0)`
     short-circuit so `X[i]` and `Y[i]` are never indexed when `i >= N`, yielding the
     defined fallback `0.0` rather than Triton's undefined masked-load value.
  2. Store `Out[i] = T.if_then_else(i < N, x + y, Out[i])` preserves inactive tail lanes
     `N <= i < M` by reading and writing back `Out[i]`. Consequently, TileLang requires
     inactive tail cells `Out[N..M-1]` to hold readable `.fp32` cells in the input state
     (and passes them through `storeCell` under a non-trivial `RoundingModel`), whereas
     Triton leaves inactive tail cells completely untouched regardless of their initial tag.
  3. On active lanes `i < N` and on all exterior addresses `o >= M` or other regions,
     both frontends agree identically under exact real arithmetic (`RoundingModel.triv`);
     they also agree on inactive tail lanes `N <= i < M` whenever initial tail cells hold
     real/FP32 values.

Every kernel disables fast math (`TL_ENABLE_FAST_MATH: False`). Pure-Python reference
wrappers at the bottom run with stdlib Python 3 without `tvm`/`tilelang` installed.
No claim is made about IEEE-754 rounding or GPU runtime execution here.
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
def flat_vector_add(X, Y, M, N):
    X: T.Tensor([N], T.float32)
    Y: T.Tensor([N], T.float32)
    Out = T.empty([M], T.float32)
    with T.Kernel(M, threads=1) as i:
        x = T.if_then_else(i < N, X[i], 0.0)
        y = T.if_then_else(i < N, Y[i], 0.0)
        Out[i] = T.if_then_else(i < N, x + y, Out[i])
    return Out


@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})
def flat_vector_add_commuted(X, Y, M, N):
    X: T.Tensor([N], T.float32)
    Y: T.Tensor([N], T.float32)
    Out = T.empty([M], T.float32)
    with T.Kernel(M, threads=1) as i:
        x = T.if_then_else(i < N, X[i], 0.0)
        y = T.if_then_else(i < N, Y[i], 0.0)
        Out[i] = T.if_then_else(i < N, y + x, Out[i])
    return Out


@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})
def flat_vector_add_unmasked(X, Y, M, N):
    X: T.Tensor([N], T.float32)
    Y: T.Tensor([N], T.float32)
    Out = T.empty([M], T.float32)
    with T.Kernel(M, threads=1) as i:
        x = T.if_then_else(i < N, X[i], 0.0)
        y = T.if_then_else(i < N, Y[i], 0.0)
        Out[i] = x + y
    return Out


@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})
def flat_vector_sub(X, Y, M, N):
    X: T.Tensor([N], T.float32)
    Y: T.Tensor([N], T.float32)
    Out = T.empty([M], T.float32)
    with T.Kernel(M, threads=1) as i:
        x = T.if_then_else(i < N, X[i], 0.0)
        y = T.if_then_else(i < N, Y[i], 0.0)
        Out[i] = T.if_then_else(i < N, x - y, Out[i])
    return Out


# ---------------------------------------------------------------------------
# Pure-Python stdlib reference wrappers (no TVM/TileLang/PyTorch required)
# ---------------------------------------------------------------------------

def run_flat_vector_add_ref(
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
        if i < n:
            out[i] = x + y
    return out


def run_flat_vector_add_commuted_ref(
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
        if i < n:
            out[i] = y + x
    return out


def run_flat_vector_add_unmasked_ref(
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
        out[i] = x + y
    return out


def run_flat_vector_sub_ref(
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
        if i < n:
            out[i] = x - y
    return out
