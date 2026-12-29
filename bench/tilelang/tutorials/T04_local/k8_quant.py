"""Authored project kernel: TileLang single-GPU port of T04 K8 (`_quant_kernel`, #2587).

Mirrors the repaired `_quant_kernel` in Tutorial 04 source
`bench/dist/tutorials/T04/04-deepseek-infer-all2all-fixed.py` (lines 339-376, which adds the
missing row bound `off_m[:, None] < m` to `scale_mask` relative to `04-deepseek-infer-all2all.py`
lines 336-372). There is no upstream TileLang counterpart at pinned
`tile-ai/tilelang@35850c06875bcc84751417982bf7b4d662bafdbc`.

Deviation and scope disclosure vs Tutorial 04:
- **Divisibility / tail columns (`N % FP8_GSIZE != 0`):** This port matches Tutorial 04 **only
  when `FP8_GSIZE` divides `N` (`N % FP8_GSIZE == 0`, `NUM_GROUPS == N // FP8_GSIZE`)**. When
  `N % FP8_GSIZE != 0`, Tutorial 04 sets `NUM_GROUPS = N // FP8_GSIZE` (floor) and masks partial
  tail columns. The Lean theorems (`k8_quant_cta`, `k8_quant_grid`) explicitly restrict to
  `0 < fp8Gsize` and `numGroups * fp8Gsize = n`.
- **Grid / tile / parameter structure:** Tutorial 04's `BM = 16` row tile, `UNROLL_FACTOR = 4`
  `tl.static_range` loop, and reshapes are replaced by one CTA per `(row, g)` group on a
  `(GRID_M, NUM_GROUPS)` grid (with `M <= GRID_M` modeling padded row launches such as
  `ceil(M / BM) * BM` when `M % BM != 0`), with `NUM_GROUPS`, `GRID_M`, and `SCALE_ROWS` passed
  as explicit kernel parameters (`M <= SCALE_ROWS`, allowing exact `SCALE_ROWS = M` or
  guard-padded `GRID_M <= SCALE_ROWS` buffers).
- **FP8 / exact-real boundary:** Because FP8 (`float8_e4m3fn`) is outside the six admitted
  TileLang DSL tensor dtypes (`T.float32`, `T.float16`, `T.bfloat16`, `T.int32`, `T.int64`,
  `T.bool`) and outside `scripts/interp/gen_inputs.py`, `Input` is BF16 (`T.bfloat16`),
  `OutScale` is FP32 (`[SCALE_ROWS, NUM_GROUPS]`), and `Out` carries pre-FP8-cast FP32 values
  (`group.to(tl.float32) / scale`, matching the dual of `k9_dequant.py`). Exact real-number
  semantics (`R`) with abstract cast/store rounding (`RoundingModel`) only; no claim is made
  about IEEE-754/BF16/FP8 E4M3 rounding, clamping, subnormals, or all-zero group `0 / 0` NaN
  behavior (in Lean's exact reals `0 / 0 = 0`, whereas hardware produces NaN).

Kernels:
- `quant_kernel`: repaired 2-D groupwise quantizer computing `scale = absmax(group) * (1.0 / 448.0)`
  and storing `Out[row, g * FP8_GSIZE + j] = group_frag[j] / scale` and `OutScale[row, g] = scale`
  only when `row < M` (preserving all guard/exterior cells when `M <= row < GRID_M`).
- `quant_neg_drop_scale_row_guard` (negative control 1): drops `if row < M:` around
  `OutScale[row, g] = scale`, mirroring Tutorial 04's unrepaired `scale_mask` omission; fails
  out-of-bounds when `SCALE_ROWS = M` and clobbers guard rows with `0.0` when
  `M <= row < GRID_M <= SCALE_ROWS`.
- `quant_neg_no_fp8_max_inv` (negative control 2): drops `* (1.0 / 448.0)` (`scale = absmax_frag[0]`),
  disagreeing on both `OutScale` and `Out` by a factor of `448` on every nonzero group.

Every kernel disables fast math (`TL_ENABLE_FAST_MATH: False`). Pure-Python reference wrappers
at the bottom run with stdlib Python 3 without `tvm`/`tilelang` installed.
"""
from __future__ import annotations

import importlib
from typing import Sequence

try:
    tilelang = importlib.import_module("tilelang")
    T = importlib.import_module("tilelang.language")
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

FP8_MAX_INV = 1.0 / 448.0


@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})
def quant_kernel(Input, OutScale, M, N, NUM_GROUPS, FP8_GSIZE, GRID_M, SCALE_ROWS):
    Input: T.Tensor([M, N], T.bfloat16)
    OutScale: T.Tensor([SCALE_ROWS, NUM_GROUPS], T.float32)
    Out = T.empty([M, N], T.float32)
    with T.Kernel(GRID_M, NUM_GROUPS, threads=128) as (row, g):
        group_frag = T.alloc_fragment([FP8_GSIZE], T.float32)
        absmax_frag = T.alloc_fragment([1], T.float32)
        T.clear(group_frag)
        if row < M:
            T.copy(Input[row, g * FP8_GSIZE:(g + 1) * FP8_GSIZE], group_frag)
        T.reduce_absmax(group_frag, absmax_frag, dim=0, clear=True)
        scale = absmax_frag[0] * (1.0 / 448.0)
        if row < M:
            for j in T.Parallel(FP8_GSIZE):
                Out[row, g * FP8_GSIZE + j] = group_frag[j] / scale
        if row < M:
            OutScale[row, g] = scale
    return Out


@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})
def quant_neg_drop_scale_row_guard(Input, OutScale, M, N, NUM_GROUPS, FP8_GSIZE, GRID_M, SCALE_ROWS):
    Input: T.Tensor([M, N], T.bfloat16)
    OutScale: T.Tensor([SCALE_ROWS, NUM_GROUPS], T.float32)
    Out = T.empty([M, N], T.float32)
    with T.Kernel(GRID_M, NUM_GROUPS, threads=128) as (row, g):
        group_frag = T.alloc_fragment([FP8_GSIZE], T.float32)
        absmax_frag = T.alloc_fragment([1], T.float32)
        T.clear(group_frag)
        if row < M:
            T.copy(Input[row, g * FP8_GSIZE:(g + 1) * FP8_GSIZE], group_frag)
        T.reduce_absmax(group_frag, absmax_frag, dim=0, clear=True)
        scale = absmax_frag[0] * (1.0 / 448.0)
        if row < M:
            for j in T.Parallel(FP8_GSIZE):
                Out[row, g * FP8_GSIZE + j] = group_frag[j] / scale
        OutScale[row, g] = scale
    return Out


@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})
def quant_neg_no_fp8_max_inv(Input, OutScale, M, N, NUM_GROUPS, FP8_GSIZE, GRID_M, SCALE_ROWS):
    Input: T.Tensor([M, N], T.bfloat16)
    OutScale: T.Tensor([SCALE_ROWS, NUM_GROUPS], T.float32)
    Out = T.empty([M, N], T.float32)
    with T.Kernel(GRID_M, NUM_GROUPS, threads=128) as (row, g):
        group_frag = T.alloc_fragment([FP8_GSIZE], T.float32)
        absmax_frag = T.alloc_fragment([1], T.float32)
        T.clear(group_frag)
        if row < M:
            T.copy(Input[row, g * FP8_GSIZE:(g + 1) * FP8_GSIZE], group_frag)
        T.reduce_absmax(group_frag, absmax_frag, dim=0, clear=True)
        scale = absmax_frag[0]
        if row < M:
            for j in T.Parallel(FP8_GSIZE):
                Out[row, g * FP8_GSIZE + j] = group_frag[j] / scale
        if row < M:
            OutScale[row, g] = scale
    return Out


# ---------------------------------------------------------------------------
# Pure-Python stdlib reference wrappers (no TVM/TileLang/PyTorch required)
# ---------------------------------------------------------------------------

def _validate_quant_inputs(
    inp: Sequence[Sequence[float]],
    fp8_gsize: int,
    grid_m: int | None,
    scale_rows: int | None,
    scale_init: Sequence[Sequence[float]] | None,
) -> tuple[int, int, int, int, int, list[list[float]]]:
    if fp8_gsize <= 0:
        raise ValueError(f"fp8_gsize must be positive, got {fp8_gsize}")
    m = len(inp)
    if m == 0:
        raise ValueError("Input must have at least one row")
    n = len(inp[0])
    if n == 0 or n % fp8_gsize != 0:
        raise ValueError("N must be a positive multiple of fp8_gsize")
    for row in inp:
        if len(row) != n:
            raise ValueError("Input rows must have uniform width")
    num_groups = n // fp8_gsize
    gm = m if grid_m is None else grid_m
    sr = m if scale_rows is None else scale_rows
    if gm < m:
        raise ValueError(f"grid_m ({gm}) must be >= M ({m})")
    if sr < m:
        raise ValueError(f"scale_rows ({sr}) must be >= M ({m})")
    if scale_init is None:
        scales = [[0.0] * num_groups for _ in range(sr)]
    else:
        if len(scale_init) != sr or any(len(r) != num_groups for r in scale_init):
            raise ValueError("scale_init shape must equal (scale_rows, num_groups)")
        scales = [[float(v) for v in r] for r in scale_init]
    return m, n, num_groups, gm, sr, scales


def run_quant_ref(
    inp: Sequence[Sequence[float]],
    fp8_gsize: int,
    grid_m: int | None = None,
    scale_rows: int | None = None,
    scale_init: Sequence[Sequence[float]] | None = None,
) -> tuple[list[list[float]], list[list[float]]]:
    m, n, num_groups, gm, _sr, scales = _validate_quant_inputs(
        inp, fp8_gsize, grid_m, scale_rows, scale_init
    )
    out = [[0.0] * n for _ in range(m)]
    for row in range(gm):
        for g in range(num_groups):
            if row < m:
                grp = [float(inp[row][g * fp8_gsize + j]) for j in range(fp8_gsize)]
                scale = max(abs(x) for x in grp) * FP8_MAX_INV
                for j, x in enumerate(grp):
                    out[row][g * fp8_gsize + j] = 0.0 if scale == 0.0 else x / scale
                scales[row][g] = scale
    return out, scales


def run_quant_neg_drop_scale_row_guard_ref(
    inp: Sequence[Sequence[float]],
    fp8_gsize: int,
    grid_m: int,
    scale_rows: int,
    scale_init: Sequence[Sequence[float]] | None = None,
) -> tuple[list[list[float]], list[list[float]]]:
    m, n, num_groups, gm, sr, scales = _validate_quant_inputs(
        inp, fp8_gsize, grid_m, scale_rows, scale_init
    )
    if sr < gm:
        raise IndexError(
            f"unguarded OutScale write accesses row {gm - 1} outside scale_rows={sr}"
        )
    out = [[0.0] * n for _ in range(m)]
    for row in range(gm):
        for g in range(num_groups):
            if row < m:
                grp = [float(inp[row][g * fp8_gsize + j]) for j in range(fp8_gsize)]
            else:
                grp = [0.0] * fp8_gsize
            scale = max(abs(x) for x in grp) * FP8_MAX_INV
            if row < m:
                for j, x in enumerate(grp):
                    out[row][g * fp8_gsize + j] = 0.0 if scale == 0.0 else x / scale
            scales[row][g] = scale
    return out, scales


def run_quant_neg_no_fp8_max_inv_ref(
    inp: Sequence[Sequence[float]],
    fp8_gsize: int,
    grid_m: int | None = None,
    scale_rows: int | None = None,
    scale_init: Sequence[Sequence[float]] | None = None,
) -> tuple[list[list[float]], list[list[float]]]:
    m, n, num_groups, gm, _sr, scales = _validate_quant_inputs(
        inp, fp8_gsize, grid_m, scale_rows, scale_init
    )
    out = [[0.0] * n for _ in range(m)]
    for row in range(gm):
        for g in range(num_groups):
            if row < m:
                grp = [float(inp[row][g * fp8_gsize + j]) for j in range(fp8_gsize)]
                scale = max(abs(x) for x in grp)
                for j, x in enumerate(grp):
                    out[row][g * fp8_gsize + j] = 0.0 if scale == 0.0 else x / scale
                scales[row][g] = scale
    return out, scales
