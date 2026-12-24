"""Authored project kernel: TileLang single-GPU port of T04 K7 (`calc_gather_index._kernel`, #2587 Part 3B).

Mirrors `calc_gather_index._kernel` in the repaired Tutorial 04 source
`bench/dist/tutorials/T04/04-deepseek-infer-all2all-fixed.py` (lines 299-316; textually identical
to `04-deepseek-infer-all2all.py` lines 296-313, shifted by +3 lines). There is no upstream
TileLang counterpart at pinned `tile-ai/tilelang@35850c06875bcc84751417982bf7b4d662bafdbc`.

Deviation disclosure vs Tutorial 04:
- Tutorial `calc_gather_index._kernel` runs `BLOCK_SIZE = 1024` lanes per program with mask
  `offset < ntokens * topk` and `other=-1`, reads a 2-D `scatter_index`, and writes into a
  host-zeroed `gather_index` (`torch.zeros`).
- This port runs one single-thread CTA per offset (`offset in [0, TOTAL)`) with no lane mask
  on a flattened 1-D `ScatterIndex`, allocates `T.empty` output (relying on the permutation
  premise so every cell in `[0, ROW_END - ROW_START)` is written), binds `TOPK`, `ROW_START`,
  and `ROW_END` as compile-time parameters, and encodes `s >= ROW_START and s < ROW_END` as
  nested `if` statements (since `and` in `if` is TileScale-only in `VeriTile.TileLang`).

Kernels:
- `gather_index_kernel`: 1-D int32 kernel over `offset in [0, TOTAL)` reading `s = ScatterIndex[offset]`,
  checking `s >= ROW_START` and `s < ROW_END`, and storing `GatherIndex[s - ROW_START] = offset // TOPK`.
- `gather_index_neg_drop_row_start` (negative control 1): drops `- ROW_START` from the destination index
  (`GatherIndex[s] = offset // TOPK`), misplacing writes whenever `ROW_START > 0` (Lean negative theorem
  runs on a widened buffer `ROW_END <= OUT_LEN`; in the kernel's own `OUT_LEN = ROW_END - ROW_START`
  geometry it writes out of bounds).
- `gather_index_neg_no_topk_div` (negative control 2, memory-safe GPU control): drops `// TOPK`
  (`GatherIndex[s - ROW_START] = offset`), writing flat `(token, k)` positions instead of token indices
  whenever `TOPK >= 2`.

Every kernel disables fast math (`TL_ENABLE_FAST_MATH: False`). Pure-Python reference wrappers
at the bottom run with stdlib Python 3 without `tvm`/`tilelang` installed.
Exact signed 32-bit integer arithmetic; no floating-point claim.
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


@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})
def gather_index_kernel(ScatterIndex, TOTAL, TOPK, ROW_START, ROW_END, OUT_LEN):
    ScatterIndex: T.Tensor([TOTAL], T.int32)
    GatherIndex = T.empty([OUT_LEN], T.int32)
    with T.Kernel(TOTAL, threads=1) as offset:
        s = ScatterIndex[offset]
        if s >= ROW_START:
            if s < ROW_END:
                GatherIndex[s - ROW_START] = offset // TOPK
    return GatherIndex


@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})
def gather_index_neg_drop_row_start(ScatterIndex, TOTAL, TOPK, ROW_START, ROW_END, OUT_LEN):
    ScatterIndex: T.Tensor([TOTAL], T.int32)
    GatherIndex = T.empty([OUT_LEN], T.int32)
    with T.Kernel(TOTAL, threads=1) as offset:
        s = ScatterIndex[offset]
        if s >= ROW_START:
            if s < ROW_END:
                GatherIndex[s] = offset // TOPK
    return GatherIndex


@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})
def gather_index_neg_no_topk_div(ScatterIndex, TOTAL, TOPK, ROW_START, ROW_END, OUT_LEN):
    ScatterIndex: T.Tensor([TOTAL], T.int32)
    GatherIndex = T.empty([OUT_LEN], T.int32)
    with T.Kernel(TOTAL, threads=1) as offset:
        s = ScatterIndex[offset]
        if s >= ROW_START:
            if s < ROW_END:
                GatherIndex[s - ROW_START] = offset
    return GatherIndex


# ---------------------------------------------------------------------------
# Pure-Python stdlib reference wrappers (no TVM/TileLang/PyTorch required)
# ---------------------------------------------------------------------------

def scatter_from_exp_indices(exp_indices_flat: Sequence[int]) -> list[int]:
    """Host permutation matching `exp_indices.flatten().argsort(stable=True).argsort()` (T04:315-316)."""
    sorted_pos = [idx for idx, _ in sorted(enumerate(exp_indices_flat), key=lambda kv: kv[1])]
    scatter = [0] * len(sorted_pos)
    for rank_pos, flat_idx in enumerate(sorted_pos):
        scatter[flat_idx] = rank_pos
    return scatter


def run_gather_index_ref(
    scatter_index: Sequence[int],
    topk: int,
    row_start: int,
    row_end: int,
    out_init: Sequence[int] | None = None,
) -> list[int]:
    if topk <= 0:
        raise ValueError(f"topk must be positive, got {topk}")
    if row_start < 0 or row_end < row_start:
        raise ValueError(f"invalid row slice [{row_start}, {row_end})")
    out_len = row_end - row_start
    out = [0] * out_len if out_init is None else [int(v) for v in out_init]
    if len(out) < out_len:
        raise ValueError("out_init shorter than row_end - row_start")
    for offset, s in enumerate(scatter_index):
        si = int(s)
        if row_start <= si < row_end:
            out[si - row_start] = offset // topk
    return out


def run_gather_index_neg_drop_row_start_ref(
    scatter_index: Sequence[int],
    topk: int,
    row_start: int,
    row_end: int,
    out_init: Sequence[int],
) -> list[int]:
    if topk <= 0:
        raise ValueError(f"topk must be positive, got {topk}")
    out = [int(v) for v in out_init]
    if len(out) < row_end:
        raise ValueError("out_init must have length >= row_end for drop_row_start control")
    for offset, s in enumerate(scatter_index):
        si = int(s)
        if row_start <= si < row_end:
            out[si] = offset // topk
    return out


def run_gather_index_neg_no_topk_div_ref(
    scatter_index: Sequence[int],
    topk: int,
    row_start: int,
    row_end: int,
    out_init: Sequence[int] | None = None,
) -> list[int]:
    if topk <= 0:
        raise ValueError(f"topk must be positive, got {topk}")
    if row_start < 0 or row_end < row_start:
        raise ValueError(f"invalid row slice [{row_start}, {row_end})")
    out_len = row_end - row_start
    out = [0] * out_len if out_init is None else [int(v) for v in out_init]
    if len(out) < out_len:
        raise ValueError("out_init shorter than row_end - row_start")
    for offset, s in enumerate(scatter_index):
        si = int(s)
        if row_start <= si < row_end:
            out[si - row_start] = offset
    return out
