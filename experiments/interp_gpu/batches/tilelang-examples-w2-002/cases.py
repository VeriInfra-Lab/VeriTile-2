"""Shared Wave 2 case matrix, source pins, and PyTorch reference specs for #235.

Covers all landed K-L.3 (`bench/tilelang/examples/reduce/kernels.py`, #230),
K-L.4 (`bench/tilelang/examples/softmax/kernels.py`, #231), and K-L.5
(`bench/tilelang/examples/logsumexp/kernels.py` and `welford/kernels.py`, #232)
TileLang kernels, along with their K-L.7 (#234) and K-L.5 Triton counterparts
under `bench/examples/`.

IMPORTANT (Reference Status):
`torch_reference` and `negative_expected_tensors` are Python/PyTorch
re-implementations of each kernel's specification; they are NOT mechanically
derived from Lean. Committed CPU unit tests in `test_tilelang_examples_w2.py`
tie them directly to the concrete closed Lean output-value witnesses cited in
each batch `README.md`.

This module performs no top-level `torch` or `tilelang` imports so CPU-only
unit tests and manifest generators run with stdlib Python 3 alone.
"""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
import struct
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
SCRIPTS = ROOT / "scripts"

TILELANG_PIN = "35850c06875bcc84751417982bf7b4d662bafdbc"
TRITON_PIN = "3.5.1"

# Issue #2372 Tier-A stated boundaries (observed in judged Wave 2 bundles #2368, #2369, #2370):
# (A) NaN inputs lie outside the real-valued Lean model; keep the PyTorch reference unchanged
#     and classify `reduce/row_wise_max/special` apart from agree/disagree as `out_of_model_scope`.
# (B) `welford_twopass` is refused by TileLang LayoutInference on fragment `ones_f` at pinned
#     commit `35850c06875bcc84751417982bf7b4d662bafdbc`; keep the quoted source unchanged and
#     classify those entries apart from agree/disagree as `compile_refusal` (#1709 candidate).
OUT_OF_MODEL_SCOPE_CASE_IDS = frozenset({
    "reduce/row_wise_max/special",
})
STATED_COMPILE_REFUSAL_CASE_IDS = frozenset({
    "welford/welford_twopass/single_row",
    "welford/welford_twopass/single_row_boundary",
    "welford/welford_twopass/multi_row",
})
STATED_COMPILE_REFUSAL_PAIR_IDS = frozenset({
    "welford/online_vs_twopass/single_row",
    "welford/online_vs_twopass/multi_row",
})
WELFORD_TWOPASS_COMPILE_REFUSAL_SIGNATURE = (
    "The layout for fragment ones_f can not be inferred correctly"
)

LOG2_E = 1.0 / math.log(2.0)
LN_2 = math.log(2.0)

SENTINELS = {
    "fp32": "0x7fc0dead",
    "fp16": "0x7ead",
    "bf16": "0x7fcd",
}

# Exact repository-relative source files and pinned SHA-256 digests verified at launch.
SOURCE_PINS = {
    "bench/tilelang/examples/reduce/kernels.py": (
        "d35bd2f6e82cff5328a38831e2e57fbc57c95f0531bf90f1a423d507c278551d"
    ),
    "bench/tilelang/examples/softmax/kernels.py": (
        "201b950066947eebc3b1b2289d080a91f4bf895a39861c3c554df2a0a10cc73a"
    ),
    "bench/tilelang/examples/logsumexp/kernels.py": (
        "9de47822cf61bbc3cf852910eef7b73d4792e9830d982b64679548ef0dae094f"
    ),
    "bench/tilelang/examples/welford/kernels.py": (
        "f0033e0f0f57acd962ac7ca8c4ab86ddfe58b99a148d3fceae62ec90b70d7339"
    ),
    "bench/examples/RowWiseSum/RowWiseSum.py": (
        "a847d56fafcd803927dedc7cccd6d4e3da12b75c60acb76cd67d3dace4e8a30e"
    ),
    "bench/examples/RowWiseMax/RowWiseMax.py": (
        "104f0c446d89470a9a0433e639a31b34063bf30f62e68c455e5e26ea410fdbbb"
    ),
    "bench/examples/SoftmaxStable/SoftmaxStable.py": (
        "5e6d4376bd80d5d861aac5d3829e193246b296d4d7c36331a646fd11a16c56c6"
    ),
    "bench/examples/OnlineSoftmax/OnlineSoftmax.py": (
        "dc40b50e23c94cb33a07fd4f9a6c8142ba9f2ad02d6446d9fffaca1d5e2f4bf2"
    ),
    "bench/examples/StableLogSumExp/StableLogSumExp.py": (
        "81398cb404781c43e9eac779c340757780a8fba429fc1cd01dc1f83b4977d6e7"
    ),
    "bench/examples/Welford/Welford.py": (
        "5b021702042d4df0bf7213b5dabec155956f757dc489268d057273fbc9f51601"
    ),
}

REDUCE_TL = "bench/tilelang/examples/reduce/kernels.py"
SOFTMAX_TL = "bench/tilelang/examples/softmax/kernels.py"
LOGSUMEXP_TL = "bench/tilelang/examples/logsumexp/kernels.py"
WELFORD_TL = "bench/tilelang/examples/welford/kernels.py"

ROWSUM_TR = "bench/examples/RowWiseSum/RowWiseSum.py"
ROWMAX_TR = "bench/examples/RowWiseMax/RowWiseMax.py"
SOFTMAX_STABLE_TR = "bench/examples/SoftmaxStable/SoftmaxStable.py"
ONLINE_SOFTMAX_TR = "bench/examples/OnlineSoftmax/OnlineSoftmax.py"
LOGSUMEXP_TR = "bench/examples/StableLogSumExp/StableLogSumExp.py"
WELFORD_TR = "bench/examples/Welford/Welford.py"


def verify_pinned_source(rel_path: str, expected_sha256: str | None = None, root: Path = ROOT) -> Path:
    """Resolve `rel_path` under `root` and verify its pinned SHA-256 digest."""
    if rel_path not in SOURCE_PINS:
        raise ValueError(f"unregistered source path {rel_path!r}")
    pinned = SOURCE_PINS[rel_path]
    if expected_sha256 is not None and expected_sha256 != pinned:
        raise ValueError(f"source_sha256 mismatch for {rel_path}: {expected_sha256} != {pinned}")
    path = (root / rel_path).resolve()
    if not path.is_relative_to(root.resolve()) or not path.is_file():
        raise ValueError(f"pinned source missing or outside repository: {rel_path}")
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != pinned:
        raise ValueError(f"source digest drift for {rel_path}: {actual} != {pinned}")
    return path


def _inp(name: str, dtype: str, shape: list[int], cls: str, seed: int, **extra) -> dict:
    gen = {"class": cls, "seed": seed, **extra}
    return {"name": name, "dtype": dtype, "shape": list(shape), "gen": gen}


def _out(name: str, dtype: str, shape: list[int]) -> dict:
    return {"name": name, "dtype": dtype, "shape": list(shape), "sentinel": SENTINELS[dtype]}


def _case(
    case_id: str,
    *,
    wave_group: str,
    family: str,
    op: str,
    control_kind: str,
    tilelang_source: str,
    triton_source: str | None,
    params: dict,
    inputs: list[dict],
    outputs: list[dict],
    triton_outputs: list[dict] | None = None,
    kl7_pair: str | None = None,
    must_disagree_outputs: tuple[str, ...] = (),
    allow_nonfinite: bool = False,
) -> dict:
    return {
        "id": case_id,
        "wave_group": wave_group,
        "family": family,
        "op": op,
        "control_kind": control_kind,
        "has_triton_pair": triton_source is not None,
        "tilelang_source": tilelang_source,
        "triton_source": triton_source,
        "kl7_pair": kl7_pair,
        "params": params,
        "inputs": inputs,
        "outputs": outputs,
        "triton_outputs": outputs if triton_outputs is None else triton_outputs,
        "must_disagree_outputs": tuple(must_disagree_outputs),
        "allow_nonfinite": allow_nonfinite,
    }


# Shared input templates ensuring byte-identical inputs across paired cases and agree pairs.
_REDUCE_NORMAL_IN = [_inp("x", "fp32", [4, 32], "normal", 235100)]
_REDUCE_STRIDED_IN = [_inp("x", "fp32", [4, 48], "boundary", 235101)]
_REDUCE_SPECIAL_IN = [_inp("x", "fp32", [8, 4], "special", 235103)]

_SOFTMAX_NORMAL_IN = [_inp("x", "fp32", [4, 32], "normal", 235110)]
_SOFTMAX_BOUNDARY_IN = [_inp("x", "fp32", [3, 16], "boundary", 235111)]

_LSE_NORMAL_IN = [_inp("x", "fp32", [4, 128], "normal", 235120)]
# Seed 235129 on [8, 4] hits all three guarded_logsumexp branches: keep, simplify, fallback.
_LSE_BOUNDARY_IN = [_inp("x", "fp32", [8, 4], "boundary", 235129)]

_WELFORD_SINGLE_NORMAL_IN = [_inp("x", "fp32", [1, 128], "normal", 235131)]
_WELFORD_SINGLE_BOUNDARY_IN = [_inp("x", "fp32", [1, 32], "boundary", 235132)]
_WELFORD_MULTI_NORMAL_IN = [_inp("x", "fp32", [4, 128], "normal", 235133)]
_WELFORD_NEG_IN = [_inp("x", "fp32", [4, 16], "normal", 235130)]

_WELFORD_SINGLE_TL_OUT = [
    _out("mean", "bf16", [1]),
    _out("m2", "fp32", [1]),
    _out("var", "bf16", [1]),
]
_WELFORD_SINGLE_TR_OUT = [
    _out("mean", "bf16", [1]),
    _out("var", "bf16", [1]),
]
_WELFORD_MULTI_TL_OUT = [
    _out("mean", "bf16", [4]),
    _out("m2", "fp32", [4]),
    _out("var", "bf16", [4]),
]


# ---------------------------------------------------------------------------
# Wave 2 cases:
#   11 K-L.3 reduce + 8 K-L.4 softmax + 8 K-L.5 logsumexp + 8 K-L.5 welford = 35 total
#   (30 positive/variant + 5 negative controls; 28 Triton-paired cases)
# ---------------------------------------------------------------------------
WAVE2_CASES = (
    # ---- K-L.3: RowWiseSum & RowWiseMax (5 TileLang kernels) ----
    _case(
        "reduce/row_wise_sum/normal",
        wave_group="K-L.3",
        family="reduce",
        op="row_wise_sum",
        control_kind="positive",
        tilelang_source=REDUCE_TL,
        triton_source=ROWSUM_TR,
        kl7_pair="Pair 4: RowWiseSum",
        params={"m": 4, "n": 32, "b": 32},
        inputs=_REDUCE_NORMAL_IN,
        outputs=[_out("out", "fp32", [4])],
    ),
    _case(
        "reduce/row_wise_sum/boundary",
        wave_group="K-L.3",
        family="reduce",
        op="row_wise_sum",
        control_kind="positive",
        tilelang_source=REDUCE_TL,
        triton_source=ROWSUM_TR,
        kl7_pair="Pair 4: RowWiseSum",
        params={"m": 4, "n": 48, "b": 32},
        inputs=_REDUCE_STRIDED_IN,
        outputs=[_out("out", "fp32", [4])],
    ),
    _case(
        "reduce/row_wise_sum/special",
        wave_group="K-L.3",
        family="reduce",
        op="row_wise_sum",
        control_kind="positive",
        tilelang_source=REDUCE_TL,
        triton_source=ROWSUM_TR,
        kl7_pair="Pair 4: RowWiseSum",
        params={"m": 8, "n": 4, "b": 4},
        inputs=_REDUCE_SPECIAL_IN,
        outputs=[_out("out", "fp32", [8])],
        allow_nonfinite=True,
    ),
    _case(
        "reduce/row_wise_sum_reversed/normal",
        wave_group="K-L.3",
        family="reduce",
        op="row_wise_sum_reversed",
        control_kind="variant",
        tilelang_source=REDUCE_TL,
        triton_source=ROWSUM_TR,
        kl7_pair="Pair 4: RowWiseSum",
        params={"m": 4, "n": 32, "b": 32},
        inputs=_REDUCE_NORMAL_IN,
        outputs=[_out("out", "fp32", [4])],
    ),
    _case(
        "reduce/row_wise_sum_reversed/boundary",
        wave_group="K-L.3",
        family="reduce",
        op="row_wise_sum_reversed",
        control_kind="variant",
        tilelang_source=REDUCE_TL,
        triton_source=ROWSUM_TR,
        kl7_pair="Pair 4: RowWiseSum",
        params={"m": 4, "n": 48, "b": 32},
        inputs=_REDUCE_STRIDED_IN,
        outputs=[_out("out", "fp32", [4])],
    ),
    _case(
        "reduce/row_wise_max/normal",
        wave_group="K-L.3",
        family="reduce",
        op="row_wise_max",
        control_kind="positive",
        tilelang_source=REDUCE_TL,
        triton_source=ROWMAX_TR,
        kl7_pair="Pair 5: RowWiseMax",
        params={"m": 4, "n": 32, "b": 32},
        inputs=_REDUCE_NORMAL_IN,
        outputs=[_out("out", "fp32", [4])],
    ),
    _case(
        "reduce/row_wise_max/boundary",
        wave_group="K-L.3",
        family="reduce",
        op="row_wise_max",
        control_kind="positive",
        tilelang_source=REDUCE_TL,
        triton_source=ROWMAX_TR,
        kl7_pair="Pair 5: RowWiseMax",
        params={"m": 4, "n": 48, "b": 32},
        inputs=_REDUCE_STRIDED_IN,
        outputs=[_out("out", "fp32", [4])],
    ),
    _case(
        "reduce/row_wise_max/special",
        wave_group="K-L.3",
        family="reduce",
        op="row_wise_max",
        control_kind="positive",
        tilelang_source=REDUCE_TL,
        triton_source=ROWMAX_TR,
        kl7_pair="Pair 5: RowWiseMax",
        params={"m": 8, "n": 4, "b": 4},
        inputs=_REDUCE_SPECIAL_IN,
        outputs=[_out("out", "fp32", [8])],
        allow_nonfinite=True,
    ),
    _case(
        "reduce/row_wise_max_inlined/normal",
        wave_group="K-L.3",
        family="reduce",
        op="row_wise_max_inlined",
        control_kind="variant",
        tilelang_source=REDUCE_TL,
        triton_source=ROWMAX_TR,
        kl7_pair="Pair 5: RowWiseMax",
        params={"m": 4, "n": 32, "b": 32},
        inputs=_REDUCE_NORMAL_IN,
        outputs=[_out("out", "fp32", [4])],
    ),
    _case(
        "reduce/row_wise_max_inlined/boundary",
        wave_group="K-L.3",
        family="reduce",
        op="row_wise_max_inlined",
        control_kind="variant",
        tilelang_source=REDUCE_TL,
        triton_source=ROWMAX_TR,
        kl7_pair="Pair 5: RowWiseMax",
        params={"m": 4, "n": 48, "b": 32},
        inputs=_REDUCE_STRIDED_IN,
        outputs=[_out("out", "fp32", [4])],
    ),
    _case(
        "reduce/row_wise_sum_wrong_axis/normal",
        wave_group="K-L.3",
        family="reduce",
        op="row_wise_sum_wrong_axis",
        control_kind="negative_refusal_or_disagree",
        tilelang_source=REDUCE_TL,
        triton_source=None,
        kl7_pair="Negative: WrongAxis",
        params={"m": 4, "n": 32, "b": 32},
        inputs=_REDUCE_NORMAL_IN,
        outputs=[_out("out", "fp32", [4])],
        must_disagree_outputs=("out",),
    ),
    # ---- K-L.4: SoftmaxStable & OnlineSoftmax (4 TileLang kernels) ----
    _case(
        "softmax/naive_softmax/normal",
        wave_group="K-L.4",
        family="softmax",
        op="naive_softmax",
        control_kind="positive",
        tilelang_source=SOFTMAX_TL,
        triton_source=SOFTMAX_STABLE_TR,
        kl7_pair="Pair 6: SoftmaxStable",
        params={"m": 4, "b": 32},
        inputs=_SOFTMAX_NORMAL_IN,
        outputs=[_out("out", "bf16", [4, 32])],
    ),
    _case(
        "softmax/naive_softmax/boundary",
        wave_group="K-L.4",
        family="softmax",
        op="naive_softmax",
        control_kind="positive",
        tilelang_source=SOFTMAX_TL,
        triton_source=SOFTMAX_STABLE_TR,
        kl7_pair="Pair 6: SoftmaxStable",
        params={"m": 3, "b": 16},
        inputs=_SOFTMAX_BOUNDARY_IN,
        outputs=[_out("out", "bf16", [3, 16])],
    ),
    _case(
        "softmax/stable_softmax/normal",
        wave_group="K-L.4",
        family="softmax",
        op="stable_softmax",
        control_kind="variant",
        tilelang_source=SOFTMAX_TL,
        triton_source=SOFTMAX_STABLE_TR,
        kl7_pair="Pair 6: SoftmaxStable",
        params={"m": 4, "b": 32},
        inputs=_SOFTMAX_NORMAL_IN,
        outputs=[_out("out", "bf16", [4, 32])],
    ),
    _case(
        "softmax/stable_softmax/boundary",
        wave_group="K-L.4",
        family="softmax",
        op="stable_softmax",
        control_kind="variant",
        tilelang_source=SOFTMAX_TL,
        triton_source=SOFTMAX_STABLE_TR,
        kl7_pair="Pair 6: SoftmaxStable",
        params={"m": 3, "b": 16},
        inputs=_SOFTMAX_BOUNDARY_IN,
        outputs=[_out("out", "bf16", [3, 16])],
    ),
    _case(
        "softmax/batch_softmax/normal",
        wave_group="K-L.4",
        family="softmax",
        op="batch_softmax",
        control_kind="positive",
        tilelang_source=SOFTMAX_TL,
        triton_source=ONLINE_SOFTMAX_TR,
        kl7_pair="Pair 7: OnlineSoftmax",
        params={"m": 4, "b": 32},
        inputs=_SOFTMAX_NORMAL_IN,
        outputs=[_out("out", "fp32", [4, 32])],
    ),
    _case(
        "softmax/batch_softmax/boundary",
        wave_group="K-L.4",
        family="softmax",
        op="batch_softmax",
        control_kind="positive",
        tilelang_source=SOFTMAX_TL,
        triton_source=ONLINE_SOFTMAX_TR,
        kl7_pair="Pair 7: OnlineSoftmax",
        params={"m": 3, "b": 16},
        inputs=_SOFTMAX_BOUNDARY_IN,
        outputs=[_out("out", "fp32", [3, 16])],
    ),
    _case(
        "softmax/online_softmax/normal",
        wave_group="K-L.4",
        family="softmax",
        op="online_softmax",
        control_kind="variant",
        tilelang_source=SOFTMAX_TL,
        triton_source=ONLINE_SOFTMAX_TR,
        kl7_pair="Pair 7: OnlineSoftmax",
        params={"m": 4, "b": 32},
        inputs=_SOFTMAX_NORMAL_IN,
        outputs=[_out("out", "fp32", [4, 32])],
    ),
    _case(
        "softmax/online_softmax/boundary",
        wave_group="K-L.4",
        family="softmax",
        op="online_softmax",
        control_kind="variant",
        tilelang_source=SOFTMAX_TL,
        triton_source=ONLINE_SOFTMAX_TR,
        kl7_pair="Pair 7: OnlineSoftmax",
        params={"m": 3, "b": 16},
        inputs=_SOFTMAX_BOUNDARY_IN,
        outputs=[_out("out", "fp32", [3, 16])],
    ),
    # ---- K-L.5: StableLogSumExp (5 TileLang kernels) ----
    _case(
        "logsumexp/direct_logsumexp/normal",
        wave_group="K-L.5",
        family="logsumexp",
        op="direct_logsumexp",
        control_kind="positive",
        tilelang_source=LOGSUMEXP_TL,
        triton_source=LOGSUMEXP_TR,
        params={"m": 4, "n": 128},
        inputs=_LSE_NORMAL_IN,
        outputs=[_out("out", "bf16", [4])],
    ),
    _case(
        "logsumexp/direct_logsumexp/boundary",
        wave_group="K-L.5",
        family="logsumexp",
        op="direct_logsumexp",
        control_kind="positive",
        tilelang_source=LOGSUMEXP_TL,
        triton_source=LOGSUMEXP_TR,
        params={"m": 8, "n": 4},
        inputs=_LSE_BOUNDARY_IN,
        outputs=[_out("out", "bf16", [8])],
    ),
    _case(
        "logsumexp/stable_logsumexp/normal",
        wave_group="K-L.5",
        family="logsumexp",
        op="stable_logsumexp",
        control_kind="variant",
        tilelang_source=LOGSUMEXP_TL,
        triton_source=LOGSUMEXP_TR,
        params={"m": 4, "n": 128},
        inputs=_LSE_NORMAL_IN,
        outputs=[_out("out", "bf16", [4])],
    ),
    _case(
        "logsumexp/stable_logsumexp/boundary",
        wave_group="K-L.5",
        family="logsumexp",
        op="stable_logsumexp",
        control_kind="variant",
        tilelang_source=LOGSUMEXP_TL,
        triton_source=LOGSUMEXP_TR,
        params={"m": 8, "n": 4},
        inputs=_LSE_BOUNDARY_IN,
        outputs=[_out("out", "bf16", [8])],
    ),
    _case(
        "logsumexp/guarded_logsumexp/normal",
        wave_group="K-L.5",
        family="logsumexp",
        op="guarded_logsumexp",
        control_kind="variant",
        tilelang_source=LOGSUMEXP_TL,
        triton_source=LOGSUMEXP_TR,
        params={"m": 4, "n": 128},
        inputs=_LSE_NORMAL_IN,
        outputs=[_out("out", "bf16", [4])],
    ),
    _case(
        "logsumexp/guarded_logsumexp/boundary",
        wave_group="K-L.5",
        family="logsumexp",
        op="guarded_logsumexp",
        control_kind="variant",
        tilelang_source=LOGSUMEXP_TL,
        triton_source=LOGSUMEXP_TR,
        params={"m": 8, "n": 4},
        inputs=_LSE_BOUNDARY_IN,
        outputs=[_out("out", "bf16", [8])],
    ),
    _case(
        "logsumexp/missing_max/normal",
        wave_group="K-L.5",
        family="logsumexp",
        op="logsumexp_missing_max",
        control_kind="negative_disagree",
        tilelang_source=LOGSUMEXP_TL,
        triton_source=None,
        params={"m": 4, "n": 128},
        inputs=_LSE_NORMAL_IN,
        outputs=[_out("out", "bf16", [4])],
        must_disagree_outputs=("out",),
    ),
    _case(
        "logsumexp/wrong_reduce/normal",
        wave_group="K-L.5",
        family="logsumexp",
        op="logsumexp_wrong_reduce",
        control_kind="negative_disagree",
        tilelang_source=LOGSUMEXP_TL,
        triton_source=None,
        params={"m": 4, "n": 128},
        inputs=_LSE_NORMAL_IN,
        outputs=[_out("out", "bf16", [4])],
        must_disagree_outputs=("out",),
    ),
    # ---- K-L.5: Welford (4 TileLang kernels; single-row paired with Triton, multi-row TileLang) ----
    _case(
        "welford/welford_online/single_row",
        wave_group="K-L.5",
        family="welford",
        op="welford_online",
        control_kind="positive",
        tilelang_source=WELFORD_TL,
        triton_source=WELFORD_TR,
        params={"m": 1, "n": 128},
        inputs=_WELFORD_SINGLE_NORMAL_IN,
        outputs=_WELFORD_SINGLE_TL_OUT,
        triton_outputs=_WELFORD_SINGLE_TR_OUT,
    ),
    _case(
        "welford/welford_online/single_row_boundary",
        wave_group="K-L.5",
        family="welford",
        op="welford_online",
        control_kind="positive",
        tilelang_source=WELFORD_TL,
        triton_source=WELFORD_TR,
        params={"m": 1, "n": 32},
        inputs=_WELFORD_SINGLE_BOUNDARY_IN,
        outputs=_WELFORD_SINGLE_TL_OUT,
        triton_outputs=_WELFORD_SINGLE_TR_OUT,
    ),
    _case(
        "welford/welford_online/multi_row",
        wave_group="K-L.5",
        family="welford",
        op="welford_online",
        control_kind="positive",
        tilelang_source=WELFORD_TL,
        triton_source=None,
        params={"m": 4, "n": 128},
        inputs=_WELFORD_MULTI_NORMAL_IN,
        outputs=_WELFORD_MULTI_TL_OUT,
    ),
    _case(
        "welford/welford_twopass/single_row",
        wave_group="K-L.5",
        family="welford",
        op="welford_twopass",
        control_kind="variant",
        tilelang_source=WELFORD_TL,
        triton_source=WELFORD_TR,
        params={"m": 1, "n": 128},
        inputs=_WELFORD_SINGLE_NORMAL_IN,
        outputs=_WELFORD_SINGLE_TL_OUT,
        triton_outputs=_WELFORD_SINGLE_TR_OUT,
    ),
    _case(
        "welford/welford_twopass/single_row_boundary",
        wave_group="K-L.5",
        family="welford",
        op="welford_twopass",
        control_kind="variant",
        tilelang_source=WELFORD_TL,
        triton_source=WELFORD_TR,
        params={"m": 1, "n": 32},
        inputs=_WELFORD_SINGLE_BOUNDARY_IN,
        outputs=_WELFORD_SINGLE_TL_OUT,
        triton_outputs=_WELFORD_SINGLE_TR_OUT,
    ),
    _case(
        "welford/welford_twopass/multi_row",
        wave_group="K-L.5",
        family="welford",
        op="welford_twopass",
        control_kind="variant",
        tilelang_source=WELFORD_TL,
        triton_source=None,
        params={"m": 4, "n": 128},
        inputs=_WELFORD_MULTI_NORMAL_IN,
        outputs=_WELFORD_MULTI_TL_OUT,
    ),
    _case(
        "welford/welford_online_sq_delta/normal",
        wave_group="K-L.5",
        family="welford",
        op="welford_online_sq_delta",
        control_kind="negative_disagree",
        tilelang_source=WELFORD_TL,
        triton_source=None,
        params={"m": 4, "n": 16},
        inputs=_WELFORD_NEG_IN,
        outputs=_WELFORD_MULTI_TL_OUT,
        must_disagree_outputs=("m2", "var"),
    ),
    _case(
        "welford/welford_online_reset_in_loop/normal",
        wave_group="K-L.5",
        family="welford",
        op="welford_online_reset_in_loop",
        control_kind="negative_disagree",
        tilelang_source=WELFORD_TL,
        triton_source=None,
        params={"m": 4, "n": 16},
        inputs=_WELFORD_NEG_IN,
        outputs=_WELFORD_MULTI_TL_OUT,
        must_disagree_outputs=("m2", "var"),
    ),
)

CASE_BY_ID = {spec["id"]: spec for spec in WAVE2_CASES}
if len(CASE_BY_ID) != len(WAVE2_CASES):
    raise AssertionError("duplicate case id in WAVE2_CASES")

PAIRED_CASES = tuple(spec for spec in WAVE2_CASES if spec["has_triton_pair"])
NEGATIVE_CONTROL_KINDS = ("negative_disagree", "negative_refusal_or_disagree")

# Same-environment TileLang original vs comparison-variant pairs for native Protocol 1 `mode: "agree"`.
AGREE_PAIRS = (
    {
        "id": "reduce/row_wise_sum_vs_reversed/normal",
        "wave_group": "K-L.3",
        "original_case_id": "reduce/row_wise_sum/normal",
        "candidate_case_id": "reduce/row_wise_sum_reversed/normal",
    },
    {
        "id": "reduce/row_wise_sum_vs_reversed/boundary",
        "wave_group": "K-L.3",
        "original_case_id": "reduce/row_wise_sum/boundary",
        "candidate_case_id": "reduce/row_wise_sum_reversed/boundary",
    },
    {
        "id": "reduce/row_wise_max_vs_inlined/normal",
        "wave_group": "K-L.3",
        "original_case_id": "reduce/row_wise_max/normal",
        "candidate_case_id": "reduce/row_wise_max_inlined/normal",
    },
    {
        "id": "reduce/row_wise_max_vs_inlined/boundary",
        "wave_group": "K-L.3",
        "original_case_id": "reduce/row_wise_max/boundary",
        "candidate_case_id": "reduce/row_wise_max_inlined/boundary",
    },
    {
        "id": "softmax/naive_vs_stable/normal",
        "wave_group": "K-L.4",
        "original_case_id": "softmax/naive_softmax/normal",
        "candidate_case_id": "softmax/stable_softmax/normal",
    },
    {
        "id": "softmax/naive_vs_stable/boundary",
        "wave_group": "K-L.4",
        "original_case_id": "softmax/naive_softmax/boundary",
        "candidate_case_id": "softmax/stable_softmax/boundary",
    },
    {
        "id": "softmax/batch_vs_online/normal",
        "wave_group": "K-L.4",
        "original_case_id": "softmax/batch_softmax/normal",
        "candidate_case_id": "softmax/online_softmax/normal",
    },
    {
        "id": "softmax/batch_vs_online/boundary",
        "wave_group": "K-L.4",
        "original_case_id": "softmax/batch_softmax/boundary",
        "candidate_case_id": "softmax/online_softmax/boundary",
    },
    {
        "id": "logsumexp/direct_vs_stable/normal",
        "wave_group": "K-L.5",
        "original_case_id": "logsumexp/direct_logsumexp/normal",
        "candidate_case_id": "logsumexp/stable_logsumexp/normal",
    },
    {
        "id": "logsumexp/stable_vs_guarded/normal",
        "wave_group": "K-L.5",
        "original_case_id": "logsumexp/stable_logsumexp/normal",
        "candidate_case_id": "logsumexp/guarded_logsumexp/normal",
    },
    {
        "id": "logsumexp/stable_vs_guarded/boundary",
        "wave_group": "K-L.5",
        "original_case_id": "logsumexp/stable_logsumexp/boundary",
        "candidate_case_id": "logsumexp/guarded_logsumexp/boundary",
    },
    {
        "id": "welford/online_vs_twopass/single_row",
        "wave_group": "K-L.5",
        "original_case_id": "welford/welford_online/single_row",
        "candidate_case_id": "welford/welford_twopass/single_row",
    },
    {
        "id": "welford/online_vs_twopass/multi_row",
        "wave_group": "K-L.5",
        "original_case_id": "welford/welford_online/multi_row",
        "candidate_case_id": "welford/welford_twopass/multi_row",
    },
)

AGREE_PAIR_BY_ID = {pair["id"]: pair for pair in AGREE_PAIRS}


def materialize_inputs(inputs_spec: list[dict], sha_cache: dict | None = None) -> list[dict]:
    """Attach exact `gen_inputs` SHA-256 digests to input descriptors."""
    if str(SCRIPTS) not in sys.path:
        sys.path.insert(0, str(SCRIPTS))
    from interp import gen_inputs

    if sha_cache is None:
        sha_cache = {}
    out = []
    for spec in inputs_spec:
        key = (
            spec["dtype"],
            tuple(spec["shape"]),
            tuple(sorted(spec["gen"].items())),
        )
        digest = sha_cache.get(key)
        if digest is None:
            tensor = gen_inputs.generate(spec["dtype"], spec["shape"], spec["gen"])
            digest = tensor.sha256()
            sha_cache[key] = digest
        out.append({
            "name": spec["name"],
            "dtype": spec["dtype"],
            "shape": list(spec["shape"]),
            "gen": dict(spec["gen"]),
            "sha256": digest,
        })
    return out


def torch_reference(inputs: dict, outputs: dict, spec: dict) -> None:
    """PyTorch re-implementation of each kernel's positive mathematical specification.

    For negative controls (`control_kind` in `NEGATIVE_CONTROL_KINDS`), this writes the
    positive specification output so the development-side judge can verify both that
    the mutated GPU kernel disagrees with the positive spec and that a forced-positive
    output fails the judge.
    """
    import torch

    op = spec["op"]
    params = spec["params"]

    if op in ("row_wise_sum", "row_wise_sum_reversed", "row_wise_sum_wrong_axis"):
        b = params["b"]
        x = inputs["x"][:, :b].to(torch.float32)
        outputs["out"].copy_(x.sum(dim=1).to(torch.float32))
        return

    if op in ("row_wise_max", "row_wise_max_inlined"):
        b = params["b"]
        x = inputs["x"][:, :b].to(torch.float32)
        outputs["out"].copy_(x.amax(dim=1).to(torch.float32))
        return

    if op in ("naive_softmax", "stable_softmax"):
        x = inputs["x"].to(torch.float32)
        outputs["out"].copy_(torch.softmax(x, dim=1).to(torch.bfloat16))
        return

    if op in ("batch_softmax", "online_softmax"):
        x = inputs["x"].to(torch.float32)
        outputs["out"].copy_(torch.softmax(x, dim=1).to(torch.float32))
        return

    if op in (
        "direct_logsumexp",
        "stable_logsumexp",
        "guarded_logsumexp",
        "logsumexp_missing_max",
        "logsumexp_wrong_reduce",
    ):
        x = inputs["x"].to(torch.float32)
        outputs["out"].copy_(torch.logsumexp(x, dim=1).to(torch.bfloat16))
        return

    if op in (
        "welford_online",
        "welford_twopass",
        "welford_online_sq_delta",
        "welford_online_reset_in_loop",
    ):
        n = params["n"]
        x = inputs["x"].to(torch.float32)
        mu = x.mean(dim=1)
        diff = x - mu.unsqueeze(1)
        m2 = (diff * diff).sum(dim=1)
        var = m2 / float(n)
        if "mean" in outputs:
            outputs["mean"].copy_(mu.to(torch.bfloat16))
        if "m2" in outputs:
            outputs["m2"].copy_(m2.to(torch.float32))
        if "var" in outputs:
            outputs["var"].copy_(var.to(torch.bfloat16))
        return

    raise ValueError(f"unsupported op {op!r}")


def _pack_floats(dtype: str, values: list[float]) -> bytes:
    if str(SCRIPTS) not in sys.path:
        sys.path.insert(0, str(SCRIPTS))
    from interp import gen_inputs

    out = bytearray()
    for v in values:
        if dtype == "fp32":
            out += struct.pack("<f", float(v))
        elif dtype == "bf16":
            out += gen_inputs.encode_float("bf16", float(v))
        else:
            raise ValueError(f"unsupported negative-reference dtype {dtype!r}")
    return bytes(out)


def negative_expected_values(op: str, rows: list[list[float]], params: dict) -> dict[str, list[float]]:
    """Pure-Python re-implementation of each mutated negative-control kernel's output."""
    if op == "row_wise_sum_wrong_axis":
        return {"out": [float(row[0]) for row in rows]}

    if op == "logsumexp_missing_max":
        out = []
        for row in rows:
            m = max(row)
            s = sum(math.pow(2.0, (x - m) * LOG2_E) for x in row)
            out.append(math.log2(s) * LN_2)
        return {"out": out}

    if op == "logsumexp_wrong_reduce":
        out = []
        for row in rows:
            m = max(row)
            s = max(math.pow(2.0, (x - m) * LOG2_E) for x in row)
            out.append(m + math.log2(s) * LN_2)
        return {"out": out}

    if op == "welford_online_sq_delta":
        means, m2s, vars_ = [], [], []
        for row in rows:
            cnt = 0.0
            mean = 0.0
            m2 = 0.0
            for x in row:
                cnt += 1.0
                delta = x - mean
                mean = mean + delta / cnt
                m2 = m2 + delta * delta
            means.append(mean)
            m2s.append(m2)
            vars_.append(m2 / cnt)
        return {"mean": means, "m2": m2s, "var": vars_}

    if op == "welford_online_reset_in_loop":
        means, m2s, vars_ = [], [], []
        for row in rows:
            cnt = 0.0
            mean = 0.0
            m2 = 0.0
            for x in row:
                m2 = 0.0
                cnt += 1.0
                delta = x - mean
                mean = mean + delta / cnt
                delta2 = x - mean
                m2 = m2 + delta * delta2
            means.append(mean)
            m2s.append(m2)
            vars_.append(m2 / cnt)
        return {"mean": means, "m2": m2s, "var": vars_}

    raise ValueError(f"op {op!r} is not a negative control")


def negative_expected_tensors(test: dict, spec: dict) -> dict[str, object]:
    """Generate expected mutated-kernel output `tensorfile.Tensor`s for a negative control."""
    if str(SCRIPTS) not in sys.path:
        sys.path.insert(0, str(SCRIPTS))
    from interp import compare as interp_compare, gen_inputs, tensorfile

    x_spec, = test["inputs"]
    x_tensor = gen_inputs.generate(x_spec["dtype"], x_spec["shape"], x_spec["gen"])
    if x_tensor.sha256() != x_spec["sha256"]:
        raise ValueError(f"{test['id']}: input sha256 mismatch while building negative expectation")
    flat = interp_compare.decode(x_tensor)[0]
    m, n = x_spec["shape"]
    rows = [list(flat[r * n : (r + 1) * n]) for r in range(m)]
    expected_vals = negative_expected_values(spec["op"], rows, spec["params"])
    tensors = {}
    for out_spec in test["outputs"]:
        name = out_spec["name"]
        vals = expected_vals[name]
        tensors[name] = tensorfile.Tensor(
            out_spec["dtype"],
            tuple(out_spec["shape"]),
            _pack_floats(out_spec["dtype"], vals),
        )
    return tensors
