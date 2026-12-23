"""Shared List 71 (#2585) case matrix, source pins, and PyTorch reference specs.

Covers all five newly written List 71 Item 10.3a TileLang worked examples (each
packaged in its own per-source Protocol-1 batch per Owner List 71 Rule 10.6):
- `tilelang-l71-flat-vector-add-002` (`bench/tilelang/examples/flat_vector_add/kernels.py`)
- `tilelang-l71-float-dtype-add-002` (`bench/tilelang/examples/float_dtype_add/kernels.py`)
- `tilelang-l71-adam-update-002` (`bench/tilelang/examples/adam_update/kernels.py`)
- `tilelang-l71-float-dtype-softmax-001` (`bench/tilelang/examples/float_dtype_softmax/kernels.py`)
- `tilelang-l71-fused-layernorm-001` (`bench/tilelang/examples/fused_layernorm/kernels.py`)

alongside their unmodified Triton counterparts in `tilelang-examples-l71-triton-002`.

IMPORTANT (Reference Status):
`torch_reference` and `negative_expected_tensors` are Python/PyTorch
re-implementations of each kernel's mathematical specification; they are NOT
mechanically derived from Lean. Committed CPU unit tests in each per-source
batch tie them directly to the concrete closed Lean output-value witnesses in
each example's `Check.lean`.

This module performs no top-level `torch`, `triton`, or `tilelang` imports so
CPU-only unit tests and manifest generators run with stdlib Python 3 alone.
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
TRITON_BATCH_ID = "tilelang-examples-l71-triton-002"

LOG2_E = 1.0 / math.log(2.0)

SENTINELS = {
    "fp32": "0x7fc0dead",
    "fp16": "0x7ead",
    "bf16": "0x7fcd",
}

FAMILY_ORDER = (
    "flat_vector_add",
    "float_dtype_add",
    "adam_update",
    "float_dtype_softmax",
    "fused_layernorm",
)

FAMILY_BATCH_IDS = {
    "flat_vector_add": "tilelang-l71-flat-vector-add-002",
    "float_dtype_add": "tilelang-l71-float-dtype-add-002",
    "adam_update": "tilelang-l71-adam-update-002",
    "float_dtype_softmax": "tilelang-l71-float-dtype-softmax-001",
    "fused_layernorm": "tilelang-l71-fused-layernorm-001",
}

BATCH_ID_TO_FAMILY = {batch_id: family for family, batch_id in FAMILY_BATCH_IDS.items()}

FAMILY_TITLES = {
    "flat_vector_add": "FlatVectorAdd",
    "float_dtype_add": "FloatDTypeAdd",
    "adam_update": "AdamUpdateGridLaunch",
    "float_dtype_softmax": "FloatDTypeSoftmax",
    "fused_layernorm": "FusedLayerNorm",
}

# Exact repository-relative source files and pinned SHA-256 digests verified at launch.
SOURCE_PINS = {
    "bench/tilelang/examples/flat_vector_add/kernels.py": (
        "3e7206f23b035fa8a4d042c7272721bb4ae55ce1389bc2e58bacfbdd35754e8c"
    ),
    "bench/tilelang/examples/float_dtype_add/kernels.py": (
        "c2010df2f0ca7ba5948dd6b4adb49f48451becfc38a47e1d1fd9c8195dd670b2"
    ),
    "bench/tilelang/examples/adam_update/kernels.py": (
        "ad912af932e0dfa944847aa0e79c96f7927486329ede38f5dcb88eab7a87d4ce"
    ),
    "bench/tilelang/examples/float_dtype_softmax/kernels.py": (
        "cd34dae62b82008214b1fc64b92fc1c426248eae8509bf8292ba7e4a74472781"
    ),
    "bench/tilelang/examples/fused_layernorm/kernels.py": (
        "b8c9f7220e4ef95f55c9636259cad154077029abe3d68b546362fde44bcdede9"
    ),
    "bench/examples/FlatVectorAdd/FlatVectorAdd.py": (
        "7ad3b73c43f69c96dd488cb878016b702e5d1fd0684b83ac4a3e34fb393c8f22"
    ),
    "bench/examples/FloatDTypeAdd/FloatDTypeAdd.py": (
        "9864986a2fb41d5a0d2b8552f67202e1b8c71cc66d969caf08df3c9cc88d55cc"
    ),
    "bench/examples/AdamUpdateGridLaunch/AdamUpdateGridLaunch.py": (
        "7eb01b44b8ffd2374e1da2d6fa567c88c8224cd1cc8c5cd6bd50e01d114f761a"
    ),
    "bench/examples/FloatDTypeSoftmax/FloatDTypeSoftmax.py": (
        "240a4b52bed7c83ef867e13f834bf6a9b44d5ebf9b2e256a752c487daa35877e"
    ),
    "bench/examples/FusedLayerNorm/FusedLayerNorm.py": (
        "f1ac489a38d4d0f10a9d1388b87be02cc1d0b5d0d2cdd39796e573a197d8ebcd"
    ),
}

FLAT_ADD_TL = "bench/tilelang/examples/flat_vector_add/kernels.py"
FLOAT_ADD_TL = "bench/tilelang/examples/float_dtype_add/kernels.py"
ADAM_TL = "bench/tilelang/examples/adam_update/kernels.py"
SOFTMAX_TL = "bench/tilelang/examples/float_dtype_softmax/kernels.py"
LAYERNORM_TL = "bench/tilelang/examples/fused_layernorm/kernels.py"

FLAT_ADD_TR = "bench/examples/FlatVectorAdd/FlatVectorAdd.py"
FLOAT_ADD_TR = "bench/examples/FloatDTypeAdd/FloatDTypeAdd.py"
ADAM_TR = "bench/examples/AdamUpdateGridLaunch/AdamUpdateGridLaunch.py"
SOFTMAX_TR = "bench/examples/FloatDTypeSoftmax/FloatDTypeSoftmax.py"
LAYERNORM_TR = "bench/examples/FusedLayerNorm/FusedLayerNorm.py"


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
    family: str,
    op: str,
    control_kind: str,
    tilelang_source: str,
    triton_source: str | None,
    params: dict,
    inputs: list[dict],
    outputs: list[dict],
    must_disagree_outputs: tuple[str, ...] = (),
    allow_nonfinite: bool = False,
) -> dict:
    return {
        "id": case_id,
        "family": family,
        "tilelang_batch_id": FAMILY_BATCH_IDS[family],
        "op": op,
        "control_kind": control_kind,
        "has_triton_pair": triton_source is not None,
        "tilelang_source": tilelang_source,
        "triton_source": triton_source,
        "params": params,
        "inputs": inputs,
        "outputs": outputs,
        "must_disagree_outputs": tuple(must_disagree_outputs),
        "allow_nonfinite": allow_nonfinite,
    }


# Shared input templates ensuring byte-identical inputs across positive/variant/negative
# cases and across each per-source TileLang batch and `tilelang-examples-l71-triton-002`.
_FLAT_ADD_NORMAL_IN = [
    _inp("x", "fp32", [256], "normal", 258501),
    _inp("y", "fp32", [256], "normal", 258502),
]
_FLAT_ADD_BOUNDARY_IN = [
    _inp("x", "fp32", [100], "boundary", 258503),
    _inp("y", "fp32", [100], "boundary", 258504),
]

_FLOAT_ADD_NORMAL_IN = [
    _inp("x", "fp32", [256], "normal", 258511),
    _inp("y", "fp32", [256], "normal", 258512),
]
_FLOAT_ADD_SPECIAL_IN = [
    _inp("x", "fp32", [256], "special", 258513),
    _inp("y", "fp32", [256], "special", 258514),
]

# Exact binary32 Lion hyperparameters chosen so `2 * lr = 0.5 >> 1e-2` makes the
# `adam_update_wrong_sign` negative control unmistakably fail the tolerance gate.
_ADAM_PARAMS_NORMAL = {
    "m": 256,
    "n": 256,
    "block": 128,
    "lr": 0.25,
    "wd": 0.5,
    "beta1": 0.75,
    "beta2": 0.875,
}
_ADAM_PARAMS_BOUNDARY = {
    "m": 128,
    "n": 100,
    "block": 128,
    "lr": 0.25,
    "wd": 0.5,
    "beta1": 0.75,
    "beta2": 0.875,
}
_ADAM_NORMAL_IN = [
    _inp("p", "fp32", [256], "normal", 258521),
    _inp("grad", "fp32", [256], "normal", 258522),
    _inp("exp_avg", "fp32", [256], "normal", 258523),
]
_ADAM_BOUNDARY_IN = [
    _inp("p", "fp32", [128], "boundary", 258524),
    _inp("grad", "fp32", [100], "boundary", 258525),
    _inp("exp_avg", "fp32", [128], "boundary", 258526),
]
_ADAM_NORMAL_OUT = [
    _out("p_out", "fp32", [256]),
    _out("exp_avg_out", "fp32", [256]),
]
_ADAM_BOUNDARY_OUT = [
    _out("p_out", "fp32", [128]),
    _out("exp_avg_out", "fp32", [128]),
]

_SOFTMAX_NORMAL_IN = [_inp("x", "fp32", [4, 64], "normal", 258531)]
_SOFTMAX_SINGLE_ROW_IN = [_inp("x", "fp32", [1, 32], "boundary", 258532)]

_LAYERNORM_NORMAL_IN = [
    _inp("x", "fp32", [4, 64], "normal", 258541),
    _inp("gamma", "fp32", [64], "normal", 258542),
    _inp("beta", "fp32", [64], "normal", 258543),
]
_LAYERNORM_STRIDED_IN = [
    _inp("x", "fp32", [4, 48], "boundary", 258544),
    _inp("gamma", "fp32", [32], "boundary", 258545),
    _inp("beta", "fp32", [32], "boundary", 258546),
]

# ---------------------------------------------------------------------------
# List 71 (#2585) cases across all 5 per-source TileLang batches:
#   5 families x (2 positive + 2 variant + 1 negative) = 25 total TileLang cases
#   (20 Triton-paired positive/variant cases + 5 negative-control cross-front-end pairs)
# ---------------------------------------------------------------------------
L71_CASES = (
    # ---- Family 1: FlatVectorAdd (`tilelang-l71-flat-vector-add-002`) ----
    _case(
        "flat_vector_add/flat_vector_add/normal",
        family="flat_vector_add",
        op="flat_vector_add",
        control_kind="positive",
        tilelang_source=FLAT_ADD_TL,
        triton_source=FLAT_ADD_TR,
        params={"m": 256, "n": 256, "block": 64},
        inputs=_FLAT_ADD_NORMAL_IN,
        outputs=[_out("out", "fp32", [256])],
    ),
    _case(
        "flat_vector_add/flat_vector_add/boundary",
        family="flat_vector_add",
        op="flat_vector_add",
        control_kind="positive",
        tilelang_source=FLAT_ADD_TL,
        triton_source=FLAT_ADD_TR,
        params={"m": 128, "n": 100, "block": 64},
        inputs=_FLAT_ADD_BOUNDARY_IN,
        outputs=[_out("out", "fp32", [100])],
    ),
    _case(
        "flat_vector_add/flat_vector_add_commuted/normal",
        family="flat_vector_add",
        op="flat_vector_add_commuted",
        control_kind="variant",
        tilelang_source=FLAT_ADD_TL,
        triton_source=FLAT_ADD_TR,
        params={"m": 256, "n": 256, "block": 64},
        inputs=_FLAT_ADD_NORMAL_IN,
        outputs=[_out("out", "fp32", [256])],
    ),
    _case(
        "flat_vector_add/flat_vector_add_commuted/boundary",
        family="flat_vector_add",
        op="flat_vector_add_commuted",
        control_kind="variant",
        tilelang_source=FLAT_ADD_TL,
        triton_source=FLAT_ADD_TR,
        params={"m": 128, "n": 100, "block": 64},
        inputs=_FLAT_ADD_BOUNDARY_IN,
        outputs=[_out("out", "fp32", [100])],
    ),
    _case(
        "flat_vector_add/flat_vector_sub/normal",
        family="flat_vector_add",
        op="flat_vector_sub",
        control_kind="negative",
        tilelang_source=FLAT_ADD_TL,
        triton_source=None,
        params={"m": 256, "n": 256},
        inputs=_FLAT_ADD_NORMAL_IN,
        outputs=[_out("out", "fp32", [256])],
        must_disagree_outputs=("out",),
    ),
    # ---- Family 2: FloatDTypeAdd (`tilelang-l71-float-dtype-add-002`) ----
    _case(
        "float_dtype_add/float_add/normal",
        family="float_dtype_add",
        op="float_add",
        control_kind="positive",
        tilelang_source=FLOAT_ADD_TL,
        triton_source=FLOAT_ADD_TR,
        params={"n": 256, "block": 128},
        inputs=_FLOAT_ADD_NORMAL_IN,
        outputs=[_out("out", "fp32", [256])],
    ),
    _case(
        "float_dtype_add/float_add/special",
        family="float_dtype_add",
        op="float_add",
        control_kind="positive",
        tilelang_source=FLOAT_ADD_TL,
        triton_source=FLOAT_ADD_TR,
        params={"n": 256, "block": 128},
        inputs=_FLOAT_ADD_SPECIAL_IN,
        outputs=[_out("out", "fp32", [256])],
        allow_nonfinite=True,
    ),
    _case(
        "float_dtype_add/float_add_commuted/normal",
        family="float_dtype_add",
        op="float_add_commuted",
        control_kind="variant",
        tilelang_source=FLOAT_ADD_TL,
        triton_source=FLOAT_ADD_TR,
        params={"n": 256, "block": 128},
        inputs=_FLOAT_ADD_NORMAL_IN,
        outputs=[_out("out", "fp32", [256])],
    ),
    _case(
        "float_dtype_add/float_add_commuted/special",
        family="float_dtype_add",
        op="float_add_commuted",
        control_kind="variant",
        tilelang_source=FLOAT_ADD_TL,
        triton_source=FLOAT_ADD_TR,
        params={"n": 256, "block": 128},
        inputs=_FLOAT_ADD_SPECIAL_IN,
        outputs=[_out("out", "fp32", [256])],
        allow_nonfinite=True,
    ),
    _case(
        "float_dtype_add/float_sub/normal",
        family="float_dtype_add",
        op="float_sub",
        control_kind="negative",
        tilelang_source=FLOAT_ADD_TL,
        triton_source=None,
        params={"n": 256},
        inputs=_FLOAT_ADD_NORMAL_IN,
        outputs=[_out("out", "fp32", [256])],
        must_disagree_outputs=("out",),
    ),
    # ---- Family 3: AdamUpdateGridLaunch (`tilelang-l71-adam-update-002`) ----
    _case(
        "adam_update/adam_update/normal",
        family="adam_update",
        op="adam_update",
        control_kind="positive",
        tilelang_source=ADAM_TL,
        triton_source=ADAM_TR,
        params=dict(_ADAM_PARAMS_NORMAL),
        inputs=_ADAM_NORMAL_IN,
        outputs=_ADAM_NORMAL_OUT,
    ),
    _case(
        "adam_update/adam_update/boundary",
        family="adam_update",
        op="adam_update",
        control_kind="positive",
        tilelang_source=ADAM_TL,
        triton_source=ADAM_TR,
        params=dict(_ADAM_PARAMS_BOUNDARY),
        inputs=_ADAM_BOUNDARY_IN,
        outputs=_ADAM_BOUNDARY_OUT,
    ),
    _case(
        "adam_update/adam_update_commuted/normal",
        family="adam_update",
        op="adam_update_commuted",
        control_kind="variant",
        tilelang_source=ADAM_TL,
        triton_source=ADAM_TR,
        params=dict(_ADAM_PARAMS_NORMAL),
        inputs=_ADAM_NORMAL_IN,
        outputs=_ADAM_NORMAL_OUT,
    ),
    _case(
        "adam_update/adam_update_commuted/boundary",
        family="adam_update",
        op="adam_update_commuted",
        control_kind="variant",
        tilelang_source=ADAM_TL,
        triton_source=ADAM_TR,
        params=dict(_ADAM_PARAMS_BOUNDARY),
        inputs=_ADAM_BOUNDARY_IN,
        outputs=_ADAM_BOUNDARY_OUT,
    ),
    _case(
        "adam_update/adam_update_wrong_sign/normal",
        family="adam_update",
        op="adam_update_wrong_sign",
        control_kind="negative",
        tilelang_source=ADAM_TL,
        triton_source=None,
        params={k: v for k, v in _ADAM_PARAMS_NORMAL.items() if k != "block"},
        inputs=_ADAM_NORMAL_IN,
        outputs=_ADAM_NORMAL_OUT,
        must_disagree_outputs=("p_out",),
    ),
    # ---- Family 4: FloatDTypeSoftmax (`tilelang-l71-float-dtype-softmax-001`) ----
    _case(
        "float_dtype_softmax/stable_softmax_fp32/normal",
        family="float_dtype_softmax",
        op="stable_softmax_fp32",
        control_kind="positive",
        tilelang_source=SOFTMAX_TL,
        triton_source=SOFTMAX_TR,
        params={"m": 4, "b": 64},
        inputs=_SOFTMAX_NORMAL_IN,
        outputs=[_out("out", "fp32", [4, 64])],
    ),
    _case(
        "float_dtype_softmax/stable_softmax_fp32/single_row",
        family="float_dtype_softmax",
        op="stable_softmax_fp32",
        control_kind="positive",
        tilelang_source=SOFTMAX_TL,
        triton_source=SOFTMAX_TR,
        params={"m": 1, "b": 32},
        inputs=_SOFTMAX_SINGLE_ROW_IN,
        outputs=[_out("out", "fp32", [1, 32])],
    ),
    _case(
        "float_dtype_softmax/reciprocal_softmax_fp32/normal",
        family="float_dtype_softmax",
        op="reciprocal_softmax_fp32",
        control_kind="variant",
        tilelang_source=SOFTMAX_TL,
        triton_source=SOFTMAX_TR,
        params={"m": 4, "b": 64},
        inputs=_SOFTMAX_NORMAL_IN,
        outputs=[_out("out", "fp32", [4, 64])],
    ),
    _case(
        "float_dtype_softmax/reciprocal_softmax_fp32/single_row",
        family="float_dtype_softmax",
        op="reciprocal_softmax_fp32",
        control_kind="variant",
        tilelang_source=SOFTMAX_TL,
        triton_source=SOFTMAX_TR,
        params={"m": 1, "b": 32},
        inputs=_SOFTMAX_SINGLE_ROW_IN,
        outputs=[_out("out", "fp32", [1, 32])],
    ),
    _case(
        "float_dtype_softmax/unnormalized_softmax_fp32/normal",
        family="float_dtype_softmax",
        op="unnormalized_softmax_fp32",
        control_kind="negative",
        tilelang_source=SOFTMAX_TL,
        triton_source=None,
        params={"m": 4, "b": 64},
        inputs=_SOFTMAX_NORMAL_IN,
        outputs=[_out("out", "fp32", [4, 64])],
        must_disagree_outputs=("out",),
    ),
    # ---- Family 5: FusedLayerNorm (`tilelang-l71-fused-layernorm-001`) ----
    _case(
        "fused_layernorm/two_pass_layernorm/normal",
        family="fused_layernorm",
        op="two_pass_layernorm",
        control_kind="positive",
        tilelang_source=LAYERNORM_TL,
        triton_source=LAYERNORM_TR,
        params={"m": 4, "n": 64, "s": 64, "eps": 1e-5},
        inputs=_LAYERNORM_NORMAL_IN,
        outputs=[_out("out", "bf16", [4, 64])],
    ),
    _case(
        "fused_layernorm/two_pass_layernorm/boundary",
        family="fused_layernorm",
        op="two_pass_layernorm",
        control_kind="positive",
        tilelang_source=LAYERNORM_TL,
        triton_source=LAYERNORM_TR,
        params={"m": 4, "n": 32, "s": 48, "eps": 1e-5},
        inputs=_LAYERNORM_STRIDED_IN,
        outputs=[_out("out", "bf16", [4, 32])],
    ),
    _case(
        "fused_layernorm/fused_layernorm/normal",
        family="fused_layernorm",
        op="fused_layernorm",
        control_kind="variant",
        tilelang_source=LAYERNORM_TL,
        triton_source=LAYERNORM_TR,
        params={"m": 4, "n": 64, "s": 64, "eps": 1e-5},
        inputs=_LAYERNORM_NORMAL_IN,
        outputs=[_out("out", "bf16", [4, 64])],
    ),
    _case(
        "fused_layernorm/fused_layernorm/boundary",
        family="fused_layernorm",
        op="fused_layernorm",
        control_kind="variant",
        tilelang_source=LAYERNORM_TL,
        triton_source=LAYERNORM_TR,
        params={"m": 4, "n": 32, "s": 48, "eps": 1e-5},
        inputs=_LAYERNORM_STRIDED_IN,
        outputs=[_out("out", "bf16", [4, 32])],
    ),
    _case(
        "fused_layernorm/layernorm_no_beta/normal",
        family="fused_layernorm",
        op="layernorm_no_beta",
        control_kind="negative",
        tilelang_source=LAYERNORM_TL,
        triton_source=None,
        params={"m": 4, "n": 64, "s": 64, "eps": 1e-5},
        inputs=_LAYERNORM_NORMAL_IN,
        outputs=[_out("out", "bf16", [4, 64])],
        must_disagree_outputs=("out",),
    ),
)

CASE_BY_ID = {spec["id"]: spec for spec in L71_CASES}
if len(CASE_BY_ID) != len(L71_CASES):
    raise AssertionError("duplicate case id in L71_CASES")

CASES_BY_FAMILY = {
    family: tuple(spec for spec in L71_CASES if spec["family"] == family)
    for family in FAMILY_ORDER
}
PAIRED_CASES = tuple(spec for spec in L71_CASES if spec["has_triton_pair"])
PAIRED_BY_FAMILY = {
    family: tuple(spec for spec in PAIRED_CASES if spec["family"] == family)
    for family in FAMILY_ORDER
}
NEGATIVE_CASES = tuple(spec for spec in L71_CASES if spec["control_kind"] == "negative")
NEGATIVE_CONTROL_KINDS = ("negative",)

# Expected-to-disagree cross-front-end control pairs (one per source family):
# each pairs a mutated TileLang negative-control case against the positive Triton
# counterpart on byte-identical input SHA-256 digests.
NEGATIVE_XFE_PAIRS = (
    {
        "id": "flat_vector_add/flat_vector_sub_vs_flat_vector_add/normal",
        "family": "flat_vector_add",
        "tilelang_batch_id": FAMILY_BATCH_IDS["flat_vector_add"],
        "tilelang_case_id": "flat_vector_add/flat_vector_sub/normal",
        "triton_case_id": "flat_vector_add/flat_vector_add/normal",
        "must_disagree_outputs": ("out",),
    },
    {
        "id": "float_dtype_add/float_sub_vs_float_add/normal",
        "family": "float_dtype_add",
        "tilelang_batch_id": FAMILY_BATCH_IDS["float_dtype_add"],
        "tilelang_case_id": "float_dtype_add/float_sub/normal",
        "triton_case_id": "float_dtype_add/float_add/normal",
        "must_disagree_outputs": ("out",),
    },
    {
        "id": "adam_update/adam_update_wrong_sign_vs_adam_update/normal",
        "family": "adam_update",
        "tilelang_batch_id": FAMILY_BATCH_IDS["adam_update"],
        "tilelang_case_id": "adam_update/adam_update_wrong_sign/normal",
        "triton_case_id": "adam_update/adam_update/normal",
        "must_disagree_outputs": ("p_out",),
    },
    {
        "id": "float_dtype_softmax/unnormalized_vs_stable_softmax_fp32/normal",
        "family": "float_dtype_softmax",
        "tilelang_batch_id": FAMILY_BATCH_IDS["float_dtype_softmax"],
        "tilelang_case_id": "float_dtype_softmax/unnormalized_softmax_fp32/normal",
        "triton_case_id": "float_dtype_softmax/stable_softmax_fp32/normal",
        "must_disagree_outputs": ("out",),
    },
    {
        "id": "fused_layernorm/layernorm_no_beta_vs_two_pass_layernorm/normal",
        "family": "fused_layernorm",
        "tilelang_batch_id": FAMILY_BATCH_IDS["fused_layernorm"],
        "tilelang_case_id": "fused_layernorm/layernorm_no_beta/normal",
        "triton_case_id": "fused_layernorm/two_pass_layernorm/normal",
        "must_disagree_outputs": ("out",),
    },
)

NEGATIVE_XFE_BY_FAMILY = {
    pair["family"]: pair for pair in NEGATIVE_XFE_PAIRS
}


def materialize_inputs(inputs_spec: list[dict], sha_cache: dict | None = None) -> list[dict]:
    """Attach pinned `gen_inputs` SHA-256 digests to input descriptors."""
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
            digest = gen_inputs.generate(spec["dtype"], spec["shape"], spec["gen"]).sha256()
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

    For negative controls (`control_kind == "negative"`), this writes the positive
    specification output so `judge.py` checks BOTH disagreement with the positive
    specification and agreement with the mutated-kernel expectation.
    """
    import torch

    op = spec["op"]
    params = spec["params"]

    if op in (
        "flat_vector_add",
        "flat_vector_add_commuted",
        "flat_vector_sub",
        "float_add",
        "float_add_commuted",
        "float_sub",
    ):
        outputs["out"].copy_(inputs["x"].to(torch.float32) + inputs["y"].to(torch.float32))
        return

    if op in ("adam_update", "adam_update_commuted", "adam_update_wrong_sign"):
        n = params["n"]
        lr = float(params["lr"])
        wd = float(params["wd"])
        beta1 = float(params["beta1"])
        beta2 = float(params["beta2"])
        p_all = inputs["p"].to(torch.float32).clone()
        ea_all = inputs["exp_avg"].to(torch.float32).clone()
        p = p_all[:n]
        grad = inputs["grad"].to(torch.float32)
        ea = ea_all[:n]
        p_decayed = p * (1.0 - lr * wd)
        diff = ea - grad
        update = diff * beta1 + grad
        neg_lr = torch.full_like(update, -lr)
        pos_lr = torch.full_like(update, lr)
        zero = torch.zeros_like(update)
        step = torch.where(update != 0.0, torch.where(update > 0.0, neg_lr, pos_lr), zero)
        p_all[:n] = p_decayed + step
        ea_all[:n] = diff * beta2 + grad
        outputs["p_out"].copy_(p_all)
        outputs["exp_avg_out"].copy_(ea_all)
        return

    if op in ("stable_softmax_fp32", "reciprocal_softmax_fp32", "unnormalized_softmax_fp32"):
        x = inputs["x"].to(torch.float32)
        shifted = x - x.amax(dim=-1, keepdim=True)
        exps = torch.exp(shifted)
        outputs["out"].copy_(exps / exps.sum(dim=-1, keepdim=True))
        return

    if op in ("two_pass_layernorm", "fused_layernorm", "layernorm_no_beta"):
        n = params["n"]
        eps = float(params["eps"])
        x = inputs["x"][:, :n].to(torch.float32)
        gamma = inputs["gamma"].to(torch.float32)
        beta = inputs["beta"].to(torch.float32)
        mu = x.sum(dim=-1, keepdim=True) / float(n)
        diff = x - mu
        var = (diff * diff).sum(dim=-1, keepdim=True) / float(n)
        rstd = 1.0 / torch.sqrt(var + eps)
        y = diff * rstd * gamma + beta
        outputs["out"].copy_(y.to(torch.bfloat16))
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


def negative_expected_values(op: str, decoded_inputs: dict[str, list[float]], params: dict) -> dict[str, list[float]]:
    """Pure-Python re-implementation of each mutated negative-control kernel's output."""
    if op in ("flat_vector_sub", "float_sub"):
        xs = decoded_inputs["x"]
        ys = decoded_inputs["y"]
        return {"out": [float(a) - float(b) for a, b in zip(xs, ys)]}

    if op == "adam_update_wrong_sign":
        m = params["m"]
        n = params["n"]
        lr = float(params["lr"])
        wd = float(params["wd"])
        beta1 = float(params["beta1"])
        beta2 = float(params["beta2"])
        p_in = decoded_inputs["p"]
        grad_in = decoded_inputs["grad"]
        ea_in = decoded_inputs["exp_avg"]
        p_out = [float(v) for v in p_in]
        ea_out = [float(v) for v in ea_in]
        for i in range(m):
            if i < n:
                p = float(p_in[i])
                g = float(grad_in[i])
                ea = float(ea_in[i])
                p_decayed = p * (1.0 - lr * wd)
                diff = ea - g
                update = diff * beta1 + g
                if update != 0.0:
                    step = lr if update > 0.0 else -lr
                else:
                    step = 0.0
                p_out[i] = p_decayed + step
                ea_out[i] = diff * beta2 + g
        return {"p_out": p_out, "exp_avg_out": ea_out}

    if op == "unnormalized_softmax_fp32":
        m = params["m"]
        b = params["b"]
        flat = decoded_inputs["x"]
        out: list[float] = []
        for r in range(m):
            row = flat[r * b : (r + 1) * b]
            peak = max(row)
            out.extend(math.pow(2.0, (x - peak) * LOG2_E) for x in row)
        return {"out": out}

    if op == "layernorm_no_beta":
        m = params["m"]
        n = params["n"]
        s = params["s"]
        eps = float(params["eps"])
        flat_x = decoded_inputs["x"]
        gamma = decoded_inputs["gamma"]
        out = []
        for r in range(m):
            row = flat_x[r * s : r * s + n]
            mu = sum(row) / float(n)
            var = sum((v - mu) * (v - mu) for v in row) / float(n)
            rstd = 1.0 / math.sqrt(var + eps)
            out.extend((row[j] - mu) * rstd * gamma[j] for j in range(n))
        return {"out": out}

    raise ValueError(f"op {op!r} is not a negative control")


def negative_expected_tensors(test: dict, spec: dict) -> dict[str, object]:
    """Generate expected mutated-kernel output `tensorfile.Tensor`s for a negative control."""
    if str(SCRIPTS) not in sys.path:
        sys.path.insert(0, str(SCRIPTS))
    from interp import compare as interp_compare, gen_inputs, tensorfile

    decoded_inputs: dict[str, list[float]] = {}
    for inp_spec in test["inputs"]:
        tensor = gen_inputs.generate(inp_spec["dtype"], inp_spec["shape"], inp_spec["gen"])
        if tensor.sha256() != inp_spec["sha256"]:
            raise ValueError(
                f"{test['id']}: input {inp_spec['name']!r} sha256 mismatch while building negative expectation"
            )
        decoded_inputs[inp_spec["name"]] = list(interp_compare.decode(tensor)[0])

    expected_vals = negative_expected_values(spec["op"], decoded_inputs, spec["params"])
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
