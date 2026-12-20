"""Shared Wave-1 case definitions, source pins, and Torch references for Issue #235.

Covers all landed K-L.2 (`bench/tilelang/examples/elementwise/kernels.py`, #229) and
K-L.6 (`bench/tilelang/examples/families/kernels.py`, #233) kernels alongside their
Triton counterparts under `bench/examples/` and `bench/tritonbench_g/`.

Wave 2 (K-L.3 #230, K-L.4 #231, K-L.5 #232) will be added in a follow-up batch set
once those PRs land on `main`.

This module performs no top-level `torch`, `triton`, or `tilelang` imports so CPU-only
unit tests and manifest generators run with stdlib Python 3 alone.
"""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
SCRIPTS = ROOT / "scripts"

TILELANG_PIN = "35850c06875bcc84751417982bf7b4d662bafdbc"
TRITON_PIN = "3.5.1"

SENTINELS = {
    "fp32": "0x7fc0dead",
    "fp16": "0x7ead",
    "bf16": "0x7fcd",
}

# Exact repository-relative source files and pinned SHA-256 digests verified at launch.
SOURCE_PINS = {
    "bench/tilelang/examples/elementwise/kernels.py": (
        "f82c00449ecf532634557b212a037e8bd40fb60941b61024c8d67761c6a117c9"
    ),
    "bench/tilelang/examples/families/kernels.py": (
        "149ccefafe2d30c1f22f72e8ef154711299c49b82049f9e139da0bf3b2a0043d"
    ),
    "bench/examples/VectorAdd/VectorAdd.py": (
        "a8ab6295786151ca2fdd296d81fe92a86f1a2fcfb282f68c8055d0ee10650701"
    ),
    "bench/examples/FusedSiLU/FusedSiLU.py": (
        "767205c4e25d249415c499be7b4db740a84cf1e9d4cda1b37df8f03cf5373405"
    ),
    "bench/examples/FusedSwiglu/FusedSwiglu.py": (
        "bb381b21f410a386cf64585366775874f93fad003dca9e5ba7dac0a7e0baeea1"
    ),
    "bench/tritonbench_g/vector_addition/vector_addition.py": (
        "6f811509d89fcff88dd0eb7b7f7bb0855654b3cd6261c774acbe1d6c5ccde67c"
    ),
    "bench/tritonbench_g/matrix_transpose/matrix_transpose.py": (
        "65c0331486c8d416b2082d24d34df54e5f32a44c0c5dab63fdf48705dd46ae76"
    ),
    "bench/tritonbench_g/matmul_triton1/matmul_triton1.py": (
        "c7931c5bca1d26f28929c475b91a6f7dae5106343c5837b897134c9d2e7a619b"
    ),
    "bench/tritonbench_g/softmax_triton3/softmax_triton3.py": (
        "adc965cae60a9ab39da6c061b2d9c59784f93b6373aeee4752ff26421749b4b6"
    ),
    "bench/tritonbench_g/attention_fwd_triton2/attention_fwd_triton2.py": (
        "7b42fff209c6f4c559066b41714fe99b188b1d4c629397689a1a5283c0d82935"
    ),
    "bench/tritonbench_g/rotary_transform/rotary_transform.py": (
        "ddfdeb074351da3b54198647c4cdffd9953cec44abbb6db9ed82b291afd04ee5"
    ),
}

ELEM_TL = "bench/tilelang/examples/elementwise/kernels.py"
FAM_TL = "bench/tilelang/examples/families/kernels.py"
VECADD_TR = "bench/examples/VectorAdd/VectorAdd.py"
SILU_TR = "bench/examples/FusedSiLU/FusedSiLU.py"
SWIGLU_TR = "bench/examples/FusedSwiglu/FusedSwiglu.py"
FAM_VECADD_TR = "bench/tritonbench_g/vector_addition/vector_addition.py"
FAM_TRANS_TR = "bench/tritonbench_g/matrix_transpose/matrix_transpose.py"
FAM_MATMUL_TR = "bench/tritonbench_g/matmul_triton1/matmul_triton1.py"
FAM_SOFTMAX_TR = "bench/tritonbench_g/softmax_triton3/softmax_triton3.py"
FAM_ATTN_TR = "bench/tritonbench_g/attention_fwd_triton2/attention_fwd_triton2.py"
FAM_ROTARY_TR = "bench/tritonbench_g/rotary_transform/rotary_transform.py"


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
        "params": params,
        "inputs": inputs,
        "outputs": outputs,
        "allow_nonfinite": allow_nonfinite,
    }


# ---------------------------------------------------------------------------
# Wave 1 cases: 15 K-L.2 element-wise cases + 16 K-L.6 family cases = 31 total
# ---------------------------------------------------------------------------

_VECADD_NORMAL_IN = [
    _inp("x", "fp32", [256], "normal", 23501),
    _inp("y", "fp32", [256], "normal", 23502),
]
_VECADD_SPECIAL_IN = [
    _inp("x", "fp32", [256], "special", 23505),
    _inp("y", "fp32", [256], "special", 23506),
]
_SILU_NORMAL_IN = [
    _inp("x", "fp32", [256], "normal", 23511),
    _inp("gate", "fp32", [256], "normal", 23512),
    _inp("residual", "fp32", [256], "normal", 23513),
]
_SWIGLU_NORMAL_IN = [
    _inp("x", "fp32", [256], "normal", 23521),
    _inp("y", "fp32", [256], "normal", 23522),
]
_SWIGLU_BOUNDARY_IN = [
    _inp("x", "fp32", [100], "boundary", 23523),
    _inp("y", "fp32", [100], "boundary", 23524),
]

WAVE1_CASES = (
    # ---- K-L.2: VectorAdd (original, commuted, tiled, tiled commuted, negative) ----
    _case(
        "elementwise/vector_add/normal",
        wave_group="K-L.2",
        family="elementwise",
        op="vector_add",
        control_kind="positive",
        tilelang_source=ELEM_TL,
        triton_source=VECADD_TR,
        params={"n": 256, "block": 128},
        inputs=_VECADD_NORMAL_IN,
        outputs=[_out("out", "fp32", [256])],
    ),
    _case(
        "elementwise/vector_add/special",
        wave_group="K-L.2",
        family="elementwise",
        op="vector_add",
        control_kind="positive",
        tilelang_source=ELEM_TL,
        triton_source=VECADD_TR,
        params={"n": 256, "block": 128},
        inputs=_VECADD_SPECIAL_IN,
        outputs=[_out("out", "fp32", [256])],
        allow_nonfinite=True,
    ),
    _case(
        "elementwise/vector_add_commuted/normal",
        wave_group="K-L.2",
        family="elementwise",
        op="vector_add_commuted",
        control_kind="variant",
        tilelang_source=ELEM_TL,
        triton_source=VECADD_TR,
        params={"n": 256, "block": 128},
        inputs=_VECADD_NORMAL_IN,
        outputs=[_out("out", "fp32", [256])],
    ),
    _case(
        "elementwise/vector_add_commuted/special",
        wave_group="K-L.2",
        family="elementwise",
        op="vector_add_commuted",
        control_kind="variant",
        tilelang_source=ELEM_TL,
        triton_source=VECADD_TR,
        params={"n": 256, "block": 128},
        inputs=_VECADD_SPECIAL_IN,
        outputs=[_out("out", "fp32", [256])],
        allow_nonfinite=True,
    ),
    _case(
        "elementwise/vector_add_tiled/normal",
        wave_group="K-L.2",
        family="elementwise",
        op="vector_add_tiled",
        control_kind="variant",
        tilelang_source=ELEM_TL,
        triton_source=VECADD_TR,
        params={"n": 256, "block": 128},
        inputs=_VECADD_NORMAL_IN,
        outputs=[_out("out", "fp32", [256])],
    ),
    _case(
        "elementwise/vector_add_tiled_commuted/normal",
        wave_group="K-L.2",
        family="elementwise",
        op="vector_add_tiled_commuted",
        control_kind="variant",
        tilelang_source=ELEM_TL,
        triton_source=VECADD_TR,
        params={"n": 256, "block": 128},
        inputs=_VECADD_NORMAL_IN,
        outputs=[_out("out", "fp32", [256])],
    ),
    _case(
        "elementwise/vector_sub/normal",
        wave_group="K-L.2",
        family="elementwise",
        op="vector_sub",
        control_kind="negative_control",
        tilelang_source=ELEM_TL,
        triton_source=None,
        params={"n": 256},
        inputs=_VECADD_NORMAL_IN,
        outputs=[_out("out", "fp32", [256])],
    ),
    # ---- K-L.2: FusedSiLU (fused, 3-launch unfused, negative control) ----
    _case(
        "elementwise/fused_silu/normal",
        wave_group="K-L.2",
        family="elementwise",
        op="fused_silu",
        control_kind="positive",
        tilelang_source=ELEM_TL,
        triton_source=SILU_TR,
        params={"n": 256, "block": 128},
        inputs=_SILU_NORMAL_IN,
        outputs=[_out("out", "bf16", [256])],
    ),
    _case(
        "elementwise/unfused_silu/normal",
        wave_group="K-L.2",
        family="elementwise",
        op="unfused_silu",
        control_kind="variant",
        tilelang_source=ELEM_TL,
        triton_source=SILU_TR,
        params={"n": 256, "block": 128},
        inputs=_SILU_NORMAL_IN,
        outputs=[_out("out", "bf16", [256])],
    ),
    _case(
        "elementwise/fused_silu_no_residual/normal",
        wave_group="K-L.2",
        family="elementwise",
        op="fused_silu_no_residual",
        control_kind="negative_control",
        tilelang_source=ELEM_TL,
        triton_source=None,
        params={"n": 256},
        inputs=_SILU_NORMAL_IN,
        outputs=[_out("out", "bf16", [256])],
    ),
    # ---- K-L.2: FusedSwiglu (fused, 2-launch unfused, unmasked negative) ----
    _case(
        "elementwise/fused_swiglu/normal",
        wave_group="K-L.2",
        family="elementwise",
        op="fused_swiglu",
        control_kind="positive",
        tilelang_source=ELEM_TL,
        triton_source=SWIGLU_TR,
        params={"m": 256, "n": 256, "block": 64},
        inputs=_SWIGLU_NORMAL_IN,
        outputs=[_out("out", "bf16", [256])],
    ),
    _case(
        "elementwise/fused_swiglu/boundary",
        wave_group="K-L.2",
        family="elementwise",
        op="fused_swiglu",
        control_kind="positive",
        tilelang_source=ELEM_TL,
        triton_source=SWIGLU_TR,
        params={"m": 128, "n": 100, "block": 64},
        inputs=_SWIGLU_BOUNDARY_IN,
        outputs=[_out("out", "bf16", [100])],
    ),
    _case(
        "elementwise/unfused_swiglu/normal",
        wave_group="K-L.2",
        family="elementwise",
        op="unfused_swiglu",
        control_kind="variant",
        tilelang_source=ELEM_TL,
        triton_source=SWIGLU_TR,
        params={"m": 256, "n": 256, "block": 64},
        inputs=_SWIGLU_NORMAL_IN,
        outputs=[_out("out", "bf16", [256])],
    ),
    _case(
        "elementwise/unfused_swiglu/boundary",
        wave_group="K-L.2",
        family="elementwise",
        op="unfused_swiglu",
        control_kind="variant",
        tilelang_source=ELEM_TL,
        triton_source=SWIGLU_TR,
        params={"m": 128, "n": 100, "block": 64},
        inputs=_SWIGLU_BOUNDARY_IN,
        outputs=[_out("out", "bf16", [100])],
    ),
    _case(
        "elementwise/fused_swiglu_unmasked/boundary",
        wave_group="K-L.2",
        family="elementwise",
        op="fused_swiglu_unmasked",
        control_kind="negative_control",
        tilelang_source=ELEM_TL,
        triton_source=None,
        params={"m": 128, "n": 100},
        inputs=_SWIGLU_BOUNDARY_IN,
        outputs=[_out("out", "bf16", [128])],
    ),
    # ---- K-L.6 Family A1: vector_addition ----
    _case(
        "families/vector_addition/normal",
        wave_group="K-L.6",
        family="A1",
        op="family_vector_addition",
        control_kind="positive",
        tilelang_source=FAM_TL,
        triton_source=FAM_VECADD_TR,
        params={"n": 2048},
        inputs=[
            _inp("x", "fp32", [2048], "normal", 23531),
            _inp("y", "fp32", [2048], "normal", 23532),
        ],
        outputs=[_out("out", "fp32", [2048])],
    ),
    _case(
        "families/vector_addition/boundary_aligned",
        wave_group="K-L.6",
        family="A1",
        op="family_vector_addition",
        control_kind="positive",
        tilelang_source=FAM_TL,
        triton_source=FAM_VECADD_TR,
        params={"n": 1280},
        inputs=[
            _inp("x", "fp32", [1280], "boundary", 23533),
            _inp("y", "fp32", [1280], "boundary", 23534),
        ],
        outputs=[_out("out", "fp32", [1280])],
    ),
    _case(
        "families/vector_addition/boundary_tail",
        wave_group="K-L.6",
        family="A1",
        op="family_vector_addition",
        control_kind="positive",
        tilelang_source=FAM_TL,
        triton_source=FAM_VECADD_TR,
        params={"n": 1091},
        inputs=[
            _inp("x", "fp32", [1091], "boundary", 23535),
            _inp("y", "fp32", [1091], "boundary", 23536),
        ],
        outputs=[_out("out", "fp32", [1091])],
    ),
    # ---- K-L.6 Family B2: matrix_transpose ----
    _case(
        "families/matrix_transpose/normal",
        wave_group="K-L.6",
        family="B2",
        op="family_matrix_transpose",
        control_kind="positive",
        tilelang_source=FAM_TL,
        triton_source=FAM_TRANS_TR,
        params={"m": 32, "d": 32},
        inputs=[_inp("x", "fp16", [32, 32], "normal", 23541)],
        outputs=[_out("out", "fp16", [32, 32])],
    ),
    _case(
        "families/matrix_transpose/rectangular",
        wave_group="K-L.6",
        family="B2",
        op="family_matrix_transpose",
        control_kind="positive",
        tilelang_source=FAM_TL,
        triton_source=FAM_TRANS_TR,
        params={"m": 16, "d": 64},
        inputs=[_inp("x", "fp16", [16, 64], "normal", 23542)],
        outputs=[_out("out", "fp16", [64, 16])],
    ),
    _case(
        "families/matrix_transpose/special",
        wave_group="K-L.6",
        family="B2",
        op="family_matrix_transpose",
        control_kind="positive",
        tilelang_source=FAM_TL,
        triton_source=FAM_TRANS_TR,
        params={"m": 16, "d": 32},
        inputs=[_inp("x", "fp16", [16, 32], "special", 23543)],
        outputs=[_out("out", "fp16", [32, 16])],
        allow_nonfinite=True,
    ),
    # ---- K-L.6 Family B1: matmul_triton1 ----
    _case(
        "families/matmul_triton1/normal",
        wave_group="K-L.6",
        family="B1",
        op="family_matmul_triton1",
        control_kind="positive",
        tilelang_source=FAM_TL,
        triton_source=FAM_MATMUL_TR,
        params={"m": 64, "n": 64, "k": 64},
        inputs=[
            _inp("x", "fp32", [64, 64], "normal", 23551),
            _inp("y", "fp32", [64, 64], "normal", 23552),
        ],
        outputs=[_out("out", "fp32", [64, 64])],
    ),
    _case(
        "families/matmul_triton1/boundary",
        wave_group="K-L.6",
        family="B1",
        op="family_matmul_triton1",
        control_kind="positive",
        tilelang_source=FAM_TL,
        triton_source=FAM_MATMUL_TR,
        params={"m": 37, "n": 53, "k": 41},
        inputs=[
            _inp("x", "fp32", [37, 41], "boundary", 23553),
            _inp("y", "fp32", [41, 53], "boundary", 23554),
        ],
        outputs=[_out("out", "fp32", [37, 53])],
    ),
    # ---- K-L.6 Family A2: softmax_triton3 ----
    _case(
        "families/softmax_triton3/unmasked_normal",
        wave_group="K-L.6",
        family="A2",
        op="family_softmax_triton3",
        control_kind="positive",
        tilelang_source=FAM_TL,
        triton_source=FAM_SOFTMAX_TR,
        params={"rows": 16, "n": 64, "masked": False},
        inputs=[_inp("x", "fp32", [16, 64], "normal", 23561)],
        outputs=[_out("out", "fp32", [16, 64])],
    ),
    _case(
        "families/softmax_triton3/unmasked_boundary",
        wave_group="K-L.6",
        family="A2",
        op="family_softmax_triton3",
        control_kind="positive",
        tilelang_source=FAM_TL,
        triton_source=FAM_SOFTMAX_TR,
        params={"rows": 13, "n": 37, "masked": False},
        inputs=[_inp("x", "fp32", [13, 37], "boundary", 23562)],
        outputs=[_out("out", "fp32", [13, 37])],
    ),
    _case(
        "families/softmax_triton3/masked_boundary",
        wave_group="K-L.6",
        family="A2",
        op="family_softmax_triton3",
        control_kind="positive",
        tilelang_source=FAM_TL,
        triton_source=FAM_SOFTMAX_TR,
        params={"rows": 13, "n": 37, "masked": True},
        inputs=[
            _inp("x", "fp32", [13, 37], "boundary", 23563),
            _inp("mask", "fp32", [13, 37], "boundary", 23564),
        ],
        outputs=[_out("out", "fp32", [13, 37])],
    ),
    # ---- K-L.6 Family C1: attention_fwd_triton2 ----
    _case(
        "families/attention_fwd_triton2/normal",
        wave_group="K-L.6",
        family="C1",
        op="family_attention_fwd_triton2",
        control_kind="positive",
        tilelang_source=FAM_TL,
        triton_source=FAM_ATTN_TR,
        params={"z": 1, "h": 2, "n": 64, "d": 96},
        inputs=[
            _inp("q", "fp32", [1, 2, 64, 96], "normal", 23571),
            _inp("k", "fp32", [1, 2, 64, 96], "normal", 23572),
            _inp("v", "fp32", [1, 2, 64, 96], "normal", 23573),
            _inp("qs", "fp32", [1, 2, 1], "normal", 23503),
            _inp("ks", "fp32", [1, 2, 1], "normal", 23516),
        ],
        outputs=[_out("out", "bf16", [1, 2, 64, 96])],
    ),
    _case(
        "families/attention_fwd_triton2/boundary",
        wave_group="K-L.6",
        family="C1",
        op="family_attention_fwd_triton2",
        control_kind="positive",
        tilelang_source=FAM_TL,
        triton_source=FAM_ATTN_TR,
        params={"z": 1, "h": 2, "n": 144, "d": 96},
        inputs=[
            _inp("q", "fp32", [1, 2, 144, 96], "boundary", 23574),
            _inp("k", "fp32", [1, 2, 144, 96], "boundary", 23575),
            _inp("v", "fp32", [1, 2, 144, 96], "boundary", 23576),
            _inp("qs", "fp32", [1, 2, 2], "normal", 23643),
            _inp("ks", "fp32", [1, 2, 3], "normal", 24030),
        ],
        outputs=[_out("out", "bf16", [1, 2, 144, 96])],
    ),
    # ---- K-L.6 Family C2: rotary_transform (all branches covered) ----
    _case(
        "families/rotary_transform/fixed_normal",
        wave_group="K-L.6",
        family="C2",
        op="family_rotary_transform",
        control_kind="positive",
        tilelang_source=FAM_TL,
        triton_source=FAM_ROTARY_TR,
        params={
            "batch": 2,
            "tokens": 16,
            "heads": 2,
            "d": 32,
            "half": 16,
            "rows": 16,
            "fixed": 8,
            "shift": 0,
            "varlen": False,
            "per_batch": False,
            "interleaved": False,
            "conjugate": False,
            "cu_dtype": "int32",
            "offset_dtype": "int32",
            "cu_seqlens": None,
            "max_seqlen": None,
        },
        inputs=[
            _inp("x", "fp32", [2, 8, 2, 32], "normal", 23581),
            _inp("cos", "fp32", [16, 16], "normal", 23582),
            _inp("sin", "fp32", [16, 16], "normal", 23583),
        ],
        outputs=[_out("out", "fp32", [2, 8, 2, 32])],
    ),
    _case(
        "families/rotary_transform/fixed_interleaved_conj_suffix",
        wave_group="K-L.6",
        family="C2",
        op="family_rotary_transform",
        control_kind="positive",
        tilelang_source=FAM_TL,
        triton_source=FAM_ROTARY_TR,
        params={
            "batch": 2,
            "tokens": 14,
            "heads": 2,
            "d": 32,
            "half": 12,
            "rows": 10,
            "fixed": 7,
            "shift": 0,
            "varlen": False,
            "per_batch": True,
            "interleaved": True,
            "conjugate": True,
            "cu_dtype": "int32",
            "offset_dtype": "int32",
            "cu_seqlens": None,
            "max_seqlen": None,
        },
        inputs=[
            _inp("x", "fp32", [2, 7, 2, 32], "boundary", 23584),
            _inp("cos", "fp32", [10, 12], "boundary", 23585),
            _inp("sin", "fp32", [10, 12], "boundary", 23586),
            _inp("offsets", "int32", [2], "normal", 23601, low=2, high=6),
        ],
        outputs=[_out("out", "fp32", [2, 7, 2, 32])],
    ),
    _case(
        "families/rotary_transform/varlen_perbatch_int64",
        wave_group="K-L.6",
        family="C2",
        op="family_rotary_transform",
        control_kind="positive",
        tilelang_source=FAM_TL,
        triton_source=FAM_ROTARY_TR,
        params={
            "batch": 3,
            "tokens": 11,
            "heads": 2,
            "d": 32,
            "half": 12,
            "rows": 8,
            "fixed": 6,
            "shift": 0,
            "varlen": True,
            "per_batch": True,
            "interleaved": False,
            "conjugate": True,
            "cu_dtype": "int64",
            "offset_dtype": "int64",
            "cu_seqlens": [0, 3, 5, 11],
            "max_seqlen": 6,
        },
        inputs=[
            _inp("x", "fp32", [11, 2, 32], "boundary", 23587),
            _inp("cos", "fp32", [8, 12], "boundary", 23588),
            _inp("sin", "fp32", [8, 12], "boundary", 23589),
            _inp("offsets", "int64", [3], "normal", 23602, low=1, high=5),
        ],
        outputs=[_out("out", "fp32", [11, 2, 32])],
    ),
)

CASE_BY_ID = {spec["id"]: spec for spec in WAVE1_CASES}
TRITON_PAIRED_CASES = tuple(spec for spec in WAVE1_CASES if spec["has_triton_pair"])


# ---------------------------------------------------------------------------
# Native Protocol-1 `mode: "agree"` pairs within `env: "tilelang"` (K-L.2)
# ---------------------------------------------------------------------------

AGREE_PAIRS = (
    {
        "id": "elementwise/vector_add_vs_commuted/normal",
        "original_case_id": "elementwise/vector_add/normal",
        "candidate_case_id": "elementwise/vector_add_commuted/normal",
    },
    {
        "id": "elementwise/vector_add_vs_commuted/special",
        "original_case_id": "elementwise/vector_add/special",
        "candidate_case_id": "elementwise/vector_add_commuted/special",
    },
    {
        "id": "elementwise/vector_add_tiled_vs_commuted/normal",
        "original_case_id": "elementwise/vector_add_tiled/normal",
        "candidate_case_id": "elementwise/vector_add_tiled_commuted/normal",
    },
    {
        "id": "elementwise/vector_add_scalar_vs_tiled/normal",
        "original_case_id": "elementwise/vector_add/normal",
        "candidate_case_id": "elementwise/vector_add_tiled/normal",
    },
    {
        "id": "elementwise/fused_silu_vs_unfused/normal",
        "original_case_id": "elementwise/fused_silu/normal",
        "candidate_case_id": "elementwise/unfused_silu/normal",
    },
    {
        "id": "elementwise/fused_swiglu_vs_unfused/normal",
        "original_case_id": "elementwise/fused_swiglu/normal",
        "candidate_case_id": "elementwise/unfused_swiglu/normal",
    },
    {
        "id": "elementwise/fused_swiglu_vs_unfused/boundary",
        "original_case_id": "elementwise/fused_swiglu/boundary",
        "candidate_case_id": "elementwise/unfused_swiglu/boundary",
    },
)

AGREE_PAIR_BY_ID = {pair["id"]: pair for pair in AGREE_PAIRS}


def materialize_inputs(input_specs: list[dict], cache: dict | None = None) -> list[dict]:
    """Attach pinned `gen_inputs` SHA-256 digests to input specs."""
    if str(SCRIPTS) not in sys.path:
        sys.path.insert(0, str(SCRIPTS))
    from interp import gen_inputs

    result = []
    for spec in input_specs:
        key = (
            spec["dtype"],
            tuple(spec["shape"]),
            tuple(sorted(spec["gen"].items())),
        )
        if cache is not None and key in cache:
            digest = cache[key]
        else:
            digest = gen_inputs.generate(spec["dtype"], spec["shape"], spec["gen"]).sha256()
            if cache is not None:
                cache[key] = digest
        result.append({
            "name": spec["name"],
            "dtype": spec["dtype"],
            "shape": list(spec["shape"]),
            "gen": dict(spec["gen"]),
            "sha256": digest,
        })
    return result


def torch_reference(inputs: dict, outputs: dict, spec: dict) -> None:
    """Shared GPU Torch reference used by both TileLang and Triton compare batches."""
    import torch

    op = spec["op"]
    params = spec["params"]

    if op in ("vector_add", "vector_add_commuted", "vector_add_tiled", "vector_add_tiled_commuted", "family_vector_addition"):
        outputs["out"].copy_(inputs["x"] + inputs["y"])
        return

    if op == "vector_sub":
        outputs["out"].copy_(inputs["x"] - inputs["y"])
        return

    if op in ("fused_silu", "unfused_silu"):
        z = inputs["x"].float() * inputs["gate"].float()
        silu = z * torch.sigmoid(z)
        outputs["out"].copy_((inputs["residual"].float() + silu).to(torch.bfloat16))
        return

    if op == "fused_silu_no_residual":
        z = inputs["x"].float() * inputs["gate"].float()
        outputs["out"].copy_((z * torch.sigmoid(z)).to(torch.bfloat16))
        return

    if op in ("fused_swiglu", "unfused_swiglu"):
        x = inputs["x"].float()
        y = inputs["y"].float()
        sil = (x * torch.sigmoid(x)).to(torch.bfloat16).float()
        outputs["out"].copy_((sil * y).to(torch.bfloat16))
        return

    if op == "fused_swiglu_unmasked":
        m = params["m"]
        n = params["n"]
        x = inputs["x"].float()
        y = inputs["y"].float()
        sil = (x * torch.sigmoid(x)).to(torch.bfloat16).float()
        full = torch.zeros((m,), dtype=torch.bfloat16, device=x.device)
        full[:n] = (sil * y).to(torch.bfloat16)
        outputs["out"].copy_(full)
        return

    if op == "family_matrix_transpose":
        outputs["out"].copy_(inputs["x"].transpose(0, 1).contiguous())
        return

    if op == "family_matmul_triton1":
        outputs["out"].copy_(inputs["x"].float() @ inputs["y"].float())
        return

    if op == "family_softmax_triton3":
        x = inputs["x"].float()
        shifted = x - x.amax(dim=-1, keepdim=True)
        if params["masked"]:
            shifted = shifted + inputs["mask"].float()
        num = torch.exp(shifted)
        outputs["out"].copy_(num / num.sum(dim=-1, keepdim=True))
        return

    if op == "family_attention_fwd_triton2":
        q = inputs["q"].float()
        k = inputs["k"].float()
        v = inputs["v"].float()
        qs = inputs["qs"].float()
        ks = inputs["ks"].float()
        n = params["n"]
        q_idx = torch.arange(n, device=q.device) // 128
        k_idx = torch.arange(n, device=q.device) // 64
        scores = torch.matmul(q, k.transpose(-1, -2))
        scores = scores * qs[:, :, q_idx].unsqueeze(-1) * ks[:, :, k_idx].unsqueeze(-2)
        shifted = scores - scores.amax(dim=-1, keepdim=True)
        weights = torch.exp2(shifted)
        den = weights.sum(dim=-1, keepdim=True)
        out = torch.matmul(weights, v) / den
        outputs["out"].copy_(out.to(torch.bfloat16))
        return

    if op == "family_rotary_transform":
        x = inputs["x"].float()
        cos = inputs["cos"].float()
        sin = inputs["sin"].float()
        batch = params["batch"]
        tokens = params["tokens"]
        heads = params["heads"]
        d = params["d"]
        half = params["half"]
        rows = params["rows"]
        fixed = params["fixed"]
        varlen = params["varlen"]
        per_batch = params["per_batch"]
        interleaved = params["interleaved"]
        conjugate = params["conjugate"]

        x_3d = x if varlen else x.reshape(tokens, heads, d)
        out_3d = x_3d.clone()
        starts = list(params["cu_seqlens"]) if varlen else [b * fixed for b in range(batch + 1)]
        shifts = (
            [int(v) for v in inputs["offsets"].detach().cpu().tolist()]
            if per_batch
            else [int(params["shift"])] * batch
        )
        for b in range(batch):
            first, stop = starts[b], starts[b + 1]
            seqlen = stop - first
            if seqlen == 0:
                continue
            pos = torch.arange(seqlen, device=x.device, dtype=torch.int64) + shifts[b]
            in_bounds = pos < rows
            safe_pos = pos.clamp(0, rows - 1)
            co = torch.where(
                in_bounds[:, None],
                cos[safe_pos],
                torch.ones((1, half), dtype=torch.float32, device=x.device),
            )[:, None, :]
            sn = torch.where(
                in_bounds[:, None],
                sin[safe_pos],
                torch.zeros((1, half), dtype=torch.float32, device=x.device),
            )[:, None, :]
            if conjugate:
                sn = -sn
            seg = x_3d[first:stop]
            if interleaved:
                a = seg[:, :, 0 : 2 * half : 2]
                b_val = seg[:, :, 1 : 2 * half : 2]
                out_3d[first:stop, :, 0 : 2 * half : 2] = a * co - b_val * sn
                out_3d[first:stop, :, 1 : 2 * half : 2] = a * sn + b_val * co
            else:
                a = seg[:, :, 0:half]
                b_val = seg[:, :, half : 2 * half]
                out_3d[first:stop, :, 0:half] = a * co - b_val * sn
                out_3d[first:stop, :, half : 2 * half] = a * sn + b_val * co
        outputs["out"].copy_(out_3d.reshape(outputs["out"].shape))
        return

    raise ValueError(f"unsupported reference op {op!r}")


LOG2_E = math.log2(math.e)
