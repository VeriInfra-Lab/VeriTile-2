"""Protocol-1 `mode: "agree"` batch generator and Triton harness for V3.9 (#257).

Owner item 14, option (a) preparation (candidate branch / draft PR only; not
requested until the owner selects option (a)).

Covers both proved nanoGPT V3.9 fusion pairs from `bench/equiv/nanogpt_fusion/`:
  - Pair 1: Linear -> exact-erf GELU (two-pass) vs fused Linear+GELU epilogue
  - Pair 2: Linear -> Residual Add (dropout = 0.0, two-pass) vs fused Linear+Residual epilogue
Plus all three deterministic negative controls from `bench/equiv/nanogpt_fusion/Equiv.lean`:
  - 1A: dropped GELU epilogue (`fusedLinearNoGelu`)
  - 1B: cubic-tanh GELU epilogue (`fusedLinearTanhGelu`)
  - 2A: dropped residual add epilogue (`fusedLinearNoResidual`)

Performs zero top-level `torch` or `triton` imports so CPU-only tests,
manifest checks, and offline judging run with Python's standard library alone.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import importlib
import importlib.util
import json
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

BATCH_ID = "v3-nanogpt-fusion-001"
ENTRY_PREFIX = f"experiments/interp_gpu/batches/{BATCH_ID}/harness.py"
OUTPUT_SENTINEL = "0x7fc0dead"
COMPILE_OPTIONS = {"enable_fp_fusion": False}

SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

NANOGPT_FUSION_KERNELS_REL = "bench/equiv/nanogpt_fusion/kernels.py"
NANOGPT_FUSION_KERNELS_SHA256 = (
    "b9087f94df54f7a43fe859c175c15e64606be8beae700d8590b7d5ab55941c17"
)
NANOGPT_FUSION_LEAN_REL = "bench/equiv/nanogpt_fusion/Kernels.lean"
NANOGPT_FUSION_LEAN_SHA256 = (
    "728269b25b9385249612bba7f028d0f50fcaf9e3548e2e60cbb8836b55064f3c"
)
NANOGPT_LINEAR_TRITON_REL = "bench/nanogpt/linear/triton/linear.py"
NANOGPT_LINEAR_TRITON_SHA256 = (
    "cdf3a30beed945445d3a1b5d3e3b6bb366bddb4eb7e47057f91ffa8dfdbd5ff0"
)
NANOGPT_GELU_TRITON_REL = "bench/nanogpt/gelu/triton/kernels.py"
NANOGPT_GELU_TRITON_SHA256 = (
    "d585f2ec4566788e29ddcb32708d1540c6c97312fee34b5cf3a799685f5ce4d6"
)

PINNED_SOURCES = {
    NANOGPT_FUSION_KERNELS_REL: NANOGPT_FUSION_KERNELS_SHA256,
    NANOGPT_FUSION_LEAN_REL: NANOGPT_FUSION_LEAN_SHA256,
    NANOGPT_LINEAR_TRITON_REL: NANOGPT_LINEAR_TRITON_SHA256,
    NANOGPT_GELU_TRITON_REL: NANOGPT_GELU_TRITON_SHA256,
}

# Exact `int32` input generator parameters reproducing `Check.lean` / `Equiv.lean`
# concrete 2x2x2 witness matrices (`witnessX`, `witnessW`, `witnessB`, `witnessRes`).
WITNESS_INPUT_SPECS = {
    "x": {"name": "x", "dtype": "int32", "shape": [2, 2], "gen": {"class": "normal", "seed": 421, "low": -1, "high": 2}},
    "w": {"name": "w", "dtype": "int32", "shape": [2, 2], "gen": {"class": "normal", "seed": 122, "low": -1, "high": 2}},
    "b": {"name": "b", "dtype": "int32", "shape": [2], "gen": {"class": "normal", "seed": 4, "low": 0, "high": 1}},
    "res": {"name": "res", "dtype": "int32", "shape": [2, 2], "gen": {"class": "normal", "seed": 3852, "low": -2, "high": 5}},
}


def _fp32_inputs(rows: int, inputs: int, outputs: int, *, cls: str, seed_base: int, add_bias: bool, has_res: bool) -> list[dict]:
    specs = [
        {"name": "x", "dtype": "fp32", "shape": [rows, inputs], "gen": {"class": cls, "seed": seed_base}},
        {"name": "w", "dtype": "fp32", "shape": [outputs, inputs], "gen": {"class": cls, "seed": seed_base + 1}},
    ]
    if add_bias:
        specs.append({"name": "b", "dtype": "fp32", "shape": [outputs], "gen": {"class": cls, "seed": seed_base + 2}})
    if has_res:
        specs.append({"name": "res", "dtype": "fp32", "shape": [rows, outputs], "gen": {"class": cls, "seed": seed_base + 3}})
    return specs


def _witness_inputs(*, add_bias: bool, has_res: bool) -> list[dict]:
    keys = ["x", "w"]
    if add_bias:
        keys.append("b")
    if has_res:
        keys.append("res")
    return [json.loads(json.dumps(WITNESS_INPUT_SPECS[k])) for k in keys]


CASE_SPECS = [
    {
        "id": "linear_gelu/exact_small",
        "pair_kind": "linear_gelu",
        "candidate_kind": "fused_linear_gelu",
        "role": "positive",
        "expected_outcome": "agree",
        "tolerance": "fp32_strict_4ulp",
        "lean_ref": "Check.lean:client_pair1_concrete_2x2_bias",
        "rows": 2,
        "inputs": 2,
        "outputs": 2,
        "block": 2,
        "add_bias": True,
        "input_dtype": "int32",
        "input_specs": _witness_inputs(add_bias=True, has_res=False),
    },
    {
        "id": "linear_gelu/nobias_padded",
        "pair_kind": "linear_gelu",
        "candidate_kind": "fused_linear_gelu",
        "role": "positive",
        "expected_outcome": "agree",
        "tolerance": "fp32_strict_4ulp",
        "lean_ref": "Check.lean:client_pair1_concrete_2x2_nobias_padded",
        "rows": 2,
        "inputs": 2,
        "outputs": 2,
        "block": 4,
        "add_bias": False,
        "input_dtype": "int32",
        "input_specs": _witness_inputs(add_bias=False, has_res=False),
    },
    {
        "id": "linear_gelu/normal",
        "pair_kind": "linear_gelu",
        "candidate_kind": "fused_linear_gelu",
        "role": "positive",
        "expected_outcome": "agree",
        "tolerance": "fp32_strict_4ulp",
        "lean_ref": "Equiv.lean:pair1_ordinary_launch_equiv",
        "rows": 32,
        "inputs": 64,
        "outputs": 64,
        "block": 64,
        "add_bias": True,
        "input_dtype": "fp32",
        "input_specs": _fp32_inputs(32, 64, 64, cls="normal", seed_base=25710, add_bias=True, has_res=False),
    },
    {
        "id": "linear_gelu/boundary",
        "pair_kind": "linear_gelu",
        "candidate_kind": "fused_linear_gelu",
        "role": "positive",
        "expected_outcome": "agree",
        "tolerance": "fp32_strict_4ulp",
        "lean_ref": "Equiv.lean:pair1_ordinary_launch_equiv",
        "rows": 13,
        "inputs": 37,
        "outputs": 19,
        "block": 64,
        "add_bias": True,
        "input_dtype": "fp32",
        "input_specs": _fp32_inputs(13, 37, 19, cls="boundary", seed_base=25720, add_bias=True, has_res=False),
    },
    {
        "id": "linear_gelu/negative_dropped_gelu",
        "pair_kind": "linear_gelu",
        "candidate_kind": "fused_linear_no_gelu",
        "role": "negative_control",
        "expected_outcome": "expected_mismatch",
        "tolerance": "negative_gate_1e-2",
        "lean_ref": "Equiv.lean:neg_pair1_dropped_gelu_not_equiv",
        "rows": 2,
        "inputs": 2,
        "outputs": 2,
        "block": 2,
        "add_bias": True,
        "input_dtype": "int32",
        "input_specs": _witness_inputs(add_bias=True, has_res=False),
    },
    {
        "id": "linear_gelu/negative_tanh_gelu",
        "pair_kind": "linear_gelu",
        "candidate_kind": "fused_linear_tanh_gelu",
        "role": "negative_control",
        "expected_outcome": "expected_mismatch",
        "tolerance": "negative_strict_1e-4_100ulp",
        "lean_ref": "Equiv.lean:neg_pair1_tanh_gelu_not_equiv",
        "rows": 16,
        "inputs": 32,
        "outputs": 32,
        "block": 32,
        "add_bias": True,
        "input_dtype": "fp32",
        "input_specs": _fp32_inputs(16, 32, 32, cls="normal", seed_base=25730, add_bias=True, has_res=False),
    },
    {
        "id": "linear_residual/exact_small",
        "pair_kind": "linear_residual",
        "candidate_kind": "fused_linear_residual",
        "role": "positive",
        "expected_outcome": "agree",
        "tolerance": "exact_0ulp",
        "lean_ref": "Check.lean:client_pair2_concrete_2x2_bias",
        "rows": 2,
        "inputs": 2,
        "outputs": 2,
        "block": 2,
        "add_bias": True,
        "input_dtype": "int32",
        "input_specs": _witness_inputs(add_bias=True, has_res=True),
    },
    {
        "id": "linear_residual/nobias_padded",
        "pair_kind": "linear_residual",
        "candidate_kind": "fused_linear_residual",
        "role": "positive",
        "expected_outcome": "agree",
        "tolerance": "exact_0ulp",
        "lean_ref": "Check.lean:client_pair2_concrete_2x2_nobias_padded",
        "rows": 2,
        "inputs": 2,
        "outputs": 2,
        "block": 4,
        "add_bias": False,
        "input_dtype": "int32",
        "input_specs": _witness_inputs(add_bias=False, has_res=True),
    },
    {
        "id": "linear_residual/normal",
        "pair_kind": "linear_residual",
        "candidate_kind": "fused_linear_residual",
        "role": "positive",
        "expected_outcome": "agree",
        "tolerance": "fp32_strict_2ulp",
        "lean_ref": "Equiv.lean:pair2_ordinary_launch_equiv",
        "rows": 32,
        "inputs": 64,
        "outputs": 64,
        "block": 64,
        "add_bias": True,
        "input_dtype": "fp32",
        "input_specs": _fp32_inputs(32, 64, 64, cls="normal", seed_base=25740, add_bias=True, has_res=True),
    },
    {
        "id": "linear_residual/boundary",
        "pair_kind": "linear_residual",
        "candidate_kind": "fused_linear_residual",
        "role": "positive",
        "expected_outcome": "agree",
        "tolerance": "fp32_strict_2ulp",
        "lean_ref": "Equiv.lean:pair2_ordinary_launch_equiv",
        "rows": 13,
        "inputs": 37,
        "outputs": 19,
        "block": 64,
        "add_bias": True,
        "input_dtype": "fp32",
        "input_specs": _fp32_inputs(13, 37, 19, cls="boundary", seed_base=25750, add_bias=True, has_res=True),
    },
    {
        "id": "linear_residual/negative_dropped_residual",
        "pair_kind": "linear_residual",
        "candidate_kind": "fused_linear_no_residual",
        "role": "negative_control",
        "expected_outcome": "expected_mismatch",
        "tolerance": "negative_gate_1e-2",
        "lean_ref": "Equiv.lean:neg_pair2_dropped_residual_not_equiv",
        "rows": 2,
        "inputs": 2,
        "outputs": 2,
        "block": 2,
        "add_bias": True,
        "input_dtype": "int32",
        "input_specs": _witness_inputs(add_bias=True, has_res=True),
    },
]

CASE_BY_ID = {spec["id"]: spec for spec in CASE_SPECS}


def verify_pinned_file(path: Path | str, expected_sha256: str, label: str) -> Path:
    """Verify that `path` exists and its raw bytes match `expected_sha256`."""
    if not isinstance(expected_sha256, str) or not SHA256_RE.fullmatch(expected_sha256):
        raise ValueError(f"invalid expected SHA-256 pin for {label}: {expected_sha256!r}")
    resolved = Path(path).resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"pinned source {label} not found at {resolved}")
    actual = sha256(resolved.read_bytes()).hexdigest()
    if actual != expected_sha256:
        raise ValueError(
            f"SHA-256 mismatch for pinned source {label}: expected {expected_sha256}, got {actual}"
        )
    return resolved


def verify_pinned_source(rel_path: str, expected_sha256: str, root: Path | str | None = None) -> Path:
    """Verify a repository-relative pinned source file by raw-byte SHA-256."""
    base = ROOT if root is None else Path(root)
    return verify_pinned_file(base / rel_path, expected_sha256, rel_path)


def verify_pinned_sources(root: Path | str | None = None) -> dict[str, str]:
    """Verify every pinned repository source file before any kernel load or launch."""
    base = ROOT if root is None else Path(root)
    verified = {}
    for rel_path, expected in PINNED_SOURCES.items():
        verify_pinned_source(rel_path, expected, root=base)
        verified[rel_path] = expected
    return verified


def verify_pinned_module(module, expected_sha256: str, label: str) -> Path:
    """Verify the backing `__file__` of an imported module against `expected_sha256`."""
    mod_file = getattr(module, "__file__", None)
    if not mod_file:
        raise ValueError(f"pinned module {label} has no __file__")
    return verify_pinned_file(Path(mod_file), expected_sha256, label)


def _load_module_from_path(module_name: str, path: Path):
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"unable to load module {module_name} from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def expected_launch(case_spec: dict) -> dict:
    """Return the exact pinned `launch` dictionary for a case."""
    return {
        "case_id": case_spec["id"],
        "pair_kind": case_spec["pair_kind"],
        "candidate_kind": case_spec["candidate_kind"],
        "role": case_spec["role"],
        "expected_outcome": case_spec["expected_outcome"],
        "tolerance": case_spec["tolerance"],
        "lean_ref": case_spec["lean_ref"],
        "rows": case_spec["rows"],
        "inputs": case_spec["inputs"],
        "outputs": case_spec["outputs"],
        "block": case_spec["block"],
        "add_bias": case_spec["add_bias"],
        "grid": [case_spec["rows"], case_spec["outputs"]],
        "compile_options": dict(COMPILE_OPTIONS),
        "source_pins": dict(PINNED_SOURCES),
    }


def build_batch() -> dict:
    """Construct the complete Protocol-1 `mode: "agree"` batch specification."""
    from interp import gen_inputs

    tests = []
    for case_spec in CASE_SPECS:
        inputs_with_sha = []
        for inp in case_spec["input_specs"]:
            tensor = gen_inputs.generate(inp["dtype"], inp["shape"], inp["gen"])
            inputs_with_sha.append({**inp, "sha256": tensor.sha256()})
        tests.append(
            {
                "id": case_spec["id"],
                "frontend": "triton",
                "launch": expected_launch(case_spec),
                "inputs": inputs_with_sha,
                "outputs": [
                    {
                        "name": "y",
                        "dtype": "fp32",
                        "shape": [case_spec["rows"], case_spec["outputs"]],
                        "sentinel": OUTPUT_SENTINEL,
                    }
                ],
                "repeats": 1,
                "pair": {
                    "original": f"{ENTRY_PREFIX}::original",
                    "candidate": f"{ENTRY_PREFIX}::candidate",
                },
            }
        )

    return {
        "protocol": 1,
        "batch_id": BATCH_ID,
        "mode": "agree",
        "supersedes": None,
        "requires": {
            "sm": 90,
            "gpus": 1,
            "nodes": 1,
            "env": "triton",
        },
        "timeout_s": 600,
        "notes": [
            "Issue #257 (V3.9) owner item 14 option (a) preparation: Protocol-1 agree batch for nanoGPT Linear -> exact-erf GELU and Linear -> Residual Add (dropout = 0.0), two-pass non-fused (original) vs single-pass fused (candidate). Owner selected option (a) (owner list 63 item 1, 2026-12-21); requested after landing on main. One GPU, no timing; may run on a partially occupied GPU.",
            "Positive cases cover concrete 2x2x2 Check.lean witnesses (with bias and bias-free padded block=4), realistic 32x64x64 FP32 normal tiles, and ragged 13x37x19 boundary tiles (block=64). Exact witnesses arrive as int32 tensors cast to FP32 on device.",
            "Deterministic negative controls mirror Equiv.lean: linear_gelu/negative_dropped_gelu (1A), linear_gelu/negative_tanh_gelu (1B, cubic-tanh GELU via 2*sigmoid(2u)-1), and linear_residual/negative_dropped_residual (2A). Each negative control is expected to disagree on GPU.",
            "Every Triton kernel launches with compile_options.enable_fp_fusion = False to prevent unmodeled FP contraction across epilogue boundaries.",
        ],
        "tests": tests,
    }


def _validate_launch(launch: dict) -> dict:
    case_id = launch.get("case_id")
    if case_id not in CASE_BY_ID:
        raise ValueError(f"unknown v3-nanogpt-fusion-001 case_id {case_id!r}")
    case_spec = CASE_BY_ID[case_id]
    if launch != expected_launch(case_spec):
        raise ValueError(f"launch parameters drift for case {case_id!r}")
    if launch["block"] < launch["inputs"] or (launch["block"] & (launch["block"] - 1)) != 0:
        raise ValueError(f"block ({launch['block']}) must be a power of 2 >= inputs ({launch['inputs']})")
    return case_spec


def _prepare_tensors(case_spec: dict, inputs: dict, outputs: dict, torch_mod):
    rows = case_spec["rows"]
    in_dim = case_spec["inputs"]
    out_dim = case_spec["outputs"]
    add_bias = case_spec["add_bias"]
    has_res = case_spec["pair_kind"] == "linear_residual"
    expected_in_dtype = torch_mod.int32 if case_spec["input_dtype"] == "int32" else torch_mod.float32

    required_in = {"x", "w"}
    if add_bias:
        required_in.add("b")
    if has_res:
        required_in.add("res")
    if set(inputs) != required_in or set(outputs) != {"y"}:
        raise ValueError(
            f"{case_spec['id']}: unexpected tensor keys inputs={sorted(inputs)} outputs={sorted(outputs)}"
        )

    x_raw = inputs["x"]
    w_raw = inputs["w"]
    y = outputs["y"]
    device = x_raw.device

    expected_shapes = {"x": (rows, in_dim), "w": (out_dim, in_dim)}
    if add_bias:
        expected_shapes["b"] = (out_dim,)
    if has_res:
        expected_shapes["res"] = (rows, out_dim)

    for name, shape in expected_shapes.items():
        tensor = inputs[name]
        if (
            tuple(tensor.shape) != shape
            or tensor.dtype != expected_in_dtype
            or tensor.device != device
            or not tensor.is_contiguous()
        ):
            raise ValueError(
                f"{case_spec['id']}: invalid input {name} shape/dtype/device/contiguity"
            )

    if (
        tuple(y.shape) != (rows, out_dim)
        or y.dtype != torch_mod.float32
        or y.device != device
        or not y.is_contiguous()
    ):
        raise ValueError(f"{case_spec['id']}: invalid output y shape/dtype/device/contiguity")

    x = x_raw.to(torch_mod.float32) if case_spec["input_dtype"] == "int32" else x_raw
    w = w_raw.to(torch_mod.float32) if case_spec["input_dtype"] == "int32" else w_raw
    if add_bias:
        b = inputs["b"].to(torch_mod.float32) if case_spec["input_dtype"] == "int32" else inputs["b"]
    else:
        b = x
    if has_res:
        res = inputs["res"].to(torch_mod.float32) if case_spec["input_dtype"] == "int32" else inputs["res"]
    else:
        res = None
    return x, w, b, res, y


def _load_runtime_modules(root: Path | None = None):
    """Verify all pinned source files and load the Triton kernel modules."""
    base = ROOT if root is None else Path(root)
    verify_pinned_sources(root=base)
    torch_mod = importlib.import_module("torch")

    linear_path = verify_pinned_source(NANOGPT_LINEAR_TRITON_REL, NANOGPT_LINEAR_TRITON_SHA256, root=base)
    gelu_path = verify_pinned_source(NANOGPT_GELU_TRITON_REL, NANOGPT_GELU_TRITON_SHA256, root=base)

    linear_mod = _load_module_from_path("veritile_nanogpt_linear_triton", linear_path)
    verify_pinned_module(linear_mod, NANOGPT_LINEAR_TRITON_SHA256, NANOGPT_LINEAR_TRITON_REL)

    gelu_mod = _load_module_from_path("veritile_nanogpt_gelu_triton", gelu_path)
    verify_pinned_module(gelu_mod, NANOGPT_GELU_TRITON_SHA256, NANOGPT_GELU_TRITON_REL)

    triton_kernels = _load_module_from_path("v3_nanogpt_fusion_001_kernels_triton", HERE / "kernels_triton.py")
    return torch_mod, linear_mod, gelu_mod, triton_kernels


def original(inputs: dict, outputs: dict, launch: dict) -> None:
    """Protocol-1 `agree` `original` entry: two-pass non-fused nanoGPT pipeline."""
    case_spec = _validate_launch(launch)
    torch_mod, linear_mod, gelu_mod, triton_kernels = _load_runtime_modules()
    x, w, b, res, y = _prepare_tensors(case_spec, inputs, outputs, torch_mod)

    rows = case_spec["rows"]
    in_dim = case_spec["inputs"]
    out_dim = case_spec["outputs"]
    block = case_spec["block"]
    add_bias = case_spec["add_bias"]
    fp_fusion = launch["compile_options"]["enable_fp_fusion"]

    z = torch_mod.empty((rows, out_dim), device=x.device, dtype=torch_mod.float32)
    linear_mod._dot[(rows, out_dim)](
        x,
        w,
        b,
        z,
        in_dim,
        block,
        in_dim,
        1,
        in_dim,
        1,
        out_dim,
        add_bias,
        enable_fp_fusion=fp_fusion,
    )
    if case_spec["pair_kind"] == "linear_gelu":
        gelu_mod.gelu_forward[(rows * out_dim,)](z, y, enable_fp_fusion=fp_fusion)
    elif case_spec["pair_kind"] == "linear_residual":
        triton_kernels.residual_add_kernel[(rows * out_dim,)](res, z, y, enable_fp_fusion=fp_fusion)
    else:
        raise ValueError(f"unsupported pair_kind {case_spec['pair_kind']!r}")


def candidate(inputs: dict, outputs: dict, launch: dict) -> None:
    """Protocol-1 `agree` `candidate` entry: single-pass fused kernel or negative control."""
    case_spec = _validate_launch(launch)
    torch_mod, linear_mod, _gelu_mod, triton_kernels = _load_runtime_modules()
    x, w, b, res, y = _prepare_tensors(case_spec, inputs, outputs, torch_mod)

    rows = case_spec["rows"]
    in_dim = case_spec["inputs"]
    out_dim = case_spec["outputs"]
    block = case_spec["block"]
    add_bias = case_spec["add_bias"]
    fp_fusion = launch["compile_options"]["enable_fp_fusion"]
    kind = case_spec["candidate_kind"]

    if kind == "fused_linear_gelu":
        triton_kernels.fused_linear_gelu_kernel[(rows, out_dim)](
            x,
            w,
            b,
            y,
            in_dim,
            out_dim,
            block,
            add_bias,
            enable_fp_fusion=fp_fusion,
        )
    elif kind in ("fused_linear_no_gelu", "fused_linear_no_residual"):
        linear_mod._dot[(rows, out_dim)](
            x,
            w,
            b,
            y,
            in_dim,
            block,
            in_dim,
            1,
            in_dim,
            1,
            out_dim,
            add_bias,
            enable_fp_fusion=fp_fusion,
        )
    elif kind == "fused_linear_tanh_gelu":
        triton_kernels.fused_linear_tanh_gelu_kernel[(rows, out_dim)](
            x,
            w,
            b,
            y,
            in_dim,
            out_dim,
            block,
            add_bias,
            enable_fp_fusion=fp_fusion,
        )
    elif kind == "fused_linear_residual":
        triton_kernels.fused_linear_residual_kernel[(rows, out_dim)](
            x,
            w,
            b,
            res,
            y,
            in_dim,
            out_dim,
            block,
            add_bias,
            enable_fp_fusion=fp_fusion,
        )
    else:
        raise ValueError(f"unsupported candidate_kind {kind!r}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Generate or verify batch.json for v3-nanogpt-fusion-001.")
    parser.add_argument("--check", action="store_true", help="Exit non-zero if batch.json differs.")
    args = parser.parse_args(argv)
    verify_pinned_sources()
    rendered = json.dumps(build_batch(), indent=2) + "\n"
    target = HERE / "batch.json"
    if args.check:
        if not target.is_file() or target.read_text(encoding="utf-8") != rendered:
            print(f"{target.name} is out of date; re-run harness.py", file=sys.stderr)
            return 1
        return 0
    target.write_text(rendered, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
