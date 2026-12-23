"""Protocol 1 GPU compare batch generator and TileLang harness for `tilelang-t04-k5-ceil-div-001` (#2587 Part 3B).

Project-authored single-GPU TileLang port of Tutorial 04 K5 (`ceil_div`,
`bench/dist/tutorials/T04/04-deepseek-infer-all2all.py` lines 78-79).
No top-level `torch`, `triton`, or `tilelang` imports so CPU-only unit tests
and manifest checks run with stdlib Python 3 alone.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import struct
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

BATCH_ID = "tilelang-t04-k5-ceil-div-001"
ENTRY_PREFIX = f"experiments/interp_gpu/batches/{BATCH_ID}/runner.py"
TILELANG_PIN = "35850c06875bcc84751417982bf7b4d662bafdbc"
SOURCE_REL = "bench/tilelang/tutorials/T04_local/k5_ceil_div.py"
SOURCE_SHA256 = "a689145f460850405cf23bf1211d0e543a0d21024b15ab69eaabfab7209a08ca"
COMPILE_ERROR_TAG = "TileLangCompileError: TileLang compile/lowering failed"
INT32_SENTINEL = "0x80000000"


class TileLangCompileError(Exception):
    """Exception tagged so `gpurun.child_main` maps it to `COMPILE_ERROR_EXIT` (3)."""


CASE_SPECS = (
    {
        "id": "k5_ceil_div/ceil_div_kernel/normal",
        "op": "ceil_div_kernel",
        "control_kind": "positive",
        "params": {"n": 256},
        "inputs": (
            {"name": "a", "dtype": "int32", "shape": [256], "gen": {"class": "normal", "seed": 258701, "low": 0, "high": 200}},
            {"name": "b", "dtype": "int32", "shape": [256], "gen": {"class": "normal", "seed": 258702, "low": 1, "high": 16}},
        ),
        "outputs": (
            {"name": "out", "dtype": "int32", "shape": [256], "sentinel": INT32_SENTINEL},
        ),
    },
    {
        "id": "k5_ceil_div/ceil_div_kernel/boundary",
        "op": "ceil_div_kernel",
        "control_kind": "positive",
        "params": {"n": 100},
        "inputs": (
            {"name": "a", "dtype": "int32", "shape": [100], "gen": {"class": "boundary", "seed": 258703, "low": 0, "high": 512}},
            {"name": "b", "dtype": "int32", "shape": [100], "gen": {"class": "boundary", "seed": 258704, "low": 1, "high": 16}},
        ),
        "outputs": (
            {"name": "out", "dtype": "int32", "shape": [100], "sentinel": INT32_SENTINEL},
        ),
    },
    {
        "id": "k5_ceil_div/ceil_div_neg_off_by_one/normal",
        "op": "ceil_div_neg_off_by_one",
        "control_kind": "negative",
        "must_disagree_outputs": ("out",),
        "params": {"n": 256},
        "inputs": (
            {"name": "a", "dtype": "int32", "shape": [256], "gen": {"class": "normal", "seed": 258701, "low": 0, "high": 200}},
            {"name": "b", "dtype": "int32", "shape": [256], "gen": {"class": "normal", "seed": 258702, "low": 1, "high": 16}},
        ),
        "outputs": (
            {"name": "out", "dtype": "int32", "shape": [256], "sentinel": INT32_SENTINEL},
        ),
    },
)

CASE_BY_ID = {spec["id"]: spec for spec in CASE_SPECS}


def verify_pinned_source(rel_path: str = SOURCE_REL, expected_sha256: str = SOURCE_SHA256, root: Path = ROOT) -> Path:
    path = root / rel_path
    if not path.is_file():
        raise FileNotFoundError(f"missing pinned source: {path}")
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != expected_sha256:
        raise ValueError(f"source_sha256 mismatch for {rel_path}: expected {expected_sha256}, got {actual}")
    return path


def expected_launch(spec: dict) -> dict:
    return {
        "case_id": spec["id"],
        "op": spec["op"],
        "control_kind": spec["control_kind"],
        "source_path": SOURCE_REL,
        "source_sha256": SOURCE_SHA256,
        "compile_options": {"tl.enable_fast_math": False},
        **spec["params"],
    }


def _materialize_inputs(input_specs: tuple[dict, ...]) -> list[dict]:
    from interp import gen_inputs

    result = []
    for spec in input_specs:
        tensor = gen_inputs.generate(spec["dtype"], spec["shape"], spec["gen"])
        result.append({
            "name": spec["name"],
            "dtype": spec["dtype"],
            "shape": list(spec["shape"]),
            "gen": dict(spec["gen"]),
            "sha256": tensor.sha256(),
        })
    return result


def build_batch() -> dict:
    tests = []
    for spec in CASE_SPECS:
        tests.append({
            "id": spec["id"],
            "frontend": "tilelang",
            "entry": f"{ENTRY_PREFIX}::run",
            "launch": expected_launch(spec),
            "inputs": _materialize_inputs(spec["inputs"]),
            "outputs": [dict(out) for out in spec["outputs"]],
            "reference": {
                "kind": "torch",
                "entry": f"{ENTRY_PREFIX}::reference",
            },
            "repeats": 1,
        })
    return {
        "protocol": 1,
        "batch_id": BATCH_ID,
        "mode": "compare",
        "supersedes": None,
        "requires": {
            "sm": 90,
            "gpus": 1,
            "nodes": 1,
            "env": "tilelang",
            "free_memory_per_gpu_gib": 1,
        },
        "timeout_s": 600,
        "notes": [
            "Issue #2587 Part 3B: project-authored single-GPU TileLang port of T04 K5 (`ceil_div`, `04-deepseek-infer-all2all.py:78-79`); no upstream TileLang counterpart exists at 35850c0.",
            "Every TileLang kernel disables fast math (TL_ENABLE_FAST_MATH: False). Compile rejections are tagged with TileLangCompileError and must not stop the batch.",
            "Expected-to-fail negative control `k5_ceil_div/ceil_div_neg_off_by_one/normal` drops `- 1` and emits the positive `ceil_div` reference so the judge verifies both expected disagreement and mutated-kernel fidelity.",
            "Exact signed 32-bit integer arithmetic (`a >= 0`, `b > 0`, `a + b < 2^31`); no floating-point claim.",
        ],
        "tests": tests,
    }


def validate_launch(launch: dict) -> dict:
    case_id = launch.get("case_id")
    if case_id not in CASE_BY_ID:
        raise ValueError(f"unknown case_id {case_id!r}")
    spec = CASE_BY_ID[case_id]
    if launch != expected_launch(spec):
        raise ValueError(f"launch parameters drift for case {case_id!r}")
    return spec


def _load_pinned_source(root: Path = ROOT):
    path = verify_pinned_source(SOURCE_REL, SOURCE_SHA256, root=root)
    spec = importlib.util.spec_from_file_location("t04_local_k5_ceil_div", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["t04_local_k5_ceil_div"] = module
    spec.loader.exec_module(module)
    return module


def _compile_eager(jit_fn, *args, label: str):
    try:
        return jit_fn.compile(*args)
    except Exception as exc:
        raise TileLangCompileError(f"{COMPILE_ERROR_TAG} for {label}") from exc


def run(inputs: dict, outputs: dict, launch: dict) -> None:
    """`gpurun` entry point for `tilelang-t04-k5-ceil-div-001`."""
    spec = validate_launch(launch)
    mod = _load_pinned_source()
    a, b = inputs["a"], inputs["b"]
    n = spec["params"]["n"]
    jit_fn = getattr(mod, spec["op"])
    kernel = _compile_eager(jit_fn, a, b, n, label=spec["id"])
    outputs["out"].copy_(kernel(a, b))


def reference(inputs: dict, outputs: dict, launch: dict) -> None:
    """`gpurun` Torch reference entry point computing exact positive `ceil_div`."""
    import torch

    validate_launch(launch)
    a = inputs["a"].to(torch.int64)
    b = inputs["b"].to(torch.int64)
    res = torch.div(a + b - 1, b, rounding_mode="floor").to(torch.int32)
    outputs["out"].copy_(res)


def negative_expected_tensors(test: dict, spec: dict) -> dict:
    """Deterministic expected output tensors for the K5 off-by-one negative control."""
    from interp import compare as interp_compare, gen_inputs, tensorfile

    if spec["op"] != "ceil_div_neg_off_by_one":
        raise ValueError(f"not a negative control op: {spec['op']!r}")
    in_map = {
        inp["name"]: list(interp_compare.decode(gen_inputs.generate(inp["dtype"], inp["shape"], inp["gen"]))[0])
        for inp in test["inputs"]
    }
    vals = [(int(a) + int(b)) // int(b) for a, b in zip(in_map["a"], in_map["b"])]
    raw = struct.pack(f"<{len(vals)}i", *vals)
    return {"out": tensorfile.Tensor("int32", (len(vals),), raw)}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=f"Generate or verify batch.json for {BATCH_ID}.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true", help="Write batch.json deterministically (default).")
    mode.add_argument("--check", action="store_true", help="Exit non-zero if batch.json differs.")
    args = parser.parse_args(argv)
    rendered = json.dumps(build_batch(), indent=2) + "\n"
    target = HERE / "batch.json"
    if args.check:
        if not target.is_file() or target.read_text(encoding="utf-8") != rendered:
            print(f"{target.name} is out of date; re-run runner.py --write", file=sys.stderr)
            return 1
        return 0
    target.write_text(rendered, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
