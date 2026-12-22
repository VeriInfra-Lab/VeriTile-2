"""Protocol 1 GPU compare batch generator and TileLang harness for Issue #2585 (List 71 10.3a).

Covers all five newly written List 71 TileLang worked examples on one visible H800 (`sm_90`)
in the pinned `tilelang` environment (`35850c0`):
- `bench/tilelang/examples/flat_vector_add/kernels.py`
- `bench/tilelang/examples/float_dtype_add/kernels.py`
- `bench/tilelang/examples/adam_update/kernels.py`
- `bench/tilelang/examples/float_dtype_softmax/kernels.py`
- `bench/tilelang/examples/fused_layernorm/kernels.py`

This module performs no top-level `torch` or `tilelang` imports so CPU-only unit tests
and manifest generators run with stdlib Python 3 alone.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
SCRIPTS = ROOT / "scripts"
BATCH_ID = "tilelang-examples-l71-001"
ENTRY_PREFIX = f"experiments/interp_gpu/batches/{BATCH_ID}/runner.py"
COMPILE_ERROR_TAG = "TileLangCompileError: TileLang compile/lowering failed"


def _load_cases():
    path = HERE / "cases.py"
    spec = importlib.util.spec_from_file_location("tilelang_examples_l71_001_cases", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


CASES = _load_cases()


class TileLangCompileError(Exception):
    """Exception tagged so `gpurun.child_main` maps it to `COMPILE_ERROR_EXIT` (3)."""


def expected_launch(spec: dict) -> dict:
    """Return the exact pinned `launch` dictionary for a List 71 TileLang compare case."""
    source_path = spec["tilelang_source"]
    return {
        "case_id": spec["id"],
        "family": spec["family"],
        "op": spec["op"],
        "control_kind": spec["control_kind"],
        "source_path": source_path,
        "source_sha256": CASES.SOURCE_PINS[source_path],
        "compile_options": {"tl.enable_fast_math": False},
        **spec["params"],
    }


def build_batch() -> dict:
    """Return the complete Protocol 1 `batch.json` dictionary for `tilelang-examples-l71-001`."""
    tests = []
    sha_cache = {}
    for spec in CASES.L71_CASES:
        tests.append({
            "id": spec["id"],
            "frontend": "tilelang",
            "entry": f"{ENTRY_PREFIX}::run",
            "launch": expected_launch(spec),
            "inputs": CASES.materialize_inputs(spec["inputs"], sha_cache),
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
        },
        "timeout_s": 600,
        "notes": [
            "Issue #2585 (List 71 10.3a): TileLang compare batch for all five newly authored worked-example sources (FlatVectorAdd, FloatDTypeAdd, AdamUpdateGridLaunch, FloatDTypeSoftmax, FusedLayerNorm) on one H800 with TileLang 35850c0.",
            "Every TileLang kernel disables fast math (TL_ENABLE_FAST_MATH: False). Compile rejections are tagged with TileLangCompileError and must not stop the batch.",
            "Negative controls (flat_vector_sub, float_sub, adam_update_wrong_sign, unnormalized_softmax_fp32, layernorm_no_beta) emit positive-spec Torch references so judge.py checks both disagreement with the positive spec and agreement with the expected mutated output.",
            "Cross-front-end Triton <-> TileLang agreement across all 20 positive/variant cases is paired offline with tilelang-examples-l71-triton-001 on byte-identical inputs because Protocol 1 environments separate Triton (3.5.1) and TileLang (35850c0).",
            "FloatDTypeSoftmax documents the FP64-vs-FP32 internal working precision boundary (Triton widens to tl.float64, TileLang computes in T.float32 because T.float64 is outside the admitted TileLang subset; both emit FP32 outputs).",
        ],
        "tests": tests,
    }


def _validate_launch(launch: dict) -> dict:
    case_id = launch.get("case_id")
    if case_id not in CASES.CASE_BY_ID:
        raise ValueError(f"unknown case_id {case_id!r}")
    spec = CASES.CASE_BY_ID[case_id]
    if launch != expected_launch(spec):
        raise ValueError(f"launch parameters drift for case {case_id!r}")
    return spec


def _load_pinned_module(rel_path: str, expected_sha256: str, module_name: str, root: Path = ROOT):
    path = CASES.verify_pinned_source(rel_path, expected_sha256, root=root)
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def _compile_eager(jit_fn, *args, label: str):
    try:
        return jit_fn.compile(*args)
    except Exception as exc:
        raise TileLangCompileError(f"TileLang compile/lowering failed for {label}") from exc


def execute_case(spec: dict, inputs: dict, outputs: dict, root: Path = ROOT) -> None:
    """Compile and execute one List 71 TileLang case against its pinned repo source."""
    import torch

    op = spec["op"]
    params = spec["params"]
    source_path = spec["tilelang_source"]
    source_sha256 = CASES.SOURCE_PINS[source_path]
    mod_name = f"l71_tilelang_{spec['family']}"
    mod = _load_pinned_module(source_path, source_sha256, mod_name, root=root)

    # ---- Family 1: FlatVectorAdd ----
    if op in ("flat_vector_add", "flat_vector_add_commuted", "flat_vector_sub"):
        x, y = inputs["x"], inputs["y"]
        m, n = params["m"], params["n"]
        jit_fn = getattr(mod, op)
        kernel = _compile_eager(jit_fn, x, y, m, n, label=spec["id"])
        res = kernel(x, y)
        outputs["out"].copy_(res[:n])
        return

    # ---- Family 2: FloatDTypeAdd ----
    if op in ("float_add", "float_add_commuted", "float_sub"):
        x, y = inputs["x"], inputs["y"]
        n = params["n"]
        jit_fn = getattr(mod, op)
        kernel = _compile_eager(jit_fn, x, y, n, label=spec["id"])
        outputs["out"].copy_(kernel(x, y))
        return

    # ---- Family 3: AdamUpdateGridLaunch (in-place P and ExpAvg) ----
    if op in ("adam_update", "adam_update_commuted", "adam_update_wrong_sign"):
        # Clone in-place inputs so `run` and `reference` never alias or mutate shared inputs.
        p_buf = inputs["p"].clone()
        grad = inputs["grad"]
        ea_buf = inputs["exp_avg"].clone()
        m, n = params["m"], params["n"]
        hp = torch.tensor(
            [params["lr"], params["wd"], params["beta1"], params["beta2"]],
            dtype=torch.float32,
            device=p_buf.device,
        )
        jit_fn = getattr(mod, op)
        kernel = _compile_eager(jit_fn, p_buf, grad, ea_buf, hp, m, n, label=spec["id"])
        p_res = kernel(p_buf, grad, ea_buf, hp)
        outputs["p_out"].copy_(p_res)
        outputs["exp_avg_out"].copy_(ea_buf)
        return

    # ---- Family 4: FloatDTypeSoftmax ----
    if op in ("stable_softmax_fp32", "reciprocal_softmax_fp32", "unnormalized_softmax_fp32"):
        x = inputs["x"]
        m, b = params["m"], params["b"]
        consts = torch.tensor([CASES.LOG2_E], dtype=torch.float32, device=x.device)
        jit_fn = getattr(mod, op)
        kernel = _compile_eager(jit_fn, x, consts, m, b, label=spec["id"])
        outputs["out"].copy_(kernel(x, consts))
        return

    # ---- Family 5: FusedLayerNorm ----
    if op in ("two_pass_layernorm", "fused_layernorm", "layernorm_no_beta"):
        x = inputs["x"]
        gamma = inputs["gamma"]
        beta = inputs["beta"]
        m, n, s = params["m"], params["n"], params["s"]
        eps_t = torch.tensor([params["eps"]], dtype=torch.float32, device=x.device)
        jit_fn = getattr(mod, op)
        kernel = _compile_eager(jit_fn, x, gamma, beta, eps_t, m, n, s, label=spec["id"])
        res = kernel(x, gamma, beta, eps_t)
        outputs["out"].copy_(res[:, :n])
        return

    raise ValueError(f"unsupported TileLang op {op!r}")


def run(inputs: dict, outputs: dict, launch: dict) -> None:
    """`gpurun` entry point for `tilelang-examples-l71-001`."""
    spec = _validate_launch(launch)
    execute_case(spec, inputs, outputs)


def reference(inputs: dict, outputs: dict, launch: dict) -> None:
    """`gpurun` Torch reference entry point for `tilelang-examples-l71-001`."""
    spec = _validate_launch(launch)
    CASES.torch_reference(inputs, outputs, spec)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate or verify batch.json for tilelang-examples-l71-001."
    )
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
