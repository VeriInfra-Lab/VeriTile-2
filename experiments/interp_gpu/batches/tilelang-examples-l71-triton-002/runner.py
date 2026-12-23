"""Protocol 1 GPU compare batch generator and Triton harness for Issue #2585 (List 71 10.3a).

Runs all 20 unmodified Triton 3.5.1 counterparts for the five newly authored List 71
worked examples (`FlatVectorAdd`, `FloatDTypeAdd`, `AdamUpdateGridLaunch`,
`FloatDTypeSoftmax`, `FusedLayerNorm`) on one visible H800 (`sm_90`) on
**byte-identical inputs** shared with the five per-source TileLang batches:
- `tilelang-l71-flat-vector-add-002`
- `tilelang-l71-float-dtype-add-002`
- `tilelang-l71-adam-update-002`
- `tilelang-l71-float-dtype-softmax-001`
- `tilelang-l71-fused-layernorm-001`

Because `documents/GpuExchangeProtocol.md` section 9 separates the `triton` (`3.5.1`)
and `tilelang` (`35850c0`) Python environments, cross-front-end Triton <-> TileLang
agreement (including expected-to-disagree negative-control cross-front-end pairs) is
scored offline by `judge.py`.

This module performs no top-level `torch` or `triton` imports so CPU-only unit tests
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
BATCH_ID = "tilelang-examples-l71-triton-002"
ENTRY_PREFIX = f"experiments/interp_gpu/batches/{BATCH_ID}/runner.py"


def _load_cases():
    path = HERE / "cases.py"
    spec = importlib.util.spec_from_file_location("tilelang_examples_l71_cases", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


CASES = _load_cases()
PAIRED_CASES = CASES.PAIRED_CASES
PAIRED_CASE_BY_ID = {spec["id"]: spec for spec in PAIRED_CASES}

FP_FUSION_OFF_OPS = frozenset({
    "two_pass_layernorm",
    "fused_layernorm",
})


def expected_launch(spec: dict) -> dict:
    """Return the exact pinned `launch` dictionary for a List 71 Triton counterpart case."""
    source_path = spec["triton_source"]
    if source_path is None:
        raise ValueError(f"case {spec['id']!r} has no Triton counterpart")
    launch = {
        "case_id": spec["id"],
        "family": spec["family"],
        "op": spec["op"],
        "control_kind": spec["control_kind"],
        "paired_tilelang_batch": spec["tilelang_batch_id"],
        "source_path": source_path,
        "source_sha256": CASES.SOURCE_PINS[source_path],
        **spec["params"],
    }
    if spec["op"] in FP_FUSION_OFF_OPS:
        launch["compile_options"] = {"enable_fp_fusion": False}
    return launch


def build_batch() -> dict:
    """Return the complete Protocol 1 `batch.json` dictionary for `tilelang-examples-l71-triton-002`."""
    tests = []
    sha_cache = {}
    for spec in PAIRED_CASES:
        tests.append({
            "id": spec["id"],
            "frontend": "triton",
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
        "supersedes": "tilelang-examples-l71-triton-001",
        "requires": {
            "sm": 90,
            "gpus": 1,
            "nodes": 1,
            "env": "triton",
        },
        "timeout_s": 600,
        "notes": [
            "Issue #2585 (List 71 10.3a / Rule 10.6): Triton 3.5.1 counterpart batch paired byte-for-byte on inputs with the five per-source TileLang batches (tilelang-l71-flat-vector-add-002, tilelang-l71-float-dtype-add-002, tilelang-l71-adam-update-002, tilelang-l71-float-dtype-softmax-001, tilelang-l71-fused-layernorm-001).",
            "Protocol 1 environments separate Triton (3.5.1) and TileLang (35850c0); judge.py scores single-bundle Triton outputs and offline cross-front-end TileLang-vs-Triton comparisons across 1 to 5 per-source TileLang bundles, including one expected-to-disagree negative control pair per source family.",
            "FloatDTypeSoftmax uses FP64 working precision in Triton (stable_softmax_fp64, reciprocal_softmax_fp64) vs FP32 in TileLang because T.float64 is outside the admitted TileLang subset; both emit FP32 outputs on identical inputs.",
            "FusedLayerNorm passes enable_fp_fusion=False per bench/examples/FusedLayerNorm/FusedLayerNorm.py and passes arguments positionally to avoid Unicode keyword-name sensitivity.",
        ],
        "tests": tests,
    }


def _validate_launch(launch: dict) -> dict:
    case_id = launch.get("case_id")
    if case_id not in PAIRED_CASE_BY_ID:
        raise ValueError(f"unknown Triton paired case_id {case_id!r}")
    spec = PAIRED_CASE_BY_ID[case_id]
    if launch != expected_launch(spec):
        raise ValueError(f"launch parameters drift for case {case_id!r}")
    return spec


def _load_pinned_triton_module(rel_path: str, expected_sha256: str, root: Path = ROOT):
    path = CASES.verify_pinned_source(rel_path, expected_sha256, root=root)
    mod_name = "l71_triton_" + path.stem
    spec = importlib.util.spec_from_file_location(mod_name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = module
    spec.loader.exec_module(module)
    return module


def execute_case(spec: dict, inputs: dict, outputs: dict, root: Path = ROOT) -> None:
    """Execute one List 71 Triton counterpart against its pinned unmodified repo source."""
    import torch

    op = spec["op"]
    params = spec["params"]
    source_path = spec["triton_source"]
    source_sha256 = CASES.SOURCE_PINS[source_path]
    mod = _load_pinned_triton_module(source_path, source_sha256, root=root)

    # ---- Family 1: FlatVectorAdd ----
    if op == "flat_vector_add":
        x, y, out = inputs["x"], inputs["y"], outputs["out"]
        n, block = params["n"], params["block"]
        grid = ((n + block - 1) // block,)
        mod.flat_vector_add[grid](x, y, out, blockSize=block, nElements=n)
        return

    if op == "flat_vector_add_commuted":
        x, y, out = inputs["x"], inputs["y"], outputs["out"]
        n, block = params["n"], params["block"]
        grid = ((n + block - 1) // block,)
        mod.flat_vector_add_commuted[grid](x, y, out, blockSize=block, nElements=n)
        return

    # ---- Family 2: FloatDTypeAdd ----
    if op == "float_add":
        x, y, out = inputs["x"], inputs["y"], outputs["out"]
        n, block = params["n"], params["block"]
        if n % block != 0:
            raise ValueError("FloatDTypeAdd requires block dividing n")
        mod.float_add[(n // block,)](x, y, out, BLOCK_SIZE=block)
        return

    if op == "float_add_commuted":
        x, y, out = inputs["x"], inputs["y"], outputs["out"]
        n, block = params["n"], params["block"]
        if n % block != 0:
            raise ValueError("FloatDTypeAdd requires block dividing n")
        mod.float_add_commuted[(n // block,)](x, y, out, BLOCK_SIZE=block)
        return

    # ---- Family 3: AdamUpdateGridLaunch (in-place P and ExpAvg) ----
    if op == "adam_update":
        m, n = params["m"], params["n"]
        lr, wd, beta1, beta2 = params["lr"], params["wd"], params["beta1"], params["beta2"]
        # Clone active prefix so `update_fn_repaired` receives contiguous disjoint CUDA tensors
        # without mutating shared `inputs`.
        p_active = inputs["p"][:n].contiguous().clone()
        ea_active = inputs["exp_avg"][:n].contiguous().clone()
        mod.update_fn_repaired(p_active, inputs["grad"], ea_active, lr, wd, beta1, beta2)
        if m == n:
            outputs["p_out"].copy_(p_active)
            outputs["exp_avg_out"].copy_(ea_active)
        else:
            p_full = inputs["p"].clone()
            ea_full = inputs["exp_avg"].clone()
            p_full[:n].copy_(p_active)
            ea_full[:n].copy_(ea_active)
            outputs["p_out"].copy_(p_full)
            outputs["exp_avg_out"].copy_(ea_full)
        return

    if op == "adam_update_commuted":
        n, block = params["n"], params["block"]
        lr, wd, beta1, beta2 = params["lr"], params["wd"], params["beta1"], params["beta2"]
        p_buf = inputs["p"].clone()
        ea_buf = inputs["exp_avg"].clone()
        grid = ((n + block - 1) // block,)
        mod.commuted_update[grid](
            p_buf, inputs["grad"], ea_buf, lr, wd, beta1, beta2, n, n, BLOCK_SIZE=block
        )
        outputs["p_out"].copy_(p_buf)
        outputs["exp_avg_out"].copy_(ea_buf)
        return

    # ---- Family 4: FloatDTypeSoftmax ----
    if op == "stable_softmax_fp32":
        x, out = inputs["x"], outputs["out"]
        m, b = params["m"], params["b"]
        mod.stable_softmax_fp64[(m,)](x, out, blockSize=b)
        return

    if op == "reciprocal_softmax_fp32":
        x, out = inputs["x"], outputs["out"]
        m, b = params["m"], params["b"]
        mod.reciprocal_softmax_fp64[(m,)](x, out, blockSize=b)
        return

    # ---- Family 5: FusedLayerNorm (positional args for Unicode γReg/βReg/ε) ----
    if op in ("two_pass_layernorm", "fused_layernorm"):
        x, gamma, beta = inputs["x"], inputs["gamma"], inputs["beta"]
        m, n, s, eps = params["m"], params["n"], params["s"], params["eps"]
        kernel_fn = (
            mod.twoPassLayerNormKernel if op == "two_pass_layernorm" else mod.fusedLayerNormKernel
        )
        if s == n:
            kernel_fn[(m,)](x, gamma, beta, outputs["out"], n, s, eps, enable_fp_fusion=False)
        else:
            y_buf = torch.empty((m, s), dtype=torch.bfloat16, device=x.device)
            kernel_fn[(m,)](x, gamma, beta, y_buf, n, s, eps, enable_fp_fusion=False)
            outputs["out"].copy_(y_buf[:, :n])
        return

    raise ValueError(f"unsupported Triton paired op {op!r}")


def run(inputs: dict, outputs: dict, launch: dict) -> None:
    """`gpurun` entry point for `tilelang-examples-l71-triton-002`."""
    spec = _validate_launch(launch)
    execute_case(spec, inputs, outputs)


def reference(inputs: dict, outputs: dict, launch: dict) -> None:
    """`gpurun` Torch reference entry point for `tilelang-examples-l71-triton-002`."""
    spec = _validate_launch(launch)
    CASES.torch_reference(inputs, outputs, spec)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate or verify batch.json for tilelang-examples-l71-triton-002."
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
