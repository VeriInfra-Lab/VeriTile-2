"""Protocol 1 GPU compare batch generator and Triton harness for Issue #235 / #2372 Wave 2.

Supersedes `tilelang-examples-w2-triton-001` (#2370) with unchanged inputs,
quoted sources, and PyTorch reference, marking `reduce/row_wise_max/special`
as `out_of_model_scope` (NaN outside the real-valued Lean model) and pairing
with `tilelang-examples-w2-002` (where `welford_twopass` is a stated `#1709`
TileLang compile-refusal candidate).

Runs all 28 Triton 3.5.1 counterparts for the landed K-L.3 (RowWiseSum, RowWiseMax),
K-L.4 (SoftmaxStable, OnlineSoftmax), and K-L.5 (StableLogSumExp, Welford) examples
on byte-identical inputs shared with `tilelang-examples-w2-002`.

Covers K-L.7 (#234) Pairs 4-7 (`RowWiseSum`, `RowWiseMax`, `SoftmaxStable`,
`OnlineSoftmax`) plus K-L.5 Triton counterparts (`StableLogSumExp`, `Welford`).

Because Protocol 1 environments separate Triton (3.5.1) and TileLang (35850c0),
cross-front-end Triton <-> TileLang agreement is scored offline by `judge.py`
across this batch and `tilelang-examples-w2-002`.

This module performs no top-level `torch` or `triton` imports so CPU-only unit
tests and manifest generators run with stdlib Python 3 alone.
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
BATCH_ID = "tilelang-examples-w2-triton-002"
SUPERSEDES_BATCH_ID = "tilelang-examples-w2-triton-001"
PAIRED_TILELANG_BATCH_ID = "tilelang-examples-w2-002"
ENTRY_PREFIX = f"experiments/interp_gpu/batches/{BATCH_ID}/runner.py"


def _load_cases():
    path = HERE.parent / PAIRED_TILELANG_BATCH_ID / "cases.py"
    spec = importlib.util.spec_from_file_location("tilelang_examples_wave2_002_cases", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


CASES = _load_cases()
PAIRED_CASES = CASES.PAIRED_CASES
PAIRED_CASE_BY_ID = {spec["id"]: spec for spec in PAIRED_CASES}

FP_FUSION_OFF_OPS = frozenset({
    "batch_softmax",
    "online_softmax",
    "welford_online",
    "welford_twopass",
})


def expected_launch(spec: dict) -> dict:
    """Return the exact pinned `launch` dictionary for a Wave 2 Triton counterpart case."""
    source_path = spec["triton_source"]
    launch = {
        "case_id": spec["id"],
        "wave_group": spec["wave_group"],
        "family": spec["family"],
        "op": spec["op"],
        "control_kind": spec["control_kind"],
        "paired_tilelang_batch": PAIRED_TILELANG_BATCH_ID,
        "source_path": source_path,
        "source_sha256": CASES.SOURCE_PINS[source_path],
        **spec["params"],
    }
    if spec["kl7_pair"] is not None:
        launch["kl7_pair"] = spec["kl7_pair"]
    if spec["op"] in FP_FUSION_OFF_OPS:
        launch["compile_options"] = {"enable_fp_fusion": False}
    if spec["id"] in CASES.OUT_OF_MODEL_SCOPE_CASE_IDS:
        launch["model_scope"] = "out_of_model_scope"
    return launch


def build_batch() -> dict:
    """Return the complete Protocol 1 `batch.json` dictionary for `tilelang-examples-w2-triton-002`."""
    tests = []
    sha_cache = {}
    for spec in PAIRED_CASES:
        tests.append({
            "id": spec["id"],
            "frontend": "triton",
            "entry": f"{ENTRY_PREFIX}::run",
            "launch": expected_launch(spec),
            "inputs": CASES.materialize_inputs(spec["inputs"], sha_cache),
            "outputs": [dict(out) for out in spec["triton_outputs"]],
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
        "supersedes": SUPERSEDES_BATCH_ID,
        "requires": {
            "sm": 90,
            "gpus": 1,
            "nodes": 1,
            "env": "triton",
        },
        "timeout_s": 600,
        "notes": [
            "Issue #235 / #2372 Wave 2 (supersedes tilelang-examples-w2-triton-001 from #2370): Triton 3.5.1 counterpart batch paired byte-for-byte on inputs with tilelang-examples-w2-002 across all 28 landed K-L.3/K-L.4/K-L.5 Triton/TileLang pairs (covering K-L.7 #234 Pairs 4-7 plus K-L.5 StableLogSumExp and Welford).",
            "Inputs, quoted sources, and the PyTorch reference are unchanged from tilelang-examples-w2-triton-001. Per #2372 tier-A decision, reduce/row_wise_max/special is marked out_of_model_scope (NaN inputs lie outside the real-valued Lean model); in cross-front-end mode with tilelang-examples-w2-002, welford_twopass TileLang layout-inference refusals are reported apart from agree/disagree as compile_refusal (#1709 candidate).",
            "Protocol 1 environments separate Triton (3.5.1) and TileLang (35850c0); judge.py scores single-bundle Triton outputs and cross-front-end TileLang-vs-Triton agreement offline across both bundles.",
            "OnlineSoftmax and Welford pass enable_fp_fusion=False per their benchmark contracts; Welford uses the single-row M=1 per-program contract writing scalar BF16 mean and var.",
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
    mod_name = "k_l_w2_triton_" + path.stem
    spec = importlib.util.spec_from_file_location(mod_name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = module
    spec.loader.exec_module(module)
    return module


def execute_case(spec: dict, inputs: dict, outputs: dict, root: Path = ROOT) -> None:
    """Execute one Wave-2 Triton counterpart against its pinned repo source."""
    op = spec["op"]
    params = spec["params"]
    source_path = spec["triton_source"]
    source_sha256 = CASES.SOURCE_PINS[source_path]
    mod = _load_pinned_triton_module(source_path, source_sha256, root=root)

    # ---- K-L.3: Row reductions ----
    if op == "row_wise_sum":
        x, out = inputs["x"], outputs["out"]
        m, n, b = params["m"], params["n"], params["b"]
        mod.row_wise_sum[(m,)](x, out, nCol=n, blockSize=b)
        return

    if op == "row_wise_sum_reversed":
        x, out = inputs["x"], outputs["out"]
        m, n, b = params["m"], params["n"], params["b"]
        mod.row_wise_sum_reversed[(m,)](x, out, nCol=n, blockSize=b)
        return

    if op == "row_wise_max":
        x, out = inputs["x"], outputs["out"]
        m, n, b = params["m"], params["n"], params["b"]
        mod.row_wise_max[(m,)](x, out, nCol=n, blockSize=b)
        return

    if op == "row_wise_max_inlined":
        x, out = inputs["x"], outputs["out"]
        m, n, b = params["m"], params["n"], params["b"]
        mod.row_wise_max_inlined[(m,)](x, out, nCol=n, blockSize=b)
        return

    # ---- K-L.4: Softmax ----
    if op == "naive_softmax":
        x, out = inputs["x"], outputs["out"]
        m, b = params["m"], params["b"]
        mod.naive_softmax[(m,)](x, out, B=b)
        return

    if op == "stable_softmax":
        x, out = inputs["x"], outputs["out"]
        m, b = params["m"], params["b"]
        mod.stable_softmax[(m,)](x, out, B=b)
        return

    if op == "batch_softmax":
        x, out = inputs["x"], outputs["out"]
        m, b = params["m"], params["b"]
        mod.stableSoftmaxKernel[(m,)](x, out, blockSize=b, enable_fp_fusion=False)
        return

    if op == "online_softmax":
        x, out = inputs["x"], outputs["out"]
        m, b = params["m"], params["b"]
        mod.onlineSoftmaxKernel[(m,)](x, out, N=b, enable_fp_fusion=False)
        return

    # ---- K-L.5: StableLogSumExp ----
    if op == "direct_logsumexp":
        x, out = inputs["x"], outputs["out"]
        m, n = params["m"], params["n"]
        mod.direct_log_sum_exp[(m,)](x, out, blockSize=n)
        return

    if op in ("stable_logsumexp", "guarded_logsumexp"):
        x, out = inputs["x"], outputs["out"]
        m, n = params["m"], params["n"]
        mod.guarded_log_sum_exp[(m,)](x, out, blockSize=n)
        return

    # ---- K-L.5: Welford (single-row per-program contract: M == 1) ----
    if op == "welford_online":
        x, mean_out, var_out = inputs["x"], outputs["mean"], outputs["var"]
        m, n = params["m"], params["n"]
        if m != 1:
            raise ValueError("Triton onlineWelfordKernel requires M == 1")
        mod.onlineWelfordKernel[(1,)](x, mean_out, var_out, blockSize=n, rowStride=n, enable_fp_fusion=False)
        return

    if op == "welford_twopass":
        x, mean_out, var_out = inputs["x"], outputs["mean"], outputs["var"]
        m, n = params["m"], params["n"]
        if m != 1:
            raise ValueError("Triton twopassWelfordKernel requires M == 1")
        mod.twopassWelfordKernel[(1,)](x, mean_out, var_out, blockSize=n, rowStride=n, enable_fp_fusion=False)
        return

    raise ValueError(f"unsupported Triton paired op {op!r}")


def run(inputs: dict, outputs: dict, launch: dict) -> None:
    """`gpurun` entry point for `tilelang-examples-w2-triton-002`."""
    spec = _validate_launch(launch)
    execute_case(spec, inputs, outputs)


def reference(inputs: dict, outputs: dict, launch: dict) -> None:
    """`gpurun` Torch reference entry point for `tilelang-examples-w2-triton-002`."""
    spec = _validate_launch(launch)
    CASES.torch_reference(inputs, outputs, spec)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate or verify batch.json for tilelang-examples-w2-triton-002."
    )
    parser.add_argument("--check", action="store_true", help="Exit non-zero if batch.json differs.")
    args = parser.parse_args()
    rendered = json.dumps(build_batch(), indent=2) + "\n"
    target = HERE / "batch.json"
    if args.check:
        if not target.is_file() or target.read_text(encoding="utf-8") != rendered:
            print(f"{target.name} is out of date; re-run runner.py", file=sys.stderr)
            return 1
        return 0
    target.write_text(rendered, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
