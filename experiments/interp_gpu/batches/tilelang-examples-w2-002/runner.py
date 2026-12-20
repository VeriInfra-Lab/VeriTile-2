"""Protocol 1 GPU compare batch generator and TileLang harness for Issue #235 / #2372 Wave 2.

Supersedes `tilelang-examples-w2-001` (#2368) with unchanged inputs, quoted sources,
and PyTorch reference, marking `reduce/row_wise_max/special` as `out of model scope`
(NaN outside the real-valued Lean model) and `welford_twopass` as a stated `#1709`
compile-refusal candidate.

Covers every landed K-L.3 (`bench/tilelang/examples/reduce/kernels.py`, #230),
K-L.4 (`bench/tilelang/examples/softmax/kernels.py`, #231), and K-L.5
(`bench/tilelang/examples/logsumexp/kernels.py`, `welford/kernels.py`, #232)
TileLang kernel on one visible H800 (`sm_90`) in the pinned `tilelang`
environment (`35850c0`).

This module performs no top-level `torch` or `tilelang` imports so CPU-only
unit tests and manifest generators run with stdlib Python 3 alone.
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
BATCH_ID = "tilelang-examples-w2-002"
SUPERSEDES_BATCH_ID = "tilelang-examples-w2-001"
ENTRY_PREFIX = f"experiments/interp_gpu/batches/{BATCH_ID}/runner.py"
COMPILE_ERROR_TAG = "TileLangCompileError: TileLang compile/lowering failed"


def _load_cases():
    path = HERE / "cases.py"
    spec = importlib.util.spec_from_file_location("tilelang_examples_wave2_002_cases", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


CASES = _load_cases()


class TileLangCompileError(Exception):
    """Exception tagged so `gpurun.child_main` maps it to `COMPILE_ERROR_EXIT` (3)."""


def expected_launch(spec: dict) -> dict:
    """Return the exact pinned `launch` dictionary for a Wave 2 TileLang compare case."""
    source_path = spec["tilelang_source"]
    launch = {
        "case_id": spec["id"],
        "wave_group": spec["wave_group"],
        "family": spec["family"],
        "op": spec["op"],
        "control_kind": spec["control_kind"],
        "source_path": source_path,
        "source_sha256": CASES.SOURCE_PINS[source_path],
        "compile_options": {"tl.enable_fast_math": False},
        **spec["params"],
    }
    if spec["kl7_pair"] is not None:
        launch["kl7_pair"] = spec["kl7_pair"]
    if spec["id"] in CASES.OUT_OF_MODEL_SCOPE_CASE_IDS:
        launch["model_scope"] = "out_of_model_scope"
    if spec["id"] in CASES.STATED_COMPILE_REFUSAL_CASE_IDS:
        launch["stated_boundary"] = "compile_refusal_candidate"
    return launch


def build_batch() -> dict:
    """Return the complete Protocol 1 `batch.json` dictionary for `tilelang-examples-w2-002`."""
    tests = []
    sha_cache = {}
    for spec in CASES.WAVE2_CASES:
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
        "supersedes": SUPERSEDES_BATCH_ID,
        "requires": {
            "sm": 90,
            "gpus": 1,
            "nodes": 1,
            "env": "tilelang",
        },
        "timeout_s": 600,
        "notes": [
            "Issue #235 / #2372 Wave 2 (supersedes tilelang-examples-w2-001 from #2368): TileLang compare batch for all 18 landed K-L.3 (#230 reduce), K-L.4 (#231 softmax), and K-L.5 (#232 logsumexp, welford) kernels on one H800 with TileLang 35850c0.",
            "Inputs, quoted sources, and the PyTorch reference are unchanged from tilelang-examples-w2-001. Per #2372 tier-A decision, reduce/row_wise_max/special is marked out_of_model_scope (NaN inputs lie outside the real-valued Lean model) and welford_twopass entries are classified apart from agree/disagree as compile_refusal (#1709 candidate: TileLang LayoutInference on fragment ones_f at 35850c068).",
            "Every TileLang kernel disables fast math (TL_ENABLE_FAST_MATH: False). Compile rejections are tagged with TileLangCompileError and must not stop the batch.",
            "Negative controls (row_wise_sum_wrong_axis, logsumexp_missing_max, logsumexp_wrong_reduce, welford_online_sq_delta, welford_online_reset_in_loop) emit positive-spec Torch references so judge.py checks both disagreement with the positive spec and agreement with the expected mutated behavior.",
            "Cross-front-end Triton <-> TileLang agreement for K-L.7 (#234) Pairs 4-7 and K-L.5 counterparts is paired offline with tilelang-examples-w2-triton-002 on byte-identical inputs.",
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
    """Compile and execute one Wave-2 TileLang case against its pinned repo source."""
    import torch

    op = spec["op"]
    params = spec["params"]
    source_path = spec["tilelang_source"]
    source_sha256 = CASES.SOURCE_PINS[source_path]
    mod_name = f"k_l_w2_tilelang_{spec['family']}"
    mod = _load_pinned_module(source_path, source_sha256, mod_name, root=root)

    # ---- K-L.3: Row reductions ----
    if op in (
        "row_wise_sum",
        "row_wise_sum_reversed",
        "row_wise_max",
        "row_wise_max_inlined",
        "row_wise_sum_wrong_axis",
    ):
        x = inputs["x"]
        m, n, b = params["m"], params["n"], params["b"]
        jit_fn = getattr(mod, op)
        kernel = _compile_eager(jit_fn, x, m, n, b, label=spec["id"])
        outputs["out"].copy_(kernel(x))
        return

    # ---- K-L.4: Softmax ----
    if op in ("naive_softmax", "stable_softmax", "batch_softmax", "online_softmax"):
        fn_map = {
            "naive_softmax": mod.naive_softmax,
            "stable_softmax": mod.stable_softmax,
            "batch_softmax": mod.stableSoftmaxKernel,
            "online_softmax": mod.onlineSoftmaxKernel,
        }
        x = inputs["x"]
        m, b = params["m"], params["b"]
        consts = torch.tensor([CASES.LOG2_E, float("-inf")], dtype=torch.float32, device=x.device)
        kernel = _compile_eager(fn_map[op], x, consts, m, b, label=spec["id"])
        outputs["out"].copy_(kernel(x, consts))
        return

    # ---- K-L.5: StableLogSumExp ----
    if op in (
        "direct_logsumexp",
        "stable_logsumexp",
        "guarded_logsumexp",
        "logsumexp_missing_max",
        "logsumexp_wrong_reduce",
    ):
        x = inputs["x"]
        m, n = params["m"], params["n"]
        consts = torch.tensor([CASES.LOG2_E, CASES.LN_2], dtype=torch.float32, device=x.device)
        jit_fn = getattr(mod, op)
        kernel = _compile_eager(jit_fn, x, consts, m, n, label=spec["id"])
        outputs["out"].copy_(kernel(x, consts))
        return

    # ---- K-L.5: Welford ----
    if op in (
        "welford_online",
        "welford_twopass",
        "welford_online_sq_delta",
        "welford_online_reset_in_loop",
    ):
        x = inputs["x"]
        mean_out = outputs["mean"]
        m2_out = outputs["m2"]
        var_out = outputs["var"]
        m, n = params["m"], params["n"]
        jit_fn = getattr(mod, op)
        kernel = _compile_eager(jit_fn, x, mean_out, m2_out, m, n, label=spec["id"])
        var_res = kernel(x, mean_out, m2_out)
        var_out.copy_(var_res)
        return

    raise ValueError(f"unsupported TileLang op {op!r}")


def run(inputs: dict, outputs: dict, launch: dict) -> None:
    """`gpurun` entry point for `tilelang-examples-w2-002`."""
    spec = _validate_launch(launch)
    execute_case(spec, inputs, outputs)


def reference(inputs: dict, outputs: dict, launch: dict) -> None:
    """`gpurun` Torch reference entry point for `tilelang-examples-w2-002`."""
    spec = _validate_launch(launch)
    CASES.torch_reference(inputs, outputs, spec)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate or verify batch.json for tilelang-examples-w2-002."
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
