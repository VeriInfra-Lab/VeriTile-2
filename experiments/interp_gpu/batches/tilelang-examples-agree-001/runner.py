"""Protocol 1 GPU `agree` batch generator and TileLang pair harness for Issue #235 Wave 1.

Covers all 7 same-environment K-L.2 (`bench/tilelang/examples/elementwise/kernels.py`, #229)
original vs comparison-variant TileLang pairs on one visible H800 (`sm_90`) in the pinned
`tilelang` (`35850c0`) environment using native Protocol 1 `mode: "agree"`.

Cross-front-end Triton <-> TileLang agreement cannot share one Protocol 1 environment
(`documents/GpuExchangeProtocol.md` section 9) and is instead paired offline across
`tilelang-examples-001` (`env: "tilelang"`) and `tilelang-examples-triton-001` (`env: "triton"`).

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
BATCH_ID = "tilelang-examples-agree-001"
TILELANG_COMPARE_BATCH_ID = "tilelang-examples-001"
ENTRY_PREFIX = f"experiments/interp_gpu/batches/{BATCH_ID}/runner.py"


def _load_tilelang_runner():
    path = HERE.parent / TILELANG_COMPARE_BATCH_ID / "runner.py"
    spec = importlib.util.spec_from_file_location("tilelang_examples_001_runner", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


TL_RUNNER = _load_tilelang_runner()
CASES = TL_RUNNER.CASES


def expected_launch(pair_spec: dict) -> dict:
    """Return the exact pinned `launch` dictionary for a native `agree` pair."""
    orig = CASES.CASE_BY_ID[pair_spec["original_case_id"]]
    cand = CASES.CASE_BY_ID[pair_spec["candidate_case_id"]]
    if orig["inputs"] != cand["inputs"] or orig["outputs"] != cand["outputs"]:
        raise ValueError(f"agree pair {pair_spec['id']!r} has mismatched original/candidate IO")
    source_path = orig["tilelang_source"]
    if cand["tilelang_source"] != source_path:
        raise ValueError(f"agree pair {pair_spec['id']!r} mixes TileLang source files")
    return {
        "pair_id": pair_spec["id"],
        "original_case_id": orig["id"],
        "candidate_case_id": cand["id"],
        "original_op": orig["op"],
        "candidate_op": cand["op"],
        "source_path": source_path,
        "source_sha256": CASES.SOURCE_PINS[source_path],
        "compile_options": {"tl.enable_fast_math": False},
    }


def build_batch() -> dict:
    """Return the complete Protocol 1 `batch.json` dictionary for `tilelang-examples-agree-001`."""
    tests = []
    sha_cache = {}
    for pair_spec in CASES.AGREE_PAIRS:
        orig = CASES.CASE_BY_ID[pair_spec["original_case_id"]]
        tests.append({
            "id": pair_spec["id"],
            "frontend": "tilelang",
            "launch": expected_launch(pair_spec),
            "inputs": CASES.materialize_inputs(orig["inputs"], sha_cache),
            "outputs": [dict(out) for out in orig["outputs"]],
            "repeats": 1,
            "pair": {
                "original": f"{ENTRY_PREFIX}::original",
                "candidate": f"{ENTRY_PREFIX}::candidate",
            },
        })
    return {
        "protocol": 1,
        "batch_id": BATCH_ID,
        "mode": "agree",
        "supersedes": None,
        "requires": {
            "sm": 90,
            "gpus": 1,
            "nodes": 1,
            "env": "tilelang",
        },
        "timeout_s": 600,
        "notes": [
            "Issue #235 Wave 1: native Protocol 1 agree batch for K-L.2 (#229) TileLang original vs comparison-variant pairs on one H800 with TileLang 35850c0.",
            "Every TileLang kernel disables fast math (TL_ENABLE_FAST_MATH: False).",
            "Cross-front-end Triton <-> TileLang agreement is paired offline between tilelang-examples-001 (env: tilelang) and tilelang-examples-triton-001 (env: triton) on byte-identical inputs.",
            "Wave 2 (K-L.3 #230, K-L.4 #231, K-L.5 #232) follows in separate batches after those PRs land on main.",
        ],
        "tests": tests,
    }


def _validate_pair(launch: dict) -> dict:
    pair_id = launch.get("pair_id")
    if pair_id not in CASES.AGREE_PAIR_BY_ID:
        raise ValueError(f"unknown agree pair_id {pair_id!r}")
    pair_spec = CASES.AGREE_PAIR_BY_ID[pair_id]
    if launch != expected_launch(pair_spec):
        raise ValueError(f"launch parameters drift for agree pair {pair_id!r}")
    return pair_spec


def original(inputs: dict, outputs: dict, launch: dict) -> None:
    """`gpurun` agree `original` entry point."""
    pair_spec = _validate_pair(launch)
    spec = CASES.CASE_BY_ID[pair_spec["original_case_id"]]
    TL_RUNNER.execute_case(spec, inputs, outputs)


def candidate(inputs: dict, outputs: dict, launch: dict) -> None:
    """`gpurun` agree `candidate` entry point."""
    pair_spec = _validate_pair(launch)
    spec = CASES.CASE_BY_ID[pair_spec["candidate_case_id"]]
    TL_RUNNER.execute_case(spec, inputs, outputs)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate or verify batch.json for tilelang-examples-agree-001."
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
