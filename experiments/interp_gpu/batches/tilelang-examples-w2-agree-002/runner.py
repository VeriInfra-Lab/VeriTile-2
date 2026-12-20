"""Protocol 1 native `agree` batch generator and TileLang harness for Issue #235 / #2372 Wave 2.

Supersedes `tilelang-examples-w2-agree-001` (#2369) with unchanged inputs and
quoted sources, classifying the two `welford/online_vs_twopass/*` TileLang
layout-inference compile refusals apart from agree/disagree as `compile_refusal`
(#1709 candidate).

Compares same-environment Wave 2 TileLang original vs comparison-variant kernel pairs
across K-L.3 (`reduce`), K-L.4 (`softmax`), and K-L.5 (`logsumexp`, `welford`) on one
visible H800 (`sm_90`) in the pinned `tilelang` environment (`35850c0`), using
byte-identical inputs shared with `tilelang-examples-w2-002`.

This module performs no top-level `torch` or `tilelang` imports so CPU-only unit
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
BATCH_ID = "tilelang-examples-w2-agree-002"
SUPERSEDES_BATCH_ID = "tilelang-examples-w2-agree-001"
TILELANG_COMPARE_BATCH_ID = "tilelang-examples-w2-002"
ENTRY_PREFIX = f"experiments/interp_gpu/batches/{BATCH_ID}/runner.py"


def _load_tilelang_runner():
    path = HERE.parent / TILELANG_COMPARE_BATCH_ID / "runner.py"
    spec = importlib.util.spec_from_file_location("tilelang_examples_w2_002_runner", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


TL_RUNNER = _load_tilelang_runner()
CASES = TL_RUNNER.CASES


def expected_launch(pair_spec: dict) -> dict:
    """Return the exact pinned `launch` dictionary for a native Wave 2 `agree` pair."""
    orig = CASES.CASE_BY_ID[pair_spec["original_case_id"]]
    cand = CASES.CASE_BY_ID[pair_spec["candidate_case_id"]]
    if orig["inputs"] != cand["inputs"] or orig["outputs"] != cand["outputs"]:
        raise ValueError(f"agree pair {pair_spec['id']!r} has mismatched original/candidate IO")
    source_path = orig["tilelang_source"]
    if cand["tilelang_source"] != source_path:
        raise ValueError(f"agree pair {pair_spec['id']!r} mixes TileLang source files")
    launch = {
        "pair_id": pair_spec["id"],
        "wave_group": pair_spec["wave_group"],
        "original_case_id": orig["id"],
        "candidate_case_id": cand["id"],
        "original_op": orig["op"],
        "candidate_op": cand["op"],
        "source_path": source_path,
        "source_sha256": CASES.SOURCE_PINS[source_path],
        "compile_options": {"tl.enable_fast_math": False},
    }
    if pair_spec["id"] in CASES.STATED_COMPILE_REFUSAL_PAIR_IDS:
        launch["stated_boundary"] = "compile_refusal_candidate"
    return launch


def build_batch() -> dict:
    """Return the complete Protocol 1 `batch.json` dictionary for `tilelang-examples-w2-agree-002`."""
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
        "supersedes": SUPERSEDES_BATCH_ID,
        "requires": {
            "sm": 90,
            "gpus": 1,
            "nodes": 1,
            "env": "tilelang",
        },
        "timeout_s": 600,
        "notes": [
            "Issue #235 / #2372 Wave 2 (supersedes tilelang-examples-w2-agree-001 from #2369): native Protocol 1 agree batch for all 13 same-environment K-L.3 (#230), K-L.4 (#231), and K-L.5 (#232) TileLang original vs comparison-variant pairs on one H800 with TileLang 35850c0.",
            "Inputs and quoted sources are unchanged from tilelang-examples-w2-agree-001. Per #2372 tier-A decision, welford/online_vs_twopass/{single_row,multi_row} compile refusals matching the pinned TileLang ones_f LayoutInference signature are reported apart from agree/disagree as compile_refusal (#1709 candidate).",
            "Every TileLang kernel disables fast math (TL_ENABLE_FAST_MATH: False).",
            "Cross-front-end Triton <-> TileLang agreement for K-L.7 (#234) Pairs 4-7 and K-L.5 counterparts is paired offline between tilelang-examples-w2-002 (env: tilelang) and tilelang-examples-w2-triton-002 (env: triton) on byte-identical inputs.",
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
        description="Generate or verify batch.json for tilelang-examples-w2-agree-002."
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
