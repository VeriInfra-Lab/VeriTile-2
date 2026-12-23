"""Protocol 1 GPU compare batch generator and TileLang harness for `tilelang-t04-k7-gather-index-001` (#2587 Part 3B).

Project-authored single-GPU TileLang port of Tutorial 04 K7 (`calc_gather_index._kernel`,
`bench/dist/tutorials/T04/04-deepseek-infer-all2all.py` lines 296-313).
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

BATCH_ID = "tilelang-t04-k7-gather-index-001"
ENTRY_PREFIX = f"experiments/interp_gpu/batches/{BATCH_ID}/runner.py"
TILELANG_PIN = "35850c06875bcc84751417982bf7b4d662bafdbc"
SOURCE_REL = "bench/tilelang/tutorials/T04_local/k7_gather_index.py"
SOURCE_SHA256 = "7b6933e974661dbffbf855440835b2a4ea33ed5f136d39a47317cefa5dba4561"
COMPILE_ERROR_TAG = "TileLangCompileError: TileLang compile/lowering failed"
INT32_SENTINEL = "0x80000000"


class TileLangCompileError(Exception):
    """Exception tagged so `gpurun.child_main` maps it to `COMPILE_ERROR_EXIT` (3)."""


CASE_SPECS = (
    {
        "id": "k7_gather_index/gather_index_kernel/normal",
        "op": "gather_index_kernel",
        "control_kind": "positive",
        "params": {"ntokens": 32, "topk": 4, "total": 128, "row_start": 32, "row_end": 96, "out_len": 64},
        "inputs": (
            {"name": "exp_indices", "dtype": "int32", "shape": [32, 4], "gen": {"class": "normal", "seed": 258711, "low": 0, "high": 7}},
        ),
        "outputs": (
            {"name": "gather_index", "dtype": "int32", "shape": [64], "sentinel": INT32_SENTINEL},
        ),
    },
    {
        "id": "k7_gather_index/gather_index_kernel/boundary",
        "op": "gather_index_kernel",
        "control_kind": "positive",
        "params": {"ntokens": 25, "topk": 4, "total": 100, "row_start": 17, "row_end": 73, "out_len": 56},
        "inputs": (
            {"name": "exp_indices", "dtype": "int32", "shape": [25, 4], "gen": {"class": "boundary", "seed": 258712, "low": 0, "high": 7}},
        ),
        "outputs": (
            {"name": "gather_index", "dtype": "int32", "shape": [56], "sentinel": INT32_SENTINEL},
        ),
    },
    {
        "id": "k7_gather_index/gather_index_neg_no_topk_div/normal",
        "op": "gather_index_neg_no_topk_div",
        "control_kind": "negative",
        "must_disagree_outputs": ("gather_index",),
        "params": {"ntokens": 32, "topk": 4, "total": 128, "row_start": 32, "row_end": 96, "out_len": 64},
        "inputs": (
            {"name": "exp_indices", "dtype": "int32", "shape": [32, 4], "gen": {"class": "normal", "seed": 258711, "low": 0, "high": 7}},
        ),
        "outputs": (
            {"name": "gather_index", "dtype": "int32", "shape": [64], "sentinel": INT32_SENTINEL},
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
            "Issue #2587 Part 3B: project-authored single-GPU TileLang port of T04 K7 (`calc_gather_index._kernel`, `04-deepseek-infer-all2all.py:296-313`); no upstream TileLang counterpart exists at 35850c0.",
            "Both `run` and `reference` derive the bijective host permutation `scatter_index = exp_indices.flatten().argsort(stable=True).argsort()` matching `04-deepseek-infer-all2all.py:315-316`, guaranteeing zero write races and full coverage of `gather_index[0..OUT_LEN-1]`.",
            "Every TileLang kernel disables fast math (TL_ENABLE_FAST_MATH: False). Compile rejections are tagged with TileLangCompileError and must not stop the batch.",
            "Expected-to-fail negative control `k7_gather_index/gather_index_neg_no_topk_div/normal` drops `// TOPK` (memory-safe, writes all `OUT_LEN` cells) and emits the positive reference so the judge verifies both expected disagreement and mutated-kernel fidelity; `gather_index_neg_drop_row_start` is witnessed in `Correct.lean` and `Check.lean`.",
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
    spec = importlib.util.spec_from_file_location("t04_local_k7_gather_index", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["t04_local_k7_gather_index"] = module
    spec.loader.exec_module(module)
    return module


def _compile_eager(jit_fn, *args, label: str):
    try:
        return jit_fn.compile(*args)
    except Exception as exc:
        raise TileLangCompileError(f"{COMPILE_ERROR_TAG} for {label}") from exc


def run(inputs: dict, outputs: dict, launch: dict) -> None:
    """`gpurun` entry point for `tilelang-t04-k7-gather-index-001`."""
    spec = validate_launch(launch)
    import torch

    mod = _load_pinned_source()
    p = spec["params"]
    scatter = inputs["exp_indices"].flatten().argsort(stable=True).argsort().to(torch.int32).contiguous()
    jit_fn = getattr(mod, spec["op"])
    kernel = _compile_eager(
        jit_fn,
        scatter,
        p["total"],
        p["topk"],
        p["row_start"],
        p["row_end"],
        p["out_len"],
        label=spec["id"],
    )
    outputs["gather_index"].copy_(kernel(scatter))


def reference(inputs: dict, outputs: dict, launch: dict) -> None:
    """`gpurun` Torch reference entry point computing exact positive `gather_index`."""
    spec = validate_launch(launch)
    import torch

    p = spec["params"]
    sorted_pos = inputs["exp_indices"].flatten().argsort(stable=True)
    ref = torch.div(sorted_pos[p["row_start"]:p["row_end"]], p["topk"], rounding_mode="floor").to(torch.int32)
    outputs["gather_index"].copy_(ref)


def negative_expected_tensors(test: dict, spec: dict) -> dict:
    """Deterministic expected output tensors for the K7 missing-`// TOPK` negative control."""
    from interp import compare as interp_compare, gen_inputs, tensorfile

    if spec["op"] != "gather_index_neg_no_topk_div":
        raise ValueError(f"not a negative control op: {spec['op']!r}")
    p = spec["params"]
    inp = test["inputs"][0]
    exp_flat = list(interp_compare.decode(gen_inputs.generate(inp["dtype"], inp["shape"], inp["gen"]))[0])
    sorted_pos = [idx for idx, _ in sorted(enumerate(exp_flat), key=lambda kv: kv[1])]
    vals = sorted_pos[p["row_start"]:p["row_end"]]
    raw = struct.pack(f"<{len(vals)}i", *vals)
    return {"gather_index": tensorfile.Tensor("int32", (len(vals),), raw)}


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
