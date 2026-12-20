"""Protocol 1 GPU compare batch generator and Triton counterpart harness for Issue #235 Wave 1.

Pairs with `tilelang-examples-001` on byte-identical inputs across every landed K-L.2
(`bench/examples/{VectorAdd,FusedSiLU,FusedSwiglu}`) and K-L.6 (`bench/tritonbench_g/*`)
Triton counterpart on one visible H800 (`sm_90`) in the pinned `triton` (`3.5.1`)
environment.

Because `documents/GpuExchangeProtocol.md` section 9 separates the `triton` and
`tilelang` Python environments, cross-front-end Triton <-> TileLang agreement is
collected across these two paired Protocol 1 batches and judged offline by `judge.py`.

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
BATCH_ID = "tilelang-examples-triton-001"
PAIRED_TILELANG_BATCH_ID = "tilelang-examples-001"
ENTRY_PREFIX = f"experiments/interp_gpu/batches/{BATCH_ID}/runner.py"


def _load_cases():
    path = HERE.parent / PAIRED_TILELANG_BATCH_ID / "cases.py"
    spec = importlib.util.spec_from_file_location("tilelang_examples_wave1_cases", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


CASES = _load_cases()
PAIRED_CASE_BY_ID = {spec["id"]: spec for spec in CASES.TRITON_PAIRED_CASES}


def expected_launch(spec: dict) -> dict:
    """Return the exact pinned `launch` dictionary for a Triton counterpart case."""
    source_path = spec["triton_source"]
    if source_path is None:
        raise ValueError(f"case {spec['id']!r} has no Triton counterpart")
    launch = {
        "case_id": spec["id"],
        "wave_group": spec["wave_group"],
        "family": spec["family"],
        "op": spec["op"],
        "control_kind": spec["control_kind"],
        "source_path": source_path,
        "source_sha256": CASES.SOURCE_PINS[source_path],
        **spec["params"],
    }
    if spec["op"] in ("fused_swiglu", "unfused_swiglu"):
        launch["compile_options"] = {"enable_fp_fusion": False}
    return launch


def build_batch() -> dict:
    """Return the complete Protocol 1 `batch.json` dictionary for `tilelang-examples-triton-001`."""
    tests = []
    sha_cache = {}
    for spec in CASES.TRITON_PAIRED_CASES:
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
        "supersedes": None,
        "requires": {
            "sm": 90,
            "gpus": 1,
            "nodes": 1,
            "env": "triton",
        },
        "timeout_s": 600,
        "notes": [
            "Issue #235 Wave 1: Triton 3.5.1 counterpart batch paired byte-for-byte on inputs with tilelang-examples-001 across all 28 landed K-L.2 (#229) and K-L.6 (#233) Triton/TileLang pairs.",
            "Protocol 1 environments separate Triton (3.5.1) and TileLang (35850c0); judge.py scores single-bundle Triton outputs and cross-front-end TileLang-vs-Triton agreement offline across both bundles.",
            "FusedSiLU uses FP32 inputs and intermediates on both sides to match the admitted TileLang dtype subset (T.float64 is outside K-L.2).",
            "Wave 2 (K-L.3 #230, K-L.4 #231, K-L.5 #232) follows in separate batches after those PRs land on main.",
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
    mod_name = "k_l_triton_" + path.stem
    spec = importlib.util.spec_from_file_location(mod_name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = module
    spec.loader.exec_module(module)
    return module


def execute_case(spec: dict, inputs: dict, outputs: dict, root: Path = ROOT) -> None:
    """Execute one Wave-1 Triton counterpart against its pinned repo source."""
    import torch

    op = spec["op"]
    params = spec["params"]
    source_path = spec["triton_source"]
    source_sha256 = CASES.SOURCE_PINS[source_path]
    mod = _load_pinned_triton_module(source_path, source_sha256, root=root)

    if op in ("vector_add", "vector_add_tiled"):
        x, y, out = inputs["x"], inputs["y"], outputs["out"]
        n, block = params["n"], params["block"]
        if n % block != 0:
            raise ValueError("VectorAdd requires block dividing n")
        mod.add_kernel[(n // block,)](x, y, out, BLOCK_SIZE=block)
        return

    if op in ("vector_add_commuted", "vector_add_tiled_commuted"):
        x, y, out = inputs["x"], inputs["y"], outputs["out"]
        n, block = params["n"], params["block"]
        if n % block != 0:
            raise ValueError("VectorAdd requires block dividing n")
        mod.add_commuted_kernel[(n // block,)](x, y, out, BLOCK_SIZE=block)
        return

    if op == "fused_silu":
        x, gate, residual, out = inputs["x"], inputs["gate"], inputs["residual"], outputs["out"]
        n, block = params["n"], params["block"]
        if n % block != 0:
            raise ValueError("FusedSiLU requires block dividing n")
        mod.fused_silu[(n // block,)](x, gate, residual, out, blockSize=block)
        return

    if op == "unfused_silu":
        x, gate, residual, out = inputs["x"], inputs["gate"], inputs["residual"], outputs["out"]
        n, block = params["n"], params["block"]
        if n % block != 0:
            raise ValueError("FusedSiLU requires block dividing n")
        grid = (n // block,)
        z_buf = torch.empty((n,), dtype=torch.float32, device=x.device)
        silu_buf = torch.empty((n,), dtype=torch.float32, device=x.device)
        mod.silu_gate[grid](x, gate, z_buf, blockSize=block)
        mod.silu_activation[grid](z_buf, silu_buf, blockSize=block)
        mod.silu_residual[grid](silu_buf, residual, out, blockSize=block)
        return

    if op == "fused_swiglu":
        x, y, out = inputs["x"], inputs["y"], outputs["out"]
        n, block = params["n"], params["block"]
        grid = ((n + block - 1) // block,)
        mod.swiglu_fused[grid](x, y, out, ncols=n, BLOCK_N=block, enable_fp_fusion=False)
        return

    if op == "unfused_swiglu":
        x, y, out = inputs["x"], inputs["y"], outputs["out"]
        n, block = params["n"], params["block"]
        grid = ((n + block - 1) // block,)
        s_buf = torch.empty((n,), dtype=torch.bfloat16, device=x.device)
        mod.silu_step[grid](x, s_buf, ncols=n, BLOCK_N=block, enable_fp_fusion=False)
        mod.mul_step[grid](s_buf, y, out, ncols=n, BLOCK_N=block, enable_fp_fusion=False)
        return

    if op == "family_vector_addition":
        outputs["out"].copy_(mod.add(inputs["x"], inputs["y"]))
        return

    if op == "family_matrix_transpose":
        x, out = inputs["x"], outputs["out"]
        m, d = params["m"], params["d"]
        mod.kernel[(1,)](x, out, *x.stride(), *out.stride(), m, d)
        return

    if op == "family_matmul_triton1":
        outputs["out"].copy_(mod.matmul(inputs["x"], inputs["y"]))
        return

    if op == "family_softmax_triton3":
        mask = inputs["mask"] if params["masked"] else None
        outputs["out"].copy_(mod.softmax(inputs["x"], mask=mask))
        return

    if op == "family_attention_fwd_triton2":
        outputs["out"].copy_(
            mod.forward(inputs["q"], inputs["k"], inputs["v"], inputs["qs"], inputs["ks"])
        )
        return

    if op == "family_rotary_transform":
        x = inputs["x"]
        cos = inputs["cos"]
        sin = inputs["sin"]
        varlen = params["varlen"]
        per_batch = params["per_batch"]
        cu_seqlens = (
            torch.tensor(params["cu_seqlens"], dtype=getattr(torch, params["cu_dtype"]), device=x.device)
            if varlen
            else None
        )
        seqlen_offsets = inputs["offsets"] if per_batch else params["shift"]
        res = mod.apply_rotary(
            x,
            cos,
            sin,
            seqlen_offsets=seqlen_offsets,
            cu_seqlens=cu_seqlens,
            max_seqlen=params["max_seqlen"],
            interleaved=params["interleaved"],
            inplace=False,
            conjugate=params["conjugate"],
        )
        outputs["out"].copy_(res)
        return

    raise ValueError(f"unsupported Triton op {op!r}")


def run(inputs: dict, outputs: dict, launch: dict) -> None:
    """`gpurun` entry point for `tilelang-examples-triton-001`."""
    spec = _validate_launch(launch)
    execute_case(spec, inputs, outputs)


def reference(inputs: dict, outputs: dict, launch: dict) -> None:
    """`gpurun` Torch reference entry point for `tilelang-examples-triton-001`."""
    spec = _validate_launch(launch)
    CASES.torch_reference(inputs, outputs, spec)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate or verify batch.json for tilelang-examples-triton-001."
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
