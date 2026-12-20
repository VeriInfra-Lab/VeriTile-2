"""Protocol 1 GPU compare batch generator and TileLang harness for Issue #235 Wave 1.

Covers every landed K-L.2 (`bench/tilelang/examples/elementwise/kernels.py`, #229) and
K-L.6 (`bench/tilelang/examples/families/kernels.py`, #233) TileLang kernel on one
visible H800 (`sm_90`) in the pinned `tilelang` environment (`35850c0`).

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
BATCH_ID = "tilelang-examples-001"
ENTRY_PREFIX = f"experiments/interp_gpu/batches/{BATCH_ID}/runner.py"
COMPILE_ERROR_TAG = "TileLangCompileError: TileLang compile/lowering failed"


def _load_cases():
    path = HERE / "cases.py"
    spec = importlib.util.spec_from_file_location("tilelang_examples_wave1_cases", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


CASES = _load_cases()


class TileLangCompileError(Exception):
    """Exception tagged so `gpurun.child_main` maps it to `COMPILE_ERROR_EXIT` (3)."""


def expected_launch(spec: dict) -> dict:
    """Return the exact pinned `launch` dictionary for a TileLang compare case."""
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
    if source_path == CASES.FAM_TL and spec["op"] == "family_vector_addition":
        launch["reused_source_path"] = CASES.ELEM_TL
        launch["reused_source_sha256"] = CASES.SOURCE_PINS[CASES.ELEM_TL]
    return launch


def build_batch() -> dict:
    """Return the complete Protocol 1 `batch.json` dictionary for `tilelang-examples-001`."""
    tests = []
    sha_cache = {}
    for spec in CASES.WAVE1_CASES:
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
            "Issue #235 Wave 1: TileLang compare batch for all landed K-L.2 (#229) element-wise kernels and K-L.6 (#233) family representatives on one H800 with TileLang 35850c0.",
            "Every TileLang kernel disables fast math (TL_ENABLE_FAST_MATH: False). Compile rejections are tagged with TileLangCompileError and must not stop the batch.",
            "Cross-front-end Triton <-> TileLang agreement is paired offline with tilelang-examples-triton-001 on byte-identical inputs because Protocol 1 environments separate Triton and TileLang.",
            "Wave 2 (K-L.3 #230, K-L.4 #231, K-L.5 #232) follows in separate batches after those PRs land on main.",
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


def _load_tilelang_language():
    if str(SCRIPTS) not in sys.path:
        sys.path.insert(0, str(SCRIPTS))
    from gpurun.run import import_installed_module

    return import_installed_module("tilelang.language")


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
    """Compile and execute one Wave-1 TileLang case against its pinned repo source."""
    import torch

    op = spec["op"]
    params = spec["params"]
    source_path = spec["tilelang_source"]
    source_sha256 = CASES.SOURCE_PINS[source_path]

    # Verify every pinned TileLang module before execution.
    if source_path == CASES.ELEM_TL:
        elem_mod = _load_pinned_module(CASES.ELEM_TL, source_sha256, "k_l_tilelang_elementwise", root=root)
        fam_mod = None
    else:
        elem_mod = _load_pinned_module(
            CASES.ELEM_TL,
            CASES.SOURCE_PINS[CASES.ELEM_TL],
            "bench.tilelang.examples.elementwise.kernels",
            root=root,
        )
        fam_mod = _load_pinned_module(CASES.FAM_TL, source_sha256, "k_l_tilelang_families", root=root)

    if op == "vector_add":
        x, y = inputs["x"], inputs["y"]
        n = params["n"]
        kernel = _compile_eager(elem_mod.vector_add, x, y, n, label=spec["id"])
        outputs["out"].copy_(kernel(x, y))
        return

    if op == "vector_add_commuted":
        x, y = inputs["x"], inputs["y"]
        n = params["n"]
        kernel = _compile_eager(elem_mod.vector_add_commuted, x, y, n, label=spec["id"])
        outputs["out"].copy_(kernel(x, y))
        return

    if op == "vector_add_tiled":
        x, y = inputs["x"], inputs["y"]
        n, block = params["n"], params["block"]
        kernel = _compile_eager(elem_mod.vector_add_tiled, x, y, n, block, label=spec["id"])
        outputs["out"].copy_(kernel(x, y))
        return

    if op == "vector_add_tiled_commuted":
        x, y = inputs["x"], inputs["y"]
        n, block = params["n"], params["block"]
        kernel = _compile_eager(elem_mod.vector_add_tiled_commuted, x, y, n, block, label=spec["id"])
        outputs["out"].copy_(kernel(x, y))
        return

    if op == "vector_sub":
        x, y = inputs["x"], inputs["y"]
        n = params["n"]
        kernel = _compile_eager(elem_mod.vector_sub, x, y, n, label=spec["id"])
        outputs["out"].copy_(kernel(x, y))
        return

    if op == "fused_silu":
        x, gate, residual = inputs["x"], inputs["gate"], inputs["residual"]
        n = params["n"]
        consts = torch.tensor([CASES.LOG2_E], dtype=torch.float32, device=x.device)
        kernel = _compile_eager(elem_mod.fused_silu, x, gate, residual, consts, n, label=spec["id"])
        outputs["out"].copy_(kernel(x, gate, residual, consts))
        return

    if op == "unfused_silu":
        x, gate, residual = inputs["x"], inputs["gate"], inputs["residual"]
        n = params["n"]
        consts = torch.tensor([CASES.LOG2_E], dtype=torch.float32, device=x.device)
        k_gate = _compile_eager(elem_mod.silu_gate, x, gate, n, label=f"{spec['id']}:silu_gate")
        z = k_gate(x, gate)
        k_act = _compile_eager(elem_mod.silu_activation, z, consts, n, label=f"{spec['id']}:silu_activation")
        silu = k_act(z, consts)
        k_res = _compile_eager(elem_mod.silu_residual, silu, residual, n, label=f"{spec['id']}:silu_residual")
        outputs["out"].copy_(k_res(silu, residual))
        return

    if op == "fused_silu_no_residual":
        x, gate, residual = inputs["x"], inputs["gate"], inputs["residual"]
        n = params["n"]
        consts = torch.tensor([CASES.LOG2_E], dtype=torch.float32, device=x.device)
        kernel = _compile_eager(elem_mod.fused_silu_no_residual, x, gate, residual, consts, n, label=spec["id"])
        outputs["out"].copy_(kernel(x, gate, residual, consts))
        return

    if op == "fused_swiglu":
        x, y = inputs["x"], inputs["y"]
        m, n = params["m"], params["n"]
        consts = torch.tensor([CASES.LOG2_E], dtype=torch.float32, device=x.device)
        kernel = _compile_eager(elem_mod.fused_swiglu, x, y, consts, m, n, label=spec["id"])
        res = kernel(x, y, consts)
        outputs["out"].copy_(res[:n])
        return

    if op == "unfused_swiglu":
        x, y = inputs["x"], inputs["y"]
        m, n = params["m"], params["n"]
        consts = torch.tensor([CASES.LOG2_E], dtype=torch.float32, device=x.device)
        k_silu = _compile_eager(elem_mod.swiglu_silu_step, x, consts, m, n, label=f"{spec['id']}:silu_step")
        s_buf = k_silu(x, consts)
        k_mul = _compile_eager(elem_mod.swiglu_mul_step, s_buf, y, m, n, label=f"{spec['id']}:mul_step")
        res = k_mul(s_buf, y)
        outputs["out"].copy_(res[:n])
        return

    if op == "fused_swiglu_unmasked":
        x, y = inputs["x"], inputs["y"]
        m, n = params["m"], params["n"]
        consts = torch.tensor([CASES.LOG2_E], dtype=torch.float32, device=x.device)
        kernel = _compile_eager(elem_mod.fused_swiglu_unmasked, x, y, consts, m, n, label=spec["id"])
        outputs["out"].copy_(kernel(x, y, consts))
        return

    if op == "family_vector_addition":
        x, y, out = inputs["x"], inputs["y"], outputs["out"]
        n = params["n"]
        if x.numel() != n or y.numel() != n or out.numel() != n:
            raise ValueError("vector_addition tensor length mismatch")
        for base, width in fam_mod.add_windows(n):
            window = slice(base, base + width)
            x_win = x[window].contiguous()
            y_win = y[window].contiguous()
            kernel = _compile_eager(
                elem_mod.vector_add_tiled,
                x_win,
                y_win,
                width,
                width,
                label=f"{spec['id']}:window[{base}:{base + width}]",
            )
            out[window].copy_(kernel(x_win, y_win))
        return

    if op == "family_matrix_transpose":
        x = inputs["x"]
        m, d = params["m"], params["d"]
        kernel = _compile_eager(fam_mod.transpose, x, m, d, label=spec["id"])
        outputs["out"].copy_(kernel(x))
        return

    if op == "family_matmul_triton1":
        x_flat = inputs["x"].reshape(-1).contiguous()
        y_flat = inputs["y"].reshape(-1).contiguous()
        m, n, k = params["m"], params["n"], params["k"]
        kernel = _compile_eager(
            fam_mod.product,
            x_flat,
            y_flat,
            m,
            n,
            k,
            k,
            1,
            n,
            1,
            n,
            1,
            m * k,
            k * n,
            m * n,
            label=spec["id"],
        )
        outputs["out"].copy_(kernel(x_flat, y_flat).reshape(m, n))
        return

    if op == "family_softmax_triton3":
        x = inputs["x"]
        rows, n, masked = params["rows"], params["n"], params["masked"]
        mask = inputs["mask"] if masked else x
        log2e = torch.tensor([CASES.LOG2_E], dtype=torch.float32, device=x.device)
        kernel = _compile_eager(fam_mod.row_softmax, x, mask, log2e, rows, n, masked, label=spec["id"])
        outputs["out"].copy_(kernel(x, mask, log2e))
        return

    if op == "family_attention_fwd_triton2":
        z, h, n, d = params["z"], params["h"], params["n"], params["d"]
        bh = z * h
        q = inputs["q"].reshape(bh, n, d).contiguous()
        k = inputs["k"].reshape(bh, n, d).contiguous()
        v = inputs["v"].reshape(bh, n, d).contiguous()
        qs = inputs["qs"].reshape(bh, (n + 127) // 128).contiguous()
        ks = inputs["ks"].reshape(bh, (n + 63) // 64).contiguous()
        kernel = _compile_eager(fam_mod.attention, q, k, v, qs, ks, bh, n, label=spec["id"])
        outputs["out"].copy_(kernel(q, k, v, qs, ks).reshape(z, h, n, d))
        return

    if op == "family_rotary_transform":
        T = _load_tilelang_language()
        batch = params["batch"]
        tokens = params["tokens"]
        heads = params["heads"]
        d = params["d"]
        half = params["half"]
        rows = params["rows"]
        fixed = params["fixed"]
        shift = params["shift"]
        varlen = params["varlen"]
        per_batch = params["per_batch"]
        interleaved = params["interleaved"]
        conjugate = params["conjugate"]
        cu_dtype = params["cu_dtype"]
        offset_dtype = params["offset_dtype"]

        x = inputs["x"]
        cos = inputs["cos"]
        sin = inputs["sin"]
        x_3d = x if varlen else x.reshape(tokens, heads, d)
        out_3d = outputs["out"] if varlen else outputs["out"].reshape(tokens, heads, d)

        # Preserve unrotated suffix columns before dispatch, matching the C2 host contract.
        if 2 * half < d:
            out_3d[..., 2 * half :].copy_(x_3d[..., 2 * half :])

        torch_cu_dtype = getattr(torch, cu_dtype)
        torch_off_dtype = getattr(torch, offset_dtype)
        starts = (
            torch.tensor(params["cu_seqlens"], dtype=torch_cu_dtype, device=x.device)
            if varlen
            else torch.zeros((batch + 1,), dtype=torch_cu_dtype, device=x.device)
        )
        offsets = (
            inputs["offsets"]
            if per_batch
            else torch.zeros((batch,), dtype=torch_off_dtype, device=x.device)
        )
        try:
            kernel = fam_mod.rotary(
                batch,
                tokens,
                heads,
                d,
                half,
                rows,
                fixed,
                shift,
                varlen,
                per_batch,
                interleaved,
                conjugate,
                getattr(T, cu_dtype),
                getattr(T, offset_dtype),
            )
        except Exception as exc:
            raise TileLangCompileError(f"TileLang compile/lowering failed for {spec['id']}") from exc
        kernel(x_3d, cos, sin, starts, offsets, out_3d)
        return

    raise ValueError(f"unsupported TileLang op {op!r}")


def run(inputs: dict, outputs: dict, launch: dict) -> None:
    """`gpurun` entry point for `tilelang-examples-001`."""
    spec = _validate_launch(launch)
    execute_case(spec, inputs, outputs)


def reference(inputs: dict, outputs: dict, launch: dict) -> None:
    """`gpurun` Torch reference entry point for `tilelang-examples-001`."""
    spec = _validate_launch(launch)
    CASES.torch_reference(inputs, outputs, spec)


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate or verify batch.json for tilelang-examples-001.")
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
