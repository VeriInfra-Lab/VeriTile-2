"""Protocol 1 GPU compare batch generator and TileLang harness for `tilelang-l71-fused-layernorm-002` (#2585, #2710)."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
FAMILY = "fused_layernorm"
BATCH_ID = "tilelang-l71-fused-layernorm-002"
SUPERSEDES = "tilelang-l71-fused-layernorm-001"
ENTRY_PREFIX = f"experiments/interp_gpu/batches/{BATCH_ID}/runner.py"
SOURCE_REL_PATH = f"experiments/interp_gpu/batches/{BATCH_ID}/kernels.py"


def _load_common():
    path = HERE.parent / "tilelang-examples-l71-triton-001" / "tilelang_common.py"
    spec = importlib.util.spec_from_file_location("tilelang_examples_l71_common", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


COMMON = _load_common()
CASES = COMMON.CASES
COMPILE_ERROR_TAG = COMMON.COMPILE_ERROR_TAG
TileLangCompileError = COMMON.TileLangCompileError

# Exact pinned SHA-256 digest of `experiments/interp_gpu/batches/tilelang-l71-fused-layernorm-002/kernels.py`.
SOURCE_SHA256 = hashlib.sha256((HERE / "kernels.py").read_bytes()).hexdigest()


def verify_pinned_source(expected_sha256: str | None = None, root: Path = ROOT) -> Path:
    """Verify the `-002` TileLang FusedLayerNorm source digest on disk before loading."""
    if expected_sha256 is not None and expected_sha256 != SOURCE_SHA256:
        raise ValueError(
            f"source_sha256 mismatch for {SOURCE_REL_PATH}: {expected_sha256} != {SOURCE_SHA256}"
        )
    path = (root / SOURCE_REL_PATH).resolve()
    if not path.is_relative_to(root.resolve()) or not path.is_file():
        raise ValueError(f"pinned source missing or outside repository: {SOURCE_REL_PATH}")
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != SOURCE_SHA256:
        raise ValueError(f"source digest drift for {SOURCE_REL_PATH}: {actual} != {SOURCE_SHA256}")
    return path


def expected_launch(spec: dict) -> dict:
    """Return the exact pinned `launch` dictionary for a `tilelang-l71-fused-layernorm-002` case."""
    return {
        "case_id": spec["id"],
        "family": spec["family"],
        "op": spec["op"],
        "control_kind": spec["control_kind"],
        "source_path": SOURCE_REL_PATH,
        "source_sha256": SOURCE_SHA256,
        "compile_options": {"tl.enable_fast_math": False},
        **spec["params"],
    }


def _batch_notes() -> list[str]:
    return [
        (
            f"Issue #2585 / #2710 (List 71 10.3a): per-source TileLang compare batch `{BATCH_ID}` "
            f"for `FusedLayerNorm` on one H800 with TileLang 35850c0, superseding `{SUPERSEDES}`."
        ),
        (
            f"In `{SUPERSEDES}` (#2710), all 5 cases were compile_error because pinned TileLang "
            "(35850c06875bcc84751417982bf7b4d662bafdbc) eager IR generation rejects "
            "`(var + Eps[0]) ** 0.5` with TypeError ('Add' and 'float'). "
            f"`{SOURCE_REL_PATH}` replaces that single expression in all 3 kernels "
            "(`two_pass_layernorm`, `fused_layernorm`, `layernorm_no_beta`) with "
            "`rstd = T.rsqrt(var + Eps[0])` (`tilelang/language/tir/ir.py:251`, re-exported via "
            "`tilelang/language/common.py:18`, matching `examples/norm/layernorm.py:45`)."
        ),
        (
            "Source departure disclosure: `bench/tilelang/examples/fused_layernorm/kernels.py` is a "
            "project-authored TileLang counterpart to Triton `bench/examples/FusedLayerNorm/FusedLayerNorm.py` "
            "(not a pinned upstream TileLang example). This `-002` batch departs from that Lean-verified "
            "project source solely at `1.0 / ((var + Eps[0]) ** 0.5)` -> `T.rsqrt(var + Eps[0])`; "
            "the FusedLayerNorm cell must state this departure because the Lean proofs in "
            "`bench/tilelang/examples/fused_layernorm/{Kernels,Correct,Check}.lean` remain tied to `** 0.5`."
        ),
        (
            "All 5 case IDs, inputs (byte-identical SHA-256 digests), outputs, sentinels, Torch references, "
            "negative control (`fused_layernorm/layernorm_no_beta/normal`), and `TL_ENABLE_FAST_MATH: False` "
            f"are unchanged from `{SUPERSEDES}` and paired with `{CASES.TRITON_BATCH_ID}`."
        ),
    ]


def build_batch() -> dict:
    """Return the complete Protocol 1 `batch.json` dictionary for `tilelang-l71-fused-layernorm-002`."""
    tests = []
    sha_cache = {}
    for spec in CASES.CASES_BY_FAMILY[FAMILY]:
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
        "supersedes": SUPERSEDES,
        "requires": {
            "sm": 90,
            "gpus": 1,
            "nodes": 1,
            "env": "tilelang",
        },
        "timeout_s": 600,
        "notes": _batch_notes(),
        "tests": tests,
    }


def validate_launch(launch: dict) -> dict:
    case_id = launch.get("case_id")
    if case_id not in CASES.CASE_BY_ID:
        raise ValueError(f"unknown case_id {case_id!r}")
    spec = CASES.CASE_BY_ID[case_id]
    if spec["family"] != FAMILY:
        raise ValueError(f"case {case_id!r} does not belong to family {FAMILY!r}")
    if launch != expected_launch(spec):
        raise ValueError(f"launch parameters drift for case {case_id!r}")
    return spec


def _load_kernels_module(root: Path = ROOT):
    path = verify_pinned_source(SOURCE_SHA256, root=root)
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    mod_name = "l71_tilelang_fused_layernorm_002_kernels"
    spec = importlib.util.spec_from_file_location(mod_name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = module
    spec.loader.exec_module(module)
    return module


def run(inputs: dict, outputs: dict, launch: dict) -> None:
    """`gpurun` entry point for `tilelang-l71-fused-layernorm-002`."""
    spec = validate_launch(launch)
    op = spec["op"]
    if op not in ("two_pass_layernorm", "fused_layernorm", "layernorm_no_beta"):
        raise ValueError(f"unsupported TileLang op {op!r}")

    import torch

    mod = _load_kernels_module(root=ROOT)
    params = spec["params"]
    x = inputs["x"]
    gamma = inputs["gamma"]
    beta = inputs["beta"]
    m, n, s = params["m"], params["n"], params["s"]
    eps_t = torch.tensor([params["eps"]], dtype=torch.float32, device=x.device)
    jit_fn = getattr(mod, op)
    try:
        kernel = jit_fn.compile(x, gamma, beta, eps_t, m, n, s)
    except Exception as exc:
        raise TileLangCompileError(f"TileLang compile/lowering failed for {spec['id']}") from exc
    res = kernel(x, gamma, beta, eps_t)
    outputs["out"].copy_(res[:, :n])


def reference(inputs: dict, outputs: dict, launch: dict) -> None:
    """`gpurun` Torch reference entry point for `tilelang-l71-fused-layernorm-002`."""
    spec = validate_launch(launch)
    CASES.torch_reference(inputs, outputs, spec)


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
