"""Protocol 1 GPU compare batch generator and TileLang harness for `tilelang-t04-k9-dequant-001` (#2587 Part 3B).

Project-authored single-GPU TileLang port of Tutorial 04 K9 (`_dequant_kernel`,
`bench/dist/tutorials/T04/04-deepseek-infer-all2all.py` lines 375-408).
No top-level `torch`, `triton`, or `tilelang` imports so CPU-only unit tests
and manifest checks run with stdlib Python 3 alone.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

BATCH_ID = "tilelang-t04-k9-dequant-001"
ENTRY_PREFIX = f"experiments/interp_gpu/batches/{BATCH_ID}/runner.py"
TILELANG_PIN = "35850c06875bcc84751417982bf7b4d662bafdbc"
SOURCE_REL = "bench/tilelang/tutorials/T04_local/k9_dequant.py"
SOURCE_SHA256 = "333d5475cdee4e962d2352dcb8ff7cd77b50441be148a8d3009d919502a0f1ad"
COMPILE_ERROR_TAG = "TileLangCompileError: TileLang compile/lowering failed"
BF16_SENTINEL = "0x7fcd"
T04_FP8_GROUP_SCALES = (0.125, 0.25, 0.5, 1.0)
T04_FP8_MAX_VAL = 448.0
T04_FP8_RANK = 0


class TileLangCompileError(Exception):
    """Exception tagged so `gpurun.child_main` maps it to `COMPILE_ERROR_EXIT` (3)."""


CASE_SPECS = (
    {
        "id": "k9_dequant/dequant_kernel/normal",
        "op": "dequant_kernel",
        "control_kind": "positive",
        "params": {"m": 16, "n": 256, "num_groups": 2, "fp8_gsize": 128},
        "inputs": (
            {"name": "input", "dtype": "fp32", "shape": [16, 256], "gen": {"class": "normal", "seed": 258721}},
            {"name": "scales", "dtype": "fp32", "shape": [16, 2], "gen": {"class": "normal", "seed": 258722}},
        ),
        "outputs": (
            {"name": "out", "dtype": "bf16", "shape": [16, 256], "sentinel": BF16_SENTINEL},
        ),
    },
    {
        "id": "k9_dequant/dequant_kernel/multi_group",
        "op": "dequant_kernel",
        "control_kind": "positive",
        "params": {"m": 8, "n": 512, "num_groups": 4, "fp8_gsize": 128},
        "inputs": (
            {"name": "input", "dtype": "fp32", "shape": [8, 512], "gen": {"class": "boundary", "seed": 258723}},
            {"name": "scales", "dtype": "fp32", "shape": [8, 4], "gen": {"class": "boundary", "seed": 258724}},
        ),
        "outputs": (
            {"name": "out", "dtype": "bf16", "shape": [8, 512], "sentinel": BF16_SENTINEL},
        ),
    },
    {
        "id": "k9_dequant/dequant_kernel/t04_fp8_matched",
        "op": "dequant_kernel",
        "control_kind": "positive",
        "t04_fp8_matched": True,
        "params": {"m": 8, "n": 512, "num_groups": 4, "fp8_gsize": 128},
        "inputs": (
            {
                "name": "token_codes",
                "dtype": "int8",
                "shape": [2, 8, 512],
                "gen": {"class": "normal", "seed": 4801, "low": 1, "high": 15},
            },
        ),
        "outputs": (
            {"name": "out", "dtype": "bf16", "shape": [8, 512], "sentinel": BF16_SENTINEL},
        ),
    },
    {
        "id": "k9_dequant/dequant_neg_wrong_group/normal",
        "op": "dequant_neg_wrong_group",
        "control_kind": "negative",
        "must_disagree_outputs": ("out",),
        "params": {"m": 16, "n": 256, "num_groups": 2, "fp8_gsize": 128},
        "inputs": (
            {"name": "input", "dtype": "fp32", "shape": [16, 256], "gen": {"class": "normal", "seed": 258721}},
            {"name": "scales", "dtype": "fp32", "shape": [16, 2], "gen": {"class": "normal", "seed": 258722}},
        ),
        "outputs": (
            {"name": "out", "dtype": "bf16", "shape": [16, 256], "sentinel": BF16_SENTINEL},
        ),
    },
    {
        "id": "k9_dequant/dequant_neg_no_scale/normal",
        "op": "dequant_neg_no_scale",
        "control_kind": "negative",
        "must_disagree_outputs": ("out",),
        "params": {"m": 16, "n": 256, "num_groups": 2, "fp8_gsize": 128},
        "inputs": (
            {"name": "input", "dtype": "fp32", "shape": [16, 256], "gen": {"class": "normal", "seed": 258721}},
            {"name": "scales", "dtype": "fp32", "shape": [16, 2], "gen": {"class": "normal", "seed": 258722}},
        ),
        "outputs": (
            {"name": "out", "dtype": "bf16", "shape": [16, 256], "sentinel": BF16_SENTINEL},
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
            "Issue #2587 Part 3B: project-authored single-GPU TileLang port of T04 K9 (`_dequant_kernel`, `04-deepseek-infer-all2all.py:375-408`); no upstream TileLang counterpart exists at 35850c0.",
            "Scope boundary: FP8 (`float8_e4m3fn`) is outside the six admitted TileLang DSL tensor dtypes and `scripts/interp/gen_inputs.py`; `input` carries unpacked FP32 values (`group.to(tl.float32)`), `scales` is FP32, and `out` is BF16 (matching T04:401). Proofs hold in exact reals (`ℝ`) with abstract store rounding (`RoundingModel`); no IEEE-754/BF16 rounding bound claim.",
            "Every TileLang kernel disables fast math (TL_ENABLE_FAST_MATH: False). Compile rejections are tagged with TileLangCompileError and must not stop the batch.",
            "Mirrors repaired Tutorial 04 (`04-deepseek-infer-all2all-fixed.py:379-412`, textually identical to `04-deepseek-infer-all2all.py:375-408`) in the divisible regime `N % FP8_GSIZE == 0` (`NUM_GROUPS == N // FP8_GSIZE`); partial tails when `N % FP8_GSIZE != 0` differ from the tutorial's `val * 0` mask.",
            "Rule 10.6 matched-geometry case `k9_dequant/dequant_kernel/t04_fp8_matched` reuses `t04-fp8-001` `t04_fp8/fixed/normal`'s exact `token_codes` input (`int8 [2, 8, 512]`, `seed=4801`, `low=1`, `high=15`) at `M=8, N=512, NUM_GROUPS=4, FP8_GSIZE=128`, checking bit-identical BF16 agreement against `t04-fp8-001`'s offline exact FP8 model.",
            "Two deterministic negative controls (`dequant_neg_wrong_group` and `dequant_neg_no_scale`) emit the positive-spec Torch reference so the judge verifies both expected disagreement and mutated-kernel fidelity.",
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
    spec = importlib.util.spec_from_file_location("t04_local_k9_dequant", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["t04_local_k9_dequant"] = module
    spec.loader.exec_module(module)
    return module


def _compile_eager(jit_fn, *args, label: str):
    try:
        return jit_fn.compile(*args)
    except Exception as exc:
        raise TileLangCompileError(f"{COMPILE_ERROR_TAG} for {label}") from exc


def _t04_fp8_rank0_unpacked_lists(codes_rank0_flat, m: int, n: int, num_groups: int, fp8_gsize: int):
    """Pure-Python unpacked FP8 input `[m, n]` and scales `[m, num_groups]` matching `t04-fp8-001` rank 0."""
    inp_flat = []
    scales_flat = []
    r = T04_FP8_RANK
    for t in range(m):
        row_base = t * n
        for grp in range(num_groups):
            scale = T04_FP8_GROUP_SCALES[(r + t + grp) % len(T04_FP8_GROUP_SCALES)]
            scales_flat.append(scale)
            anchor_sign = -1.0 if (r + t + grp) % 2 else 1.0
            inp_flat.append(anchor_sign * T04_FP8_MAX_VAL)
            col_base = grp * fp8_gsize
            for k in range(1, fp8_gsize):
                col = col_base + k
                code = int(codes_rank0_flat[row_base + col])
                elem_sign = -1.0 if (r + t + col) % 2 else 1.0
                inp_flat.append(elem_sign * float(code))
    return inp_flat, scales_flat


def _resolve_inputs_torch(inputs: dict, spec: dict):
    """Return `(inp_fp32, scales_fp32)` for standard or `t04_fp8_matched` cases."""
    import torch

    p = spec["params"]
    if not spec.get("t04_fp8_matched"):
        return inputs["input"], inputs["scales"]
    token_codes = inputs["token_codes"]
    m, n, num_groups, fp8_gsize = p["m"], p["n"], p["num_groups"], p["fp8_gsize"]
    if hasattr(token_codes, "detach"):
        device = token_codes.device
        rank0 = token_codes[T04_FP8_RANK].to(torch.int64)
        row_ids = torch.arange(m, dtype=torch.int64, device=device)
        col_ids = torch.arange(n, dtype=torch.int64, device=device)
        grp_ids = torch.arange(num_groups, dtype=torch.int64, device=device)
        scale_table = torch.tensor(T04_FP8_GROUP_SCALES, dtype=torch.float32, device=device)
        scales = scale_table[(row_ids[:, None] + grp_ids[None, :] + T04_FP8_RANK) % len(T04_FP8_GROUP_SCALES)].contiguous()
        one = torch.tensor(1.0, dtype=torch.float32, device=device)
        neg_one = torch.tensor(-1.0, dtype=torch.float32, device=device)
        elem_sign = torch.where(((row_ids[:, None] + col_ids[None, :] + T04_FP8_RANK) % 2) == 1, neg_one, one)
        inp = (rank0.to(torch.float32) * elem_sign).contiguous()
        anchor_sign = torch.where(((row_ids[:, None] + grp_ids[None, :] + T04_FP8_RANK) % 2) == 1, neg_one, one)
        inp[:, ::fp8_gsize] = anchor_sign * T04_FP8_MAX_VAL
        return inp.contiguous(), scales
    # FakeTensor unit-test fallback (CPU pure-Python list tensor)
    codes_rank0 = token_codes.data[: m * n]
    inp_flat, scales_flat = _t04_fp8_rank0_unpacked_lists(codes_rank0, m, n, num_groups, fp8_gsize)
    cls = type(token_codes)
    return cls(inp_flat, (m, n), dtype=torch.float32), cls(scales_flat, (m, num_groups), dtype=torch.float32)


def t04_fp8_matched_expected_tensors(test: dict, spec: dict) -> dict:
    """Offline exact BF16 expectation for `t04_fp8_matched` matching `t04-fp8-001/judge.py` bit-for-bit."""
    from interp import compare as interp_compare, gen_inputs

    if not spec.get("t04_fp8_matched"):
        raise ValueError(f"not a t04_fp8_matched case: {spec['id']!r}")
    p = spec["params"]
    m, n, num_groups, fp8_gsize = p["m"], p["n"], p["num_groups"], p["fp8_gsize"]
    tc_spec = next(inp for inp in test["inputs"] if inp["name"] == "token_codes")
    tc_vals = list(interp_compare.decode(gen_inputs.generate(tc_spec["dtype"], tc_spec["shape"], tc_spec["gen"]))[0])
    inp_flat, scales_flat = _t04_fp8_rank0_unpacked_lists(tc_vals[: m * n], m, n, num_groups, fp8_gsize)
    out_flat = []
    for t in range(m):
        for col in range(n):
            out_flat.append(inp_flat[t * n + col] * scales_flat[t * num_groups + (col // fp8_gsize)])
    return {"out": pack_bf16((m, n), out_flat)}


def run(inputs: dict, outputs: dict, launch: dict) -> None:
    """`gpurun` entry point for `tilelang-t04-k9-dequant-001`."""
    spec = validate_launch(launch)
    mod = _load_pinned_source()
    p = spec["params"]
    inp, scales = _resolve_inputs_torch(inputs, spec)
    jit_fn = getattr(mod, spec["op"])
    kernel = _compile_eager(
        jit_fn,
        inp,
        scales,
        p["m"],
        p["n"],
        p["num_groups"],
        p["fp8_gsize"],
        label=spec["id"],
    )
    outputs["out"].copy_(kernel(inp, scales))


def reference(inputs: dict, outputs: dict, launch: dict) -> None:
    """`gpurun` Torch reference entry point computing positive block-scaled dequantization."""
    import torch

    spec = validate_launch(launch)
    p = spec["params"]
    inp_raw, scales_raw = _resolve_inputs_torch(inputs, spec)
    inp = inp_raw.to(torch.float32)
    scales = scales_raw.to(torch.float32)
    expanded = scales.repeat_interleave(p["fp8_gsize"], dim=1)
    outputs["out"].copy_((inp * expanded).to(torch.bfloat16))


def pack_bf16(shape: tuple[int, ...], flat_values) -> object:
    from interp import gen_inputs, tensorfile

    buf = bytearray()
    for val in flat_values:
        buf += gen_inputs.encode_float("bf16", float(val))
    return tensorfile.Tensor("bf16", shape, bytes(buf))


def negative_expected_tensors(test: dict, spec: dict) -> dict:
    """Deterministic expected BF16 output tensors for K9 negative controls."""
    from interp import compare as interp_compare, gen_inputs

    op = spec["op"]
    if op not in ("dequant_neg_wrong_group", "dequant_neg_no_scale"):
        raise ValueError(f"not a negative control op: {op!r}")
    p = spec["params"]
    m, n, num_groups = p["m"], p["n"], p["num_groups"]
    in_map = {
        inp["name"]: list(interp_compare.decode(gen_inputs.generate(inp["dtype"], inp["shape"], inp["gen"]))[0])
        for inp in test["inputs"]
    }
    inp_flat = in_map["input"]
    scales_flat = in_map["scales"]
    out_flat = []
    for r in range(m):
        s0 = scales_flat[r * num_groups]
        for c in range(n):
            val = inp_flat[r * n + c]
            out_flat.append(val * s0 if op == "dequant_neg_wrong_group" else val)
    return {"out": pack_bf16((m, n), out_flat)}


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
