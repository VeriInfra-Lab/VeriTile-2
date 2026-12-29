"""Protocol 1 GPU compare batch generator and TileLang harness for `tilelang-t04-k8-quant-001` (#2587).

Project-authored single-GPU TileLang port of repaired Tutorial 04 K8 (`_quant_kernel`,
`bench/dist/tutorials/T04/04-deepseek-infer-all2all-fixed.py` lines 339-376).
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

BATCH_ID = "tilelang-t04-k8-quant-001"
ENTRY_PREFIX = f"experiments/interp_gpu/batches/{BATCH_ID}/runner.py"
TILELANG_PIN = "35850c06875bcc84751417982bf7b4d662bafdbc"
SOURCE_REL = "bench/tilelang/tutorials/T04_local/k8_quant.py"
SOURCE_SHA256 = "27ac6b3c1f364f53c15b906c7eb4f95a9eda2b527b725f9d0f1f7ff1494f8f34"
COMPILE_ERROR_TAG = "TileLangCompileError: TileLang compile/lowering failed"
FP32_SENTINEL = "0x7fc0dead"
GUARD_CANARY_F32 = 999.0
GUARD_CANARY_BYTES = struct.pack("<f", GUARD_CANARY_F32)
ZERO_F32_BYTES = struct.pack("<f", 0.0)
FP8_MAX_VAL = 448.0
FP8_MAX_INV = 1.0 / FP8_MAX_VAL
T04_FP8_GROUP_SCALES = (0.125, 0.25, 0.5, 1.0)
T04_FP8_RANK = 0


class TileLangCompileError(Exception):
    """Exception tagged so `gpurun.child_main` maps it to `COMPILE_ERROR_EXIT` (3)."""


CASE_SPECS = (
    {
        "id": "k8_quant/quant_kernel/normal",
        "op": "quant_kernel",
        "control_kind": "positive",
        "params": {
            "m": 16,
            "n": 256,
            "num_groups": 2,
            "fp8_gsize": 128,
            "grid_m": 16,
            "scale_rows": 16,
        },
        "inputs": (
            {"name": "input", "dtype": "bf16", "shape": [16, 256], "gen": {"class": "normal", "seed": 258731}},
        ),
        "outputs": (
            {"name": "out", "dtype": "fp32", "shape": [16, 256], "sentinel": FP32_SENTINEL},
            {"name": "out_scale", "dtype": "fp32", "shape": [16, 2], "sentinel": FP32_SENTINEL},
        ),
    },
    {
        "id": "k8_quant/quant_kernel/oob_grid_m",
        "op": "quant_kernel",
        "control_kind": "positive",
        "guard_canary": GUARD_CANARY_F32,
        "params": {
            "m": 10,
            "n": 256,
            "num_groups": 2,
            "fp8_gsize": 128,
            "grid_m": 16,
            "scale_rows": 16,
        },
        "inputs": (
            {"name": "input", "dtype": "bf16", "shape": [10, 256], "gen": {"class": "boundary", "seed": 258732}},
        ),
        "outputs": (
            {"name": "out", "dtype": "fp32", "shape": [10, 256], "sentinel": FP32_SENTINEL},
            {"name": "out_scale", "dtype": "fp32", "shape": [16, 2], "sentinel": FP32_SENTINEL},
        ),
    },
    {
        "id": "k8_quant/quant_kernel/t04_fp8_matched",
        "op": "quant_kernel",
        "control_kind": "positive",
        "t04_fp8_matched": True,
        "params": {
            "m": 8,
            "n": 512,
            "num_groups": 4,
            "fp8_gsize": 128,
            "grid_m": 8,
            "scale_rows": 8,
        },
        "inputs": (
            {
                "name": "token_codes",
                "dtype": "int8",
                "shape": [2, 8, 512],
                "gen": {"class": "normal", "seed": 4801, "low": 1, "high": 15},
            },
        ),
        "outputs": (
            {"name": "out", "dtype": "fp32", "shape": [8, 512], "sentinel": FP32_SENTINEL},
            {"name": "out_scale", "dtype": "fp32", "shape": [8, 4], "sentinel": FP32_SENTINEL},
        ),
    },
    {
        "id": "k8_quant/quant_neg_drop_scale_row_guard/oob_grid_m",
        "op": "quant_neg_drop_scale_row_guard",
        "control_kind": "negative",
        "guard_canary": GUARD_CANARY_F32,
        "must_disagree_outputs": ("out_scale",),
        "must_agree_outputs": ("out",),
        "params": {
            "m": 10,
            "n": 256,
            "num_groups": 2,
            "fp8_gsize": 128,
            "grid_m": 16,
            "scale_rows": 16,
        },
        "inputs": (
            {"name": "input", "dtype": "bf16", "shape": [10, 256], "gen": {"class": "boundary", "seed": 258732}},
        ),
        "outputs": (
            {"name": "out", "dtype": "fp32", "shape": [10, 256], "sentinel": FP32_SENTINEL},
            {"name": "out_scale", "dtype": "fp32", "shape": [16, 2], "sentinel": FP32_SENTINEL},
        ),
    },
    {
        "id": "k8_quant/quant_neg_no_fp8_max_inv/normal",
        "op": "quant_neg_no_fp8_max_inv",
        "control_kind": "negative",
        "must_disagree_outputs": ("out", "out_scale"),
        "must_agree_outputs": (),
        "params": {
            "m": 16,
            "n": 256,
            "num_groups": 2,
            "fp8_gsize": 128,
            "grid_m": 16,
            "scale_rows": 16,
        },
        "inputs": (
            {"name": "input", "dtype": "bf16", "shape": [16, 256], "gen": {"class": "normal", "seed": 258731}},
        ),
        "outputs": (
            {"name": "out", "dtype": "fp32", "shape": [16, 256], "sentinel": FP32_SENTINEL},
            {"name": "out_scale", "dtype": "fp32", "shape": [16, 2], "sentinel": FP32_SENTINEL},
        ),
    },
)

CASE_BY_ID = {spec["id"]: spec for spec in CASE_SPECS}


def _f32(value: float) -> float:
    return struct.unpack("<f", struct.pack("<f", float(value)))[0]


def verify_pinned_source(rel_path: str = SOURCE_REL, expected_sha256: str = SOURCE_SHA256, root: Path = ROOT) -> Path:
    path = root / rel_path
    if not path.is_file():
        raise FileNotFoundError(f"missing pinned source: {path}")
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != expected_sha256:
        raise ValueError(f"source_sha256 mismatch for {rel_path}: expected {expected_sha256}, got {actual}")
    return path


def expected_launch(spec: dict) -> dict:
    launch = {
        "case_id": spec["id"],
        "op": spec["op"],
        "control_kind": spec["control_kind"],
        "source_path": SOURCE_REL,
        "source_sha256": SOURCE_SHA256,
        "compile_options": {"tl.enable_fast_math": False},
        **spec["params"],
    }
    if "guard_canary" in spec:
        launch["guard_canary"] = spec["guard_canary"]
    return launch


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
            "Issue #2587: project-authored single-GPU TileLang port of repaired T04 K8 (`_quant_kernel`, `04-deepseek-infer-all2all-fixed.py:339-376`); no upstream TileLang counterpart exists at 35850c0.",
            "Scope boundary: FP8 (`float8_e4m3fn`) is outside the six admitted TileLang DSL tensor dtypes and `scripts/interp/gen_inputs.py`; `input` is BF16, `out_scale` is FP32, and `out` carries pre-FP8-cast FP32 values (`group / scale`). Proofs hold in exact reals (`ℝ`) with abstract cast/store rounding (`RoundingModel`); no IEEE-754/BF16/FP8 E4M3 rounding, clamping, subnormal, or `0 / 0` NaN claim.",
            "Every TileLang kernel disables fast math (TL_ENABLE_FAST_MATH: False). Compile rejections are tagged with TileLangCompileError and must not stop the batch.",
            "Mirrors repaired Tutorial 04 (`04-deepseek-infer-all2all-fixed.py:339-376`) in the divisible regime `N % FP8_GSIZE == 0` (`NUM_GROUPS == N // FP8_GSIZE`); partial tail columns when `N % FP8_GSIZE != 0` are out of scope.",
            "Cases `k8_quant/quant_kernel/oob_grid_m` and `k8_quant/quant_neg_drop_scale_row_guard/oob_grid_m` (`M=10, GRID_M=16, SCALE_ROWS=16`) pre-seed guard rows `out_scale[10:16, :]` with canary `999.0` (`0x4479c000`) while keeping active rows `out_scale[0:10, :]` at the Protocol 1 sentinel `0x7fc0dead`, testing bit-for-bit guard preservation (`k8_quant_cta_oob_row_preserves_global`) vs unguarded clobber to `0.0` (`k8_quant_neg_drop_scale_row_guard_clobbers_guard`).",
            "Rule 10.6 matched-geometry case `k8_quant/quant_kernel/t04_fp8_matched` reuses `t04-fp8-001` `t04_fp8/fixed/normal`'s exact `token_codes` input (`int8 [2, 8, 512]`, `seed=4801`, `low=1`, `high=15`) at `M=8, N=512, NUM_GROUPS=4, FP8_GSIZE=128`, checking bit-identical (`0 ULP`) FP32 agreement on both `out` and `out_scale` against `t04-fp8-001`'s offline exact FP8 model.",
            "Two deterministic negative controls (`quant_neg_drop_scale_row_guard` and `quant_neg_no_fp8_max_inv`) emit the positive-spec Torch reference so the judge verifies expected disagreement against both Torch and dev-side recomputed references plus mutated-kernel fidelity.",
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
    spec = importlib.util.spec_from_file_location("t04_local_k8_quant", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["t04_local_k8_quant"] = module
    spec.loader.exec_module(module)
    return module


def _compile_eager(jit_fn, *args, label: str):
    try:
        return jit_fn.compile(*args)
    except Exception as exc:
        raise TileLangCompileError(f"{COMPILE_ERROR_TAG} for {label}") from exc


def _t04_fp8_rank0_tokens_and_expected(
    codes_rank0_flat,
    m: int,
    n: int,
    num_groups: int,
    fp8_gsize: int,
) -> tuple[list[float], list[float], list[float]]:
    """Pure-Python exact BF16 tokens, pre-FP8 FP32 outputs, and FP32 scales for `t04-fp8-001` rank 0."""
    tokens_flat: list[float] = []
    unpacked_flat: list[float] = []
    scales_flat: list[float] = []
    r = T04_FP8_RANK
    for t in range(m):
        row_base = t * n
        for grp in range(num_groups):
            scale = T04_FP8_GROUP_SCALES[(r + t + grp) % len(T04_FP8_GROUP_SCALES)]
            scales_flat.append(scale)
            anchor_sign = -1.0 if (r + t + grp) % 2 else 1.0
            anchor_q = anchor_sign * FP8_MAX_VAL
            unpacked_flat.append(anchor_q)
            tokens_flat.append(anchor_q * scale)
            col_base = grp * fp8_gsize
            for k in range(1, fp8_gsize):
                col = col_base + k
                code = int(codes_rank0_flat[row_base + col])
                elem_sign = -1.0 if (r + t + col) % 2 else 1.0
                q_val = elem_sign * float(code)
                unpacked_flat.append(q_val)
                tokens_flat.append(q_val * scale)
    return tokens_flat, unpacked_flat, scales_flat


def _resolve_input_torch(inputs: dict, spec: dict):
    """Return BF16 input tensor `[m, n]` for standard or `t04_fp8_matched` cases."""
    import torch

    if not spec.get("t04_fp8_matched"):
        return inputs["input"]
    p = spec["params"]
    m, n, num_groups, fp8_gsize = p["m"], p["n"], p["num_groups"], p["fp8_gsize"]
    token_codes = inputs["token_codes"]
    if hasattr(token_codes, "detach"):
        device = token_codes.device
        rank0 = token_codes[T04_FP8_RANK].to(torch.int64)
        row_ids = torch.arange(m, dtype=torch.int64, device=device)
        col_ids = torch.arange(n, dtype=torch.int64, device=device)
        grp_ids = torch.arange(num_groups, dtype=torch.int64, device=device)
        scale_table = torch.tensor(T04_FP8_GROUP_SCALES, dtype=torch.float32, device=device)
        group_scales = scale_table[
            (row_ids[:, None] + grp_ids[None, :] + T04_FP8_RANK) % len(T04_FP8_GROUP_SCALES)
        ]
        col_scales = group_scales.repeat_interleave(fp8_gsize, dim=1)
        one = torch.tensor(1.0, dtype=torch.float32, device=device)
        neg_one = torch.tensor(-1.0, dtype=torch.float32, device=device)
        elem_sign = torch.where(((row_ids[:, None] + col_ids[None, :] + T04_FP8_RANK) % 2) == 1, neg_one, one)
        vals = rank0.to(torch.float32) * elem_sign * col_scales
        anchor_sign = torch.where(((row_ids[:, None] + grp_ids[None, :] + T04_FP8_RANK) % 2) == 1, neg_one, one)
        vals[:, ::fp8_gsize] = anchor_sign * FP8_MAX_VAL * group_scales
        return vals.to(torch.bfloat16).contiguous()
    # FakeTensor unit-test fallback (CPU pure-Python list tensor)
    codes_rank0 = token_codes.data[: m * n]
    tokens_flat, _unpacked, _scales = _t04_fp8_rank0_tokens_and_expected(
        codes_rank0, m, n, num_groups, fp8_gsize
    )
    cls = type(token_codes)
    return cls(tokens_flat, (m, n), dtype=torch.bfloat16).to(torch.bfloat16)


def pack_fp32(shape: tuple[int, ...], flat_values) -> object:
    from interp import gen_inputs, tensorfile

    buf = bytearray()
    for val in flat_values:
        buf += gen_inputs.encode_float("fp32", float(val))
    return tensorfile.Tensor("fp32", shape, bytes(buf))


def _decode_case_input_bf16(test: dict, spec: dict) -> list[float]:
    from interp import compare as interp_compare, gen_inputs

    p = spec["params"]
    m, n, num_groups, fp8_gsize = p["m"], p["n"], p["num_groups"], p["fp8_gsize"]
    if spec.get("t04_fp8_matched"):
        tc_spec = next(inp for inp in test["inputs"] if inp["name"] == "token_codes")
        tc_vals = list(
            interp_compare.decode(gen_inputs.generate(tc_spec["dtype"], tc_spec["shape"], tc_spec["gen"]))[0]
        )
        tokens_flat, _unpacked, _scales = _t04_fp8_rank0_tokens_and_expected(
            tc_vals[: m * n], m, n, num_groups, fp8_gsize
        )
        return tokens_flat
    in_spec = next(inp for inp in test["inputs"] if inp["name"] == "input")
    return list(interp_compare.decode(gen_inputs.generate(in_spec["dtype"], in_spec["shape"], in_spec["gen"]))[0])


def _compute_quant_f32(
    inp_flat: list[float],
    m: int,
    n: int,
    num_groups: int,
    fp8_gsize: int,
    scale_rows: int,
    *,
    use_fp8_max_inv: bool = True,
    clobber_guard_rows_to_zero: bool = False,
    guard_canary: float = GUARD_CANARY_F32,
) -> tuple[list[float], list[float]]:
    inv = _f32(FP8_MAX_INV)
    out_flat = [0.0] * (m * n)
    scales_flat = [_f32(guard_canary)] * (scale_rows * num_groups)
    for row in range(m):
        for g in range(num_groups):
            base = row * n + g * fp8_gsize
            grp = [_f32(inp_flat[base + j]) for j in range(fp8_gsize)]
            absmax = max(abs(x) for x in grp)
            if absmax == 0.0:
                raise ValueError(f"all-zero group at row={row}, g={g} would trigger 0/0")
            scale = _f32(absmax * inv) if use_fp8_max_inv else absmax
            scales_flat[row * num_groups + g] = scale
            for j, x in enumerate(grp):
                out_flat[base + j] = _f32(x / scale)
    if clobber_guard_rows_to_zero and scale_rows > m:
        for row in range(m, scale_rows):
            for g in range(num_groups):
                scales_flat[row * num_groups + g] = 0.0
    return out_flat, scales_flat


def positive_expected_tensors(test: dict, spec: dict) -> dict:
    """Dev-side recomputed FP32 positive reference (`out`, `out_scale`) from regenerated `gen` inputs."""
    p = spec["params"]
    m, n, ng, gsize, sr = p["m"], p["n"], p["num_groups"], p["fp8_gsize"], p["scale_rows"]
    inp_flat = _decode_case_input_bf16(test, spec)
    out_flat, scales_flat = _compute_quant_f32(
        inp_flat,
        m,
        n,
        ng,
        gsize,
        sr,
        use_fp8_max_inv=True,
        clobber_guard_rows_to_zero=False,
        guard_canary=spec.get("guard_canary", GUARD_CANARY_F32),
    )
    return {
        "out": pack_fp32((m, n), out_flat),
        "out_scale": pack_fp32((sr, ng), scales_flat),
    }


def t04_fp8_matched_expected_tensors(test: dict, spec: dict) -> dict:
    """Offline exact FP32 expectation for `t04_fp8_matched` matching `t04-fp8-001/judge.py` bit-for-bit."""
    from interp import compare as interp_compare, gen_inputs

    if not spec.get("t04_fp8_matched"):
        raise ValueError(f"not a t04_fp8_matched case: {spec['id']!r}")
    p = spec["params"]
    m, n, num_groups, fp8_gsize = p["m"], p["n"], p["num_groups"], p["fp8_gsize"]
    tc_spec = next(inp for inp in test["inputs"] if inp["name"] == "token_codes")
    tc_vals = list(
        interp_compare.decode(gen_inputs.generate(tc_spec["dtype"], tc_spec["shape"], tc_spec["gen"]))[0]
    )
    _tokens, unpacked_flat, scales_flat = _t04_fp8_rank0_tokens_and_expected(
        tc_vals[: m * n], m, n, num_groups, fp8_gsize
    )
    return {
        "out": pack_fp32((m, n), unpacked_flat),
        "out_scale": pack_fp32((m, num_groups), scales_flat),
    }


def negative_expected_tensors(test: dict, spec: dict) -> dict:
    """Deterministic expected FP32 output tensors for K8 negative controls."""
    op = spec["op"]
    if op not in ("quant_neg_drop_scale_row_guard", "quant_neg_no_fp8_max_inv"):
        raise ValueError(f"not a negative control op: {op!r}")
    p = spec["params"]
    m, n, ng, gsize, sr = p["m"], p["n"], p["num_groups"], p["fp8_gsize"], p["scale_rows"]
    inp_flat = _decode_case_input_bf16(test, spec)
    out_flat, scales_flat = _compute_quant_f32(
        inp_flat,
        m,
        n,
        ng,
        gsize,
        sr,
        use_fp8_max_inv=(op != "quant_neg_no_fp8_max_inv"),
        clobber_guard_rows_to_zero=(op == "quant_neg_drop_scale_row_guard"),
        guard_canary=spec.get("guard_canary", GUARD_CANARY_F32),
    )
    return {
        "out": pack_fp32((m, n), out_flat),
        "out_scale": pack_fp32((sr, ng), scales_flat),
    }


def _prepare_scale_buf(out_scale_template, m: int, scale_rows: int, guard_canary: float):
    scale_buf = out_scale_template.clone()
    if scale_rows > m:
        scale_buf[m:].fill_(guard_canary)
    return scale_buf


def run(inputs: dict, outputs: dict, launch: dict) -> None:
    """`gpurun` entry point for `tilelang-t04-k8-quant-001`."""
    spec = validate_launch(launch)
    mod = _load_pinned_source()
    p = spec["params"]
    canary = spec.get("guard_canary", GUARD_CANARY_F32)
    inp = _resolve_input_torch(inputs, spec)
    compile_scale_buf = _prepare_scale_buf(outputs["out_scale"], p["m"], p["scale_rows"], canary)
    jit_fn = getattr(mod, spec["op"])
    kernel = _compile_eager(
        jit_fn,
        inp,
        compile_scale_buf,
        p["m"],
        p["n"],
        p["num_groups"],
        p["fp8_gsize"],
        p["grid_m"],
        p["scale_rows"],
        label=spec["id"],
    )
    # Prepare fresh buffer from sentinel-filled output + canary tail right before launch.
    scale_buf = _prepare_scale_buf(outputs["out_scale"], p["m"], p["scale_rows"], canary)
    out_res = kernel(inp, scale_buf)
    outputs["out"].copy_(out_res)
    outputs["out_scale"].copy_(scale_buf)


def reference(inputs: dict, outputs: dict, launch: dict) -> None:
    """`gpurun` Torch reference entry point computing positive block-scaled quantization."""
    import torch

    spec = validate_launch(launch)
    p = spec["params"]
    m, n, ng, gsize, sr = p["m"], p["n"], p["num_groups"], p["fp8_gsize"], p["scale_rows"]
    canary = spec.get("guard_canary", GUARD_CANARY_F32)
    inp = _resolve_input_torch(inputs, spec)
    grouped = inp.to(torch.float32).reshape(m, ng, gsize)
    fp8_max_inv = torch.tensor(FP8_MAX_INV, dtype=torch.float32, device=grouped.device)
    active_scales = grouped.abs().amax(dim=-1) * fp8_max_inv
    quant = (grouped / active_scales.unsqueeze(-1)).reshape(m, n)
    if sr > m:
        full_scales = torch.full((sr, ng), canary, dtype=torch.float32, device=grouped.device)
        full_scales[:m].copy_(active_scales)
    else:
        full_scales = active_scales
    outputs["out"].copy_(quant)
    outputs["out_scale"].copy_(full_scales)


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
