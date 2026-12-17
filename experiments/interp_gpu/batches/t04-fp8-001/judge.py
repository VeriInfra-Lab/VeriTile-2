#!/usr/bin/env python3
"""Offline development-side judge and batch generator for `t04-fp8-001` (Issue #1965).

Evaluates protocol-1 GPU result bundles for Tutorial 04
(`04-deepseek-infer-all2all.py` pinned original and
`04-deepseek-infer-all2all-fixed.py` repaired variant) running in FP8 mode
(`ONLINE_QUANT_FP8=True`) on one NVLink pair of H800 (`sm_90`, 2 ranks,
`env="triton-dist"` at pinned commit `7908e4ea`):

- `t04_fp8/fixed/normal`: repaired T04 (`m = 16`, multiple of 16)
- `t04_fp8/fixed/boundary`: repaired T04 (`m = 18`, `m % 16 == 2 != 0`)
- `t04_fp8/original/normal`: pinned original T04 control (`m = 16`)
- `t04_fp8/original/boundary`: pinned original T04 control (`m = 18`, exercises
  K8's row-bound defect `quant_host_stores_past_out_scale`)

Comparison rule (exact bit-for-bit, no tolerance band, no FP accuracy claim):
    Inputs are deterministic exact FP8-representable BF16 values constructed
    from pinned `int8` codes (`1..15`) with per-group power-of-two scales in
    `{0.125, 0.25, 0.5, 1.0}` and an anchor element `±448.0 * scale` at column
    0 of every 128-element group. Under these inputs, `float32(448.0 * scale) *
    float32(1 / 448.0) == scale` exactly, every quotient `val / scale` is an
    exact finite `float8_e4m3fn` integer, and the quantize -> transfer ->
    dequantize round trip is exact bit-for-bit in BF16.

    The judge enforces exact byte equality (`gpu.data == ref.data`) on:
    - `combined` against both the harness's own PyTorch FP8 reference
      (`pytorch_ref`) from the same repeat and the offline exact reference;
    - `quant_dequant` (K8 -> K9) against both `pytorch_ref` and the offline
      exact reference;
    - `pytorch_ref`, `quant_scales`, `gather_index`, `dispatch_splits`, and
      `topology` against their exact offline references;
    - repeat bit-identity (`len(distinct) == 1`) across all 3 repeats.

Guard-region rule (`quant_scale_guard`, shape `[16, 4]`, `fp32`):
    The harness allocates a contiguous `[m + 16, 4]` float32 buffer filled with
    sentinel `999.0` (`0x4479c000`), passes the leading contiguous `m`-row
    slice as `out_scale` to `_quant_kernel` (K8), and writes the trailing 16
    rows to `quant_scale_guard`.
    - On `t04_fp8/fixed/normal`, `t04_fp8/fixed/boundary`, and
      `t04_fp8/original/normal`, every guard element must equal `999.0`
      (`0x4479c000`) bit-for-bit; any changed element fails the test with class
      `guard_overwritten` (and fails `repaired_passed` on `fixed/*`).
    - On `t04_fp8/original/boundary` (control), the judge records the full
      guard-region observation (changed element count, changed rows, first
      changed linear `out_scale` index `m * (N / 128)`, whether overwritten
      cells are `0.0`, and whether the pattern matches
      `quant_host_stores_past_out_scale`) without crashing the batch.

Usage:
    PYTHONPATH=scripts python3 experiments/interp_gpu/batches/t04-fp8-001/judge.py \\
        <bundle-dir> [--batch <batch-dir>] [--request-commit <40-hex>] [--json]
    PYTHONPATH=scripts python3 experiments/interp_gpu/batches/t04-fp8-001/judge.py --write-batch

Exit codes:
    0  every test passed (including DL-03 platform checks, exact round-trip,
       repeat bit-identity, and unchanged guard regions)
    1  at least one test has a mismatch, guard-region overwrite, flaky repeat,
       timeout, or non-ok GPU status
    2  the request or result bundle is missing, incomplete, corrupt, or fails
       DL-03 platform record validation
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import struct
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from gpurun import env as gpurun_env, run as gpurun_run  # noqa: E402
from gpurun.platform_facts import a8_link_failures, require_platform  # noqa: E402
from interp import compare as interp_compare, gen_inputs, tensorfile  # noqa: E402
from interp.tensorfile import Tensor  # noqa: E402

BATCH_ID = "t04-fp8-001"
ENTRY = "experiments/interp_gpu/batches/t04-fp8-001/harness.py::run"
HEX40 = re.compile(r"^[0-9a-f]{40}$")
HEX64 = re.compile(r"^[0-9a-f]{64}$")
REQUIRED_VERSIONS = ("torch", "triton", "triton_dist", "nvshmem_library", "nvshmem_bindings")
REQUIRED_MACHINE_FIELDS = ("python", "cuda", "driver")

FP8_GSIZE = 128
FP8_MAX_VAL = 448.0
GROUP_SCALES = (0.125, 0.25, 0.5, 1.0)
GUARD_ROWS = 16
GUARD_SENTINEL_F32 = 999.0
GUARD_SENTINEL_BYTES = struct.pack("<f", GUARD_SENTINEL_F32)
ZERO_F32_BYTES = struct.pack("<f", 0.0)
BATCH_TIMEOUT_S = 600
TEST_TIMEOUT_S = 300

T04_ORIG_SHA256 = "8b644b8256ff5c669c6b30d56b21f6eed6edab424fd28ea0b7a67d725ccd2b6e"
T04_FIXED_SHA256 = "6fee72d650122a7c89fa30001a29754eeb40101512c12908ee3eaadc605fb1bc"

PREDICTED_VERDICTS = {
    "t04_fp8/fixed/normal": {
        "predicted": "pass (exact round-trip + guard unchanged)",
        "reference": (
            "TargetLedger K8 row (signed quant_fixed_launch_final_memory, "
            "quant_fixed_host_launch_final_memory, quant_fixed_launch_sound) & "
            "T04 04-deepseek-infer-all2all-fixed.py (m=16, m % 16 == 0, ONLINE_QUANT_FP8=True)"
        ),
    },
    "t04_fp8/fixed/boundary": {
        "predicted": "pass (exact round-trip + guard unchanged)",
        "reference": (
            "TargetLedger K8 row (signed quant_fixed_launch_final_memory, "
            "quant_fixed_host_launch_final_memory; T04:360-361 scale_mask adds "
            "off_m[:, None] < m so tail rows 18..31 are not written into the guard region)"
        ),
    },
    "t04_fp8/original/normal": {
        "predicted": "pass or K6 race mismatch (guard unchanged since m % 16 == 0)",
        "reference": (
            "T04 04-deepseek-infer-all2all.py control at m=16 (m % 16 == 0, no K8 tail rows; "
            "original K6 lacks entry __syncthreads(), quiet(), and exit __syncthreads())"
        ),
    },
    "t04_fp8/original/boundary": {
        "predicted": "mismatch (guard_overwritten: K8 stores past m-row out_scale allocation)",
        "reference": (
            "TargetLedger K8 row & Finding F04 (quant_host_stores_past_out_scale, "
            "quant_pinned_launch_clobbers_oob): at m=18 (m % 16 == 2 != 0), original K8 "
            "scale_mask at T04:357 lacks off_m[:, None] < m and overwrites guard rows 0..13 "
            "(backing rows 18..31, starting at out_scale[72]) with 0.0"
        ),
    },
}


class BundleError(ValueError):
    """Raised when a protocol-1 request or result bundle is missing, incomplete, or corrupt."""


def _require(condition, message):
    if not condition:
        raise BundleError(message)


def _input_spec(name, dtype, shape, gen):
    tensor = gen_inputs.generate(dtype, shape, gen)
    return {
        "name": name,
        "dtype": dtype,
        "shape": list(shape),
        "gen": dict(gen),
        "sha256": tensor.sha256(),
    }


def coverage_class(batch, test):
    """Classify coverage for single-node NVLink-pair runs."""
    if batch.get("requires", {}).get("nodes", 1) > 1:
        return "hardware_unavailable_skipped_env"
    if test["launcher"] == "triton-dist":
        return "single_node"
    raise BundleError(f"unsupported launcher {test['launcher']!r}")


def build_batch_spec():
    """Construct the canonical protocol-1 `t04-fp8-001` request dictionary."""
    cases = [
        ("t04_fp8/fixed/normal", "fixed", "normal", 8, 512, 4, 2, 3, "normal", 4801, 4810),
        ("t04_fp8/fixed/boundary", "fixed", "boundary", 9, 512, 4, 2, 3, "boundary", 4802, 4811),
        ("t04_fp8/original/normal", "original", "normal", 8, 512, 4, 2, 3, "normal", 4801, 4810),
        ("t04_fp8/original/boundary", "original", "boundary", 9, 512, 4, 2, 3, "boundary", 4802, 4811),
    ]
    tests = []
    for test_id, variant, case_kind, m, n, g, topk, rounds, cls, tok_seed, idx_seed in cases:
        max_m = m * topk
        num_groups = n // FP8_GSIZE
        tests.append({
            "id": test_id,
            "frontend": "triton-dist",
            "entry": ENTRY,
            "ledger_rows": ["K6", "K7", "K8", "K9"],
            "launch": {
                "tutorial": "04",
                "variant": variant,
                "case": case_kind,
                "M": m,
                "N": n,
                "G": g,
                "topk": topk,
                "rounds": rounds,
                "guard_rows": GUARD_ROWS,
                "online_quant_fp8": True,
            },
            "inputs": [
                _input_spec(
                    "token_codes",
                    "int8",
                    [2, m, n],
                    {"class": cls, "seed": tok_seed, "low": 1, "high": 15},
                ),
                _input_spec(
                    "exp_indices",
                    "int32",
                    [2, m, topk],
                    {"class": cls, "seed": idx_seed, "low": 0, "high": g - 1},
                ),
            ],
            "outputs": [
                {"name": "topology", "dtype": "int32", "shape": [6], "sentinel": "0x80000000"},
                {"name": "gather_index", "dtype": "int32", "shape": [max_m], "sentinel": "0x80000000"},
                {"name": "dispatch_splits", "dtype": "int32", "shape": [g + 2], "sentinel": "0x80000000"},
                {"name": "pytorch_ref", "dtype": "bf16", "shape": [max_m, n], "sentinel": "0x7fcd"},
                {"name": "combined", "dtype": "bf16", "shape": [max_m, n], "sentinel": "0x7fcd"},
                {"name": "quant_dequant", "dtype": "bf16", "shape": [max_m, n], "sentinel": "0x7fcd"},
                {"name": "quant_scales", "dtype": "fp32", "shape": [max_m, num_groups], "sentinel": "0x7fc0dead"},
                {
                    "name": "quant_scale_guard",
                    "dtype": "fp32",
                    "shape": [GUARD_ROWS, num_groups],
                    "sentinel": "0x7fc0dead",
                },
            ],
            "reference": {"kind": "none"},
            "ranks": 2,
            "launcher": "triton-dist",
            "repeats": 3,
            "timeout_s": TEST_TIMEOUT_S,
        })

    return {
        "protocol": 1,
        "batch_id": BATCH_ID,
        "mode": "dist",
        "supersedes": None,
        "requires": {"sm": 90, "gpus": 2, "nodes": 1, "env": "triton-dist"},
        "timeout_s": BATCH_TIMEOUT_S,
        "notes": [
            "Issue #1965 (list 40 item 16): protocol-1 distributed GPU batch for Tutorial 04 FP8 mode (ONLINE_QUANT_FP8=True) on both bench/dist/tutorials/T04/04-deepseek-infer-all2all-fixed.py (repaired) and bench/dist/tutorials/T04/04-deepseek-infer-all2all.py (pinned original control).",
            "Runs on one idle NVLink pair of H800 (sm_90, gpus=2, nodes=1, env=triton-dist at pinned commit 7908e4ea9010bb2238f9f05b28c904fd4b71c60a). Every test launches 3 fresh 2-rank repeats with an explicit per-test timeout_s=300 (batch timeout_s=600).",
            "Inputs are exact FP8-representable BF16 values derived from pinned int8 codes in [1, 15] with exact power-of-two per-group scales in {0.125, 0.25, 0.5, 1.0} and anchor ±448*scale at column 0 of each 128-element group. The quantize -> transfer -> dequantize round trip is exact bit-for-bit in BF16 (no tolerance band, no floating-point accuracy claim; FP accuracy belongs to #1677-#1691).",
            "K8 (_quant_kernel) guard-region check: a contiguous [m + 16, 4] float32 buffer is initialized to 999.0 (0x4479c000), its leading m-row slice is passed as out_scale, and the trailing 16 rows are recorded in quant_scale_guard. At m=18 (boundary, m % 16 == 2 != 0), fixed K8 keeps every guard element unchanged while original K8 exercises quant_host_stores_past_out_scale by overwriting guard rows 0..13 (backing rows 18..31) with 0.0 inside the allocated backing buffer.",
            "Functional round-trip + guard-region check on one NVLink pair only: passing runs do not establish race freedom, physical multi-node behavior, or floating-point accuracy. All judging happens on the development side via experiments/interp_gpu/batches/t04-fp8-001/judge.py.",
        ],
        "tests": tests,
    }


def _int32_tensor(values, shape=None):
    shape = (len(values),) if shape is None else tuple(shape)
    data = b"".join(int(v).to_bytes(4, "little", signed=True) for v in values)
    return Tensor("int32", shape, data)


def _topology_tensor(test, rank):
    return _int32_tensor([rank, test["ranks"], test["ranks"], 1, rank, rank])


def _f32_bytes(value):
    return struct.pack("<f", value)


def _bf16_bytes_exact(value):
    """Encode an exact BF16 float value to 2 little-endian bytes and verify zero rounding."""
    raw = gen_inputs.encode_float("bf16", value)
    decoded = interp_compare.decode(Tensor("bf16", (1,), raw))[0][0]
    if decoded != value:
        raise BundleError(f"value {value!r} is not exact in bf16 (decoded {decoded!r})")
    return raw


def _regenerate_inputs(test):
    tensors = {}
    for spec in test["inputs"]:
        tensor = gen_inputs.generate(spec["dtype"], spec["shape"], spec["gen"])
        _require(
            tensor.sha256() == spec["sha256"],
            f"{test['id']}: request input {spec['name']} sha256 mismatch",
        )
        tensors[spec["name"]] = tensor
    return tensors


def expected_outputs(test):
    """Compute exact per-rank reference tensors for one `t04-fp8-001` test."""
    inputs = _regenerate_inputs(test)
    ranks = test["ranks"]
    launch = test["launch"]
    m = int(launch["M"])
    n = int(launch["N"])
    g = int(launch["G"])
    topk = int(launch["topk"])
    guard_rows = int(launch["guard_rows"])
    max_m = m * topk
    epr = g // ranks
    num_groups = n // FP8_GSIZE

    code_vals, _ = interp_compare.decode(inputs["token_codes"])
    exp_vals, _ = interp_compare.decode(inputs["exp_indices"])

    gather_indices = []
    scattered_bf16_rows = []
    scattered_scale_rows = []
    splits = []
    cumsums = []

    for r in range(ranks):
        # Build exact FP8-representable BF16 rows and per-group scales for rank `r`.
        tok_rows_bf16 = []
        tok_rows_scales = []
        rank_code_base = r * m * n
        for t in range(m):
            row_bf16 = bytearray()
            row_scales = bytearray()
            row_code_base = rank_code_base + t * n
            for grp in range(num_groups):
                scale = GROUP_SCALES[(r + t + grp) % len(GROUP_SCALES)]
                row_scales += _f32_bytes(scale)
                anchor_sign = -1.0 if (r + t + grp) % 2 else 1.0
                row_bf16 += _bf16_bytes_exact(anchor_sign * FP8_MAX_VAL * scale)
                col_base = grp * FP8_GSIZE
                for k in range(1, FP8_GSIZE):
                    col = col_base + k
                    code = code_vals[row_code_base + col]
                    elem_sign = -1.0 if (r + t + col) % 2 else 1.0
                    row_bf16 += _bf16_bytes_exact(elem_sign * code * scale)
            tok_rows_bf16.append(bytes(row_bf16))
            tok_rows_scales.append(bytes(row_scales))

        exp_r = list(exp_vals[r * max_m:(r + 1) * max_m])
        sorted_pos = sorted(range(max_m), key=lambda i: exp_r[i])
        gidx = [pos // topk for pos in sorted_pos]
        gather_indices.append(gidx)
        scattered_bf16_rows.append([tok_rows_bf16[ti] for ti in gidx])
        scattered_scale_rows.append([tok_rows_scales[ti] for ti in gidx])

        sp = [0] * g
        for e in exp_r:
            sp[e] += 1
        cs = [0]
        for c in sp:
            cs.append(cs[-1] + c)
        splits.append(sp)
        cumsums.append(cs)

    # Dispatch split header received by each rank `dst`.
    dispatch_splits = []
    for dst in range(ranks):
        hdr = [0] * (g + ranks)
        exp_st = dst * epr
        for src in range(ranks):
            hdr_off = src * (epr + 1)
            for j in range(epr):
                hdr[hdr_off + j] = splits[src][exp_st + j]
            hdr[hdr_off + epr] = cumsums[src][exp_st]
        dispatch_splits.append(hdr)

    guard_expected = Tensor("fp32", (guard_rows, num_groups), GUARD_SENTINEL_BYTES * (guard_rows * num_groups))

    per_rank = {}
    for r in range(ranks):
        exact_bf16 = Tensor("bf16", (max_m, n), b"".join(scattered_bf16_rows[r]))
        exact_scales = Tensor("fp32", (max_m, num_groups), b"".join(scattered_scale_rows[r]))
        per_rank[r] = {
            "topology": _topology_tensor(test, r),
            "gather_index": _int32_tensor(gather_indices[r]),
            "dispatch_splits": _int32_tensor(dispatch_splits[r]),
            "pytorch_ref": exact_bf16,
            "combined": exact_bf16,
            "quant_dequant": exact_bf16,
            "quant_scales": exact_scales,
            "quant_scale_guard": guard_expected,
        }
    return per_rank


def _is_sentinel(tensor, sentinel_hex):
    if sentinel_hex is None:
        return False
    expected = tensorfile.filled(tensor.dtype, tensor.shape, sentinel_hex)
    return tensor.data == expected.data


def _judge_exact_tensor(gpu, ref, sentinel_hex):
    if gpu.data == ref.data:
        return True, "exact", "exact byte match"
    if _is_sentinel(gpu, sentinel_hex):
        return False, "sentinel", "output still holds unfilled sentinel"
    return False, "value_mismatch", f"sha256 {gpu.sha256()} != expected {ref.sha256()}"


def evaluate_guard_region(gpu_guard, *, variant, m, num_groups, guard_rows, sentinel_hex):
    """Evaluate K8 `quant_scale_guard` integrity and record detailed overwrite observations.

    Returns `(passed, mismatch_class, observation_dict)`.
    """
    if _is_sentinel(gpu_guard, sentinel_hex):
        return (
            False,
            "sentinel",
            {
                "observation": "unfilled_sentinel",
                "variant": variant,
                "total_elements": guard_rows * num_groups,
                "changed_elements": guard_rows * num_groups,
                "changed_rows": list(range(guard_rows)),
                "expected_oob_rows": (16 - (m % 16)) % 16,
                "first_changed_out_scale_index": m * num_groups,
                "overwritten_all_zero": False,
                "detail": "quant_scale_guard still holds unfilled gpurun sentinel",
            },
        )

    total_elements = guard_rows * num_groups
    changed_rows = set()
    changed_elements = 0
    first_changed_flat = None
    overwritten_all_zero = True
    data = gpu_guard.data

    for gr in range(guard_rows):
        for col in range(num_groups):
            flat = gr * num_groups + col
            cell = data[flat * 4:(flat + 1) * 4]
            if cell != GUARD_SENTINEL_BYTES:
                changed_elements += 1
                changed_rows.add(gr)
                if first_changed_flat is None:
                    first_changed_flat = flat
                if cell != ZERO_F32_BYTES:
                    overwritten_all_zero = False

    expected_oob_rows = (16 - (m % 16)) % 16
    sorted_changed_rows = sorted(changed_rows)
    first_out_scale_idx = (m * num_groups + first_changed_flat) if first_changed_flat is not None else None

    if changed_elements == 0:
        observation = "unchanged"
        detail = f"all {total_elements} guard elements unchanged (999.0 / 0x4479c000)"
        return (
            True,
            "guard_unchanged",
            {
                "observation": observation,
                "variant": variant,
                "total_elements": total_elements,
                "changed_elements": 0,
                "changed_rows": [],
                "expected_oob_rows": expected_oob_rows,
                "first_changed_out_scale_index": None,
                "overwritten_all_zero": False,
                "detail": detail,
            },
        )

    matches_model_oob = (
        expected_oob_rows > 0
        and sorted_changed_rows == list(range(expected_oob_rows))
        and changed_elements == expected_oob_rows * num_groups
        and overwritten_all_zero
    )
    observation = "overwritten_as_modeled" if matches_model_oob else "overwritten_other"
    detail = (
        f"{changed_elements}/{total_elements} guard elements overwritten across "
        f"guard rows {sorted_changed_rows} (first out_scale index {first_out_scale_idx}, "
        f"all_zero={overwritten_all_zero}, expected_oob_rows={expected_oob_rows})"
    )
    return (
        False,
        "guard_overwritten",
        {
            "observation": observation,
            "variant": variant,
            "total_elements": total_elements,
            "changed_elements": changed_elements,
            "changed_rows": sorted_changed_rows,
            "expected_oob_rows": expected_oob_rows,
            "first_changed_out_scale_index": first_out_scale_idx,
            "overwritten_all_zero": overwritten_all_zero,
            "detail": detail,
        },
    )


def _load_json(path, label):
    if not path.is_file():
        raise BundleError(f"missing {label}")
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as err:
        raise BundleError(f"invalid JSON in {label}: {err}") from err


def validate_and_load_bundle(batch_dir, bundle_dir, request_commit=None):
    batch_dir = Path(batch_dir)
    bundle_dir = Path(bundle_dir)
    try:
        batch = gpurun_run.load_batch(batch_dir)
    except (OSError, ValueError, KeyError) as err:
        raise BundleError(f"invalid request batch.json: {err}") from err
    _require(batch.get("batch_id") == BATCH_ID, f"unexpected batch_id {batch.get('batch_id')!r}")
    _require(
        type(batch.get("timeout_s")) is int and batch["timeout_s"] > 0,
        f"batch timeout_s must be a positive integer, got {batch.get('timeout_s')!r}",
    )
    for test in batch["tests"]:
        _require(
            type(test.get("timeout_s")) is int and test["timeout_s"] > 0,
            f"{test['id']}: per-test timeout_s must be a positive integer",
        )
    _require((bundle_dir / "DONE").is_file(), "bundle missing DONE marker")

    manifest = _load_json(bundle_dir / "manifest.json", "manifest.json")
    env_info = _load_json(bundle_dir / "env.json", "env.json")

    _require(
        manifest.get("batch_id") == BATCH_ID
        and manifest.get("protocol") == 1
        and manifest.get("mode") == "dist",
        "manifest protocol/mode/batch_id does not match request",
    )
    _require(not manifest.get("limits_exceeded"), "bundle exceeded protocol size limits")
    if request_commit is not None:
        _require(bool(HEX40.fullmatch(request_commit)), "request_commit must be a 40-hex SHA")
        _require(
            manifest.get("request_commit") == request_commit,
            f"request_commit mismatch: expected {request_commit}, got {manifest.get('request_commit')!r}",
        )
    _require(isinstance(manifest.get("tests"), dict), "manifest.tests must be an object")

    expected_ids = {t["id"] for t in batch["tests"]}
    recorded_ids = set(manifest["tests"].keys())
    _require(
        recorded_ids == expected_ids,
        f"manifest test set {sorted(recorded_ids)} != request {sorted(expected_ids)}",
    )

    if "ok" in manifest["tests"].values():
        _require(not manifest.get("env_mismatch"), f"env_mismatch non-empty: {manifest.get('env_mismatch')}")
        reasons = gpurun_env.mismatches(batch["requires"], env_info)
        _require(not reasons, f"env.json fails batch requires: {reasons}")
        _require(env_info.get("nodes") == 1, f"single-host batch requires env.nodes == 1, got {env_info.get('nodes')!r}")
        versions = env_info.get("versions", {})
        missing_versions = [name for name in REQUIRED_VERSIONS if not versions.get(name)]
        _require(not missing_versions, f"env.json missing software versions: {missing_versions}")
        missing_fields = [name for name in REQUIRED_MACHINE_FIELDS if not env_info.get(name)]
        _require(not missing_fields, f"env.json missing machine fields: {missing_fields}")
        gpus = env_info.get("gpus", [])
        req_gpus = batch["requires"]["gpus"]
        _require(
            len(gpus) >= req_gpus
            and all("H800" in g.get("name", "") and g.get("sm") == 90 for g in gpus[:req_gpus]),
            "env.json missing H800 sm_90 GPU evidence",
        )
    return batch, manifest, env_info


def _validate_test_meta(test, test_dir, manifest_status):
    meta = _load_json(test_dir / "meta.json", f"{test['id']}/meta.json")
    _require(
        meta.get("status") == manifest_status,
        f"{test['id']}: manifest status {manifest_status!r} != meta status {meta.get('status')!r}",
    )
    if manifest_status == "skipped_env":
        return meta, {}

    _require(
        meta.get("topology") is None
        and "logical_nodes" not in meta
        and "local_ranks" not in meta,
        f"{test['id']}: single-node test must not carry logical-nodes topology fields",
    )

    expected_inputs = {
        spec["name"]: {"expected_sha256": spec["sha256"], "sha256": spec["sha256"], "match": True}
        for spec in test["inputs"]
    }
    if manifest_status == "ok":
        _require(meta.get("inputs") == expected_inputs, f"{test['id']}: input hash check mismatch in meta.json")
        _require(
            meta.get("ranks") == test["ranks"] and meta.get("launcher") == test["launcher"],
            f"{test['id']}: unexpected ranks or launcher in meta.json",
        )
        _require(
            meta.get("repeats") == test["repeats"]
            and isinstance(meta.get("runs"), list)
            and len(meta["runs"]) == test["repeats"],
            f"{test['id']}: incomplete repeat count in meta.json",
        )
        seen = defaultdict(Counter)
        loaded = {}
        for rep_idx, record in enumerate(meta["runs"]):
            _require(
                record.get("status") == "ok"
                and record.get("exit_code") == 0
                and record.get("rank_status") == ["ok"] * test["ranks"],
                f"{test['id']}: repeat {rep_idx} not ok in meta.json",
            )
            outputs = record.get("outputs")
            _require(isinstance(outputs, dict), f"{test['id']}: missing outputs map in repeat {rep_idx}")
            for rank in range(test["ranks"]):
                for spec in test["outputs"]:
                    key = f"rank{rank}/{spec['name']}"
                    digest = outputs.get(key)
                    _require(
                        isinstance(digest, str) and bool(HEX64.fullmatch(digest)),
                        f"{test['id']}: invalid output sha256 for {key} repeat {rep_idx}",
                    )
                    seen[key][digest] += 1
                    if (key, digest) not in loaded:
                        tpath = test_dir / "out" / key / (digest + ".tensor")
                        _require(tpath.is_file(), f"{test['id']}: missing tensor file {tpath.name} for {key}")
                        try:
                            tensor = tensorfile.read(tpath, digest)
                        except (OSError, ValueError) as err:
                            raise BundleError(f"{test['id']}: corrupt tensor for {key}: {err}") from err
                        _require(
                            tensor.dtype == spec["dtype"] and list(tensor.shape) == spec["shape"],
                            f"{test['id']}: wrong dtype/shape for {key}",
                        )
                        loaded[key, digest] = tensor
        distinct = meta.get("distinct")
        _require(
            isinstance(distinct, dict) and {k: dict(v) for k, v in seen.items()} == distinct,
            f"{test['id']}: distinct repeat counts disagree with runs",
        )
        return meta, loaded
    return meta, {}


def judge_bundle(batch_dir, bundle_dir, request_commit=None):
    """Judge a complete `t04-fp8-001` GPU result bundle (DL-03, exact round-trip, guard region)."""
    batch, manifest, env_info = validate_and_load_bundle(batch_dir, bundle_dir, request_commit)
    try:
        require_platform(batch, bundle_dir)
    except (OSError, ValueError) as err:
        raise BundleError(str(err)) from err

    bundle_dir = Path(bundle_dir)
    test_reports = []
    variant_buckets = {"fixed": [], "original": []}

    for test in batch["tests"]:
        test_id = test["id"]
        launch = test["launch"]
        variant = launch["variant"]
        case_kind = launch["case"]
        status = manifest["tests"][test_id]
        cov = coverage_class(batch, test)
        meta, loaded = _validate_test_meta(test, bundle_dir / test_id, status)
        pred_info = PREDICTED_VERDICTS.get(test_id, {})

        if status == "skipped_env":
            entry = {
                "id": test_id,
                "variant": variant,
                "case": case_kind,
                "coverage": cov,
                "gpu_status": status,
                "verdict": "skipped_env",
                "classes": ["environment"],
                "reasons": meta.get("reasons", []),
                "predicted": pred_info.get("predicted"),
                "reference": pred_info.get("reference"),
                "guard_observations": {},
                "outputs": {},
            }
        elif status == "input_mismatch":
            entry = {
                "id": test_id,
                "variant": variant,
                "case": case_kind,
                "coverage": cov,
                "gpu_status": status,
                "verdict": "mismatch",
                "classes": ["environment"],
                "detail": "GPU side reported input_mismatch",
                "predicted": pred_info.get("predicted"),
                "reference": pred_info.get("reference"),
                "guard_observations": {},
                "outputs": {},
            }
        elif status == "timeout":
            entry = {
                "id": test_id,
                "variant": variant,
                "case": case_kind,
                "coverage": cov,
                "gpu_status": status,
                "verdict": "mismatch",
                "classes": ["liveness"],
                "detail": "GPU launch timed out",
                "predicted": pred_info.get("predicted"),
                "reference": pred_info.get("reference"),
                "guard_observations": {},
                "outputs": {},
            }
        elif status != "ok":
            entry = {
                "id": test_id,
                "variant": variant,
                "case": case_kind,
                "coverage": cov,
                "gpu_status": status,
                "verdict": "mismatch",
                "classes": ["runtime"],
                "detail": f"GPU launch ended with {status}",
                "predicted": pred_info.get("predicted"),
                "reference": pred_info.get("reference"),
                "guard_observations": {},
                "outputs": {},
            }
        else:
            expected_per_rank = expected_outputs(test)
            max_m = int(launch["M"]) * int(launch["topk"])
            num_groups = int(launch["N"]) // FP8_GSIZE
            guard_rows = int(launch["guard_rows"])
            classes = set()
            output_reports = {}
            guard_observations = {}

            # Check per-repeat agreement of `combined` and `quant_dequant` against the
            # harness's own `pytorch_ref` tensor produced in the same repeat.
            pytorch_ref_mismatches = []
            for rep_idx, record in enumerate(meta["runs"]):
                outs = record["outputs"]
                for rank in range(test["ranks"]):
                    ref_t = loaded[f"rank{rank}/pytorch_ref", outs[f"rank{rank}/pytorch_ref"]]
                    for out_name in ("combined", "quant_dequant"):
                        obs_t = loaded[f"rank{rank}/{out_name}", outs[f"rank{rank}/{out_name}"]]
                        if obs_t.data != ref_t.data:
                            classes.add("pytorch_ref_mismatch")
                            pytorch_ref_mismatches.append(
                                f"repeat {rep_idx} rank {rank} {out_name} != pytorch_ref"
                            )

            for rank in range(test["ranks"]):
                for spec in test["outputs"]:
                    name = spec["name"]
                    key = f"rank{rank}/{name}"
                    distinct_map = meta["distinct"][key]
                    flaky = len(distinct_map) != 1
                    if flaky:
                        classes.add("flaky")

                    per_digest = []
                    all_ok = True
                    for digest, reps in distinct_map.items():
                        gpu = loaded[key, digest]
                        if name == "quant_scale_guard":
                            ok, cat, obs_info = evaluate_guard_region(
                                gpu,
                                variant=variant,
                                m=max_m,
                                num_groups=num_groups,
                                guard_rows=guard_rows,
                                sentinel_hex=spec.get("sentinel"),
                            )
                            guard_observations[key] = obs_info
                            detail = obs_info["detail"]
                            if not ok:
                                all_ok = False
                                classes.add(cat)
                        else:
                            ref = expected_per_rank[rank][name]
                            ok, cat, detail = _judge_exact_tensor(gpu, ref, spec.get("sentinel"))
                            if not ok:
                                all_ok = False
                                classes.add(cat)
                        per_digest.append({
                            "sha256": digest,
                            "repeats": reps,
                            "passed": ok,
                            "class": cat,
                            "detail": detail,
                        })

                    output_reports[key] = {
                        "passed": all_ok and not flaky,
                        "flaky": flaky,
                        "repeat_bit_identical": not flaky,
                        "distinct_count": len(distinct_map),
                        "observed": per_digest,
                    }

            a8_errors = a8_link_failures(batch, test, meta)
            if a8_errors:
                classes.add("platform_a8")
            verdict = "pass" if not classes else "mismatch"
            entry = {
                "id": test_id,
                "variant": variant,
                "case": case_kind,
                "coverage": cov,
                "gpu_status": status,
                "verdict": verdict,
                "classes": sorted(classes),
                "repeats": test["repeats"],
                "predicted": pred_info.get("predicted"),
                "reference": pred_info.get("reference"),
                "guard_observations": guard_observations,
                "outputs": output_reports,
            }
            if pytorch_ref_mismatches:
                entry["pytorch_ref_mismatches"] = pytorch_ref_mismatches
            if a8_errors:
                entry["a8_failures"] = a8_errors

        test_reports.append(entry)
        variant_buckets[variant].append(entry)

    summary = {}
    for var_name, entries in variant_buckets.items():
        if all(e["verdict"] == "pass" for e in entries):
            summary[var_name] = {"verdict": "pass", "classes": []}
        elif all(e["verdict"] == "skipped_env" for e in entries):
            summary[var_name] = {"verdict": "skipped_env", "classes": ["environment"]}
        else:
            summary[var_name] = {
                "verdict": "mismatch",
                "classes": sorted({c for e in entries for c in e["classes"]}),
            }

    passed = all(e["verdict"] == "pass" for e in test_reports)
    repaired_passed = all(e["verdict"] == "pass" for e in variant_buckets["fixed"])
    return {
        "batch_id": BATCH_ID,
        "request_commit": manifest.get("request_commit"),
        "passed": passed,
        "repaired_passed": repaired_passed,
        "comparison_rule": "exact bit-for-bit equality (no tolerance band, no floating-point accuracy claim)",
        "summary": summary,
        "tests": test_reports,
        "env": {k: env_info.get(k) for k in ("gpus", "driver", "cuda", "python", "versions")},
    }


def render_markdown(report):
    lines = [
        f"Batch `{report['batch_id']}` (request commit `{report['request_commit']}`)",
        "",
        "Comparison rule: exact bit-for-bit equality on exact FP8-representable inputs "
        "(no floating-point accuracy claim; matching repeats do not show race freedom).",
        "",
        "| Variant | Verdict | Mismatch classes |",
        "| --- | --- | --- |",
    ]
    for var_name in ("fixed", "original"):
        info = report["summary"][var_name]
        cls = ", ".join(info["classes"]) if info["classes"] else "—"
        lines.append(f"| {var_name} | {info['verdict']} | {cls} |")
    lines.extend([
        "",
        "| Test | Coverage | GPU status | Verdict | Guard observation | Classes |",
        "| --- | --- | --- | --- | --- | --- |",
    ])
    for entry in report["tests"]:
        cls = ", ".join(entry["classes"]) if entry["classes"] else "—"
        guard_obs = entry.get("guard_observations", {})
        if guard_obs:
            obs_summary = ", ".join(
                f"{k.split('/')[0]}:{v['observation']}({v['changed_elements']})"
                for k, v in sorted(guard_obs.items())
            )
        else:
            obs_summary = "—"
        lines.append(
            f"| {entry['id']} | {entry['coverage']} | {entry['gpu_status']} | "
            f"{entry['verdict']} | {obs_summary} | {cls} |"
        )
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", nargs="?", type=Path, help="path to results/t04-fp8-001 bundle")
    parser.add_argument("--batch", type=Path, default=HERE, help="path to batch directory")
    parser.add_argument("--request-commit", help="expected 40-hex request commit SHA")
    parser.add_argument("--json", dest="as_json", action="store_true", help="emit JSON report")
    parser.add_argument("--write-batch", action="store_true", help="regenerate batch.json in --batch")
    args = parser.parse_args(argv)

    if args.write_batch:
        spec = build_batch_spec()
        out = args.batch / "batch.json"
        out.write_text(json.dumps(spec, indent=2) + "\n")
        gpurun_run.load_batch(args.batch)
        print(f"wrote and validated {out}")
        return 0

    if args.bundle is None:
        parser.error("bundle directory is required unless --write-batch is set")

    try:
        report = judge_bundle(args.batch, args.bundle, request_commit=args.request_commit)
    except BundleError as err:
        print(f"bundle error: {err}", file=sys.stderr)
        return 2

    if args.as_json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print(render_markdown(report))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
