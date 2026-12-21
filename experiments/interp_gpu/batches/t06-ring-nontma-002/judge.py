#!/usr/bin/env python3
"""Offline development-side judge and batch generator for `t06-ring-nontma-002` (supersedes `t06-ring-nontma-002` for Issue #2533; original Issue #2495).

Evaluates protocol-1 GPU result bundles forcing K14 (`kernel_ring_reduce_non_tma`,
`RS:639`) on `sm_90` by calling `ring_reduce_non_tma` directly
(`bench/dist/tutorials/T06/reduce_scatter_final.py:76`) on the Tutorial 06
repaired host (`bench/dist/tutorials/T06/06-inter-node-reduce-scatter-fixed.py`)
across two H800 GPUs (`sm_90`, `ranks=2`, `nodes=1`, `env="triton-dist"` at
pinned commit `7908e4ea9010bb2238f9f05b28c904fd4b71c60a`, `num_sms=16`,
`10` repeats per test):

- `t06_ring_nontma/normal`: `M = 576, N = 2048` (`M_per_rank = 288`,
  `elems_per_rank = 589,824 = 18 * 32768`, `num_blocks = 18`, `0` masked tail
  lanes; all 16 SMs active, SMs 0–1 execute two grid-stride iterations).
- `t06_ring_nontma/boundary`: `M = 526, N = 2050` (`M_per_rank = 263`,
  `elems_per_rank = 539,150 = 16 * 32768 + 14,862`, `num_blocks = 17`, last
  block `n = 16` has `14,862` active elements and `17,906` masked-off tail
  lanes; all 16 SMs active, SM 0 executes the masked tail block on its second
  grid-stride iteration).

Comparison rule (exact BF16 sum, no tolerance band):
    Each rank expands the pinned `int8` band tensor `x_band` (`[-90, 90]`) with
    deterministic per-band rank-dependent shifts `((band_idx * 3 + rank * 5) % 15) - 7`
    in `[-7, +7]`, producing per-rank values in `[-97, +97]` and 2-rank sums in
    `[-194, +194]`. Every input and every 2-rank sum is exact bit-for-bit in
    BF16 (zero rounding error). The pure-Python standard-library reference
    computes the exact BF16 sum for each rank's output slice and enforces exact
    byte equality (`gpu.data == ref.data`), rejecting unfilled sentinels
    (`0x7fcd`), BF16 mismatches (`value_mismatch`), guard-region overwrites
    (`guard_overwritten`), short repeat counts (`short_repeats`), flaky repeats
    (`flaky`), and DL-03 / A8 platform failures.

Guard-region rule (`guard`, shape `[32768]`, `bf16`):
    The harness allocates one contiguous 1D BF16 backing buffer of length
    `elems_per_rank + 32768`, fills the trailing `32,768` guard elements
    (one full `BLOCK_SIZE`) immediately after the output view with canary
    `992.0` (`0x4478`, little-endian `78 44`), and copies them to `guard`.
    Every guard element must remain `992.0` (`0x4478`) bit-for-bit; any
    modified element fails the test with explicit class `guard_overwritten`.

Usage:
    PYTHONPATH=scripts python3 experiments/interp_gpu/batches/t06-ring-nontma-002/judge.py \\
        <bundle-dir> [--batch <batch-dir>] [--request-commit <40-hex>] [--json]
    PYTHONPATH=scripts python3 experiments/interp_gpu/batches/t06-ring-nontma-002/judge.py --write-batch

Exit codes:
    0  every test passed (DL-03 + A8 platform checks, full 10 repeats, exact
       BF16 sum, untouched guard region, and repeat bit-identity)
    1  at least one test has a mismatch, guard overwrite, short repeat count,
       unfilled sentinel, flaky repeat, A8 failure, timeout, or runtime failure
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

BATCH_ID = "t06-ring-nontma-002"
ENTRY = "experiments/interp_gpu/batches/t06-ring-nontma-002/harness.py::run"
HEX40 = re.compile(r"^[0-9a-f]{40}$")
HEX64 = re.compile(r"^[0-9a-f]{64}$")
REQUIRED_VERSIONS = ("torch", "triton", "triton_dist", "nvshmem_library", "nvshmem_bindings")
REQUIRED_MACHINE_FIELDS = ("python", "cuda", "driver")

K14_BLOCK_SIZE = 32768
K14_NUM_SMS = 16
GUARD_ELEMS = K14_BLOCK_SIZE
GUARD_CANARY_BF16 = 992.0
GUARD_CANARY_U16 = 0x4478
GUARD_CANARY_BYTES = GUARD_CANARY_U16.to_bytes(2, "little")
OUTPUT_SENTINEL_HEX = "0x7fcd"
OUTPUT_SENTINEL_BYTES = (0x7FCD).to_bytes(2, "little")
BAND_ROWS = 32
REPEATS = 10
BATCH_TIMEOUT_S = 1800
TEST_TIMEOUT_S = 900

CASES = (
    ("t06_ring_nontma/normal", "normal", 576, 2048, "normal", 6141),
    ("t06_ring_nontma/boundary", "boundary", 526, 2050, "boundary", 6142),
)

PREDICTED_VERDICTS = {
    "t06_ring_nontma/normal": {
        "predicted": "pass (exact BF16 sum + guard unchanged across 10 repeats)",
        "reference": (
            "TargetLedger K14 row (RS:639, kernel_ring_reduce_non_tma) forced on sm_90 "
            "via ring_reduce_non_tma(num_sms=16): M=576, N=2048 -> elems_per_rank=589,824 "
            "= 18 * 32,768 (0 masked tail lanes)"
        ),
    },
    "t06_ring_nontma/boundary": {
        "predicted": "pass (exact BF16 sum + guard unchanged across 10 repeats)",
        "reference": (
            "TargetLedger K14 row (RS:639, kernel_ring_reduce_non_tma) forced on sm_90 "
            "via ring_reduce_non_tma(num_sms=16): M=526, N=2050 -> elems_per_rank=539,150 "
            "= 16 * 32,768 + 14,862 (last block masked with 17,906 inactive tail lanes)"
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


def _bf16_u16_to_float(bits):
    return struct.unpack("<f", struct.pack("<I", (bits & 0xFFFF) << 16))[0]


def bf16_bytes_exact(value):
    """Encode an exact BF16 float value to 2 little-endian bytes and verify zero rounding."""
    raw = gen_inputs.encode_float("bf16", float(value))
    u16 = int.from_bytes(raw, "little")
    decoded = _bf16_u16_to_float(u16)
    if decoded != value:
        raise BundleError(f"value {value!r} is not exact in bf16 (decoded {decoded!r})")
    return raw


def _int32_tensor(values, shape=None):
    shape = (len(values),) if shape is None else tuple(shape)
    data = b"".join(int(v).to_bytes(4, "little", signed=True) for v in values)
    return Tensor("int32", shape, data)


def _topology_tensor(test, rank):
    return _int32_tensor([rank, test["ranks"], test["ranks"], 1, rank, rank])


def build_batch_spec():
    """Construct the canonical protocol-1 `t06-ring-nontma-002` request dictionary."""
    tests = []
    for test_id, case_kind, m, n, gen_cls, seed in CASES:
        m_per_rank = m // 2
        tests.append({
            "id": test_id,
            "frontend": "triton-dist",
            "entry": ENTRY,
            "ledger_rows": ["K14"],
            "launch": {
                "row": "K14",
                "tutorial": "06",
                "case": case_kind,
                "M": m,
                "N": n,
                "band_rows": BAND_ROWS,
                "num_sms": K14_NUM_SMS,
                "block_size": K14_BLOCK_SIZE,
                "guard_elems": GUARD_ELEMS,
            },
            "inputs": [
                _input_spec(
                    "x_band",
                    "int8",
                    [2, BAND_ROWS, n],
                    {"class": gen_cls, "seed": seed, "low": -90, "high": 90},
                ),
            ],
            "outputs": [
                {"name": "topology", "dtype": "int32", "shape": [6], "sentinel": "0x80000000"},
                {
                    "name": "output",
                    "dtype": "bf16",
                    "shape": [m_per_rank, n],
                    "sentinel": OUTPUT_SENTINEL_HEX,
                },
                {
                    "name": "guard",
                    "dtype": "bf16",
                    "shape": [GUARD_ELEMS],
                    "sentinel": OUTPUT_SENTINEL_HEX,
                },
            ],
            "reference": {"kind": "none"},
            "ranks": 2,
            "launcher": "triton-dist",
            "repeats": REPEATS,
            "timeout_s": TEST_TIMEOUT_S,
        })

    return {
        "protocol": 1,
        "batch_id": BATCH_ID,
        "mode": "dist",
        "supersedes": "t06-ring-nontma-001",
        "requires": {"sm": 90, "gpus": 2, "nodes": 1, "env": "triton-dist"},
        "timeout_s": BATCH_TIMEOUT_S,
        "notes": [
            "Issue #2533 (superseding t06-ring-nontma-001, judgement 7910214583; original Issue #2495, owner list 63 item 7): protocol-1 distributed GPU batch forcing K14 (RS:639, kernel_ring_reduce_non_tma) on sm_90 by calling ring_reduce_non_tma directly (bench/dist/tutorials/T06/reduce_scatter_final.py:76) on the Tutorial 06 repaired host (bench/dist/tutorials/T06/06-inter-node-reduce-scatter-fixed.py). On sm_90, has_tma() is true so ring_reduce normally dispatches only to K13.",
            "Exclusive pair: no, no timing (<1 GiB per GPU; may run on a partially occupied NVLink pair per owner list 63 item 5). Identical to t06-ring-nontma-001 except per-test timeout_s=900 (batch timeout_s=1800) because repeat 10 of boundary hit the 300 s cumulative per-test deadline in #2533 (judgement 7910214583).",
            "Runs on two H800 (sm_90) GPUs (nodes=1, gpus=2, env=triton-dist at pinned commit 7908e4ea9010bb2238f9f05b28c904fd4b71c60a, launcher=triton-dist) with num_sms=16 and 10 fresh 2-rank repeats per test (per-test timeout_s=900, batch timeout_s=1800).",
            "Shapes: t06_ring_nontma/normal uses M=576, N=2048 (M_per_rank=288, elems_per_rank=589,824 = 18 * 32,768, 0 masked tail lanes, all 16 SMs active with 2 grid-stride iterations on SMs 0-1); t06_ring_nontma/boundary uses M=526, N=2050 (M_per_rank=263, elems_per_rank=539,150 = 16 * 32,768 + 14,862, 17 blocks with 17,906 masked tail lanes in the final block n=16).",
            "Guard region: allocates a contiguous 1D BF16 backing buffer of length elems_per_rank + 32,768, fills the trailing 32,768 guard elements (one full K14 BLOCK_SIZE) immediately after the output view with canary 992.0 (0x4478), and exports both output and guard. Judge fails with guard_overwritten if any guard element changes.",
            "Predicted outcome (stated before the run): pass on both t06_ring_nontma/normal and t06_ring_nontma/boundary (exact BF16 sums, all 32,768 guard elements unchanged, 10/10 bit-identical repeats). Reason: K14 (RS:639 kernel_ring_reduce_non_tma) masks every load/store with BLOCK_SIZE * n + i < elems_per_rank, keeping the masked tail block of the boundary shape inside the output.",
            "Judge (experiments/interp_gpu/batches/t06-ring-nontma-002/judge.py): pure-Python standard-library exact BF16 sum reference (per-rank inputs in [-97, +97] summing to [-194, +194], exact bit-for-bit in BF16 with zero rounding), DL-03 platform record and A8 native P2P atomic enforcement, full 10 repeats (short_repeats fails), unfilled sentinel rejection, guard-region integrity, and zero-flakiness check.",
            "Empirical single-node NVLink-pair observation only: passing runs do not prove absence of races or multi-node behavior and make no floating-point accuracy claim.",
        ],
        "tests": tests,
    }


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
    """Compute pure-Python standard-library exact BF16 sum references for one test."""
    inputs = _regenerate_inputs(test)
    ranks = test["ranks"]
    launch = test["launch"]
    m = int(launch["M"])
    n = int(launch["N"])
    band_rows = int(launch["band_rows"])
    guard_elems = int(launch["guard_elems"])
    m_per_rank = m // ranks

    x_band = inputs["x_band"]
    _require(
        tuple(x_band.shape) == (ranks, band_rows, n),
        f"{test['id']}: unexpected x_band shape {x_band.shape}",
    )
    raw_vals, _ = interp_compare.decode(x_band)
    rank_band_stride = band_rows * n

    # Precompute exact BF16 2-byte encodings for every integer in [-256, 256].
    bf16_lut = {v: bf16_bytes_exact(v) for v in range(-256, 257)}

    guard_expected = Tensor("bf16", (guard_elems,), GUARD_CANARY_BYTES * guard_elems)

    per_rank = {}
    for dst_rank in range(ranks):
        row_start = dst_rank * m_per_rank
        out_chunks = []
        for local_row in range(m_per_rank):
            global_row = row_start + local_row
            band_row = global_row % band_rows
            band_idx = global_row // band_rows
            shift0 = ((band_idx * 3 + 0 * 5) % 15) - 7
            shift1 = ((band_idx * 3 + 1 * 5) % 15) - 7
            shift_sum = shift0 + shift1
            off0 = band_row * n
            off1 = rank_band_stride + off0
            row0 = raw_vals[off0:off0 + n]
            row1 = raw_vals[off1:off1 + n]
            out_chunks.append(
                b"".join(bf16_lut[a + b + shift_sum] for a, b in zip(row0, row1))
            )
        expected_out = Tensor("bf16", (m_per_rank, n), b"".join(out_chunks))
        per_rank[dst_rank] = {
            "topology": _topology_tensor(test, dst_rank),
            "output": expected_out,
            "guard": guard_expected,
        }
    return per_rank


def _is_sentinel(tensor, sentinel_hex):
    if sentinel_hex is None:
        return False
    expected = tensorfile.filled(tensor.dtype, tensor.shape, sentinel_hex)
    return tensor.data == expected.data


def _judge_bf16_exact_output(gpu, ref, sentinel_hex):
    """Verify exact byte-for-byte BF16 sum agreement and reject any unfilled sentinel."""
    if gpu.data == ref.data:
        return True, "exact", "exact BF16 byte match"
    if _is_sentinel(gpu, sentinel_hex):
        return False, "sentinel", "output still holds unfilled sentinel"

    total = len(gpu.data) // 2
    n_cols = gpu.shape[1] if len(gpu.shape) == 2 else total
    sentinel_bytes = (
        int(sentinel_hex, 16).to_bytes(2, "little") if sentinel_hex is not None else None
    )

    sentinel_count = 0
    first_sentinel = None
    mismatch_count = 0
    first_mismatch = None

    gdata = gpu.data
    rdata = ref.data
    for idx in range(total):
        gcell = gdata[idx * 2:(idx + 1) * 2]
        rcell = rdata[idx * 2:(idx + 1) * 2]
        if sentinel_bytes is not None and gcell == sentinel_bytes:
            sentinel_count += 1
            if first_sentinel is None:
                first_sentinel = idx
        if gcell != rcell:
            mismatch_count += 1
            if first_mismatch is None:
                obs_u16 = int.from_bytes(gcell, "little")
                exp_u16 = int.from_bytes(rcell, "little")
                first_mismatch = (
                    idx,
                    idx // n_cols,
                    idx % n_cols,
                    obs_u16,
                    _bf16_u16_to_float(obs_u16),
                    exp_u16,
                    _bf16_u16_to_float(exp_u16),
                )

    if sentinel_count > 0:
        return (
            False,
            "sentinel",
            f"{sentinel_count}/{total} output elements still hold unfilled sentinel "
            f"{sentinel_hex} (first at flat index {first_sentinel})",
        )

    idx, row, col, obs_u16, obs_val, exp_u16, exp_val = first_mismatch
    return (
        False,
        "value_mismatch",
        f"{mismatch_count}/{total} BF16 elements differ; first at flat {idx} ({row}, {col}): "
        f"observed 0x{obs_u16:04x} ({obs_val}) != expected 0x{exp_u16:04x} ({exp_val})",
    )


def _judge_exact_tensor(gpu, ref, sentinel_hex):
    if gpu.data == ref.data:
        return True, "exact", "exact byte match"
    if _is_sentinel(gpu, sentinel_hex):
        return False, "sentinel", "output still holds unfilled sentinel"
    return False, "value_mismatch", f"sha256 {gpu.sha256()} != expected {ref.sha256()}"


def evaluate_guard_region(gpu_guard, *, sentinel_hex):
    """Verify every BF16 element of `guard` equals GUARD_CANARY_BF16 (0x4478) bit-for-bit."""
    total_elements = len(gpu_guard.data) // 2
    if _is_sentinel(gpu_guard, sentinel_hex):
        return (
            False,
            "sentinel",
            {
                "observation": "unfilled_sentinel",
                "total_elements": total_elements,
                "changed_elements": total_elements,
                "first_changed_index": 0,
                "last_changed_index": total_elements - 1,
                "first_observed_hex": sentinel_hex,
                "detail": "guard tensor still holds unfilled gpurun sentinel",
            },
        )

    expected_data = GUARD_CANARY_BYTES * total_elements
    if gpu_guard.data == expected_data:
        return (
            True,
            "guard_unchanged",
            {
                "observation": "unchanged",
                "total_elements": total_elements,
                "changed_elements": 0,
                "first_changed_index": None,
                "last_changed_index": None,
                "first_observed_hex": None,
                "detail": (
                    f"all {total_elements} guard elements unchanged "
                    f"({GUARD_CANARY_BF16} / 0x{GUARD_CANARY_U16:04x})"
                ),
            },
        )

    data = gpu_guard.data
    changed_elements = 0
    first_idx = None
    last_idx = None
    first_u16 = None
    for idx in range(total_elements):
        cell = data[idx * 2:(idx + 1) * 2]
        if cell != GUARD_CANARY_BYTES:
            changed_elements += 1
            if first_idx is None:
                first_idx = idx
                first_u16 = int.from_bytes(cell, "little")
            last_idx = idx

    first_val = _bf16_u16_to_float(first_u16)
    detail = (
        f"{changed_elements}/{total_elements} guard elements overwritten "
        f"(indices {first_idx}..{last_idx}; first observed 0x{first_u16:04x} = {first_val}, "
        f"expected 0x{GUARD_CANARY_U16:04x} = {GUARD_CANARY_BF16})"
    )
    return (
        False,
        "guard_overwritten",
        {
            "observation": "overwritten",
            "total_elements": total_elements,
            "changed_elements": changed_elements,
            "first_changed_index": first_idx,
            "last_changed_index": last_idx,
            "first_observed_hex": f"0x{first_u16:04x}",
            "first_observed_value": first_val,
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
        _require(
            test.get("repeats") == REPEATS,
            f"{test['id']}: request repeats must be {REPEATS}, got {test.get('repeats')!r}",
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
        _require(
            not manifest.get("env_mismatch"),
            f"env_mismatch non-empty: {manifest.get('env_mismatch')}",
        )
        reasons = gpurun_env.mismatches(batch["requires"], env_info)
        _require(not reasons, f"env.json fails batch requires: {reasons}")
        _require(
            env_info.get("nodes") == 1,
            f"single-host batch requires env.nodes == 1, got {env_info.get('nodes')!r}",
        )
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
    """Validate test meta.json and load output tensors; flag short repeat counts explicitly."""
    meta = _load_json(test_dir / "meta.json", f"{test['id']}/meta.json")
    _require(
        meta.get("status") == manifest_status,
        f"{test['id']}: manifest status {manifest_status!r} != meta status {meta.get('status')!r}",
    )
    if manifest_status == "skipped_env":
        return meta, {}, False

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
    if manifest_status != "ok":
        return meta, {}, False

    _require(meta.get("inputs") == expected_inputs, f"{test['id']}: input hash check mismatch in meta.json")
    _require(
        meta.get("ranks") == test["ranks"] and meta.get("launcher") == test["launcher"],
        f"{test['id']}: unexpected ranks or launcher in meta.json",
    )

    runs = meta.get("runs")
    _require(isinstance(runs, list), f"{test['id']}: missing runs list in meta.json")
    short_repeats = (
        meta.get("repeats") != test["repeats"] or len(runs) != test["repeats"]
    )

    seen = defaultdict(Counter)
    loaded = {}
    for rep_idx, record in enumerate(runs):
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
    return meta, loaded, short_repeats


def judge_bundle(batch_dir, bundle_dir, request_commit=None):
    """Judge a complete `t06-ring-nontma-002` GPU result bundle."""
    batch, manifest, env_info = validate_and_load_bundle(batch_dir, bundle_dir, request_commit)
    try:
        require_platform(batch, bundle_dir)
    except (OSError, ValueError) as err:
        raise BundleError(str(err)) from err

    bundle_dir = Path(bundle_dir)
    test_reports = []

    for test in batch["tests"]:
        test_id = test["id"]
        launch = test["launch"]
        case_kind = launch["case"]
        status = manifest["tests"][test_id]
        meta, loaded, short_repeats = _validate_test_meta(test, bundle_dir / test_id, status)
        pred_info = PREDICTED_VERDICTS.get(test_id, {})

        if status == "skipped_env":
            entry = {
                "id": test_id,
                "case": case_kind,
                "coverage": "single_node",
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
                "case": case_kind,
                "coverage": "single_node",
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
                "case": case_kind,
                "coverage": "single_node",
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
                "case": case_kind,
                "coverage": "single_node",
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
            classes = set()
            if short_repeats:
                classes.add("short_repeats")
            output_reports = {}
            guard_observations = {}

            for rank in range(test["ranks"]):
                for spec in test["outputs"]:
                    name = spec["name"]
                    key = f"rank{rank}/{name}"
                    distinct_map = meta["distinct"].get(key, {})
                    flaky = len(distinct_map) != 1
                    if flaky:
                        classes.add("flaky")

                    per_digest = []
                    all_ok = bool(distinct_map)
                    for digest, reps in distinct_map.items():
                        gpu = loaded[key, digest]
                        if name == "guard":
                            ok, cat, obs_info = evaluate_guard_region(
                                gpu, sentinel_hex=spec.get("sentinel")
                            )
                            guard_observations[key] = obs_info
                            detail = obs_info["detail"]
                            if not ok:
                                all_ok = False
                                classes.add(cat)
                        elif name == "output":
                            ref = expected_per_rank[rank]["output"]
                            ok, cat, detail = _judge_bf16_exact_output(
                                gpu, ref, spec.get("sentinel")
                            )
                            if not ok:
                                all_ok = False
                                classes.add(cat)
                        else:
                            ref = expected_per_rank[rank][name]
                            ok, cat, detail = _judge_exact_tensor(
                                gpu, ref, spec.get("sentinel")
                            )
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
                        "repeat_bit_identical": not flaky and bool(distinct_map),
                        "distinct_count": len(distinct_map),
                        "observed": per_digest,
                    }

            a8_errors = a8_link_failures(batch, test, meta)
            if a8_errors:
                classes.add("platform_a8")
            verdict = "pass" if not classes else "mismatch"
            entry = {
                "id": test_id,
                "case": case_kind,
                "coverage": "single_node",
                "gpu_status": status,
                "verdict": verdict,
                "classes": sorted(classes),
                "repeats_expected": test["repeats"],
                "repeats_observed": len(meta.get("runs", [])),
                "predicted": pred_info.get("predicted"),
                "reference": pred_info.get("reference"),
                "guard_observations": guard_observations,
                "outputs": output_reports,
            }
            if a8_errors:
                entry["a8_failures"] = a8_errors

        test_reports.append(entry)

    passed = all(e["verdict"] == "pass" for e in test_reports)
    return {
        "batch_id": BATCH_ID,
        "request_commit": manifest.get("request_commit"),
        "passed": passed,
        "comparison_rule": (
            "exact BF16 sum bit-for-bit equality (pure Python stdlib reference, "
            "no tolerance band, no floating-point accuracy claim) + untouched guard region"
        ),
        "tests": test_reports,
        "env": {k: env_info.get(k) for k in ("gpus", "driver", "cuda", "python", "versions")},
    }


def render_markdown(report):
    lines = [
        f"Batch `{report['batch_id']}` (request commit `{report['request_commit']}`)",
        "",
        f"Comparison rule: {report['comparison_rule']}.",
        "",
        "| Test | Coverage | GPU status | Repeats | Verdict | Guard observation | Classes |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for entry in report["tests"]:
        cls = ", ".join(entry["classes"]) if entry["classes"] else "—"
        reps = (
            f"{entry.get('repeats_observed', '—')}/{entry.get('repeats_expected', REPEATS)}"
            if "repeats_observed" in entry
            else "—"
        )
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
            f"{reps} | {entry['verdict']} | {obs_summary} | {cls} |"
        )
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "bundle",
        nargs="?",
        type=Path,
        help="path to results/t06-ring-nontma-002 bundle",
    )
    parser.add_argument("--batch", type=Path, default=HERE, help="path to batch directory")
    parser.add_argument("--request-commit", help="expected 40-hex request commit SHA")
    parser.add_argument("--json", dest="as_json", action="store_true", help="emit JSON report")
    parser.add_argument(
        "--write-batch", action="store_true", help="regenerate batch.json in --batch"
    )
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
