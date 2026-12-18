#!/usr/bin/env python3
"""Offline development-side judge and batch generator for `moe-reduce-002` (Issue #2085).

Evaluates protocol-1 GPU result bundles exercising D5 (`moe_reduce_ar.py`
original and `moe_reduce_ar_fixed.py` repaired, nonpersistent producer
`moe_gather_ar_grouped_gemm_kernel` with `BLOCK_SIZE_K = 64` and masked K-tail
loads without `other=`) on one NVLink pair of two H800 GPUs (`sm_90`, `gpus=2`,
`nodes=1`, `env="triton-dist"` at pinned commit `7908e4ea`).

Tests per variant (`original` and `fixed`):
  - `control_k64`: `K = 64` (`K % 64 == 0`, zero masked-off K-tail lanes)
  - `ktail_k72`:   `K = 72` (`K % 64 == 8`, 16-byte-aligned row stride, 56 masked-off K-tail lanes)
  - `ktail_k65`:   `K = 65` (`K % 64 == 1`, 2-byte-aligned row stride, 63 masked-off K-tail lanes)

Inputs are deterministic exact `{-1.0, +1.0}` BF16 integers with `expert_weight = 1.0`,
so every intermediate GEMM product, local top-k sum, and 2-rank allreduce output
is an exact integer in `[-256, 256]` representable in BF16 with zero rounding.
The independent pure-Python reference explicitly zero-fills masked-off K-tail
lanes `k in [K, cdiv(K, 64) * 64)` (`other = 0.0` semantics) and compares
`reduced` bit-for-bit against every repeat on every rank.

Neutral protocol-1 verdict values (per variant and overall batch):
  - `observed_inconsistent`: a variant's `K = 64` control passes cleanly
    (`observed_consistent`) and at least one of its `K % 64 != 0` cases differs
    from the zero-filled reference.
  - `observed_consistent`: every `K = 64` control and every `K % 64 != 0` case
    passes cleanly and matches the zero-filled reference bit-for-bit across all
    repeats and ranks.
  - `unavailable`: GPU/runtime unavailable (`skipped_env`), platform/A8/
    `launch_mode`/sentinel/error failure, or a `K = 64` control did not pass
    cleanly (with no variant showing clean control + K-tail inconsistency).

Scope note:
  - Empirical GPU observations on one H800 / Triton build never define semantics
    and never discharge the Lean `BLOCK_SIZE_K | K` precondition across other
    compiler builds, schedules, or architectures.

Usage:
    PYTHONPATH=scripts python3 experiments/interp_gpu/batches/moe-reduce-002/judge.py \\
        <bundle-dir> [--batch <batch-dir>] [--request-commit <40-hex>] [--json]
    PYTHONPATH=scripts python3 experiments/interp_gpu/batches/moe-reduce-002/judge.py --write-batch

Exit codes:
    0  overall verdict is `observed_consistent`
    1  overall verdict is `observed_inconsistent` or `unavailable`
    2  request or result bundle is missing, incomplete, corrupt, or fails DL-03
       platform metadata validation
"""
import argparse
from collections import Counter, defaultdict
import json
import math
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

BATCH_ID = "moe-reduce-002"
ENTRY = "experiments/interp_gpu/batches/moe-reduce-002/harness.py::run"
UPSTREAM_COMMIT = "7908e4ea9010bb2238f9f05b28c904fd4b71c60a"

D5_ORIG_SHA256 = "eb6db5e0dde75a6aa4fa90c838c392bc7ee6828382869144570d54558c5bb488"
D5_FIXED_SHA256 = "503ebdbe02cde28dd06a8b1cd4673717694dd7df09e3aea07839b499e2772a79"

BLOCK_SIZE_K = 64
HEX40 = re.compile(r"^[0-9a-f]{40}$")
HEX64 = re.compile(r"^[0-9a-f]{64}$")
REQUIRED_VERSIONS = ("torch", "triton", "triton_dist", "nvshmem_library", "nvshmem_bindings")
REQUIRED_MACHINE_FIELDS = ("python", "cuda", "driver")
VALID_VERDICTS = ("observed_consistent", "observed_inconsistent", "unavailable")

BATCH_TIMEOUT_S = 600
TEST_TIMEOUT_S = 300
EXPECT_USE_COOP = 1
EXPECT_GRID_X = 32

INTERPRETATION_BOUNDARY = (
    "Empirical GPU observation only on the recorded H800 sm_90 platform and "
    "Triton-distributed 7908e4ea build. An 'observed_consistent' outcome shows "
    "only that the observed runs matched the zero-filled K-tail reference; it "
    "does not define Triton undefined-lane semantics or discharge the Lean "
    "BLOCK_SIZE_K | K precondition across other compiler builds or hardware. "
    "An 'observed_inconsistent' outcome records that at least one K % 64 != 0 "
    "run differed from the zero-filled reference while the K = 64 control passed."
)

# Geometry shared across all 6 cases (only K varies across control_k64 / ktail_k72 / ktail_k65).
# With ntokens = 32, N = 512, n_chunks = 2: N_per_chunk = 256, block_size_m = 32,
# so blocks_m = 1 and blocks_n_per_chunk = 1 in reduce_topk_allreduce_kernel (single
# local-reduction tile on CTA 0, isolating K-tail behavior from multi-CTA consumer scheduling).
BASE_GEOM = {
    "ntokens": 32,
    "ntokens_logical": 16,
    "tok_repeat": 2,
    "topk": 2,
    "num_experts": 4,
    "N": 512,
    "N_logical": 8,
    "col_repeat": 64,
    "n_chunks": 2,
    "rounds": 2,
    "persistent": False,
}

CASE_SPECS = (
    ("control_k64", "control", "normal", 64, 6400),
    ("ktail_k72", "ktail", "boundary", 72, 6500),
    ("ktail_k65", "ktail", "boundary", 65, 6600),
)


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


def _make_case_inputs(cls, seed_base, k_dim):
    t_log = BASE_GEOM["ntokens_logical"]
    topk = BASE_GEOM["topk"]
    num_experts = BASE_GEOM["num_experts"]
    n_log = BASE_GEOM["N_logical"]

    ce_gen = {"class": cls, "seed": seed_base + 2, "low": 0, "high": num_experts - 1}
    ce_tensor = gen_inputs.generate("int32", [2, t_log, topk], ce_gen)
    ce_vals, _ = interp_compare.decode(ce_tensor)
    per_rank_slots = t_log * topk
    for r in range(2):
        seen = set(ce_vals[r * per_rank_slots:(r + 1) * per_rank_slots])
        if seen != set(range(num_experts)):
            raise ValueError(
                f"seed {seed_base + 2} does not cover all {num_experts} experts on rank {r}: {sorted(seen)}"
            )

    return [
        _input_spec(
            "x_codes",
            "int8",
            [2, t_log, topk, k_dim],
            {"class": cls, "seed": seed_base, "low": 0, "high": 1},
        ),
        _input_spec(
            "w_codes",
            "int8",
            [2, num_experts, k_dim, n_log],
            {"class": cls, "seed": seed_base + 1, "low": 0, "high": 1},
        ),
        {
            "name": "chosen_experts",
            "dtype": "int32",
            "shape": [2, t_log, topk],
            "gen": ce_gen,
            "sha256": ce_tensor.sha256(),
        },
    ]


def build_batch_spec():
    """Construct the canonical protocol-1 `moe-reduce-002` request dictionary."""
    case_inputs = {
        case_name: _make_case_inputs(cls, seed_base, k_dim)
        for case_name, _role, cls, k_dim, seed_base in CASE_SPECS
    }

    tests = []
    for variant in ("original", "fixed"):
        for case_name, role, cls, k_dim, _seed_base in CASE_SPECS:
            tests.append({
                "id": f"d5/{variant}/{case_name}",
                "frontend": "triton-dist",
                "entry": ENTRY,
                "ledger_rows": ["D5"],
                "launch": {
                    "row": "D5",
                    "variant": variant,
                    "path": "allreduce",
                    "role": role,
                    "case": case_name,
                    "input_set": cls,
                    **BASE_GEOM,
                    "K": k_dim,
                },
                "inputs": case_inputs[case_name],
                "outputs": [
                    {"name": "launch_mode", "dtype": "int32", "shape": [10], "sentinel": "0x80000000"},
                    {
                        "name": "reduced",
                        "dtype": "bf16",
                        "shape": [BASE_GEOM["ntokens"], BASE_GEOM["N"]],
                        "sentinel": "0x7fcd",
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
            "Issue #2085 (candidate from #2073): protocol-1 single-node distributed GPU batch exercising D5 (bench/dist/moe/moe_reduce_ar/moe_reduce_ar.py original and moe_reduce_ar_fixed.py repaired, nonpersistent producer moe_gather_ar_grouped_gemm_kernel with BLOCK_SIZE_K=64 and masked K-tail loads without other=) on one idle NVLink pair of two H800 sm_90 GPUs (nodes=1, gpus=2, env=triton-dist at pinned commit 7908e4ea9010bb2238f9f05b28c904fd4b71c60a, 3 fresh repeats per test, rounds=2 per repeat).",
            "Each variant runs a K=64 control (K % 64 == 0, zero masked-off K-tail lanes) and two K-tail cases: K=72 (72 % 64 == 8, 16-byte-aligned row stride, 56 masked-off K-tail lanes) and K=65 (65 % 64 == 1, 2-byte-aligned row stride, 63 masked-off K-tail lanes).",
            "Inputs are deterministic exact {-1.0, +1.0} BF16 integers constructed from pinned {0, 1} int8 codes with expert_weight=1.0, keeping every intermediate GEMM product, top-k sum, and cross-rank allreduce output an exact integer in [8, 160] representable bit-for-bit in BF16 with zero rounding ambiguity.",
            "With ntokens=32, N=512, n_chunks=2, reduce_topk_allreduce_kernel uses block_size_m=32 and block_size_n=256 (1 local-reduction tile on CTA 0), isolating K-tail masked-load behavior cleanly on both original and repaired D5 files.",
            INTERPRETATION_BOUNDARY,
            "All judging happens offline via experiments/interp_gpu/batches/moe-reduce-002/judge.py with DL-03 platform metadata and A8 P2P native-atomic checks.",
        ],
        "tests": tests,
    }


def _bf16_bits_exact_int(value):
    """Encode an exact BF16 integer in [-256, 256] and assert zero rounding."""
    if not isinstance(value, int):
        raise ValueError(f"expected exact integer, got {value!r}")
    if not (-256 <= value <= 256):
        raise ValueError(f"integer {value} exceeds exact BF16 integer range [-256, 256]")
    raw = gen_inputs.encode_float("bf16", float(value))
    decoded = interp_compare.decode(Tensor("bf16", (1,), raw))[0][0]
    if decoded != float(value):
        raise ValueError(f"integer {value} rounded in BF16 (decoded {decoded!r})")
    return raw


def _unpack_int32(tensor):
    if tensor.dtype != "int32":
        raise ValueError(f"expected int32 tensor, got {tensor.dtype}")
    count = len(tensor.data) // 4
    return list(struct.unpack(f"<{count}i", tensor.data))


def _pack_exact_bf16_matrix(rows, tok_repeat, col_repeat):
    """Expand logical (R_l, C_l) exact integer values by (tok_repeat, col_repeat) into BF16."""
    out = bytearray()
    for row in rows:
        row_bytes = bytearray()
        for val in row:
            word = _bf16_bits_exact_int(val)
            row_bytes += word * col_repeat
        out += row_bytes * tok_repeat
    return Tensor("bf16", (len(rows) * tok_repeat, len(rows[0]) * col_repeat), bytes(out))


def build_exact_logical_inputs(test):
    """Regenerate pinned inputs and reconstruct exact logical integer (x, weights, chosen_experts).

    Returns `(x_by_rank, w_by_rank, ce_by_rank)` where:
      - `x_by_rank[r][t][s][k]` is in `{-1, +1}` for `0 <= k < K`
      - `w_by_rank[r][e][k][c]` is in `{-1, +1}` for `0 <= k < K`
      - `ce_by_rank[r][t][s]` is in `[0, num_experts - 1]`
    """
    by_name = {}
    for spec in test["inputs"]:
        tensor = gen_inputs.generate(spec["dtype"], spec["shape"], spec["gen"])
        if tensor.sha256() != spec["sha256"]:
            raise BundleError(f"{test['id']}: regenerated input {spec['name']} hash mismatch")
        by_name[spec["name"]] = tensor

    launch = test["launch"]
    ranks = int(test["ranks"])
    t_log = int(launch["ntokens_logical"])
    topk = int(launch["topk"])
    num_experts = int(launch["num_experts"])
    k_dim = int(launch["K"])
    n_log = int(launch["N_logical"])

    x_codes, _ = interp_compare.decode(by_name["x_codes"])
    w_codes, _ = interp_compare.decode(by_name["w_codes"])
    ce_vals, _ = interp_compare.decode(by_name["chosen_experts"])

    x_by_rank = []
    w_by_rank = []
    ce_by_rank = []
    for r in range(ranks):
        r_x = []
        r_ce = []
        for t in range(t_log):
            t_x = []
            t_ce = []
            for s in range(topk):
                slot_idx = (r * t_log + t) * topk + s
                t_ce.append(int(ce_vals[slot_idx]))
                base = slot_idx * k_dim
                row = []
                for k in range(k_dim):
                    if 8 <= k < 48:
                        val = 1
                    elif 48 <= k < 64:
                        val = -1
                    else:
                        val = 2 * int(x_codes[base + k]) - 1
                    row.append(val)
                t_x.append(row)
            r_x.append(t_x)
            r_ce.append(t_ce)
        x_by_rank.append(r_x)
        ce_by_rank.append(r_ce)

        r_w = []
        w_rank_base = r * num_experts * k_dim * n_log
        for e in range(num_experts):
            e_base = w_rank_base + e * k_dim * n_log
            e_mat = []
            for k in range(k_dim):
                k_base = e_base + k * n_log
                if 8 <= k < 64:
                    e_mat.append([1] * n_log)
                else:
                    e_mat.append([2 * int(w_codes[k_base + c]) - 1 for c in range(n_log)])
            r_w.append(e_mat)
        w_by_rank.append(r_w)

    return x_by_rank, w_by_rank, ce_by_rank


def compute_d5_reference(test, *, tail_a_fill=0, tail_b_fill=0, reuse_k0_tail=False):
    """Independent pure-Python D5 reference over K-tiles of size `BLOCK_SIZE_K = 64`.

    By default (`tail_a_fill=0, tail_b_fill=0, reuse_k0_tail=False`), every
    masked-off K-tail lane `k in [K, cdiv(K, 64) * 64)` is explicitly zero-filled
    (`other = 0.0` semantics). Optional non-zero tail parameters model masked-off
    lane leakage for CPU self-tests.
    """
    launch = test["launch"]
    ranks = int(test["ranks"])
    t_log = int(launch["ntokens_logical"])
    tok_rep = int(launch["tok_repeat"])
    topk = int(launch["topk"])
    k_dim = int(launch["K"])
    n_log = int(launch["N_logical"])
    col_rep = int(launch["col_repeat"])

    k_tiles = (k_dim + BLOCK_SIZE_K - 1) // BLOCK_SIZE_K
    k_padded = k_tiles * BLOCK_SIZE_K

    x_by_rank, w_by_rank, ce_by_rank = build_exact_logical_inputs(test)

    local_sum = []
    for r in range(ranks):
        r_rows = []
        for t in range(t_log):
            slot_outs = []
            for s in range(topk):
                expert = ce_by_rank[r][t][s]
                x_row = x_by_rank[r][t][s]
                w_e = w_by_rank[r][expert]
                c_row = []
                for c in range(n_log):
                    acc = 0
                    for k in range(k_padded):
                        if k < k_dim:
                            a_val = x_row[k]
                            b_val = w_e[k][c]
                        elif reuse_k0_tail:
                            prev_lane = k % BLOCK_SIZE_K
                            a_val = x_row[prev_lane]
                            b_val = w_e[prev_lane][c]
                        else:
                            a_val = int(tail_a_fill)
                            b_val = int(tail_b_fill)
                        acc += a_val * b_val
                    # Verify exact BF16 representation of per-slot grouped GEMM output.
                    _bf16_bits_exact_int(acc)
                    c_row.append(acc)
                slot_outs.append(c_row)

            tok_row = []
            for c in range(n_log):
                total = sum(slot_outs[s][c] for s in range(topk))
                _bf16_bits_exact_int(total)
                tok_row.append(total)
            r_rows.append(tok_row)
        local_sum.append(r_rows)

    final_rows = []
    for t in range(t_log):
        row = []
        for c in range(n_log):
            val = sum(local_sum[r][t][c] for r in range(ranks))
            _bf16_bits_exact_int(val)
            row.append(val)
        final_rows.append(row)

    full_tensor = _pack_exact_bf16_matrix(final_rows, tok_rep, col_rep)
    return {r: full_tensor for r in range(ranks)}


_REF_CACHE = {}


def reference_outputs(test):
    """Cached exact zero-filled K-tail per-rank BF16 reference tensors for `test`."""
    launch = test["launch"]
    cache_key = (
        launch["ntokens_logical"],
        launch["tok_repeat"],
        launch["topk"],
        launch["num_experts"],
        launch["K"],
        launch["N_logical"],
        launch["col_repeat"],
        tuple((spec["name"], spec["sha256"]) for spec in test["inputs"]),
    )
    if cache_key not in _REF_CACHE:
        _REF_CACHE[cache_key] = compute_d5_reference(test)
    return _REF_CACHE[cache_key]


def _check_launch_mode(values, *, test_id, rank, ranks):
    errors = []
    if len(values) != 10:
        return [f"{test_id} rank {rank}: expected 10 launch_mode ints, got {len(values)}"]
    r, w, major, minor, sup, opt, kw_coop, kw_use, grid_x, comp_coop = values
    if r != rank or w != ranks:
        errors.append(f"{test_id} rank {rank}: rank/world mismatch ({r}, {w}) != ({rank}, {ranks})")
    if (major, minor) < (3, 3):
        errors.append(f"{test_id} rank {rank}: triton version {major}.{minor} < 3.3 (non-cooperative fallback)")
    if sup != 1:
        errors.append(f"{test_id} rank {rank}: support_launch_cooperative_grid={sup} != 1")
    if opt != 1:
        errors.append(f"{test_id} rank {rank}: launch_cooperative_grid_options missing launch_cooperative_grid=True")
    if kw_coop != 1:
        errors.append(f"{test_id} rank {rank}: observed kwarg launch_cooperative_grid={kw_coop} != 1")
    if kw_use != EXPECT_USE_COOP:
        errors.append(f"{test_id} rank {rank}: observed kwarg use_cooperative={kw_use} != {EXPECT_USE_COOP}")
    if grid_x != EXPECT_GRID_X:
        errors.append(f"{test_id} rank {rank}: observed grid_x={grid_x} != {EXPECT_GRID_X}")
    if comp_coop == 0:
        errors.append(f"{test_id} rank {rank}: compiled metadata.launch_cooperative_grid is False")
    elif comp_coop not in (-1, 1):
        errors.append(f"{test_id} rank {rank}: invalid compiled_coop sentinel {comp_coop}")
    return errors


def _compare_exact_reduced(gpu, ref, sentinel_hex):
    """Compare GPU BF16 output bit-for-bit against the exact zero-filled BF16 reference."""
    sentinel_word = int(sentinel_hex, 16) if sentinel_hex is not None else None
    sentinel_count = 0
    if sentinel_word is not None:
        raw_words = struct.unpack(f"<{len(gpu.data) // 2}H", gpu.data)
        sentinel_count = sum(1 for w in raw_words if w == sentinel_word)

    if sentinel_count > 0:
        return "sentinel", {
            "exact_match": False,
            "sentinel_count": sentinel_count,
            "ref_sha256": ref.sha256(),
        }

    if gpu.data == ref.data:
        return "exact", {
            "exact_match": True,
            "sentinel_count": 0,
            "diff_elements": 0,
            "nan_inf_count": 0,
            "max_abs_diff": 0.0,
            "ref_sha256": ref.sha256(),
        }

    gpu_vals, _ = interp_compare.decode(gpu)
    ref_vals, _ = interp_compare.decode(ref)
    cols = ref.shape[1]
    diff_elements = 0
    nan_inf_count = 0
    max_abs_diff = 0.0
    first_mismatch = None
    for idx, (gv, rv) in enumerate(zip(gpu_vals, ref_vals)):
        if not math.isfinite(gv):
            nan_inf_count += 1
            diff_elements += 1
            if first_mismatch is None:
                first_mismatch = {
                    "row": idx // cols,
                    "col": idx % cols,
                    "observed": str(gv),
                    "expected": rv,
                }
        elif gv != rv:
            diff_elements += 1
            d = abs(gv - rv)
            if d > max_abs_diff:
                max_abs_diff = d
            if first_mismatch is None:
                first_mismatch = {
                    "row": idx // cols,
                    "col": idx % cols,
                    "observed": gv,
                    "expected": rv,
                }

    return "value_diff", {
        "exact_match": False,
        "sentinel_count": 0,
        "diff_elements": diff_elements,
        "nan_inf_count": nan_inf_count,
        "max_abs_diff": max_abs_diff,
        "first_mismatch": first_mismatch,
        "ref_sha256": ref.sha256(),
    }


def _load_json(path, label):
    _require(path.is_file(), f"missing {label}: {path.name}")
    try:
        data = json.loads(path.read_text())
    except json.JSONDecodeError as err:
        raise BundleError(f"corrupt JSON in {label}: {err}") from err
    _require(isinstance(data, dict), f"{label} must be a JSON object")
    return data


def validate_and_load_bundle(batch_dir, bundle_dir, request_commit=None):
    """Validate protocol-1 bundle structure, environment pins, and machine evidence."""
    batch_dir, bundle_dir = Path(batch_dir), Path(bundle_dir)
    try:
        batch = gpurun_run.load_batch(batch_dir)
    except Exception as err:
        raise BundleError(f"invalid batch request: {err}") from err
    _require(
        batch["batch_id"] == BATCH_ID and batch["mode"] == "dist",
        f"unexpected batch_id {batch['batch_id']!r} or mode {batch['mode']!r}",
    )
    _require((bundle_dir / "DONE").is_file(), "incomplete bundle: missing DONE file")
    manifest = _load_json(bundle_dir / "manifest.json", "manifest.json")
    env_info = _load_json(bundle_dir / "env.json", "env.json")

    _require(
        manifest.get("protocol") == 1
        and manifest.get("mode") == "dist"
        and manifest.get("batch_id") == BATCH_ID,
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
        meta.get("topology") is None and "logical_nodes" not in meta and "local_ranks" not in meta,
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


def _classify_variant(entries):
    """Compute a single neutral protocol-1 verdict for one D5 variant (`original` or `fixed`)."""
    controls = [e for e in entries if e["role"] == "control"]
    ktails = [e for e in entries if e["role"] == "ktail"]
    if not controls or not ktails:
        return "unavailable", ["missing_control_or_ktail"]

    control_reasons = []
    for ctrl in controls:
        if ctrl["observation"] != "observed_consistent":
            control_reasons.append(f"{ctrl['id']}:{ctrl['observation']}")
    if control_reasons:
        return "unavailable", control_reasons

    inconsistent = [e["id"] for e in ktails if e["observation"] == "observed_inconsistent"]
    if inconsistent:
        return "observed_inconsistent", inconsistent

    unavailable = [e["id"] for e in ktails if e["observation"] != "observed_consistent"]
    if unavailable:
        return "unavailable", unavailable

    return "observed_consistent", []


def judge_bundle(batch_dir, bundle_dir, request_commit=None):
    """Judge a complete `moe-reduce-002` GPU result bundle."""
    batch, manifest, env_info = validate_and_load_bundle(batch_dir, bundle_dir, request_commit)
    try:
        require_platform(batch, bundle_dir)
    except (OSError, ValueError) as error:
        raise BundleError(str(error)) from error

    bundle_dir = Path(bundle_dir)
    test_reports = []
    by_variant = defaultdict(list)

    for test in batch["tests"]:
        test_id = test["id"]
        launch = test["launch"]
        variant = launch["variant"]
        role = launch["role"]
        k_dim = int(launch["K"])
        status = manifest["tests"][test_id]
        meta, loaded = _validate_test_meta(test, bundle_dir / test_id, status)

        if status != "ok":
            entry = {
                "id": test_id,
                "variant": variant,
                "role": role,
                "K": k_dim,
                "gpu_status": status,
                "observation": "unavailable",
                "classes": [status],
                "reasons": list(meta.get("reasons", [])) if isinstance(meta.get("reasons"), list) else [],
                "outputs": {},
            }
        else:
            refs = reference_outputs(test)
            classes = set()
            output_reports = {}
            launch_modes = {}
            launch_mode_errors = []
            sentinel_hit = False
            value_diff_hit = False

            for rank in range(test["ranks"]):
                for spec in test["outputs"]:
                    name = spec["name"]
                    key = f"rank{rank}/{name}"
                    distinct_map = meta["distinct"][key]
                    flaky = len(distinct_map) > 1
                    if flaky:
                        classes.add("flaky")

                    per_digest = []
                    all_exact = True
                    for digest, rep_count in distinct_map.items():
                        gpu = loaded[key, digest]
                        if name == "launch_mode":
                            lm_vals = _unpack_int32(gpu)
                            launch_modes[f"{key}/{digest[:8]}"] = lm_vals
                            errs = _check_launch_mode(
                                lm_vals,
                                test_id=test_id,
                                rank=rank,
                                ranks=test["ranks"],
                            )
                            ok = not errs
                            kind = "valid" if ok else "launch_mode"
                            detail = {"launch_mode": lm_vals, "errors": errs}
                            if not ok:
                                all_exact = False
                                classes.add("launch_mode")
                                launch_mode_errors.extend(errs)
                        elif name == "reduced":
                            kind, detail = _compare_exact_reduced(gpu, refs[rank], spec.get("sentinel"))
                            ok = kind == "exact"
                            if kind == "sentinel":
                                all_exact = False
                                sentinel_hit = True
                                classes.add("sentinel")
                            elif kind == "value_diff":
                                all_exact = False
                                value_diff_hit = True
                                classes.add("ktail_value_diff" if role == "ktail" else "control_value_diff")
                        else:
                            raise BundleError(f"{test_id}: unexpected output {name!r}")

                        per_digest.append({
                            "sha256": digest,
                            "repeats": rep_count,
                            "exact": ok,
                            "kind": kind,
                            "detail": detail,
                        })

                    output_reports[key] = {
                        "exact": all_exact and not flaky,
                        "flaky": flaky,
                        "repeat_bit_identical": not flaky,
                        "distinct_count": len(distinct_map),
                        "observed": per_digest,
                    }

            a8_errors = a8_link_failures(batch, test, meta)
            if a8_errors:
                classes.add("platform_a8")

            if launch_mode_errors or a8_errors or sentinel_hit:
                observation = "unavailable"
            elif value_diff_hit or "flaky" in classes:
                observation = "observed_inconsistent"
            else:
                observation = "observed_consistent"

            entry = {
                "id": test_id,
                "variant": variant,
                "role": role,
                "K": k_dim,
                "gpu_status": status,
                "observation": observation,
                "classes": sorted(classes),
                "repeats": test["repeats"],
                "launch_modes": launch_modes,
                "outputs": output_reports,
            }
            if launch_mode_errors:
                entry["launch_mode_errors"] = launch_mode_errors
            if a8_errors:
                entry["a8_failures"] = a8_errors

        test_reports.append(entry)
        by_variant[variant].append(entry)

    variant_summary = {}
    for variant in ("original", "fixed"):
        v_verdict, v_detail = _classify_variant(by_variant.get(variant, []))
        assert v_verdict in VALID_VERDICTS
        variant_summary[f"D5/{variant}"] = {
            "verdict": v_verdict,
            "detail": v_detail,
        }

    v_verdicts = [info["verdict"] for info in variant_summary.values()]
    if "observed_inconsistent" in v_verdicts:
        overall_verdict = "observed_inconsistent"
    elif all(v == "observed_consistent" for v in v_verdicts):
        overall_verdict = "observed_consistent"
    else:
        overall_verdict = "unavailable"
    assert overall_verdict in VALID_VERDICTS

    return {
        "batch_id": BATCH_ID,
        "request_commit": manifest.get("request_commit"),
        "verdict": overall_verdict,
        "interpretation_boundary": INTERPRETATION_BOUNDARY,
        "variants": variant_summary,
        "tests": test_reports,
        "env": {k: env_info.get(k) for k in ("gpus", "driver", "cuda", "python", "versions")},
    }


def render_markdown(report):
    lines = [
        f"Batch `{report['batch_id']}` (request commit `{report['request_commit']}`)",
        "",
        f"Overall verdict: `{report['verdict']}`",
        "",
        f"> {report['interpretation_boundary']}",
        "",
        "| Variant | Verdict | Notes |",
        "| --- | --- | --- |",
    ]
    for variant_key, info in report["variants"].items():
        detail = ", ".join(info["detail"]) if info["detail"] else "—"
        lines.append(f"| {variant_key} | `{info['verdict']}` | {detail} |")
    lines.extend([
        "",
        "| Test | Role | K | GPU status | Observation | Repeat bit-identical | Classes |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ])
    for entry in report["tests"]:
        cls = ", ".join(entry["classes"]) if entry["classes"] else "—"
        outs = entry.get("outputs", {})
        rep_id = (
            "yes"
            if outs and all(o.get("repeat_bit_identical") for o in outs.values())
            else ("no" if outs else "—")
        )
        lines.append(
            f"| {entry['id']} | {entry['role']} | {entry['K']} | {entry['gpu_status']} | "
            f"`{entry['observation']}` | {rep_id} | {cls} |"
        )
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", nargs="?", type=Path, help="path to results/moe-reduce-002 bundle")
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
    return 0 if report["verdict"] == "observed_consistent" else 1


if __name__ == "__main__":
    raise SystemExit(main())
