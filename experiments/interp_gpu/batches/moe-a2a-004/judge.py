#!/usr/bin/env python3
"""Development-side exact judge and batch generator for `moe-a2a-004` (Issue #2498).

Pure Python standard-library offline judge (no torch or numpy required) for the
repaired D2 dispatch kernel (`all_to_all_vdev_2d_offset_fixed.py`, V1 cw split-loop
repair with post-get `barrier_on_this_grid` at L292 and write-back loop L293-295)
across normal and boundary splits at the `moe-a2a-002` D2 geometry, 10 repeats
each, 2 context-reused rounds per repeat.

Enforces:
- DL-03 platform evidence (`platform_facts.require_platform`) and A8 native P2P
  atomic support (`platform_facts.a8_link_failures`) on both directed NVLink edges
- H800 `sm_90`, single-host (`nodes == 1`), `triton-dist` environment and software pins
- Full 10-repeat completion (`short_repeats` -> verdict `inconclusive`, exit `1`)
- Untouched sentinel rejection on every output tensor (`0x80000000` for `int32`,
  `0x7fcd` for `bf16`, rejecting both wholly and partially untouched buffers)
- Zero flakiness across all 10 repeats (`len(distinct) == 1` for every output)
- Exact cooperative `launch_mode` validation (matching `moe-coop-launch-002`/`-003`)
- Bit-exact / 0-ULP row-by-row comparison against the pure-Python exact D2 dispatch
  reference for `out_r0`, `out_r1`, `offsets_r0`, `offsets_r1`, `source_offset_r0`,
  `source_offset_r1`, `d2_meta`, and `topology`

Usage:
    PYTHONPATH=scripts python3 experiments/interp_gpu/batches/moe-a2a-004/judge.py \\
        <bundle-dir> [--batch <batch-dir>] [--request-commit <40-hex>] [--json]
    PYTHONPATH=scripts python3 experiments/interp_gpu/batches/moe-a2a-004/judge.py --write-batch

Exit codes:
    0  every test passed (DL-03 platform, env, A8, full 10 repeats, launch_mode,
       no sentinel untouched, exact row-level ref, zero flakiness)
    1  at least one test is inconclusive (`short_repeats`) or failed (`mismatch`,
       sentinel untouched, flaky repeat, A8 failure, launch_mode error, non-ok status)
    2  the request or result bundle is missing, incomplete, corrupt, or fails DL-03
       platform checks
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
from interp import gen_inputs, tensorfile  # noqa: E402

BATCH_ID = "moe-a2a-004"
SUPERSEDES = None
ENTRY = "experiments/interp_gpu/batches/moe-a2a-004/harness.py::run"
REPEATS = 10
HEX40 = re.compile(r"^[0-9a-f]{40}$")
HEX64 = re.compile(r"^[0-9a-f]{64}$")
REQUIRED_VERSIONS = ("torch", "triton", "triton_dist", "nvshmem_library", "nvshmem_bindings")
REQUIRED_MACHINE_FIELDS = ("python", "cuda", "driver")

INT32_SENTINEL = -0x80000000
BF16_SENTINEL_WORD = 0x7FCD

PREDICTED_VERDICTS = {
    "d2/fixed/normal": {
        "predicted": "pass",
        "reference": (
            "TargetLedger D2 row & DL-52 (`all_to_all_vdev_2d_offset_fixed.py` L292-295 "
            "cw split-loop + post-get barrier_on_this_grid repair; signed FinalMemory.headline, "
            "perThread_headline, v1_executed_scan_allToAllV for MAJOR_ALIGN <= 1, A8 K11, "
            "A9 cooperative grid_size=2); exact moe-a2a-002 D2 normal geometry (ne=2, "
            "major_align=1, token_len=64, 2 rounds, 10 repeats); widens #1955 "
            "(moe-coop-launch-003) narrow [8,64] x 2 repeats coverage; matching repeats do not "
            "show race freedom and undocumented E-NV6/D7 quiet reliance after D2:291 remains"
        ),
    },
    "d2/fixed/boundary": {
        "predicted": "pass",
        "reference": (
            "TargetLedger D2 row & DL-52 (`all_to_all_vdev_2d_offset_fixed.py` L292-295; "
            "signed flat-scan scope MAJOR_ALIGN <= 1); exact moe-a2a-002 D2 boundary splits "
            "(ne=3, empty expert rows [0,0], zero-length splits, trailing zero split, "
            "nsplits=6 > grid_size=2, token_len=64, 2 rounds, 10 repeats) held at major_align=1 "
            "within _fixed.py's signed domain (MAJOR_ALIGN=4 belongs to the separate #1627 "
            "all_to_all_vdev_2d_offset_aligned.py repair accepted in moe-a2a-002 #2014); "
            "matching repeats do not show race freedom"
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


def build_batch_spec():
    """Construct the canonical protocol-1 `moe-a2a-004` request dictionary."""
    d2_shapes = {
        "normal": {
            "cls": "normal",
            "seed_r0": 2101,
            "seed_r1": 2102,
            "ne": 2,
            "k": 4,
            "token_len": 64,
            "major_align": 1,
            "grid_size": 2,
            "overflow_factor": 2,
            "send_tokens": 8,
            "max_out_tokens": 12,
            "splits_r0": [
                [[2, 1], [3, 2]],
                [[1, 3], [2, 2]],
            ],
            "splits_r1": [
                [[1, 2], [2, 3]],
                [[3, 1], [1, 3]],
            ],
        },
        "boundary": {
            "cls": "boundary",
            "seed_r0": 2111,
            "seed_r1": 2112,
            "ne": 3,
            "k": 4,
            "token_len": 64,
            "major_align": 1,
            "grid_size": 2,
            "overflow_factor": 2,
            "send_tokens": 6,
            "max_out_tokens": 16,
            # Exact moe-a2a-002 D2 boundary splits: empty expert rows ([0, 0] on rank 0
            # round 0 and rank 1 round 1), zero-length splits, trailing zero split
            # (out_splits[-1] == 0 on rank 1 round 0), and nsplits=6 > grid_size=2
            # (3 iterations per CTA across the repaired L292 grid barrier), kept at
            # major_align=1 within _fixed.py's signed flat-scan domain.
            "splits_r0": [
                [[0, 1, 2], [1, 0, 2]],
                [[0, 2, 1], [2, 1, 0]],
            ],
            "splits_r1": [
                [[2, 1, 0], [0, 2, 1]],
                [[1, 0, 2], [0, 1, 2]],
            ],
        },
    }

    tests = []
    for kind in ("normal", "boundary"):
        cfg = d2_shapes[kind]
        nsplits = 2 * cfg["ne"]
        tests.append({
            "id": f"d2/fixed/{kind}",
            "frontend": "triton-dist",
            "entry": ENTRY,
            "launch": {
                "row": "D2",
                "variant": "fixed",
                "rounds": 2,
                "ne": cfg["ne"],
                "k": cfg["k"],
                "token_len": cfg["token_len"],
                "major_align": cfg["major_align"],
                "grid_size": cfg["grid_size"],
                "overflow_factor": cfg["overflow_factor"],
                "max_out_tokens": cfg["max_out_tokens"],
                "splits_r0": cfg["splits_r0"],
                "splits_r1": cfg["splits_r1"],
            },
            "inputs": [
                _input_spec(
                    "tokens_r0",
                    "int8",
                    [2, cfg["send_tokens"], cfg["token_len"]],
                    {"class": cfg["cls"], "seed": cfg["seed_r0"], "low": 1, "high": 63},
                ),
                _input_spec(
                    "tokens_r1",
                    "int8",
                    [2, cfg["send_tokens"], cfg["token_len"]],
                    {"class": cfg["cls"], "seed": cfg["seed_r1"], "low": -63, "high": -1},
                ),
            ],
            "outputs": [
                {"name": "topology", "dtype": "int32", "shape": [6], "sentinel": "0x80000000"},
                {"name": "launch_mode", "dtype": "int32", "shape": [10], "sentinel": "0x80000000"},
                {"name": "d2_meta", "dtype": "int32", "shape": [4], "sentinel": "0x80000000"},
                {"name": "offsets_r0", "dtype": "int32", "shape": [nsplits], "sentinel": "0x80000000"},
                {"name": "offsets_r1", "dtype": "int32", "shape": [nsplits], "sentinel": "0x80000000"},
                {"name": "source_offset_r0", "dtype": "int32", "shape": [nsplits], "sentinel": "0x80000000"},
                {"name": "source_offset_r1", "dtype": "int32", "shape": [nsplits], "sentinel": "0x80000000"},
                {
                    "name": "out_r0",
                    "dtype": "bf16",
                    "shape": [cfg["max_out_tokens"], cfg["token_len"]],
                    "sentinel": "0x7fcd",
                },
                {
                    "name": "out_r1",
                    "dtype": "bf16",
                    "shape": [cfg["max_out_tokens"], cfg["token_len"]],
                    "sentinel": "0x7fcd",
                },
            ],
            "reference": {"kind": "none"},
            "ranks": 2,
            "launcher": "triton-dist",
            "repeats": REPEATS,
        })

    return {
        "protocol": 1,
        "batch_id": BATCH_ID,
        "mode": "dist",
        "supersedes": SUPERSEDES,
        "requires": {
            "sm": 90,
            "gpus": 2,
            "nodes": 1,
            "env": "triton-dist",
        },
        "timeout_s": 1200,
        "notes": [
            (
                "Issue #2498 (owner list 63 item 7; Refs #1955, #1976, #2014, #1922, #184, #1702, DL-52): "
                "validates the repaired D2 dispatch source "
                "bench/dist/moe/all_to_all_vdev_2d_offset/all_to_all_vdev_2d_offset_fixed.py "
                "(SHA-256 56ab86f4de8e5fe4c4617816705a572a67a6bd78ba3ea74ca95ac02702ebc6f1; V1 cw "
                "split-loop + post-get barrier_on_this_grid at L292-295) with normal and boundary "
                "splits at the moe-a2a-002 D2 geometry, 10 fresh repeats per test, 2 context-reused "
                "rounds per repeat, and a pure-Python exact row-level judge. Widens coverage beyond "
                "#1955 (moe-coop-launch-003), which ran _fixed.py only on one uniform [8,64] case "
                "for 2 repeats; supersedes is null because moe-coop-launch-003 remains valid."
            ),
            (
                "Exclusive pair: no (no timing, small tensors; may run on a partially occupied "
                "NVLink pair per owner list 63 item 5). Platform: single physical host, 2x H800 "
                "sm_90 GPUs, env=triton-dist at pinned 7908e4ea."
            ),
            (
                "Boundary scope note: d2/fixed/normal matches moe-a2a-002's d2/*/normal geometry "
                "verbatim (ne=2, k=4, token_len=64, major_align=1, grid_size=2, max_out_tokens=12, "
                "seeds 2101/2102). d2/fixed/boundary matches moe-a2a-002's d2/*/boundary split "
                "matrices, seeds 2111/2112, ne=3, k=4, token_len=64, grid_size=2, and "
                "max_out_tokens=16 (empty expert rows [0,0], zero splits, trailing zero split, "
                "nsplits=6 > grid_size=2) with major_align=1 so both tests stay strictly within "
                "_fixed.py's signed MAJOR_ALIGN <= 1 flat-scan scope (FinalMemory.headline, "
                "perThread_headline, v1_executed_scan_allToAllV); the separate MAJOR_ALIGN > 1 "
                "aligned-scan repair (#1627) lives in all_to_all_vdev_2d_offset_aligned.py and was "
                "already accepted in moe-a2a-002 (#2014)."
            ),
            (
                "Pre-run predictions: both d2/fixed/normal and d2/fixed/boundary are expected to "
                "pass with bit-exact / 0-ULP row-level equality across all 10 repeats (both rounds, "
                "offsets_r*, source_offset_r*, out_r*, d2_meta, topology, and cooperative "
                "launch_mode) and zero flakiness (len(distinct) == 1). Exact integer payloads "
                "([1,63] in round 0, [-63,-1] in round 1) cast to BF16 with zero rounding (no "
                "floating-point claim)."
            ),
            (
                "Scope boundaries: matching repeats do not show race freedom; single-host NVLink "
                "runs exercise only hardware schedules realized on that pair; undocumented E-NV6/D7 "
                "missing quiet after D2:291 and inter-round send_data retention remain unproved. "
                "DL-52 in documents/TargetLedger.md is updated only after this batch's judged GPU "
                "result. All judging happens on the development side via "
                "experiments/interp_gpu/batches/moe-a2a-004/judge.py."
            ),
        ],
        "tests": tests,
    }


def _unpack_int8_3d(tensor, shape):
    d0, d1, d2 = shape
    if tensor.dtype != "int8" or list(tensor.shape) != [d0, d1, d2]:
        raise ValueError(f"expected int8 {shape}, got {tensor.dtype} {tensor.shape}")
    vals = struct.unpack(f"<{d0 * d1 * d2}b", tensor.data)
    out = []
    idx = 0
    for _ in range(d0):
        mat = []
        for _ in range(d1):
            mat.append(list(vals[idx:idx + d2]))
            idx += d2
        out.append(mat)
    return out


def _unpack_int32(tensor):
    if tensor.dtype != "int32":
        raise ValueError(f"expected int32 tensor, got {tensor.dtype}")
    count = len(tensor.data) // 4
    return list(struct.unpack(f"<{count}i", tensor.data))


def _unpack_bf16_words_2d(tensor):
    if tensor.dtype != "bf16" or len(tensor.shape) != 2:
        raise ValueError(f"expected 2D bf16 tensor, got {tensor.dtype} {tensor.shape}")
    nrows, ncols = tensor.shape
    words = struct.unpack(f"<{nrows * ncols}H", tensor.data)
    return [list(words[r * ncols:(r + 1) * ncols]) for r in range(nrows)]


def _bf16_bits_from_int(val):
    """Exact BF16 bit pattern for an integer in [-256, 256]."""
    bits = struct.unpack("<I", struct.pack("<f", float(val)))[0]
    if bits & 0xFFFF != 0:
        raise ValueError(f"integer {val} is not exact in bf16")
    return bits >> 16


def _pack_bf16_rows(rows):
    words = []
    for row in rows:
        for val in row:
            words.append(_bf16_bits_from_int(val))
    return tensorfile.Tensor(
        "bf16",
        (len(rows), len(rows[0])),
        struct.pack(f"<{len(words)}H", *words),
    )


def _pack_int32(vals):
    return tensorfile.Tensor("int32", (len(vals),), struct.pack(f"<{len(vals)}i", *vals))


def _flat_excl_scan(vals):
    out = []
    acc = 0
    for v in vals:
        out.append(acc)
        acc += v
    return out


def _expected_d2_partial_sum_elems(world_size, ne):
    nsplits = world_size * ne
    return 2 * ((nsplits + 31) // 32)


def _regenerate_input_map(test):
    tensors = {}
    for spec in test["inputs"]:
        t = gen_inputs.generate(spec["dtype"], spec["shape"], spec["gen"])
        if t.sha256() != spec["sha256"]:
            raise BundleError(
                f"{test['id']}: regenerated input {spec['name']} sha256 {t.sha256()} != {spec['sha256']}"
            )
        tensors[spec["name"]] = t
    return tensors


def expected_topology(test, rank):
    ranks = test["ranks"]
    return [rank, ranks, ranks, 1, rank, rank]


def expected_d2_outputs(test):
    """Pure-Python exact D2 dispatch reference (rounds 0 and 1, reused recv_data, MAJOR_ALIGN <= 1)."""
    launch = test["launch"]
    ranks = test["ranks"]
    ne = int(launch["ne"])
    token_len = int(launch["token_len"])
    major_align = int(launch["major_align"])
    if major_align > 1:
        raise BundleError(f"{test['id']}: D2 _fixed.py judge expects major_align <= 1, got {major_align}")
    max_out_tokens = int(launch["max_out_tokens"])
    inputs = _regenerate_input_map(test)

    tok_r0 = _unpack_int8_3d(inputs["tokens_r0"], test["inputs"][0]["shape"])
    tok_r1 = _unpack_int8_3d(inputs["tokens_r1"], test["inputs"][1]["shape"])

    # Persistent symmetric recv_data starts zeroed before round 0 and is reused in round 1.
    recv_bufs = [[[0] * token_len for _ in range(max_out_tokens)] for _ in range(ranks)]

    def run_round(tokens, splits_cube):
        # Sender flat exclusive scan over (world_size * ne) in rank-major order.
        in_offsets = []
        for src in range(ranks):
            flat_in = [splits_cube[src][dst][e] for dst in range(ranks) for e in range(ne)]
            in_offsets.append(_flat_excl_scan(flat_in))

        offsets_out = []
        ntoks_out = []
        tensors_out = []
        for dst in range(ranks):
            # Exchanged out_splits/source_offset transposed to expert-major (e * ranks + src).
            out_splits = []
            src_offsets = []
            for e in range(ne):
                for src in range(ranks):
                    out_splits.append(splits_cube[src][dst][e])
                    src_offsets.append(in_offsets[src][dst * ne + e])
            local_off = _flat_excl_scan(out_splits)
            for e in range(ne):
                for src in range(ranks):
                    task_id = e * ranks + src
                    cnt = out_splits[task_id]
                    s_off = src_offsets[task_id]
                    d_off = local_off[task_id]
                    for j in range(cnt):
                        recv_bufs[dst][d_off + j] = list(tokens[src][s_off + j])
            ntok = local_off[-1] + out_splits[-1]
            out_rows = [list(recv_bufs[dst][i]) for i in range(ntok)]
            while len(out_rows) < max_out_tokens:
                out_rows.append([0] * token_len)
            offsets_out.append(_pack_int32(local_off))
            ntoks_out.append(ntok)
            tensors_out.append(_pack_bf16_rows(out_rows))
        return offsets_out, ntoks_out, tensors_out

    off_r0, ntok_r0, out_r0 = run_round(tok_r0, launch["splits_r0"])
    off_r1, ntok_r1, out_r1 = run_round(tok_r1, launch["splits_r1"])
    psum_elems = _expected_d2_partial_sum_elems(ranks, ne)

    per_rank = {}
    for r in range(ranks):
        per_rank[r] = {
            "topology": _pack_int32(expected_topology(test, r)),
            "d2_meta": _pack_int32([psum_elems, ntok_r0[r], ntok_r1[r], 2]),
            "offsets_r0": off_r0[r],
            "offsets_r1": off_r1[r],
            # L293-295 writes local_split_offset back into source_offset for every task_id.
            "source_offset_r0": off_r0[r],
            "source_offset_r1": off_r1[r],
            "out_r0": out_r0[r],
            "out_r1": out_r1[r],
        }
    return per_rank


def _has_sentinel_element(tensor, sentinel_hex):
    """Return True if any element (or the whole tensor) holds the unfilled sentinel."""
    if sentinel_hex is None:
        return False
    if tensor.dtype == "int32":
        sentinel_val = struct.unpack("<i", struct.pack("<I", int(sentinel_hex, 16)))[0]
        return any(v == sentinel_val for v in _unpack_int32(tensor))
    if tensor.dtype == "bf16":
        sentinel_word = int(sentinel_hex, 16)
        count = len(tensor.data) // 2
        words = struct.unpack(f"<{count}H", tensor.data)
        return any(w == sentinel_word for w in words)
    expected = tensorfile.filled(tensor.dtype, tensor.shape, sentinel_hex)
    return tensor.data == expected.data


def _judge_bf16_rows_exact(gpu, ref, sentinel_hex):
    """Bit-exact (0-ULP) row-by-row BF16 comparison with untouched-sentinel rejection."""
    if _has_sentinel_element(gpu, sentinel_hex):
        return False, "sentinel_untouched", f"output contains unfilled sentinel {sentinel_hex}"
    gpu_rows = _unpack_bf16_words_2d(gpu)
    ref_rows = _unpack_bf16_words_2d(ref)
    if len(gpu_rows) != len(ref_rows) or (gpu_rows and len(gpu_rows[0]) != len(ref_rows[0])):
        return False, "value_mismatch", f"shape {gpu.shape} != expected {ref.shape}"
    mismatched_rows = 0
    mismatched_elems = 0
    first_diff = None
    for r_idx, (g_row, r_row) in enumerate(zip(gpu_rows, ref_rows)):
        row_diff = False
        for c_idx, (g_word, r_word) in enumerate(zip(g_row, r_row)):
            if g_word != r_word:
                row_diff = True
                mismatched_elems += 1
                if first_diff is None:
                    first_diff = (r_idx, c_idx, g_word, r_word)
        if row_diff:
            mismatched_rows += 1
    if mismatched_elems == 0:
        return True, "exact", f"exact 0-ULP row match ({len(ref_rows)} rows)"
    r_idx, c_idx, g_word, r_word = first_diff
    return (
        False,
        "value_mismatch",
        f"{mismatched_rows} mismatched row(s), {mismatched_elems} element(s); "
        f"first diff at row={r_idx} col={c_idx}: got 0x{g_word:04x} != expected 0x{r_word:04x}",
    )


def _judge_int32_exact(gpu, ref, sentinel_hex):
    """Bit-exact int32 comparison with untouched-sentinel rejection."""
    if _has_sentinel_element(gpu, sentinel_hex):
        return False, "sentinel_untouched", f"output contains unfilled sentinel {sentinel_hex}"
    got = _unpack_int32(gpu)
    exp = _unpack_int32(ref)
    if got == exp:
        return True, "exact", "exact int32 match"
    return False, "value_mismatch", f"got {got} != expected {exp}"


def check_launch_mode(values, *, test_id, output_name, rank, ranks, expect_grid_x):
    """Validate the 10-element int32 cooperative launch_mode vector."""
    errors = []
    if len(values) != 10:
        return [f"{test_id} rank {rank} {output_name}: expected 10 launch_mode ints, got {len(values)}"]
    r, w, major, minor, sup, opt, kw_coop, kw_use, grid_x, comp_coop = values
    if r != rank or w != ranks:
        errors.append(
            f"{test_id} rank {rank} {output_name}: rank/world mismatch ({r}, {w}) != ({rank}, {ranks})"
        )
    if (major, minor) < (3, 3):
        errors.append(
            f"{test_id} rank {rank} {output_name}: triton version {major}.{minor} < 3.3"
        )
    if sup != 1:
        errors.append(
            f"{test_id} rank {rank} {output_name}: support_launch_cooperative_grid={sup} != 1"
        )
    if opt != 1:
        errors.append(
            f"{test_id} rank {rank} {output_name}: launch_cooperative_grid_options missing True"
        )
    if kw_coop != 1:
        errors.append(
            f"{test_id} rank {rank} {output_name}: observed kwarg launch_cooperative_grid={kw_coop} != 1"
        )
    if kw_use != -1:
        errors.append(
            f"{test_id} rank {rank} {output_name}: observed kwarg use_cooperative={kw_use} != -1"
        )
    if grid_x != expect_grid_x:
        errors.append(
            f"{test_id} rank {rank} {output_name}: observed grid_x={grid_x} != {expect_grid_x}"
        )
    if comp_coop == 0:
        errors.append(
            f"{test_id} rank {rank} {output_name}: compiled metadata.launch_cooperative_grid is False"
        )
    elif comp_coop not in (-1, 1):
        errors.append(
            f"{test_id} rank {rank} {output_name}: invalid compiled_coop sentinel {comp_coop}"
        )
    return errors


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
    """Load test meta.json and output tensors; return `(meta, loaded, repeat_issue)`."""
    meta = _load_json(test_dir / "meta.json", f"{test['id']}/meta.json")
    _require(
        meta.get("status") == manifest_status,
        f"{test['id']}: manifest status {manifest_status!r} != meta status {meta.get('status')!r}",
    )
    if manifest_status != "ok":
        return meta, {}, None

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
    _require(meta.get("inputs") == expected_inputs, f"{test['id']}: input hash check mismatch in meta.json")
    _require(
        meta.get("ranks") == test["ranks"] and meta.get("launcher") == test["launcher"],
        f"{test['id']}: unexpected ranks or launcher in meta.json",
    )

    runs = meta.get("runs")
    _require(isinstance(runs, list), f"{test['id']}: meta.json missing runs list")
    req_repeats = int(test["repeats"])
    meta_repeats = meta.get("repeats")

    if not isinstance(meta_repeats, int) or meta_repeats < req_repeats or len(runs) < req_repeats:
        return meta, {}, (
            f"{test['id']}: short repeats (requested {req_repeats}, "
            f"meta.repeats={meta_repeats!r}, len(runs)={len(runs)})"
        )
    if meta_repeats != req_repeats or len(runs) != req_repeats:
        raise BundleError(
            f"{test['id']}: unexpected repeat count (requested {req_repeats}, "
            f"meta.repeats={meta_repeats!r}, len(runs)={len(runs)})"
        )

    ok_runs = 0
    for rep_idx, record in enumerate(runs):
        if (
            isinstance(record, dict)
            and record.get("status") == "ok"
            and record.get("exit_code") == 0
            and record.get("rank_status") == ["ok"] * test["ranks"]
        ):
            ok_runs += 1
        else:
            return meta, {}, (
                f"{test['id']}: short repeats — repeat {rep_idx} did not complete cleanly "
                f"(completed ok runs before failure: {ok_runs}/{req_repeats})"
            )

    seen = defaultdict(Counter)
    loaded = {}
    for rep_idx, record in enumerate(runs):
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
    return meta, loaded, None


def judge_bundle(batch_dir, bundle_dir, request_commit=None):
    """Judge a complete `moe-a2a-004` GPU result bundle."""
    batch, manifest, env_info = validate_and_load_bundle(batch_dir, bundle_dir, request_commit)
    try:
        require_platform(batch, bundle_dir)
    except (OSError, ValueError) as err:
        raise BundleError(str(err)) from err

    bundle_dir = Path(bundle_dir)
    test_reports = []

    for test in batch["tests"]:
        test_id = test["id"]
        status = manifest["tests"][test_id]
        meta, loaded, repeat_issue = _validate_test_meta(test, bundle_dir / test_id, status)
        pred_info = PREDICTED_VERDICTS.get(test_id, {})

        if status == "skipped_env":
            entry = {
                "id": test_id,
                "row": "D2",
                "coverage": "single_node",
                "gpu_status": status,
                "verdict": "skipped_env",
                "classes": ["environment"],
                "repeats_requested": test["repeats"],
                "repeats_completed": 0,
                "reasons": meta.get("reasons", []),
                "predicted": pred_info.get("predicted"),
                "reference": pred_info.get("reference"),
                "outputs": {},
            }
        elif status == "input_mismatch":
            entry = {
                "id": test_id,
                "row": "D2",
                "coverage": "single_node",
                "gpu_status": status,
                "verdict": "mismatch",
                "classes": ["environment"],
                "repeats_requested": test["repeats"],
                "repeats_completed": 0,
                "detail": "GPU side reported input_mismatch",
                "predicted": pred_info.get("predicted"),
                "reference": pred_info.get("reference"),
                "outputs": {},
            }
        elif status == "timeout":
            entry = {
                "id": test_id,
                "row": "D2",
                "coverage": "single_node",
                "gpu_status": status,
                "verdict": "mismatch",
                "classes": ["liveness"],
                "repeats_requested": test["repeats"],
                "repeats_completed": len(meta.get("runs", [])) if isinstance(meta.get("runs"), list) else 0,
                "detail": "GPU launch timed out",
                "predicted": pred_info.get("predicted"),
                "reference": pred_info.get("reference"),
                "outputs": {},
            }
        elif status != "ok":
            entry = {
                "id": test_id,
                "row": "D2",
                "coverage": "single_node",
                "gpu_status": status,
                "verdict": "mismatch",
                "classes": ["runtime"],
                "repeats_requested": test["repeats"],
                "repeats_completed": len(meta.get("runs", [])) if isinstance(meta.get("runs"), list) else 0,
                "detail": f"GPU launch ended with {status}",
                "predicted": pred_info.get("predicted"),
                "reference": pred_info.get("reference"),
                "outputs": {},
            }
        elif repeat_issue is not None:
            completed_ok = sum(
                1
                for rec in meta.get("runs", [])
                if isinstance(rec, dict)
                and rec.get("status") == "ok"
                and rec.get("exit_code") == 0
                and rec.get("rank_status") == ["ok"] * test["ranks"]
            )
            entry = {
                "id": test_id,
                "row": "D2",
                "coverage": "single_node",
                "gpu_status": status,
                "verdict": "inconclusive",
                "classes": ["short_repeats"],
                "repeats_requested": test["repeats"],
                "repeats_completed": completed_ok,
                "detail": repeat_issue,
                "predicted": pred_info.get("predicted"),
                "reference": pred_info.get("reference"),
                "outputs": {},
            }
        else:
            expected_per_rank = expected_d2_outputs(test)
            classes = set()
            output_reports = {}
            launch_mode_errors = []
            observed_launch_modes = {}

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
                        if name == "launch_mode":
                            if _has_sentinel_element(gpu, spec.get("sentinel")):
                                all_ok = False
                                classes.add("sentinel_untouched")
                                ok, cat, detail = (
                                    False,
                                    "sentinel_untouched",
                                    f"launch_mode contains unfilled sentinel {spec.get('sentinel')}",
                                )
                            else:
                                vals = _unpack_int32(gpu)
                                observed_launch_modes[key] = vals
                                lm_errs = check_launch_mode(
                                    vals,
                                    test_id=test_id,
                                    output_name=name,
                                    rank=rank,
                                    ranks=test["ranks"],
                                    expect_grid_x=int(test["launch"]["grid_size"]),
                                )
                                if lm_errs:
                                    all_ok = False
                                    classes.add("launch_mode")
                                    launch_mode_errors.extend(lm_errs)
                                    ok, cat, detail = False, "launch_mode", "; ".join(lm_errs)
                                else:
                                    ok, cat, detail = True, "launch_mode_ok", f"launch_mode={vals}"
                        elif spec["dtype"] == "bf16":
                            ref = expected_per_rank[rank][name]
                            ok, cat, detail = _judge_bf16_rows_exact(gpu, ref, spec.get("sentinel"))
                            if not ok:
                                all_ok = False
                                classes.add(cat)
                        else:
                            ref = expected_per_rank[rank][name]
                            ok, cat, detail = _judge_int32_exact(gpu, ref, spec.get("sentinel"))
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
                        "distinct_count": len(distinct_map),
                        "observed": per_digest,
                    }

            a8_errors = a8_link_failures(batch, test, meta)
            if a8_errors:
                classes.add("platform_a8")
            verdict = "pass" if not classes else "mismatch"
            entry = {
                "id": test_id,
                "row": "D2",
                "coverage": "single_node",
                "gpu_status": status,
                "verdict": verdict,
                "classes": sorted(classes),
                "repeats_requested": test["repeats"],
                "repeats_completed": test["repeats"],
                "predicted": pred_info.get("predicted"),
                "reference": pred_info.get("reference"),
                "launch_modes": observed_launch_modes,
                "outputs": output_reports,
            }
            if a8_errors:
                entry["a8_failures"] = a8_errors
            if launch_mode_errors:
                entry["launch_mode_errors"] = launch_mode_errors

        test_reports.append(entry)

    all_classes = sorted({c for e in test_reports for c in e["classes"]})
    if all(e["verdict"] == "pass" for e in test_reports):
        overall_verdict = "pass"
    elif any(e["verdict"] == "mismatch" for e in test_reports):
        overall_verdict = "mismatch"
    elif any(e["verdict"] == "inconclusive" for e in test_reports):
        overall_verdict = "inconclusive"
    elif all(e["verdict"] == "skipped_env" for e in test_reports):
        overall_verdict = "skipped_env"
    else:
        overall_verdict = "mismatch"

    passed = overall_verdict == "pass"
    return {
        "batch_id": BATCH_ID,
        "request_commit": manifest.get("request_commit"),
        "verdict": overall_verdict,
        "passed": passed,
        "rows": {"D2": {"verdict": overall_verdict, "classes": all_classes}},
        "tests": test_reports,
        "env": {k: env_info.get(k) for k in ("gpus", "driver", "cuda", "python", "versions")},
    }


def render_markdown(report):
    lines = [
        f"Batch `{report['batch_id']}` (request commit `{report['request_commit']}`, "
        f"verdict `{report['verdict']}`)",
        "",
        "Note: matching repeats do not show race freedom.",
        "",
        "| Row | Verdict | Classes |",
        "| --- | --- | --- |",
    ]
    d2_info = report["rows"]["D2"]
    d2_cls = ", ".join(d2_info["classes"]) if d2_info["classes"] else "—"
    lines.append(f"| D2 | {d2_info['verdict']} | {d2_cls} |")
    lines.extend([
        "",
        "| Test | Repeats | GPU status | Verdict | Predicted | Classes |",
        "| --- | --- | --- | --- | --- | --- |",
    ])
    for entry in report["tests"]:
        cls = ", ".join(entry["classes"]) if entry["classes"] else "—"
        pred = entry.get("predicted") or "—"
        reps = f"{entry.get('repeats_completed', 0)}/{entry.get('repeats_requested', REPEATS)}"
        lines.append(
            f"| {entry['id']} | {reps} | {entry['gpu_status']} | "
            f"{entry['verdict']} | {pred} | {cls} |"
        )
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", nargs="?", type=Path, help="path to results/moe-a2a-004 bundle")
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
