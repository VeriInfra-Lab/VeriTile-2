#!/usr/bin/env python3
"""Development-side judge and batch generator for `moe-a2a-002` (Issue #1976; supersedes `moe-a2a-001`).

Compares completed GPU result bundles for D1 (`all_to_all_single_2d` original and
repaired `_fixed`, under both single-node and 2-logical-node launchers) and D2
(`all_to_all_vdev_2d_offset` original and repaired `_aligned`, flat and aligned
scans) against exact host all-to-all references on exact integer payloads cast to
BF16 (no floating-point claim), enforces DL-03 platform evidence, H800 `sm_90`
environment and software pins, A8 native P2P atomic support where cited, exact
10-element `launch_mode` checks (matching `moe-coop-launch-002`), and bit-identity
across all repeats (`len(distinct) == 1`).

Usage:
    PYTHONPATH=scripts python3 experiments/interp_gpu/batches/moe-a2a-002/judge.py \\
        <bundle-dir> [--batch <batch-dir>] [--request-commit <40-hex>] [--json]
    PYTHONPATH=scripts python3 experiments/interp_gpu/batches/moe-a2a-002/judge.py --write-batch

Exit codes:
    0  every test passed (including DL-03 platform, env, A8, launch_mode, exact ref, bit-identity)
    1  at least one test has a mismatch, flaky repeat, A8 failure, launch_mode error, or non-ok status
    2  the request or result bundle is missing, incomplete, corrupt, or fails DL-03 platform checks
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

BATCH_ID = "moe-a2a-002"
SUPERSEDES = "moe-a2a-001"
ENTRY = "experiments/interp_gpu/batches/moe-a2a-002/harness.py::run"
LOGICAL_LAUNCHER = "triton-dist-logical-nodes"
HEX40 = re.compile(r"^[0-9a-f]{40}$")
HEX64 = re.compile(r"^[0-9a-f]{64}$")
REQUIRED_VERSIONS = ("torch", "triton", "triton_dist", "nvshmem_library", "nvshmem_bindings")
REQUIRED_MACHINE_FIELDS = ("python", "cuda", "driver")

# Predicted verdicts and exact ledger/Lean references for every test in this batch.
PREDICTED_VERDICTS = {
    "d1/original/one_node/normal": {
        "predicted": "pass or mismatch (flaky/payload)",
        "reference": (
            "TargetLedger D1 row; D1 REPORT.md findings 1 & 2 (D1:67, 93-94, 174-205); "
            "bench/dist/moe/all_to_all_single_2d/Proofs/Negatives.lean "
            "(missing_trailing_barrier_defects, NoTrail.missing_trailing_barrier_not_drf); "
            "intra-node K11 at D1:93-94 under A8; #664 risk R4"
        ),
    },
    "d1/original/one_node/boundary": {
        "predicted": "pass or mismatch (flaky/payload)",
        "reference": (
            "TargetLedger D1 row; D1 REPORT.md findings 1 & 2 (D1:67, 93-94, 174-205); "
            "Proofs/Negatives.lean (missing_trailing_barrier_defects); "
            "narrow grid num_sm=1 < W, masked non-power-of-2 hidden_dim=48, zero split"
        ),
    },
    "d1/original/logical_nodes/normal": {
        "predicted": "pass or mismatch (flaky/payload)",
        "reference": (
            "TargetLedger D1 row; D1 REPORT.md finding 2 (D1:174-205); "
            "Proofs/Negatives.lean (missing_trailing_barrier_defects, "
            "NoTrail.missing_trailing_barrier_not_drf): IS_INTRA_NODE=False executes mid "
            "barrier D1:185 (skipping K11) but still omits the trailing barrier between rounds"
        ),
    },
    "d1/original/logical_nodes/boundary": {
        "predicted": "pass or mismatch (flaky/payload)",
        "reference": (
            "TargetLedger D1 row; D1 REPORT.md finding 2 (D1:174-205); "
            "Proofs/Negatives.lean (missing_trailing_barrier_defects): IS_INTRA_NODE=False "
            "on narrow grid num_sm=1, hidden_dim=48, zero split, without trailing barrier"
        ),
    },
    "d1/fixed/one_node/normal": {
        "predicted": "pass",
        "reference": (
            "TargetLedger D1 row (signed Contract.single_call_correct at fixed D1:183-184, 204; "
            "unsigned model-level Contract.two_call_reuse_correct); note owner decision "
            "2026-12-04 list bh option (ii) (host_barrier_on_stream makes no source-level claim "
            "on NVSHMEMI_JOB_GPU_LDST direct load/store runs)"
        ),
    },
    "d1/fixed/one_node/boundary": {
        "predicted": "pass",
        "reference": (
            "TargetLedger D1 row (fixed D1:183-184, 204; unsigned #1472 narrow-grid / "
            "Grid.post / D1GridOutput evidence); source-level two-call reuse and direct "
            "load/store completion remain outside the signed single-call claim"
        ),
    },
    "d1/fixed/logical_nodes/normal": {
        "predicted": "pass",
        "reference": (
            "TargetLedger D1 row (signed Contract.single_call_correct; fixed D1:183-184, 204); "
            "single-host logical-nodes control flow (IS_INTRA_NODE=False, 2 host barriers/round); "
            "logical-node runs do not exercise physical inter-host NIC/RDMA transport"
        ),
    },
    "d1/fixed/logical_nodes/boundary": {
        "predicted": "pass",
        "reference": (
            "TargetLedger D1 row (fixed D1:183-184, 204; unsigned #1472 narrow-grid evidence); "
            "single-host logical-nodes control flow on narrow grid num_sm=1, hidden_dim=48, zero split"
        ),
    },
    "d2/original/normal": {
        "predicted": "pass",
        "reference": (
            "TargetLedger D2 row (signed flat-scan domain MAJOR_ALIGN=1, A8 K11, A9 cooperative "
            "grid_size=2; undocumented reliance E-NV6/D7 missing quiet after D2:291; unproved "
            "inter-round send_data retention); matching repeats do not show race freedom"
        ),
    },
    "d2/original/boundary": {
        "predicted": "runtime_error or slab-absorbed pass",
        "reference": (
            "TargetLedger D2 row & 'Separate D2 aligned-scan variant (#1627)'; "
            "bench/dist/moe/all_to_all_vdev_2d_offset/Proofs/AlignedLaunch.lean & "
            "check_aligned_indices.py (#1530): at W=2, E=3, MAJOR_ALIGN=4, original allocates "
            "partial_sum_buf[2] while valid warp 2 writes partial_sum_ptr[2] (out-of-bounds), "
            "and idle warps 3..31 lack is_valid_tile at D2:139 so they read partial_sum_ptr[2..30] "
            "and write local_offset_buf[6..63] out-of-bounds (may trap or be silently absorbed by "
            "CUDA 512-byte allocator slab padding without compute-sanitizer)"
        ),
    },
    "d2/aligned/normal": {
        "predicted": "pass",
        "reference": (
            "TargetLedger D2 row & 'Separate D2 aligned-scan variant (#1627)' "
            "(all_to_all_vdev_2d_offset_aligned.py: flat scan arm byte-identical to original; "
            "_scan_workspace_elems(2, 2)=2; unsigned index-safety repair; missing quiet after "
            "D2:291 and inter-round retention unchanged)"
        ),
    },
    "d2/aligned/boundary": {
        "predicted": "pass",
        "reference": (
            "TargetLedger D2 row & 'Separate D2 aligned-scan variant (#1627)' "
            "(all_to_all_vdev_2d_offset_aligned.py L142 is_valid_tile guard, L533-556 "
            "_scan_workspace_elems(2, 3)=3, L572/L593 partial_sum_buf sizing; D2 REPORT.md "
            "section 'Separate aligned source repair (#1627)'; unsigned index-safety repair only)"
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
    """Classify coverage without conflating single-host logical nodes with physical multi-node."""
    if batch.get("requires", {}).get("nodes", 1) > 1:
        return "hardware_unavailable_skipped_env"
    if test["launcher"] == LOGICAL_LAUNCHER:
        return "logical_nodes_single_host"
    if test["launcher"] == "triton-dist":
        return "single_node"
    raise BundleError(f"unsupported launcher {test['launcher']!r}")


def build_batch_spec():
    """Construct the canonical protocol-1 `moe-a2a-002` request dictionary."""
    tests = []

    # D1 cases: {original, fixed} x {one_node, logical_nodes} x {normal, boundary}
    d1_shapes = {
        "normal": {
            "cls": "normal",
            "seed_r0": 1101,
            "seed_r1": 1102,
            "send_rows": 8,
            "max_out_rows": 8,
            "max_m": 16,
            "hidden_dim": 64,
            "num_sm": 2,
            "splits_r0": [[3, 5], [5, 3]],
            "splits_r1": [[6, 2], [2, 6]],
        },
        "boundary": {
            "cls": "boundary",
            "seed_r0": 1111,
            "seed_r1": 1112,
            "send_rows": 5,
            "max_out_rows": 8,
            "max_m": 16,
            "hidden_dim": 48,  # non-power-of-2 (< BLOCK_SIZE=64) to exercise column mask
            "num_sm": 1,       # narrow grid (num_sm < WORLD_SIZE=2)
            "splits_r0": [[0, 5], [3, 2]],  # zero split + asymmetric recv counts (3 vs 7)
            "splits_r1": [[4, 1], [2, 3]],  # asymmetric recv counts (6 vs 4)
        },
    }

    for variant in ("original", "fixed"):
        for topo_name, launcher, logical_nodes in (
            ("one_node", "triton-dist", None),
            ("logical_nodes", LOGICAL_LAUNCHER, 2),
        ):
            for kind in ("normal", "boundary"):
                cfg = d1_shapes[kind]
                test_id = f"d1/{variant}/{topo_name}/{kind}"
                spec = {
                    "id": test_id,
                    "frontend": "triton-dist",
                    "entry": ENTRY,
                    "launch": {
                        "row": "D1",
                        "variant": variant,
                        "rounds": 2,
                        "hidden_dim": cfg["hidden_dim"],
                        "max_m": cfg["max_m"],
                        "num_sm": cfg["num_sm"],
                        "max_out_rows": cfg["max_out_rows"],
                        "splits_r0": cfg["splits_r0"],
                        "splits_r1": cfg["splits_r1"],
                    },
                    "inputs": [
                        _input_spec(
                            "tokens_r0",
                            "int8",
                            [2, cfg["send_rows"], cfg["hidden_dim"]],
                            {"class": cfg["cls"], "seed": cfg["seed_r0"], "low": 1, "high": 63},
                        ),
                        _input_spec(
                            "tokens_r1",
                            "int8",
                            [2, cfg["send_rows"], cfg["hidden_dim"]],
                            {"class": cfg["cls"], "seed": cfg["seed_r1"], "low": -63, "high": -1},
                        ),
                    ],
                    "outputs": [
                        {"name": "topology", "dtype": "int32", "shape": [6], "sentinel": "0x80000000"},
                        {"name": "launch_mode", "dtype": "int32", "shape": [10], "sentinel": "0x80000000"},
                        {"name": "copy_launch_mode", "dtype": "int32", "shape": [10], "sentinel": "0x80000000"},
                        {"name": "d1_path", "dtype": "int32", "shape": [4], "sentinel": "0x80000000"},
                        {
                            "name": "out_r0",
                            "dtype": "bf16",
                            "shape": [cfg["max_out_rows"], cfg["hidden_dim"]],
                            "sentinel": "0x7fcd",
                        },
                        {
                            "name": "out_r1",
                            "dtype": "bf16",
                            "shape": [cfg["max_out_rows"], cfg["hidden_dim"]],
                            "sentinel": "0x7fcd",
                        },
                    ],
                    "reference": {"kind": "none"},
                    "ranks": 2,
                    "launcher": launcher,
                    "repeats": 3,
                }
                if logical_nodes is not None:
                    spec["logical_nodes"] = logical_nodes
                if variant == "original" and topo_name == "one_node":
                    # Original intra-node D1 calls K11 barrier_all_intra_node_atomic_cas_block (D1:93-94).
                    spec["assumptions"] = ["A8"]
                tests.append(spec)

    # D2 cases: {original, aligned} x {normal (flat MAJOR_ALIGN=1), boundary (aligned ne=3, MAJOR_ALIGN=4)}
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
            "major_align": 4,
            "grid_size": 2,
            "overflow_factor": 2,
            "send_tokens": 6,
            "max_out_tokens": 16,
            # Includes empty expert rows ([0, 0]) and ne=3 so original hits BOTH #1530/#1627 OOB indices:
            # partial_sum_buf capacity 2 < total_tiles=3 AND unguarded idle warps 3..31 on local_offset_buf[6..63].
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

    for variant in ("original", "aligned"):
        for kind in ("normal", "boundary"):
            cfg = d2_shapes[kind]
            nsplits = 2 * cfg["ne"]
            test_id = f"d2/{variant}/{kind}"
            tests.append({
                "id": test_id,
                "frontend": "triton-dist",
                "entry": ENTRY,
                "launch": {
                    "row": "D2",
                    "variant": variant,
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
                "repeats": 3,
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
        "timeout_s": 900,
        "notes": [
            (
                "Issue #1976 (supersedes moe-a2a-001 from #1942 / #1961; owner list 40 item 16, "
                "owner list 39 decision 6, DL-52 in #1929; Refs #1942, #1961, #1929, #1922): "
                "fixes only the harness installed-submodule loading defect in moe-a2a-001/harness.py "
                "(loading triton_dist submodules via importlib.import_module so a same-named function "
                "exported on triton_dist.kernels.nvidia cannot shadow the submodule) while keeping all "
                "12 tests, inputs, shapes, source SHA-256 pins, timeout, repeats, judge rules, and "
                "predicted verdicts unchanged on one NVLink pair (sm_90, gpus=2, nodes=1, "
                "env=triton-dist at 7908e4ea), with normal and boundary exact-integer payloads "
                "(no floating-point claim; FP belongs to #1677-#1691), 3 fresh repeats per test, "
                "and 2 consecutive context-reused rounds per repeat."
            ),
            (
                "Matching repeats do not show race freedom. A single-host NVLink run observes only "
                "specific hardware schedules and cannot rule out missing completion edges, cross-round "
                "buffer overwrite races, or out-of-bounds accesses absorbed into CUDA allocator slabs."
            ),
            (
                "D1 logical-nodes boundary: bench/dist/moe/all_to_all_single_2d/all_to_all_single_2d.py "
                "(original) chooses IS_INTRA_NODE = (world_size <= local_world_size) at D1:180-185, while "
                "create_all_to_all_single_2d_context (D1:145-158) hardcodes local_world_size=8. The harness "
                "constructs AllToAllSingle2DContext(..., local_world_size=LOCAL_WORLD_SIZE) directly so "
                "triton-dist-logical-nodes (logical_nodes=2, LOCAL_WORLD_SIZE=1) exercises IS_INTRA_NODE=False "
                "on both original and repaired D1, while triton-dist (LOCAL_WORLD_SIZE=2) exercises original "
                "IS_INTRA_NODE=True (K11 under A8) vs repaired unconditional IS_INTRA_NODE=False. Logical-node "
                "runs on one NVLink pair cover control flow only and cannot exercise physical inter-host "
                "NIC/RDMA/IBGDA transport; NVSHMEM still uses P2P/NVLink on one host, and per the 2026-12-04 "
                "owner decision (list bh option (ii), PrimitiveSources.md host_barrier_on_stream) the signed "
                "model makes no source-level claim on NVSHMEMI_JOB_GPU_LDST direct load/store runs."
            ),
            (
                "Predicted verdicts for original tests (references in documents/TargetLedger.md D1/D2 rows "
                "and bench/dist/moe/*/REPORT.md): "
                "(1) d1/original/one_node/{normal,boundary}: pass or mismatch (flaky/payload) — D1 findings 1 & 2 "
                "(D1:67, 93-94, 174-205; Proofs/Negatives.lean missing_trailing_barrier_defects, "
                "NoTrail.missing_trailing_barrier_not_drf; K11 reused across 2 rounds under A8; #664 risk R4); "
                "(2) d1/original/logical_nodes/{normal,boundary}: pass or mismatch (flaky/payload) — D1 finding 2 "
                "(IS_INTRA_NODE=False issues mid barrier D1:185 but omits trailing barrier between rounds; "
                "Proofs/Negatives.lean missing_trailing_barrier_defects); "
                "(3) d2/original/normal (MAJOR_ALIGN=1): pass — flat scan is in the signed D2 domain (A8 K11, "
                "A9 cooperative grid_size=2), while missing quiet after D2:291 (E-NV6/D7 undocumented reliance) "
                "and inter-round send_data retention remain unproved; "
                "(4) d2/original/boundary (ne=3, MAJOR_ALIGN=4): runtime_error or slab-absorbed pass — #1530/#1627 "
                "(Proofs/AlignedLaunch.lean, check_aligned_indices.py): partial_sum_buf[2] is smaller than "
                "total_tiles=3 (valid warp 2 writes partial_sum_ptr[2] out-of-bounds) and idle warps 3..31 lack "
                "is_valid_tile at D2:139 (reading partial_sum_ptr[2..30] and writing local_offset_buf[6..63] "
                "out-of-bounds; PyTorch 512-byte CUDA slabs may absorb the writes unless trapped or sanitized)."
            ),
            (
                "Predicted verdicts for repaired tests: d1/fixed/{one_node,logical_nodes}/{normal,boundary} "
                "(all_to_all_single_2d_fixed.py L183-184, L204; signed Contract.single_call_correct, unsigned "
                "model-level Contract.two_call_reuse_correct) and d2/aligned/{normal,boundary} "
                "(all_to_all_vdev_2d_offset_aligned.py L142, L533-556, L572, L593; TargetLedger 'Separate D2 "
                "aligned-scan variant (#1627)') are predicted to pass with exact reference equality and "
                "bit-identical repeats; matching repeats do not show race freedom."
            ),
            (
                "Every test records the 10-element int32 launch_mode vector matching moe-coop-launch-002. "
                "All judging happens on the development side via experiments/interp_gpu/batches/moe-a2a-002/judge.py."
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


def _align_up(val, align):
    rounded = ((val + align - 1) // align) * align
    return max(rounded, align)


def _aligned_excl_scan(vals, rows, cols, major_align):
    """Exact host model of D2 aligned scan (`OffsetLayout.alignedScan`, D2:95-142)."""
    if major_align <= 1:
        return _flat_excl_scan(vals)
    out = []
    row_start = 0
    for r in range(rows):
        acc = 0
        for c in range(cols):
            out.append(row_start + acc)
            acc += vals[r * cols + c]
        row_start = _align_up(row_start + acc, major_align)
    return out


def _expected_d2_partial_sum_elems(variant, world_size, ne):
    nsplits = world_size * ne
    flat = 2 * ((nsplits + 31) // 32)
    if variant == "original":
        return flat
    if variant == "aligned":
        return max(
            flat,
            world_size * ((ne + 31) // 32),
            ne * ((world_size + 31) // 32),
        )
    raise ValueError(f"unsupported D2 variant {variant!r}")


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
    if test["launcher"] == LOGICAL_LAUNCHER:
        nodes = test["logical_nodes"]
        local = ranks // nodes
        local_rank = rank % local
        return [rank, ranks, local, nodes, local_rank, local_rank]
    return [rank, ranks, ranks, 1, rank, rank]


def expected_d1_outputs(test):
    """Compute exact per-rank expected outputs for a D1 test (rounds 0 and 1)."""
    launch = test["launch"]
    ranks = test["ranks"]
    hidden_dim = int(launch["hidden_dim"])
    max_out_rows = int(launch["max_out_rows"])
    variant = launch["variant"]
    inputs = _regenerate_input_map(test)

    tok_r0 = _unpack_int8_3d(inputs["tokens_r0"], test["inputs"][0]["shape"])
    tok_r1 = _unpack_int8_3d(inputs["tokens_r1"], test["inputs"][1]["shape"])

    if variant == "fixed":
        d1_path = [0, 0, 2, 2]
    elif test["launcher"] == LOGICAL_LAUNCHER:
        d1_path = [0, 0, 1, 1]
    else:
        d1_path = [1, 1, 0, 0]

    def exchange_round(tokens, splits_mat):
        # Compute per-sender exclusive slice boundaries.
        send_starts = []
        for s in range(ranks):
            starts = _flat_excl_scan(splits_mat[s])
            send_starts.append(starts)
        per_rank = []
        for dst in range(ranks):
            rows = []
            for src in range(ranks):
                cnt = splits_mat[src][dst]
                st = send_starts[src][dst]
                rows.extend(tokens[src][st:st + cnt])
            while len(rows) < max_out_rows:
                rows.append([0] * hidden_dim)
            per_rank.append(_pack_bf16_rows(rows))
        return per_rank

    out_r0 = exchange_round(tok_r0, launch["splits_r0"])
    out_r1 = exchange_round(tok_r1, launch["splits_r1"])

    per_rank = {}
    for r in range(ranks):
        per_rank[r] = {
            "topology": _pack_int32(expected_topology(test, r)),
            "d1_path": _pack_int32(d1_path),
            "out_r0": out_r0[r],
            "out_r1": out_r1[r],
        }
    return per_rank


def expected_d2_outputs(test):
    """Compute exact per-rank expected outputs for a D2 test (rounds 0 and 1, reused recv_data)."""
    launch = test["launch"]
    ranks = test["ranks"]
    ne = int(launch["ne"])
    token_len = int(launch["token_len"])
    major_align = int(launch["major_align"])
    max_out_tokens = int(launch["max_out_tokens"])
    variant = launch["variant"]
    inputs = _regenerate_input_map(test)

    tok_r0 = _unpack_int8_3d(inputs["tokens_r0"], test["inputs"][0]["shape"])
    tok_r1 = _unpack_int8_3d(inputs["tokens_r1"], test["inputs"][1]["shape"])

    # Persistent symmetric recv_data starts zeroed before round 0 and is reused in round 1.
    recv_bufs = [[[0] * token_len for _ in range(max_out_tokens)] for _ in range(ranks)]

    def run_round(tokens, splits_cube):
        # Sender flat exclusive scan over (world_size * ne).
        in_offsets = []
        for s in range(ranks):
            flat_in = [splits_cube[s][dst][e] for dst in range(ranks) for e in range(ne)]
            in_offsets.append(_flat_excl_scan(flat_in))

        offsets_out = []
        ntoks_out = []
        tensors_out = []
        for dst in range(ranks):
            out_splits = []
            src_offsets = []
            for e in range(ne):
                for src in range(ranks):
                    out_splits.append(splits_cube[src][dst][e])
                    src_offsets.append(in_offsets[src][dst * ne + e])
            local_off = _aligned_excl_scan(out_splits, ne, ranks, major_align)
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
    psum_elems = _expected_d2_partial_sum_elems(variant, ranks, ne)

    per_rank = {}
    for r in range(ranks):
        per_rank[r] = {
            "topology": _pack_int32(expected_topology(test, r)),
            "d2_meta": _pack_int32([psum_elems, ntok_r0[r], ntok_r1[r], 2]),
            "offsets_r0": off_r0[r],
            "offsets_r1": off_r1[r],
            "out_r0": out_r0[r],
            "out_r1": out_r1[r],
        }
    return per_rank


def check_launch_mode(values, *, test_id, output_name, rank, ranks, expect_coop, expect_grid_x):
    """Validate the 10-element int32 launch_mode vector (moe-coop-launch-002 schema)."""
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
    if kw_use != -1:
        errors.append(
            f"{test_id} rank {rank} {output_name}: observed kwarg use_cooperative={kw_use} != -1"
        )
    if grid_x != expect_grid_x:
        errors.append(
            f"{test_id} rank {rank} {output_name}: observed grid_x={grid_x} != {expect_grid_x}"
        )
    if expect_coop:
        if kw_coop != 1:
            errors.append(
                f"{test_id} rank {rank} {output_name}: observed kwarg launch_cooperative_grid={kw_coop} != 1"
            )
        if comp_coop == 0:
            errors.append(
                f"{test_id} rank {rank} {output_name}: compiled metadata.launch_cooperative_grid is False"
            )
        elif comp_coop not in (-1, 1):
            errors.append(
                f"{test_id} rank {rank} {output_name}: invalid compiled_coop sentinel {comp_coop}"
            )
    else:
        if kw_coop != -1:
            errors.append(
                f"{test_id} rank {rank} {output_name}: unexpected kwarg launch_cooperative_grid={kw_coop} != -1"
            )
        if comp_coop == 1:
            errors.append(
                f"{test_id} rank {rank} {output_name}: unexpected cooperative compiled metadata on non-coop kernel"
            )
        elif comp_coop not in (-1, 0):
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

    if test["launcher"] == LOGICAL_LAUNCHER:
        expected_local = test["ranks"] // test["logical_nodes"]
        _require(
            meta.get("topology") == "logical-nodes"
            and meta.get("logical_nodes") == test["logical_nodes"]
            and meta.get("local_ranks") == expected_local,
            f"{test['id']}: logical-nodes test missing required topology label or dimensions",
        )
    else:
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


def judge_bundle(batch_dir, bundle_dir, request_commit=None):
    """Judge a complete `moe-a2a-002` GPU result bundle (DL-03, env, A8, launch_mode, exact ref, bit-identity)."""
    batch, manifest, env_info = validate_and_load_bundle(batch_dir, bundle_dir, request_commit)
    try:
        require_platform(batch, bundle_dir)
    except (OSError, ValueError) as err:
        raise BundleError(str(err)) from err

    bundle_dir = Path(bundle_dir)
    test_reports = []
    row_buckets = {"D1": [], "D2": []}

    for test in batch["tests"]:
        test_id = test["id"]
        row = test["launch"]["row"]
        status = manifest["tests"][test_id]
        cov = coverage_class(batch, test)
        meta, loaded = _validate_test_meta(test, bundle_dir / test_id, status)
        pred_info = PREDICTED_VERDICTS.get(test_id, {})

        if status == "skipped_env":
            entry = {
                "id": test_id,
                "row": row,
                "coverage": cov,
                "gpu_status": status,
                "verdict": "skipped_env",
                "classes": ["environment"],
                "reasons": meta.get("reasons", []),
                "predicted": pred_info.get("predicted"),
                "reference": pred_info.get("reference"),
                "outputs": {},
            }
        elif status == "input_mismatch":
            entry = {
                "id": test_id,
                "row": row,
                "coverage": cov,
                "gpu_status": status,
                "verdict": "mismatch",
                "classes": ["environment"],
                "detail": "GPU side reported input_mismatch",
                "predicted": pred_info.get("predicted"),
                "reference": pred_info.get("reference"),
                "outputs": {},
            }
        elif status == "timeout":
            entry = {
                "id": test_id,
                "row": row,
                "coverage": cov,
                "gpu_status": status,
                "verdict": "mismatch",
                "classes": ["liveness"],
                "detail": "GPU launch timed out",
                "predicted": pred_info.get("predicted"),
                "reference": pred_info.get("reference"),
                "outputs": {},
            }
        elif status != "ok":
            entry = {
                "id": test_id,
                "row": row,
                "coverage": cov,
                "gpu_status": status,
                "verdict": "mismatch",
                "classes": ["runtime"],
                "detail": f"GPU launch ended with {status}",
                "predicted": pred_info.get("predicted"),
                "reference": pred_info.get("reference"),
                "outputs": {},
            }
        else:
            expected_per_rank = expected_d1_outputs(test) if row == "D1" else expected_d2_outputs(test)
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
                        if name in ("launch_mode", "copy_launch_mode"):
                            vals = _unpack_int32(gpu)
                            observed_launch_modes[key] = vals
                            if row == "D2":
                                lm_errs = check_launch_mode(
                                    vals,
                                    test_id=test_id,
                                    output_name=name,
                                    rank=rank,
                                    ranks=test["ranks"],
                                    expect_coop=True,
                                    expect_grid_x=int(test["launch"]["grid_size"]),
                                )
                            else:
                                expect_grid = (
                                    int(test["launch"]["num_sm"])
                                    if name == "launch_mode"
                                    else test["ranks"]
                                )
                                lm_errs = check_launch_mode(
                                    vals,
                                    test_id=test_id,
                                    output_name=name,
                                    rank=rank,
                                    ranks=test["ranks"],
                                    expect_coop=False,
                                    expect_grid_x=expect_grid,
                                )
                            if lm_errs:
                                all_ok = False
                                classes.add("launch_mode")
                                launch_mode_errors.extend(lm_errs)
                                ok, cat, detail = False, "launch_mode", "; ".join(lm_errs)
                            else:
                                ok, cat, detail = True, "launch_mode_ok", f"launch_mode={vals}"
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
                        "distinct_count": len(distinct_map),
                        "observed": per_digest,
                    }

            a8_errors = a8_link_failures(batch, test, meta)
            if a8_errors:
                classes.add("platform_a8")
            verdict = "pass" if not classes else "mismatch"
            entry = {
                "id": test_id,
                "row": row,
                "coverage": cov,
                "gpu_status": status,
                "verdict": verdict,
                "classes": sorted(classes),
                "repeats": test["repeats"],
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
        row_buckets[row].append(entry)

    rows_summary = {}
    for row_id, entries in row_buckets.items():
        if all(e["verdict"] == "pass" for e in entries):
            rows_summary[row_id] = {"verdict": "pass", "classes": []}
        elif all(e["verdict"] == "skipped_env" for e in entries):
            rows_summary[row_id] = {"verdict": "skipped_env", "classes": ["environment"]}
        else:
            classes = sorted({c for e in entries for c in e["classes"]})
            rows_summary[row_id] = {"verdict": "mismatch", "classes": classes}

    passed = all(e["verdict"] == "pass" for e in test_reports)
    return {
        "batch_id": BATCH_ID,
        "request_commit": manifest.get("request_commit"),
        "passed": passed,
        "rows": rows_summary,
        "tests": test_reports,
        "env": {k: env_info.get(k) for k in ("gpus", "driver", "cuda", "python", "versions")},
    }


def render_markdown(report):
    lines = [
        f"Batch `{report['batch_id']}` (request commit `{report['request_commit']}`)",
        "",
        "Note: matching repeats do not show race freedom.",
        "",
        "| Row | Verdict | Mismatch classes |",
        "| --- | --- | --- |",
    ]
    for row_id in ("D1", "D2"):
        info = report["rows"][row_id]
        cls = ", ".join(info["classes"]) if info["classes"] else "—"
        lines.append(f"| {row_id} | {info['verdict']} | {cls} |")
    lines.extend([
        "",
        "| Test | Coverage | GPU status | Verdict | Predicted | Classes |",
        "| --- | --- | --- | --- | --- | --- |",
    ])
    for entry in report["tests"]:
        cls = ", ".join(entry["classes"]) if entry["classes"] else "—"
        pred = entry.get("predicted") or "—"
        lines.append(
            f"| {entry['id']} | {entry['coverage']} | {entry['gpu_status']} | "
            f"{entry['verdict']} | {pred} | {cls} |"
        )
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", nargs="?", type=Path, help="path to results/moe-a2a-002 bundle")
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
