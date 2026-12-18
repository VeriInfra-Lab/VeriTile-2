#!/usr/bin/env python3
"""Development-side judge and batch generator for `moe-a2a-003` (Issue #2076; Refs #2014).

Compares completed GPU result bundles for D1 (`all_to_all_single_2d` original,
minimal trailing-barrier-only `trailing_only`, and full host-only repaired `fixed`,
under single-node and 2-logical-node launchers with 10 fresh repeats of 2
context-reused rounds each) against exact host all-to-all references on exact
integer payloads cast to BF16 (no floating-point claim), enforces DL-03 platform
evidence, H800 `sm_90` environment and software pins, A8 native P2P atomic support
where cited (`d1/original/one_node/*` and `d1/trailing_only/one_node/*`), exact
10-element `launch_mode` checks (matching `moe-coop-launch-002`), bit-identity
across all 10 repeats (`len(distinct) == 1`), and round-1 payload overwrite
signature attribution (`round1_payload_signature`) on mismatched `out_r0` tensors.

Usage:
    PYTHONPATH=scripts python3 experiments/interp_gpu/batches/moe-a2a-003/judge.py \\
        <bundle-dir> [--batch <batch-dir>] [--request-commit <40-hex>] [--json]
    PYTHONPATH=scripts python3 experiments/interp_gpu/batches/moe-a2a-003/judge.py --write-batch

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

BATCH_ID = "moe-a2a-003"
ENTRY = "experiments/interp_gpu/batches/moe-a2a-003/harness.py::run"
LOGICAL_LAUNCHER = "triton-dist-logical-nodes"
REPEATS = 10
TIMEOUT_S = 1200
HEX40 = re.compile(r"^[0-9a-f]{40}$")
HEX64 = re.compile(r"^[0-9a-f]{64}$")
REQUIRED_VERSIONS = ("torch", "triton", "triton_dist", "nvshmem_library", "nvshmem_bindings")
REQUIRED_MACHINE_FIELDS = ("python", "cuda", "driver")

SETUP_STATEMENT = (
    "One physical host, one idle NVLink pair of two H800 GPUs (sm_90), with "
    "two logical nodes (launcher triton-dist-logical-nodes, logical_nodes 2, "
    "local_ranks 1, context built with local_world_size = 1). There is no "
    "physical inter-node run, and the batch claims no inter-node coverage. "
    "Environment triton-dist at 7908e4ea, as pinned in moe-a2a-002."
)

# Predicted verdicts and exact ledger/Lean references for every test in this batch.
PREDICTED_VERDICTS = {
    "d1/original/one_node/normal": {
        "predicted": "pass or mismatch (flaky/payload)",
        "mode": "pass_or_payload_mismatch",
        "reference": (
            "TargetLedger D1 row; D1 REPORT.md findings 1 & 2 (D1:67, 93-94, 174-205); "
            "bench/dist/moe/all_to_all_single_2d/Proofs/Negatives.lean "
            "(NoTrail.missing_trailing_barrier_not_drf); intra-node K11 at D1:93-94 "
            "under A8; #664 risk R4; passed in moe-a2a-002 (#2014) over 3 repeats"
        ),
    },
    "d1/original/one_node/boundary": {
        "predicted": "pass or mismatch (flaky/payload)",
        "mode": "pass_or_payload_mismatch",
        "reference": (
            "TargetLedger D1 row; D1 REPORT.md findings 1 & 2 (D1:67, 93-94, 174-205); "
            "Proofs/Negatives.lean (NoTrail.missing_trailing_barrier_not_drf); "
            "narrow grid num_sm=1 < W, masked non-power-of-2 hidden_dim=48, zero split; "
            "passed in moe-a2a-002 (#2014) over 3 repeats"
        ),
    },
    "d1/original/logical_nodes/normal": {
        "predicted": "mismatch (round1_payload_signature)",
        "mode": "round1_payload_mismatch",
        "reference": (
            "TargetLedger D1 row; D1 REPORT.md finding 2 (D1:174-205); "
            "Proofs/Negatives.lean (NoTrail.missing_trailing_barrier_not_drf): "
            "IS_INTRA_NODE=False executes mid barrier D1:185 (d1_path=[0,0,1,1]) "
            "but omits trailing barrier; moe-a2a-002 (#2014) observed peer round-1 "
            "rows in out_r0 in 3/3 repeats on one rank per repeat"
        ),
    },
    "d1/original/logical_nodes/boundary": {
        "predicted": "mismatch (round1_payload_signature)",
        "mode": "round1_payload_mismatch",
        "reference": (
            "TargetLedger D1 row; D1 REPORT.md finding 2 (D1:174-205); "
            "Proofs/Negatives.lean (NoTrail.missing_trailing_barrier_not_drf): "
            "IS_INTRA_NODE=False on narrow grid num_sm=1, hidden_dim=48, zero split "
            "(d1_path=[0,0,1,1]); moe-a2a-002 (#2014) observed peer round-1 rows in "
            "out_r0 in 3/3 repeats on rank 0"
        ),
    },
    "d1/trailing_only/one_node/normal": {
        "predicted": "pass",
        "mode": "pass",
        "reference": (
            "Minimal trailing-barrier-only variant (all_to_all_single_2d_trailing_only.py: "
            "pinned original plus only trailing nvshmem_barrier_all_on_stream() before return); "
            "retains IS_INTRA_NODE=True (K11 under A8) with d1_path=[1,1,1,1]; "
            "matching repeats do not show race freedom"
        ),
    },
    "d1/trailing_only/one_node/boundary": {
        "predicted": "pass",
        "mode": "pass",
        "reference": (
            "Minimal trailing-barrier-only variant on narrow grid num_sm=1, hidden_dim=48, "
            "zero split; retains IS_INTRA_NODE=True (K11 under A8) with d1_path=[1,1,1,1]; "
            "matching repeats do not show race freedom"
        ),
    },
    "d1/trailing_only/logical_nodes/normal": {
        "predicted": "pass",
        "mode": "pass",
        "reference": (
            "Minimal trailing-barrier-only variant under logical_nodes=2 (IS_INTRA_NODE=False, "
            "d1_path=[0,0,2,2]: mid barrier D1:185 plus added trailing barrier); isolates the "
            "trailing barrier alone against d1/original/logical_nodes/normal; matching repeats "
            "do not show race freedom"
        ),
    },
    "d1/trailing_only/logical_nodes/boundary": {
        "predicted": "pass",
        "mode": "pass",
        "reference": (
            "Minimal trailing-barrier-only variant under logical_nodes=2 on narrow grid "
            "num_sm=1, hidden_dim=48, zero split (IS_INTRA_NODE=False, d1_path=[0,0,2,2]); "
            "isolates the trailing barrier alone against d1/original/logical_nodes/boundary; "
            "matching repeats do not show race freedom"
        ),
    },
    "d1/fixed/logical_nodes/normal": {
        "predicted": "pass",
        "mode": "pass",
        "reference": (
            "Control: TargetLedger D1 row (all_to_all_single_2d_fixed.py L183-184, L204; "
            "signed Contract.single_call_correct, unsigned model-level Contract.two_call_reuse_correct); "
            "single-host logical-nodes control flow (IS_INTRA_NODE=False, d1_path=[0,0,2,2]); "
            "matching repeats do not show race freedom"
        ),
    },
    "d1/fixed/logical_nodes/boundary": {
        "predicted": "pass",
        "mode": "pass",
        "reference": (
            "Control: TargetLedger D1 row (all_to_all_single_2d_fixed.py L183-184, L204; "
            "unsigned #1472 narrow-grid evidence); single-host logical-nodes control flow "
            "on narrow grid num_sm=1, hidden_dim=48, zero split (d1_path=[0,0,2,2]); "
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
    """Construct the canonical protocol-1 `moe-a2a-003` request dictionary."""
    tests = []

    # Same D1 shapes, splits, seeds, and exact-integer inputs as `moe-a2a-002`.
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

    test_matrix = (
        ("original", "one_node", "triton-dist", None),
        ("original", "logical_nodes", LOGICAL_LAUNCHER, 2),
        ("trailing_only", "one_node", "triton-dist", None),
        ("trailing_only", "logical_nodes", LOGICAL_LAUNCHER, 2),
        ("fixed", "logical_nodes", LOGICAL_LAUNCHER, 2),
    )

    for variant, topo_name, launcher, logical_nodes in test_matrix:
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
                "repeats": REPEATS,
            }
            if logical_nodes is not None:
                spec["logical_nodes"] = logical_nodes
            if variant in ("original", "trailing_only") and topo_name == "one_node":
                # Both original and trailing_only intra-node D1 call K11
                # barrier_all_intra_node_atomic_cas_block (D1:93-94).
                spec["assumptions"] = ["A8"]
            tests.append(spec)

    return {
        "protocol": 1,
        "batch_id": BATCH_ID,
        "mode": "dist",
        "supersedes": None,
        "requires": {
            "sm": 90,
            "gpus": 2,
            "nodes": 1,
            "env": "triton-dist",
        },
        "timeout_s": TIMEOUT_S,
        "notes": [
            (
                "Issue #2076 (Refs #2014; follow-up to moe-a2a-002, owner list 44 item 10): "
                "reruns D1 original with 10 fresh repeats per test of 2 context-reused rounds, "
                "adds the minimal trailing-barrier-only variant d1/trailing_only (pinned original "
                "with only a trailing nvshmem_barrier_all_on_stream() added before return, nothing "
                "else from _fixed), and keeps d1/fixed/logical_nodes/{normal,boundary} as the control "
                "with the same inputs, shapes, seeds, exact-integer BF16 payloads (no FP claim), "
                "source SHA-256 pins, DL-03 platform record, and judge rules."
            ),
            SETUP_STATEMENT,
            (
                "Matching repeats do not show race freedom. A single-host NVLink run observes only "
                "specific hardware schedules and cannot rule out missing completion edges or "
                "cross-round buffer overwrite races. This batch does not modify any finding table."
            ),
            (
                "D1 variant isolation: original takes IS_INTRA_NODE=True with 0 host barriers under "
                "one_node (d1_path=[1,1,0,0], K11 under A8) and IS_INTRA_NODE=False with 1 mid barrier "
                "under logical_nodes (d1_path=[0,0,1,1]). trailing_only adds only the trailing "
                "nvshmem_barrier_all_on_stream() before returning, keeping IS_INTRA_NODE=True with "
                "1 trailing barrier under one_node (d1_path=[1,1,1,1], K11 under A8) and "
                "IS_INTRA_NODE=False with mid+trailing barriers under logical_nodes (d1_path=[0,0,2,2]). "
                "fixed unconditionally sets IS_INTRA_NODE=False with mid+trailing barriers "
                "(d1_path=[0,0,2,2] under logical_nodes). Per the 2026-12-04 owner decision "
                "(list bh option (ii), PrimitiveSources.md host_barrier_on_stream), the signed model "
                "makes no source-level claim on NVSHMEMI_JOB_GPU_LDST direct load/store runs."
            ),
            (
                "Predicted verdicts: "
                "(1) d1/original/logical_nodes/{normal,boundary}: mismatch with the round-1 payload "
                "signature (round1_payload_signature: wrong rows in out_r0 hold the peer rank's "
                "round-1 tokens_r1 slice, while out_r1 and metadata match; D1 REPORT.md finding 2, "
                "Proofs/Negatives.lean NoTrail.missing_trailing_barrier_not_drf); "
                "(2) d1/original/one_node/{normal,boundary}: pass or mismatch (flaky/payload); "
                "(3) every d1/trailing_only/{one_node,logical_nodes}/{normal,boundary} and "
                "d1/fixed/logical_nodes/{normal,boundary}: pass with exact reference equality and "
                "bit-identical repeats across all 10 repeats. Matching repeats do not show race freedom."
            ),
            (
                "Every test records the 10-element int32 launch_mode vector matching moe-coop-launch-002. "
                "All judging happens on the development side via experiments/interp_gpu/batches/moe-a2a-003/judge.py."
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


def _unpack_bf16_rows(tensor):
    if tensor.dtype != "bf16" or len(tensor.shape) != 2:
        raise ValueError(f"expected 2D bf16 tensor, got {tensor.dtype} {tensor.shape}")
    rows, cols = int(tensor.shape[0]), int(tensor.shape[1])
    words = struct.unpack(f"<{rows * cols}H", tensor.data)
    return [list(words[r * cols:(r + 1) * cols]) for r in range(rows)]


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


def expected_d1_path(test):
    variant = test["launch"]["variant"]
    is_logical = test["launcher"] == LOGICAL_LAUNCHER
    if variant == "fixed":
        return [0, 0, 2, 2]
    if variant == "trailing_only":
        return [0, 0, 2, 2] if is_logical else [1, 1, 1, 1]
    if variant == "original":
        return [0, 0, 1, 1] if is_logical else [1, 1, 0, 0]
    raise BundleError(f"unsupported D1 variant {variant!r}")


def expected_d1_outputs(test):
    """Compute exact per-rank expected outputs for a D1 test (rounds 0 and 1)."""
    launch = test["launch"]
    ranks = test["ranks"]
    hidden_dim = int(launch["hidden_dim"])
    max_out_rows = int(launch["max_out_rows"])
    inputs = _regenerate_input_map(test)

    tok_r0 = _unpack_int8_3d(inputs["tokens_r0"], test["inputs"][0]["shape"])
    tok_r1 = _unpack_int8_3d(inputs["tokens_r1"], test["inputs"][1]["shape"])
    d1_path = expected_d1_path(test)

    def exchange_round(tokens, splits_mat):
        send_starts = [_flat_excl_scan(splits_mat[s]) for s in range(ranks)]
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


def expected_round1_overwrite_candidates(test, dst_rank):
    """Map each row index of `out_r0` on `dst_rank` to its peer round-1 overwrite candidate.

    When a sender `src` enters round 1 before `dst_rank` finishes reading `recv_buf[src]`
    in round 0, `src` writes `splits_r1[src][dst_rank]` rows starting at row 0 of
    `recv_buf[src]`. In `dst_rank`'s `out_r0`, `src`'s round-0 rows begin at
    `dst_slot_start = sum(splits_r0[s][dst_rank] for s < src)`. Thus for
    `0 <= i < min(splits_r0[src][dst_rank], splits_r1[src][dst_rank])`, output row
    `dst_slot_start + i` can be overwritten by `tokens_r1[src][send_start_r1[src][dst_rank] + i]`.
    """
    launch = test["launch"]
    ranks = test["ranks"]
    max_out_rows = int(launch["max_out_rows"])
    splits_r0 = launch["splits_r0"]
    splits_r1 = launch["splits_r1"]
    inputs = _regenerate_input_map(test)
    tok_r1 = _unpack_int8_3d(inputs["tokens_r1"], test["inputs"][1]["shape"])

    send_starts_r1 = [_flat_excl_scan(splits_r1[s]) for s in range(ranks)]
    candidates = [None] * max_out_rows
    dst_row = 0
    for src in range(ranks):
        cnt_r0 = int(splits_r0[src][dst_rank])
        cnt_r1 = int(splits_r1[src][dst_rank])
        st_r1 = send_starts_r1[src][dst_rank]
        overlap = min(cnt_r0, cnt_r1)
        for i in range(overlap):
            r1_row_idx = st_r1 + i
            words = [_bf16_bits_from_int(v) for v in tok_r1[src][r1_row_idx]]
            candidates[dst_row + i] = {
                "src_rank": src,
                "src_r1_row": r1_row_idx,
                "words": words,
            }
        dst_row += cnt_r0
    return candidates


def check_round1_payload_signature(test, dst_rank, gpu_out_r0, ref_out_r0):
    """Check whether every mismatched element in `out_r0` matches the peer's round-1 slice."""
    gpu_rows = _unpack_bf16_rows(gpu_out_r0)
    ref_rows = _unpack_bf16_rows(ref_out_r0)
    candidates = expected_round1_overwrite_candidates(test, dst_rank)

    diff_elements = 0
    r1_matched_elements = 0
    non_r1_diff_elements = 0
    affected_rows = []
    sources_seen = set()

    for row_idx, (g_row, r_row) in enumerate(zip(gpu_rows, ref_rows)):
        row_diffs = 0
        row_r1_matches = 0
        cand = candidates[row_idx]
        cand_words = cand["words"] if cand is not None else None
        for col_idx, (gw, rw) in enumerate(zip(g_row, r_row)):
            if gw != rw:
                diff_elements += 1
                row_diffs += 1
                if cand_words is not None and gw == cand_words[col_idx]:
                    r1_matched_elements += 1
                    row_r1_matches += 1
                else:
                    non_r1_diff_elements += 1
        if row_diffs > 0:
            if cand is not None and row_r1_matches == row_diffs:
                sources_seen.add(cand["src_rank"])
            affected_rows.append({
                "out_row": row_idx,
                "diff_cols": row_diffs,
                "r1_matched_cols": row_r1_matches,
                "src_rank": cand["src_rank"] if cand is not None else None,
                "src_r1_row": cand["src_r1_row"] if cand is not None else None,
            })

    peer_only = bool(sources_seen) and all(src != dst_rank for src in sources_seen)
    matched = (
        diff_elements > 0
        and non_r1_diff_elements == 0
        and r1_matched_elements == diff_elements
        and peer_only
    )
    return {
        "matched": matched,
        "peer_only": peer_only,
        "diff_elements": diff_elements,
        "r1_matched_elements": r1_matched_elements,
        "non_r1_diff_elements": non_r1_diff_elements,
        "affected_rows": affected_rows,
    }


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


def _matches_prediction(pred_info, verdict, classes, output_reports, r1_sig_summary):
    mode = pred_info.get("mode")
    cls_set = set(classes)
    if mode == "pass":
        return verdict == "pass"
    if mode == "pass_or_payload_mismatch":
        if verdict == "pass":
            return True
        return verdict == "mismatch" and cls_set <= {"value_mismatch", "flaky", "round1_payload_signature"}
    if mode == "round1_payload_mismatch":
        if verdict != "mismatch":
            return False
        if not (cls_set <= {"value_mismatch", "flaky", "round1_payload_signature"}):
            return False
        if "round1_payload_signature" not in cls_set:
            return False
        # Every non-out_r0 output must pass exact reference checks, and every
        # mismatched out_r0 digest must satisfy the round-1 payload signature.
        for key, rep in output_reports.items():
            if not key.endswith("/out_r0") and not rep["passed"]:
                return False
        return (
            r1_sig_summary["mismatched_out_r0_digests"] > 0
            and r1_sig_summary["non_signature_out_r0_digests"] == 0
        )
    return False


def judge_bundle(batch_dir, bundle_dir, request_commit=None):
    """Judge a complete `moe-a2a-003` GPU result bundle (DL-03, env, A8, launch_mode, exact ref, bit-identity)."""
    batch, manifest, env_info = validate_and_load_bundle(batch_dir, bundle_dir, request_commit)
    try:
        require_platform(batch, bundle_dir)
    except (OSError, ValueError) as err:
        raise BundleError(str(err)) from err

    bundle_dir = Path(bundle_dir)
    test_reports = []
    row_buckets = {"D1": []}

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
                "matches_prediction": False,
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
                "matches_prediction": False,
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
                "matches_prediction": False,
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
                "matches_prediction": False,
                "reference": pred_info.get("reference"),
                "outputs": {},
            }
        else:
            expected_per_rank = expected_d1_outputs(test)
            classes = set()
            output_reports = {}
            launch_mode_errors = []
            observed_launch_modes = {}
            r1_sig_summary = {
                "mismatched_out_r0_digests": 0,
                "signature_out_r0_digests": 0,
                "non_signature_out_r0_digests": 0,
                "signature_repeats": 0,
                "details": [],
            }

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
                        r1_sig = None
                        if name in ("launch_mode", "copy_launch_mode"):
                            vals = _unpack_int32(gpu)
                            observed_launch_modes[key] = vals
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
                                if name == "out_r0" and cat == "value_mismatch":
                                    r1_sig_summary["mismatched_out_r0_digests"] += 1
                                    r1_sig = check_round1_payload_signature(test, rank, gpu, ref)
                                    if r1_sig["matched"]:
                                        classes.add("round1_payload_signature")
                                        r1_sig_summary["signature_out_r0_digests"] += 1
                                        r1_sig_summary["signature_repeats"] += reps
                                    else:
                                        r1_sig_summary["non_signature_out_r0_digests"] += 1
                                    r1_sig_summary["details"].append({
                                        "rank": rank,
                                        "sha256": digest,
                                        "repeats": reps,
                                        **r1_sig,
                                    })
                        rec = {
                            "sha256": digest,
                            "repeats": reps,
                            "passed": ok,
                            "class": cat,
                            "detail": detail,
                        }
                        if r1_sig is not None:
                            rec["round1_payload_signature"] = r1_sig
                        per_digest.append(rec)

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
            sorted_classes = sorted(classes)
            matches_pred = _matches_prediction(
                pred_info, verdict, sorted_classes, output_reports, r1_sig_summary
            )
            entry = {
                "id": test_id,
                "row": row,
                "coverage": cov,
                "gpu_status": status,
                "verdict": verdict,
                "classes": sorted_classes,
                "repeats": test["repeats"],
                "predicted": pred_info.get("predicted"),
                "matches_prediction": matches_pred,
                "reference": pred_info.get("reference"),
                "launch_modes": observed_launch_modes,
                "round1_payload_signature": r1_sig_summary,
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
    all_within_predictions = all(e["matches_prediction"] for e in test_reports)
    return {
        "batch_id": BATCH_ID,
        "request_commit": manifest.get("request_commit"),
        "passed": passed,
        "all_within_predictions": all_within_predictions,
        "rows": rows_summary,
        "tests": test_reports,
        "env": {k: env_info.get(k) for k in ("gpus", "driver", "cuda", "python", "versions")},
    }


def render_markdown(report):
    lines = [
        f"Batch `{report['batch_id']}` (request commit `{report['request_commit']}`)",
        "",
        f"All verdicts within predictions: `{'yes' if report['all_within_predictions'] else 'no'}`.",
        "Note: matching repeats do not show race freedom.",
        "",
        "| Row | Verdict | Mismatch classes |",
        "| --- | --- | --- |",
    ]
    for row_id in ("D1",):
        info = report["rows"][row_id]
        cls = ", ".join(info["classes"]) if info["classes"] else "—"
        lines.append(f"| {row_id} | {info['verdict']} | {cls} |")
    lines.extend([
        "",
        "| Test | Coverage | GPU status | Verdict | Predicted | Matches prediction | Classes |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ])
    for entry in report["tests"]:
        cls = ", ".join(entry["classes"]) if entry["classes"] else "—"
        pred = entry.get("predicted") or "—"
        mp = "yes" if entry.get("matches_prediction") else "no"
        lines.append(
            f"| {entry['id']} | {entry['coverage']} | {entry['gpu_status']} | "
            f"{entry['verdict']} | {pred} | {mp} | {cls} |"
        )
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", nargs="?", type=Path, help="path to results/moe-a2a-003 bundle")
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
