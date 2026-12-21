#!/usr/bin/env python3
"""Development-side judge and batch generator for `moe-a2a-inter-node-001` (Issue #2497).

Compares completed GPU result bundles for D3 (`all_to_all_vdev_2d_offset_inter_node`
original and repaired `_fixed` on 2 logical nodes of 1 rank each over one H800 NVLink
pair, `triton-dist-logical-nodes`) against an exact pure-Python standard-library D3
two-hop model reference (no torch or numpy required on the development side).

Enforces:
- DL-03 platform facts via `gpurun.platform_facts.require_platform`
- H800 `sm_90` environment, `env.nodes == 1`, software version pins, and `DONE`
- Logical-nodes metadata (`topology == "logical-nodes"`, `logical_nodes == 2`,
  `local_ranks == 1`, `ranks == 2`, `launcher == "triton-dist-logical-nodes"`)
- Full 10 repeats per test (`short_repeats` -> `inconclusive`, exit `1`)
- Sentinel-untouched rejection (`0x80000000` for `int32`, `0x7fcd` for `bf16`)
- Exact 10-element `launch_mode` checks (cooperative launch and observed grid)
- Exact row-by-row comparison against the D3 model prediction on both rounds
- Zero-flakiness across all 10 repeats (`len(distinct) == 1`)

Usage:
    PYTHONPATH=scripts python3 experiments/interp_gpu/batches/moe-a2a-inter-node-001/judge.py \\
        <bundle-dir> [--batch <batch-dir>] [--request-commit <40-hex>] [--json]
    PYTHONPATH=scripts python3 experiments/interp_gpu/batches/moe-a2a-inter-node-001/judge.py \\
        --write-batch

Exit codes:
    0  every test passed (DL-03 platform, logical-nodes metadata, full 10 repeats,
       launch_mode, exact D3 rows/metadata, zero flakiness)
    1  at least one test is `inconclusive` (`short_repeats`), `mismatch`, `flaky`,
       `sentinel`, `launch_mode`, or non-ok status
    2  the request or result bundle is missing, incomplete, corrupt, fails DL-03
       platform checks, or violates logical-nodes metadata invariants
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
from gpurun.platform_facts import require_platform  # noqa: E402
from interp import gen_inputs, tensorfile  # noqa: E402

BATCH_ID = "moe-a2a-inter-node-001"
SUPERSEDES = None
ENTRY = "experiments/interp_gpu/batches/moe-a2a-inter-node-001/harness.py::run"
LOGICAL_LAUNCHER = "triton-dist-logical-nodes"
HEX40 = re.compile(r"^[0-9a-f]{40}$")
HEX64 = re.compile(r"^[0-9a-f]{64}$")
REQUIRED_VERSIONS = ("torch", "triton", "triton_dist", "nvshmem_library", "nvshmem_bindings")
REQUIRED_MACHINE_FIELDS = ("python", "cuda", "driver")

INT32_SENTINEL_VAL = -0x80000000
BF16_SENTINEL_BITS = 0x7FCD

# Predicted verdicts and exact D3 ledger / REPORT / Lean references per test.
PREDICTED_VERDICTS = {
    "d3/original/normal": {
        "predicted": "pass or mismatch (flaky/payload/liveness)",
        "reference": (
            "documents/TargetLedger.md row D3; "
            "bench/dist/moe/all_to_all_vdev_2d_offset_inter_node/REPORT.md: "
            "missing Hop-1 completion edge before per_node_data_signal ADD (D3:215-231, "
            "LIT-c05, D1/D7 undocumented reliance: fence() excludes NBI put completion); "
            "system-scope CUDA ld_acquire waits on NVSHMEM-written exchange_meta_signal "
            "(D3:183-202, D3:236) and per_node_data_signal (D3:289-292, LIT-b07, E-NV12); "
            "omitted same-node relay wait (D3:288 skips src_node == node_id; "
            "Proofs/OriginalRace.lean original_no_same_node_wait_race); plain tl.store "
            "signal-pad zeroing (D3:139; model counterexample plainZero_ownRank_race_and_not_drf "
            "for localWorldSize >= 2); LIT-c08/LIT-c10 third-rank pull reliance (not exercised "
            "at local_world_size=1 on NVLink); 1-CTA source-read defect (D3:203-231, D3:528-529, "
            "avoided here by grid_size=2). Matching repeats do not show race freedom."
        ),
    },
    "d3/original/boundary": {
        "predicted": "pass or mismatch (flaky/payload/liveness)",
        "reference": (
            "documents/TargetLedger.md row D3; "
            "bench/dist/moe/all_to_all_vdev_2d_offset_inter_node/REPORT.md: same D3 findings "
            "as d3/original/normal (LIT-c05 D3:215-231, LIT-b07 D3:236 and D3:289-292, omitted "
            "same-node wait D3:288, plain D3:139 signal zeroing), exercised here with ne=4, "
            "grid_size=3 (2 push CTAs updating per_node_data_signal without quiet() and 3-CTA "
            "strided pull), zero splits, empty experts, pure cross-node round 0, and asymmetric "
            "round 1. Matching repeats do not show race freedom."
        ),
    },
    "d3/fixed/normal": {
        "predicted": "pass",
        "reference": (
            "documents/TargetLedger.md row D3 & DL-52; "
            "bench/dist/moe/all_to_all_vdev_2d_offset_inter_node/all_to_all_vdev_2d_offset_inter_node_fixed.py "
            "(C1-C16, H1-H2: C8 signal_op SET 0 + quiet, C1/C5/C7 pre-grid-barrier quiet, "
            "C2 Hop-1 quiet before per_node_data_signal ADD, C3/C4/C12/C14 SHMEM signal_wait_until "
            "on both same-node and remote-node signals, C9-C11/C13 relay forwarding into fwd_buffer, "
            "C15 K11 CAS deletion; Proofs/ForwardingModel.lean, Proofs/ForwardingNoIntraBar.lean, "
            "Proofs/RepairedLoweredSim.lean R1-R4). Single-host logical-nodes control flow only "
            "(logical_nodes=2, local_ranks=1 over NVLink); matching repeats do not show race freedom."
        ),
    },
    "d3/fixed/boundary": {
        "predicted": "pass",
        "reference": (
            "documents/TargetLedger.md row D3 & DL-52; "
            "bench/dist/moe/all_to_all_vdev_2d_offset_inter_node/all_to_all_vdev_2d_offset_inter_node_fixed.py "
            "(C1-C16, H1-H2; Proofs/ForwardingModel.lean, Proofs/ForwardingNoIntraBar.lean, "
            "Proofs/RepairedLoweredSim.lean R1-R4) on boundary splits: ne=4, grid_size=3 "
            "(2 push CTAs -> per_node_data_signal >= 2, strided 3-CTA pull), zero splits, "
            "empty experts, pure cross-node round 0, asymmetric round 1, and 2-round context reuse. "
            "Single-host logical-nodes control flow only; matching repeats do not show race freedom."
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
    """Construct the canonical protocol-1 `moe-a2a-inter-node-001` request dictionary."""
    d3_shapes = {
        "normal": {
            "cls": "normal",
            "seed_r0": 3101,
            "seed_r1": 3102,
            "ne": 2,
            "k": 4,
            "token_len": 64,
            "major_align": 1,
            "grid_size": 2,
            "overflow_factor": 2,
            "max_token_num_per_rank": 16,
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
            "seed_r0": 3111,
            "seed_r1": 3112,
            "ne": 4,
            "k": 4,
            "token_len": 48,
            "major_align": 1,
            "grid_size": 3,
            "overflow_factor": 2,
            "max_token_num_per_rank": 16,
            "send_tokens": 9,
            "max_out_tokens": 16,
            # Round 0: pure cross-node traffic (zero self-sends), empty expert rows,
            # leading and trailing zeros. Round 1: mixed same-node + cross-node with
            # asymmetric receive totals (12 vs 6) and scattered zero splits.
            "splits_r0": [
                [[0, 0, 0, 0], [3, 0, 6, 0]],
                [[2, 0, 4, 3], [0, 0, 0, 0]],
            ],
            "splits_r1": [
                [[4, 0, 2, 0], [0, 2, 0, 1]],
                [[0, 3, 1, 2], [2, 0, 1, 0]],
            ],
        },
    }

    tests = []
    for variant in ("original", "fixed"):
        for kind in ("normal", "boundary"):
            cfg = d3_shapes[kind]
            nsplits = 2 * cfg["ne"]
            test_id = f"d3/{variant}/{kind}"
            tests.append({
                "id": test_id,
                "frontend": "triton-dist",
                "entry": ENTRY,
                "launch": {
                    "row": "D3",
                    "variant": variant,
                    "rounds": 2,
                    "ne": cfg["ne"],
                    "k": cfg["k"],
                    "token_len": cfg["token_len"],
                    "major_align": cfg["major_align"],
                    "grid_size": cfg["grid_size"],
                    "overflow_factor": cfg["overflow_factor"],
                    "max_token_num_per_rank": cfg["max_token_num_per_rank"],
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
                    {"name": "d3_meta", "dtype": "int32", "shape": [6], "sentinel": "0x80000000"},
                    {"name": "out_splits_r0", "dtype": "int32", "shape": [nsplits], "sentinel": "0x80000000"},
                    {"name": "out_splits_r1", "dtype": "int32", "shape": [nsplits], "sentinel": "0x80000000"},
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
                "launcher": LOGICAL_LAUNCHER,
                "logical_nodes": 2,
                "repeats": 10,
                "timeout_s": 900,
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
                "Issue #2497 (owner list 63 items 5 & 7, owner list 39 decision 6, DL-52 in "
                "documents/TargetLedger.md): functional GPU validation batch for row D3 "
                "(all_to_all_vdev_2d_offset_inter_node original and repaired _fixed) on one "
                "H800 NVLink pair (sm_90, gpus=2, nodes=1, env=triton-dist at 7908e4ea) using "
                "launcher triton-dist-logical-nodes (2 ranks as 2 logical nodes of 1 rank each, "
                "LOCAL_WORLD_SIZE=1, nnodes=2), 10 fresh repeats per test, 2 context-reused "
                "rounds per repeat, exact-integer BF16 payloads (no floating-point claim)."
            ),
            (
                "Exclusive pair: no (no timing, small tensors, NVSHMEM heap ~1 GB per rank; "
                "may run on a partially occupied NVLink pair per owner list 63 item 5)."
            ),
            (
                "Logical-nodes scope boundary (documents/GpuInterNodeRuns.md): running 2 logical "
                "nodes of 1 rank on one physical host (meta.json topology='logical-nodes', "
                "logical_nodes=2, local_ranks=1) exercises nnodes>1 control flow, signal layout, "
                "and relay-forwarding paths without physical inter-host NIC/RDMA/IBGDA transport "
                "or multi-rank intra-node forwarding (local_world_size=1). Matching repeats do "
                "not show race freedom."
            ),
            (
                "Predicted verdicts (citing documents/TargetLedger.md row D3 and "
                "bench/dist/moe/all_to_all_vdev_2d_offset_inter_node/REPORT.md): "
                "(1) d3/original/{normal,boundary}: pass or mismatch (flaky/payload/liveness) "
                "— missing Hop-1 completion edge before per_node_data_signal ADD (D3:215-231, "
                "LIT-c05, D1/D7), system-scope CUDA ld_acquire waits on NVSHMEM-written "
                "exchange_meta_signal (D3:183-202, D3:236) and per_node_data_signal (D3:289-292, "
                "LIT-b07, E-NV12), omitted same-node relay wait (D3:288), plain tl.store "
                "signal-pad zeroing (D3:139), LIT-c08/LIT-c10 third-rank pull reliance, and "
                "1-CTA source-read defect (D3:203-231, D3:528-529, avoided here by explicit "
                "grid_size=2 for normal and grid_size=3 for boundary); "
                "(2) d3/fixed/{normal,boundary}: pass — exact row and metadata agreement with "
                "the D3 model prediction and bit-identical outputs across all 10 repeats "
                "(all_to_all_vdev_2d_offset_inter_node_fixed.py C1-C16, H1-H2; "
                "Proofs/ForwardingModel.lean, Proofs/ForwardingNoIntraBar.lean, "
                "Proofs/RepairedLoweredSim.lean R1-R4)."
            ),
            (
                "Every test records DL-03 platform facts and the 10-element int32 launch_mode "
                "vector matching moe-coop-launch-002 and moe-a2a-002. All judging happens on "
                "the development side via "
                "experiments/interp_gpu/batches/moe-a2a-inter-node-001/judge.py."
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
    rows, cols = tensor.shape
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


def _next_power_of_2(n):
    p = 1
    while p < n:
        p <<= 1
    return p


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
    nodes = test["logical_nodes"]
    local = ranks // nodes
    local_rank = rank % local
    return [rank, ranks, local, nodes, local_rank, local_rank]


def expected_d3_outputs(test):
    """Compute exact per-rank expected outputs from the D3 two-hop routing model.

    Models `Routing.lean::twoHop_allToAllV` and `ForwardingModel.lean` for
    `all_to_all_vdev_2d` (`rank_in_row=True`, `has_input_offset=False`, `MAJOR_ALIGN=1`)
    across 2 consecutive rounds on `ranks=2`, `logical_nodes=2` (`local_world_size=1`),
    and cross-checks two-hop relay delivery against direct expert-major S7 `AllToAllV`.
    """
    launch = test["launch"]
    ranks = int(test["ranks"])
    nnodes = int(test["logical_nodes"])
    local_world_size = ranks // nnodes
    ne = int(launch["ne"])
    token_len = int(launch["token_len"])
    major_align = int(launch["major_align"])
    if major_align != 1:
        raise ValueError(f"D3 reference expects major_align == 1, got {major_align}")
    max_token_num_per_rank = int(launch["max_token_num_per_rank"])
    overflow_factor = int(launch["overflow_factor"])
    max_recv_tokens_per_rank = max_token_num_per_rank * max(1, overflow_factor)
    max_out_tokens = int(launch["max_out_tokens"])
    signal_pad_len = _next_power_of_2(2 * nnodes + 2 * local_world_size)

    inputs = _regenerate_input_map(test)
    tok_r0 = _unpack_int8_3d(inputs["tokens_r0"], test["inputs"][0]["shape"])
    tok_r1 = _unpack_int8_3d(inputs["tokens_r1"], test["inputs"][1]["shape"])

    def run_round(tokens, splits_cube):
        # Phase 0: per-sender input offsets and per-node relay offsets.
        in_offsets = []
        per_node_offsets = []
        send_totals = []
        for s in range(ranks):
            flat_in = [int(splits_cube[s][dst][e]) for dst in range(ranks) for e in range(ne)]
            in_off = _flat_excl_scan(flat_in)
            in_offsets.append(in_off)
            send_totals.append(in_off[-1] + flat_in[-1])

            pno = []
            for nid in range(nnodes):
                node_splits = [
                    int(splits_cube[s][nid * local_world_size + lr][e])
                    for lr in range(local_world_size)
                    for e in range(ne)
                ]
                pno.extend(_flat_excl_scan(node_splits))
            per_node_offsets.append(pno)

        # Hop 1: push each (s -> dst, eid) segment into relay's transfer_buffer.
        # Track slot ownership explicitly to prove relay segments are disjoint and in-bounds.
        relay_buf = [
            [[0] * token_len for _ in range(nnodes * max_recv_tokens_per_rank)]
            for _ in range(ranks)
        ]
        relay_written = [set() for _ in range(ranks)]
        for s in range(ranks):
            src_node = s // local_world_size
            src_local = s % local_world_size
            for dst in range(ranks):
                dst_node = dst // local_world_size
                relay = src_local + dst_node * local_world_size
                for e in range(ne):
                    split_id = dst * ne + e
                    cnt = int(splits_cube[s][dst][e])
                    s_off = in_offsets[s][split_id]
                    p_off = per_node_offsets[s][split_id]
                    for j in range(cnt):
                        slot = src_node * max_recv_tokens_per_rank + p_off + j
                        if not (0 <= slot < nnodes * max_recv_tokens_per_rank):
                            raise ValueError(f"relay slot {slot} out of bounds")
                        if slot in relay_written[relay]:
                            raise ValueError(f"overlapping relay slot {slot} on relay {relay}")
                        relay_written[relay].add(slot)
                        relay_buf[relay][slot] = list(tokens[s][s_off + j])

        # Phase 3 & Hop 2: receiver transposed out_splits (ne, ranks), out_source_offset,
        # and exact pull from relay (or forwarded own buffer) into expert-major output.
        out_splits_list = []
        out_offsets_list = []
        recv_totals = []
        out_tensors = []
        for dst in range(ranks):
            dst_node = dst // local_world_size
            out_splits = [
                int(splits_cube[src][dst][e])
                for e in range(ne)
                for src in range(ranks)
            ]
            out_off = _flat_excl_scan(out_splits)
            recv_tot = out_off[-1] + out_splits[-1]
            if recv_tot > max_out_tokens:
                raise ValueError(
                    f"rank {dst} recv_tot={recv_tot} exceeds max_out_tokens={max_out_tokens}"
                )

            rows = [[0] * token_len for _ in range(max_out_tokens)]
            for e in range(ne):
                for src in range(ranks):
                    split_id = e * ranks + src
                    cnt = out_splits[split_id]
                    d_off = out_off[split_id]
                    src_node = src // local_world_size
                    src_local = src % local_world_size
                    relay = src_local + dst_node * local_world_size
                    p_off = per_node_offsets[src][dst * ne + e]
                    s_off = in_offsets[src][dst * ne + e]
                    for j in range(cnt):
                        slot = src_node * max_recv_tokens_per_rank + p_off + j
                        two_hop_row = relay_buf[relay][slot]
                        direct_row = tokens[src][s_off + j]
                        if two_hop_row != direct_row:
                            raise AssertionError(
                                f"D3 two-hop model disagreed with direct S7 AllToAllV at "
                                f"dst={dst}, src={src}, e={e}, j={j}"
                            )
                        rows[d_off + j] = list(two_hop_row)

            out_splits_list.append(_pack_int32(out_splits))
            out_offsets_list.append(_pack_int32(out_off))
            recv_totals.append(recv_tot)
            out_tensors.append(_pack_bf16_rows(rows))

        return send_totals, recv_totals, out_splits_list, out_offsets_list, out_tensors

    send_r0, recv_r0, os_r0, off_r0, out_r0 = run_round(tok_r0, launch["splits_r0"])
    send_r1, recv_r1, os_r1, off_r1, out_r1 = run_round(tok_r1, launch["splits_r1"])

    per_rank = {}
    for r in range(ranks):
        per_rank[r] = {
            "topology": _pack_int32(expected_topology(test, r)),
            "d3_meta": _pack_int32([send_r0[r], recv_r0[r], send_r1[r], recv_r1[r], 2, signal_pad_len]),
            "out_splits_r0": os_r0[r],
            "out_splits_r1": os_r1[r],
            "offsets_r0": off_r0[r],
            "offsets_r1": off_r1[r],
            "out_r0": out_r0[r],
            "out_r1": out_r1[r],
        }
    return per_rank


def check_launch_mode(values, *, test_id, output_name, rank, ranks, expect_grid_x):
    """Validate the 10-element int32 launch_mode vector (cooperative grid expected)."""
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
    """Validate test meta.json and tensors; return `(meta, loaded, repeat_issue)`."""
    meta = _load_json(test_dir / "meta.json", f"{test['id']}/meta.json")
    _require(
        meta.get("status") == manifest_status,
        f"{test['id']}: manifest status {manifest_status!r} != meta status {meta.get('status')!r}",
    )
    if manifest_status == "skipped_env":
        return meta, {}, None

    expected_local = test["ranks"] // test["logical_nodes"]
    _require(
        meta.get("ranks") == test["ranks"] and meta.get("launcher") == test["launcher"],
        f"{test['id']}: unexpected ranks or launcher in meta.json",
    )
    _require(
        meta.get("topology") == "logical-nodes"
        and meta.get("logical_nodes") == test["logical_nodes"]
        and meta.get("local_ranks") == expected_local,
        f"{test['id']}: logical-nodes test missing required topology='logical-nodes', "
        f"logical_nodes={test['logical_nodes']}, local_ranks={expected_local} "
        f"(got topology={meta.get('topology')!r}, logical_nodes={meta.get('logical_nodes')!r}, "
        f"local_ranks={meta.get('local_ranks')!r})",
    )

    if manifest_status != "ok":
        return meta, {}, None

    expected_inputs = {
        spec["name"]: {"expected_sha256": spec["sha256"], "sha256": spec["sha256"], "match": True}
        for spec in test["inputs"]
    }
    _require(meta.get("inputs") == expected_inputs, f"{test['id']}: input hash check mismatch in meta.json")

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


def _has_sentinel(tensor, sentinel_hex):
    """True iff the whole tensor or any element still holds the unfilled sentinel pattern."""
    if sentinel_hex is None:
        return False
    expected = tensorfile.filled(tensor.dtype, tensor.shape, sentinel_hex)
    if tensor.data == expected.data:
        return True
    if tensor.dtype == "int32" and sentinel_hex.lower() == "0x80000000":
        return any(v == INT32_SENTINEL_VAL for v in _unpack_int32(tensor))
    if tensor.dtype == "bf16" and sentinel_hex.lower() == "0x7fcd":
        count = len(tensor.data) // 2
        return any(w == BF16_SENTINEL_BITS for w in struct.unpack(f"<{count}H", tensor.data))
    return False


def _judge_exact_rows(gpu, ref, sentinel_hex):
    """Compare a 2D BF16 output tensor row-by-row against the exact D3 model reference."""
    if _has_sentinel(gpu, sentinel_hex):
        return False, "sentinel", "output still contains unfilled sentinel 0x7fcd"
    gpu_rows = _unpack_bf16_rows(gpu)
    ref_rows = _unpack_bf16_rows(ref)
    if gpu_rows == ref_rows:
        return True, "exact", f"exact match on all {len(ref_rows)} rows"
    bad_rows = 0
    first = None
    for r_idx, (g_row, e_row) in enumerate(zip(gpu_rows, ref_rows)):
        if g_row != e_row:
            bad_rows += 1
            if first is None:
                for c_idx, (gv, ev) in enumerate(zip(g_row, e_row)):
                    if gv != ev:
                        first = (r_idx, c_idx, gv, ev)
                        break
    r_idx, c_idx, gv, ev = first
    return (
        False,
        "value_mismatch",
        f"{bad_rows}/{len(ref_rows)} rows mismatch; first at row {r_idx} col {c_idx}: "
        f"got 0x{gv:04x}, expected 0x{ev:04x}",
    )


def _judge_exact_int32(gpu, ref, sentinel_hex):
    if _has_sentinel(gpu, sentinel_hex):
        return False, "sentinel", "output still contains unfilled sentinel 0x80000000"
    g_vals = _unpack_int32(gpu)
    r_vals = _unpack_int32(ref)
    if g_vals == r_vals:
        return True, "exact", f"exact match ({g_vals})"
    return False, "value_mismatch", f"got {g_vals}, expected {r_vals}"


def judge_bundle(batch_dir, bundle_dir, request_commit=None):
    """Judge a `moe-a2a-inter-node-001` GPU result bundle."""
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
        cov = coverage_class(batch, test)
        meta, loaded, repeat_issue = _validate_test_meta(test, bundle_dir / test_id, status)
        pred_info = PREDICTED_VERDICTS.get(test_id, {})

        if status == "skipped_env":
            entry = {
                "id": test_id,
                "row": "D3",
                "variant": test["launch"]["variant"],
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
                "row": "D3",
                "variant": test["launch"]["variant"],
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
                "row": "D3",
                "variant": test["launch"]["variant"],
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
                "row": "D3",
                "variant": test["launch"]["variant"],
                "coverage": cov,
                "gpu_status": status,
                "verdict": "mismatch",
                "classes": ["runtime"],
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
                "row": "D3",
                "variant": test["launch"]["variant"],
                "coverage": cov,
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
            expected_per_rank = expected_d3_outputs(test)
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
                            if _has_sentinel(gpu, spec.get("sentinel")):
                                all_ok = False
                                classes.add("sentinel")
                                ok, cat, detail = False, "sentinel", "launch_mode contains unfilled sentinel 0x80000000"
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
                            ok, cat, detail = _judge_exact_rows(gpu, ref, spec.get("sentinel"))
                            if not ok:
                                all_ok = False
                                classes.add(cat)
                        else:
                            ref = expected_per_rank[rank][name]
                            ok, cat, detail = _judge_exact_int32(gpu, ref, spec.get("sentinel"))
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

            verdict = "pass" if not classes else "mismatch"
            entry = {
                "id": test_id,
                "row": "D3",
                "variant": test["launch"]["variant"],
                "coverage": cov,
                "gpu_status": status,
                "verdict": verdict,
                "classes": sorted(classes),
                "repeats": test["repeats"],
                "topology": meta.get("topology"),
                "logical_nodes": meta.get("logical_nodes"),
                "local_ranks": meta.get("local_ranks"),
                "predicted": pred_info.get("predicted"),
                "reference": pred_info.get("reference"),
                "launch_modes": observed_launch_modes,
                "outputs": output_reports,
            }
            if launch_mode_errors:
                entry["launch_mode_errors"] = launch_mode_errors

        test_reports.append(entry)

    def _summarize_entries(entries):
        if any(e["verdict"] == "inconclusive" for e in entries):
            verdict = "inconclusive"
        elif entries and all(e["verdict"] == "pass" for e in entries):
            verdict = "pass"
        elif entries and all(e["verdict"] == "skipped_env" for e in entries):
            verdict = "skipped_env"
        else:
            verdict = "mismatch"
        return {
            "verdict": verdict,
            "classes": sorted({c for e in entries for c in e["classes"]}),
        }

    overall_summary = _summarize_entries(test_reports)
    overall_verdict = overall_summary["verdict"]
    orig_summary = _summarize_entries([e for e in test_reports if e["variant"] == "original"])
    fixed_summary = _summarize_entries([e for e in test_reports if e["variant"] == "fixed"])
    return {
        "batch_id": BATCH_ID,
        "request_commit": manifest.get("request_commit"),
        "verdict": overall_verdict,
        "passed": overall_verdict == "pass",
        "rows": {
            "D3_original": orig_summary,
            "D3_fixed": fixed_summary,
        },
        "tests": test_reports,
        "env": {k: env_info.get(k) for k in ("gpus", "driver", "cuda", "python", "versions")},
    }


def render_markdown(report):
    lines = [
        f"Batch `{report['batch_id']}` (request commit `{report['request_commit']}`): **{report['verdict']}**",
        "",
        "Note: matching repeats do not show race freedom; single-host logical nodes exercise "
        "`nnodes > 1` control flow over NVLink without physical inter-host NIC/RDMA transport.",
        "",
        "| Test | Coverage | GPU status | Verdict | Predicted | Classes |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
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
    parser.add_argument("bundle", nargs="?", type=Path, help="path to results/moe-a2a-inter-node-001 bundle")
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
