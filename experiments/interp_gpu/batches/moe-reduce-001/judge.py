#!/usr/bin/env python3
"""Offline development-side judge and request generator for `moe-reduce-001` (Issue #1923).

Judges protocol-1 GPU result bundles for D4 (`moe_reduce_rs.py` original and
`moe_reduce_rs_fixed.py` repaired, across both `a2a` and `ring` paths) and D5
(`moe_reduce_ar.py` original and `moe_reduce_ar_fixed.py` repaired, via
`run_moe_reduce_ar`) on one NVLink pair (`sm_90`, `gpus=2`, `nodes=1`,
`triton-dist` at `7908e4ea`).

Checks enforced on every test:
  1. Protocol-1 bundle completeness, `env.json` H800 `sm_90` and software pins,
     input SHA-256 verification, and DL-03 platform facts (`require_platform`).
  2. A8 native P2P atomic support (`cudaDevP2PAttrNativeAtomicSupported`) on
     both directed links (`0->1`, `1->0`) for D4 and D5.
  3. Exact 10-element `int32` cooperative `launch_mode` vector matching
     `moe-coop-launch-002` (`grid_x == 16` and `use_cooperative == 1` for D4
     a2a; `grid_x == 6` and `use_cooperative == -1` for D4 ring; `grid_x == 32`
     and `use_cooperative == 1` for D5 allreduce).
  4. Bit-identity across all `repeats >= 3` fresh launches for every output
     tensor on every rank (`len(distinct) == 1`).
  5. Numerical check of `reduced` against a deterministic host reference
     (`scripts/interp/compare.py`): zero sentinel `footprint`, zero `nan_inf`,
     and zero `semantics`-class deviation beyond `TOLERANCE_BAND`
     (`0.1 + 0.05 * max|ref|`). A difference that fails only the comparator's
     `1e-2 + 1e-2 * |ref|` gate while staying inside `TOLERANCE_BAND` (with
     expected `launch_mode`, bit-identical repeats, zero footprint/NaN/Inf,
     and DL-03 + A8 checks satisfied) is reported as `tolerance_discrepancy`
     and referred to `#1677–#1691` rather than failing the verdict.

Scope notes:
  - Matching repeats do not show race freedom; race freedom rests on the Lean
    theorems and their stated assumptions/scope limits.
  - The host reference is a numerical check, not an FP claim (FP numerics and
    accuracy belong to `#1677–#1691`). Inputs are `normal`/`boundary` on the
    `2^-16` grid and the host reference sums in sequential FP32 while GPU
    grouped GEMM uses `tl.dot`; therefore the comparator tolerance outcome
    (`1e-2 + 1e-2 * |ref|`) is not predicted for repaired runs.

Usage:
    PYTHONPATH=scripts python3 experiments/interp_gpu/batches/moe-reduce-001/judge.py \\
        <bundle-dir> [--batch <batch-dir>] [--request-commit <40-hex>] [--json]

Exit codes:
    0  every test passed or had only a `tolerance_discrepancy` referred to
       `#1677–#1691` (with DL-03 platform, A8, `launch_mode`, repeat
       bit-identity, and zero footprint/NaN/Inf/`semantics` checks satisfied)
    1  at least one test has a `semantics` mismatch, `flaky` repeat,
       `launch_mode` error, `platform_a8` failure, or non-`ok` GPU status
    2  the request or result bundle is missing, incomplete, corrupt, or fails
       DL-03 platform checks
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

BATCH_ID = "moe-reduce-001"
ENTRY = "experiments/interp_gpu/batches/moe-reduce-001/harness.py::run"
HEX40 = re.compile(r"^[0-9a-f]{40}$")
HEX64 = re.compile(r"^[0-9a-f]{64}$")
REQUIRED_VERSIONS = ("torch", "triton", "triton_dist", "nvshmem_library", "nvshmem_bindings")
REQUIRED_MACHINE_FIELDS = ("python", "cuda", "driver")
TOLERANCE_BAND = (0.1, 0.05)  # (abs, rel) band separating minor drift from semantic errors
NUMERICAL_DISCREPANCY_REF = "#1677-#1691"
PASS_VERDICTS = ("pass", "tolerance_discrepancy")

# Per-path expected launch_mode fields: (expect_use_cooperative, expect_grid_x)
PATH_LAUNCH_EXPECTATIONS = {
    ("D4", "a2a"): (1, 16),
    ("D4", "ring"): (-1, 6),
    ("D5", "allreduce"): (1, 32),
}

# Predicted verdicts and Lean/ledger references for every (row, variant, path) triple.
# Note: inputs are normal/boundary (2^-16 grid) and the host reference sums in sequential
# FP32 while GPU grouped GEMM uses tl.dot, so the 1e-2 + 1e-2*|ref| tolerance outcome is
# NOT predicted (FP accuracy belongs to #1677-#1691).
PREDICTED_VERDICTS = {
    ("D4", "original", "a2a"): {
        "verdict": (
            "pass or fail (schedule-dependent: may fail with semantics-class mismatch or "
            "flaky repeats on Call-2 context reuse via D4 ledger row F08 "
            "[stale_flag_allows_early_scatter], or satisfy launch_mode/repeat/semantics "
            "checks when the race window does not trigger; 1e-2 + 1e-2*|ref| tolerance "
            "outcome not predicted — FP accuracy belongs to #1677-#1691)"
        ),
        "lean_refs": [
            "D4 ledger row (documents/TargetLedger.md: D4 moe_reduce_rs kernels)",
            "#1590",
            "D4 ledger row F08 (model counterexample): VeriTile.Bench.MoeReduceRS.Distributed.stale_flag_allows_early_scatter (bench/dist/moe/moe_reduce_rs/Proofs/Negatives.lean; host wait_stream D4:920 before gemm_done_flag.zero_() D4:945)",
            "D4 ledger row F07 (model counterexample): VeriTile.Bench.MoeReduceRS.Distributed.original_release_counter_not_drf (bench/dist/moe/moe_reduce_rs/Proofs/Negatives.lean; release-only GPU counter ADD D4:243/324 vs plain reset D4:246/327)",
        ],
    },
    ("D4", "fixed", "a2a"): {
        "verdict": (
            "pass on exact batch checks (expected launch_mode [grid_x=16, use_cooperative=1], "
            "bit-identical repeats [len(distinct) == 1], zero sentinel footprint/NaN/Inf, "
            "zero semantics-class mismatch, DL-03 + A8 checks satisfied; 1e-2 + 1e-2*|ref| "
            "tolerance outcome not predicted — FP accuracy belongs to #1677-#1691)"
        ),
        "lean_refs": [
            "D4 ledger row (documents/TargetLedger.md: D4 moe_reduce_rs kernels)",
            "#1590",
            "Signed a2a_implements_all / a2a_completes / a2a_can_complete (bench/dist/moe/moe_reduce_rs/Proofs/A2AConsumerImplements.lean, A2AConsumerComplete.lean)",
            "Host ready-reset check (bench/dist/moe/moe_reduce_rs/Proofs/check_host_rounds.py)",
        ],
    },
    ("D4", "original", "ring"): {
        "verdict": (
            "pass or fail (schedule-dependent: may fail with semantics-class mismatch or "
            "flaky repeats on Call-2 context reuse via D4 ledger row F08 "
            "[stale_flag_allows_early_scatter] or ring counter/fence gap, or satisfy "
            "launch_mode/repeat/semantics checks when NVLink/L2 coherence masks races; "
            "1e-2 + 1e-2*|ref| tolerance outcome not predicted — FP accuracy belongs to #1677-#1691)"
        ),
        "lean_refs": [
            "D4 ledger row (documents/TargetLedger.md: D4 moe_reduce_rs kernels)",
            "#1590",
            "D4 ledger row F08 (model counterexample): VeriTile.Bench.MoeReduceRS.Distributed.stale_flag_allows_early_scatter (bench/dist/moe/moe_reduce_rs/Proofs/Negatives.lean)",
            "D4 ledger row F07 (model counterexample): VeriTile.Bench.MoeReduceRS.Distributed.original_release_counter_not_drf (bench/dist/moe/moe_reduce_rs/Proofs/Negatives.lean)",
            "D4 ring last-arriver release-only counter D4:723 and missing fence before signal_op D4:725 (bench/dist/moe/moe_reduce_rs/Proofs/CounterRepair.lean, RingConsumerNegative.lean)",
        ],
    },
    ("D4", "fixed", "ring"): {
        "verdict": (
            "pass on exact batch checks (expected launch_mode [grid_x=6, use_cooperative=-1], "
            "bit-identical repeats [len(distinct) == 1], zero sentinel footprint/NaN/Inf, "
            "zero semantics-class mismatch, DL-03 + A8 checks satisfied; 1e-2 + 1e-2*|ref| "
            "tolerance outcome not predicted — FP accuracy belongs to #1677-#1691)"
        ),
        "lean_refs": [
            "D4 ledger row (documents/TargetLedger.md: D4 moe_reduce_rs kernels)",
            "#1590",
            "Signed ring_implements_all / ring_completes / ring_can_complete (bench/dist/moe/moe_reduce_rs/Proofs/RingConsumerImplements.lean; under A21/A22)",
            "Repaired counter and ring fence AST check (bench/dist/moe/moe_reduce_rs/check_sources.py, Proofs/CounterRepair.lean)",
        ],
    },
    ("D5", "original", "allreduce"): {
        "verdict": (
            "pass or fail (schedule-dependent: may fail with semantics-class mismatch or "
            "flaky repeats when CTA 0 publishes before CTAs 1..2 finish symm_reduce_buffer "
            "writes via D5 ledger row F09 [source_missing_grid_barrier_race / source_not_drf], "
            "or satisfy launch_mode/repeat/semantics checks when CTAs finish first; "
            "1e-2 + 1e-2*|ref| tolerance outcome not predicted — FP accuracy belongs to #1677-#1691)"
        ),
        "lean_refs": [
            "D5 ledger row (documents/TargetLedger.md: D5 moe_reduce_ar kernels)",
            "#1517",
            "D5 ledger row F09 (model counterexample): VeriTile.Bench.MoeReduceAR.SourceRace.source_missing_grid_barrier_race / source_not_drf (bench/dist/moe/moe_reduce_ar/Proofs/SourceRace.lean; missing pre-publish barrier_on_this_grid before D5:616)",
            "D5 ledger row F09 hand-written negative: no_pre_barrier_race_and_wrong_output (bench/dist/moe/moe_reduce_ar/Proofs/Negatives.lean)",
            "D5 ledger row F10 (undocumented reliance): release-only producer tile counters D5:398/479 (bench/dist/moe/moe_reduce_ar/Proofs/Producer.lean; unrepaired_counter_not_drf in Negatives.lean; unrepaired_counter_32_2chunk_not_drf in UnifiedScaledProofs.lean)",
        ],
    },
    ("D5", "fixed", "allreduce"): {
        "verdict": (
            "pass on exact batch checks (expected launch_mode [grid_x=32, use_cooperative=1], "
            "bit-identical repeats [len(distinct) == 1], zero sentinel footprint/NaN/Inf, "
            "zero semantics-class mismatch, DL-03 + A8 checks satisfied; 1e-2 + 1e-2*|ref| "
            "tolerance outcome not predicted — FP accuracy belongs to #1677-#1691)"
        ),
        "lean_refs": [
            "D5 ledger row (documents/TargetLedger.md: D5 moe_reduce_ar kernels)",
            "#1517",
            "Signed unified_implements_all / unified_completes / scaled_implements_all / scaledSource_drf / scaledSource_post (bench/dist/moe/moe_reduce_ar/Proofs/UnifiedCompiled.lean, ScaledConsumer.lean, ScaledRawTransfer.lean)",
            "Unified P=32 producer+consumer proofs (bench/dist/moe/moe_reduce_ar/Proofs/UnifiedScaledProofs.lean, UnifiedScaledRawTransfer.lean)",
        ],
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


def _make_case_inputs(cls, seed_base, ntokens_logical, topk, num_experts, k_dim, n_logical):
    return [
        _input_spec("x", "bf16", [2, ntokens_logical, topk, k_dim], {"class": cls, "seed": seed_base}),
        _input_spec("weights", "bf16", [2, num_experts, k_dim, n_logical], {"class": cls, "seed": seed_base + 1}),
        _input_spec(
            "chosen_experts",
            "int32",
            [2, ntokens_logical, topk],
            {"class": cls, "seed": seed_base + 2, "low": 0, "high": num_experts - 1},
        ),
        _input_spec("expert_weight", "fp32", [2, ntokens_logical, topk], {"class": cls, "seed": seed_base + 3}),
    ]


def build_batch_spec():
    """Construct the canonical protocol-1 `moe-reduce-001` request dictionary."""
    # Precompute shared input specs per (row, input_set) so original vs fixed
    # and D4 a2a vs ring run on identical byte-pinned inputs.
    d4_normal_inputs = _make_case_inputs("normal", 4010, 16, 2, 4, 64, 8)
    d4_boundary_inputs = _make_case_inputs("boundary", 4020, 32, 4, 8, 128, 8)
    d5_normal_inputs = _make_case_inputs("normal", 5010, 16, 2, 4, 64, 8)
    d5_boundary_inputs = _make_case_inputs("boundary", 5020, 35, 3, 4, 128, 8)

    d4_geoms = {
        "normal": {
            "inputs": d4_normal_inputs,
            "out_rows": 256,
            "params": {
                "ntokens": 512,
                "ntokens_logical": 16,
                "tok_repeat": 32,
                "topk": 2,
                "num_experts": 4,
                "K": 64,
                "N": 512,
                "N_logical": 8,
                "col_repeat": 64,
                "n_chunks": 2,
                "rounds": 2,
                "input_scale": 0.25,
                "persistent": False,
            },
        },
        "boundary": {
            "inputs": d4_boundary_inputs,
            "out_rows": 128,
            "params": {
                "ntokens": 256,
                "ntokens_logical": 32,
                "tok_repeat": 8,
                "topk": 4,
                "num_experts": 8,
                "K": 128,
                "N": 512,
                "N_logical": 8,
                "col_repeat": 64,
                "n_chunks": 4,
                "rounds": 2,
                "input_scale": 0.25,
                "persistent": False,
            },
        },
    }

    d5_geoms = {
        "normal": {
            "inputs": d5_normal_inputs,
            "out_rows": 64,
            "params": {
                "ntokens": 64,
                "ntokens_logical": 16,
                "tok_repeat": 4,
                "topk": 2,
                "num_experts": 4,
                "K": 64,
                "N": 512,
                "N_logical": 8,
                "col_repeat": 64,
                "n_chunks": 2,
                "rounds": 2,
                "input_scale": 0.25,
                "persistent": False,
            },
        },
        "boundary": {
            "inputs": d5_boundary_inputs,
            "out_rows": 70,
            "params": {
                "ntokens": 70,
                "ntokens_logical": 35,
                "tok_repeat": 2,
                "topk": 3,
                "num_experts": 4,
                "K": 128,
                "N": 512,
                "N_logical": 8,
                "col_repeat": 64,
                "n_chunks": 2,
                "rounds": 2,
                "input_scale": 0.25,
                "persistent": False,
            },
        },
    }

    tests = []

    # D4: original and fixed, both a2a and ring paths, normal and boundary input sets.
    for path in ("a2a", "ring"):
        for variant in ("original", "fixed"):
            for case_name in ("normal", "boundary"):
                cfg = d4_geoms[case_name]
                tests.append({
                    "id": f"d4/{variant}/{path}/{case_name}",
                    "frontend": "triton-dist",
                    "entry": ENTRY,
                    "launch": {
                        "row": "D4",
                        "variant": variant,
                        "path": path,
                        "input_set": case_name,
                        **cfg["params"],
                    },
                    "inputs": cfg["inputs"],
                    "outputs": [
                        {"name": "launch_mode", "dtype": "int32", "shape": [10], "sentinel": "0x80000000"},
                        {"name": "reduced", "dtype": "bf16", "shape": [cfg["out_rows"], 512], "sentinel": "0x7fcd"},
                    ],
                    "reference": {"kind": "none"},
                    "ranks": 2,
                    "launcher": "triton-dist",
                    "repeats": 3,
                })

    # D5: original and fixed, run_moe_reduce_ar, normal and boundary input sets.
    for variant in ("original", "fixed"):
        for case_name in ("normal", "boundary"):
            cfg = d5_geoms[case_name]
            tests.append({
                "id": f"d5/{variant}/allreduce/{case_name}",
                "frontend": "triton-dist",
                "entry": ENTRY,
                "launch": {
                    "row": "D5",
                    "variant": variant,
                    "path": "allreduce",
                    "input_set": case_name,
                    **cfg["params"],
                },
                "inputs": cfg["inputs"],
                "outputs": [
                    {"name": "launch_mode", "dtype": "int32", "shape": [10], "sentinel": "0x80000000"},
                    {"name": "reduced", "dtype": "bf16", "shape": [cfg["out_rows"], 512], "sentinel": "0x7fcd"},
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
        "supersedes": None,
        "requires": {"sm": 90, "gpus": 2, "nodes": 1, "env": "triton-dist"},
        "timeout_s": 600,
        "notes": [
            "Issue #1923 (owner list 40 items 14(b) & 16; DL-52): protocol-1 distributed GPU batch exercising both the pinned original and repaired files of D4 (bench/dist/moe/moe_reduce_rs/moe_reduce_rs.py and moe_reduce_rs_fixed.py on both a2a and ring paths) and D5 (bench/dist/moe/moe_reduce_ar/moe_reduce_ar.py and moe_reduce_ar_fixed.py via run_moe_reduce_ar) on one idle NVLink pair (2 H800 sm_90 GPUs, nodes=1, triton-dist at 7908e4ea, 3 fresh repeats per test). Refs #1590, #1517.",
            "Matching repeats do not show race freedom. Passing outputs on observed GPU schedules establish only bit-identical repeats and absence of observed semantics-class mismatches on those runs; race freedom rests on the Lean theorems and their stated assumptions and scope boundaries.",
            "The host reference in judge.py is a numerical check, not an FP claim (FP numerics and accuracy belong to #1677-#1691). Because inputs are normal/boundary on the 2^-16 grid and the host reference sums in sequential FP32 while GPU grouped GEMM uses tl.dot, the comparator tolerance outcome (|gpu - ref| <= 1e-2 + 1e-2 * |ref|) is not predicted. A tolerance-only discrepancy inside TOLERANCE_BAND (0.1 + 0.05 * max|ref|), with expected launch_mode, bit-identical repeats (len(distinct) == 1), zero sentinel footprint/NaN/Inf, zero semantics-class mismatch, and DL-03 + A8 checks satisfied, is reported as tolerance_discrepancy and referred to #1677-#1691 without failing repaired_passed or exit status.",
            "Predicted verdicts for D4 original a2a (d4/original/a2a/{normal,boundary}): pass or fail (schedule-dependent; 1e-2 + 1e-2*|ref| tolerance outcome not predicted). D4 ledger row model counterexample F08 (VeriTile.Bench.MoeReduceRS.Distributed.stale_flag_allows_early_scatter, bench/dist/moe/moe_reduce_rs/Proofs/Negatives.lean) predicts that on Call-2 context reuse (rounds=2), reduce_stream.wait_stream(current_stream) (D4:920) precedes gemm_done_flag.zero_() (D4:945), allowing the consumer to observe stale 1 and scatter uninitialized/stale grouped_gemm_out values into symm_reduce_scatter_buffer (showing as a semantics-class mismatch or flaky repeats if the race window hits). D4 ledger row model counterexample F07 (VeriTile.Bench.MoeReduceRS.Distributed.original_release_counter_not_drf, bench/dist/moe/moe_reduce_rs/Proofs/Negatives.lean) identifies the GPU release-only producer counter ADD (D4:243/324) vs plain counter reset (D4:246/327), which sm_90 L2 coherence commonly masks on hardware.",
            "Predicted verdicts for D4 original ring (d4/original/ring/{normal,boundary}): pass or fail (schedule-dependent; 1e-2 + 1e-2*|ref| tolerance outcome not predicted). Same Call-2 stream-capture ready-reset race — D4 ledger row model counterexample F08 (VeriTile.Bench.MoeReduceRS.Distributed.stale_flag_allows_early_scatter, Proofs/Negatives.lean) — and release-only producer counter — D4 ledger row model counterexample F07 (VeriTile.Bench.MoeReduceRS.Distributed.original_release_counter_not_drf, Proofs/Negatives.lean) — plus the D4 ring consumer's release-only system-scope rs_counter ADD (D4:723) and missing libshmem_device.fence() before libshmem_device.signal_op (D4:725; Proofs/CounterRepair.lean, RingConsumerNegative.lean). If D4 ledger row F08 (stale_flag_allows_early_scatter) or a lagging peer store manifests, outputs fail with a semantics-class mismatch or show flaky repeats; otherwise NVLink/L2 ordering may mask the races and the run passes exact batch checks.",
            "Predicted verdicts for D5 original allreduce (d5/original/allreduce/{normal,boundary}): pass or fail (schedule-dependent; 1e-2 + 1e-2*|ref| tolerance outcome not predicted). D5 ledger row model counterexample F09 (VeriTile.Bench.MoeReduceAR.SourceRace.source_missing_grid_barrier_race / source_not_drf in bench/dist/moe/moe_reduce_ar/Proofs/SourceRace.lean; no_pre_barrier_race_and_wrong_output in Proofs/Negatives.lean) predicts that in reduce_topk_allreduce_kernel (32 CTAs), CTA 0 publishes topk_done_ptr[n_chunk] = 1 (D5:617) without a preceding barrier_on_this_grid, allowing remote CTAs 1..2 to read zero/stale symm_reduce_buffer tiles (D5:640) while local CTAs 1..2 are still writing them (normal has 2 M-tiles, boundary has 3 M-tiles). D5 ledger row undocumented reliance F10 (release-only producer tile counters D5:398/479; bench/dist/moe/moe_reduce_ar/Proofs/Producer.lean, unrepaired_counter_not_drf in Proofs/Negatives.lean, unrepaired_counter_32_2chunk_not_drf in Proofs/UnifiedScaledProofs.lean) is typically masked by sm_90 L2 coherence.",
            "Predicted verdicts for all repaired runs (d4/fixed/{a2a,ring}/{normal,boundary}, d5/fixed/allreduce/{normal,boundary}): pass on every check this batch supports directly — expected launch_mode (grid_x=16, use_cooperative=1 for D4 a2a; grid_x=6, use_cooperative=-1 for D4 ring; grid_x=32, use_cooperative=1 for D5 allreduce), bit-identical repeats (len(distinct) == 1 across all 3 fresh repeats), zero sentinel footprint, NaN, or Inf, zero semantics-class mismatch against the host reference, and DL-03 platform + A8 P2P atomic checks satisfied. The tolerance outcome (1e-2 + 1e-2 * |ref|) is not predicted (FP accuracy belongs to #1677-#1691); any tolerance-only difference inside TOLERANCE_BAND is reported as tolerance_discrepancy referred to #1677-#1691.",
            "Each test records the exact 10-element int32 launch_mode vector as in moe-coop-launch-002 (grid_x=16, use_cooperative=1 for D4 a2a; grid_x=6, use_cooperative=-1 for D4 ring; grid_x=32, use_cooperative=1 for D5 allreduce). Both D4 and D5 cite A8 (p2p_native_atomic_supported); judge.py enforces DL-03 platform evidence and A8 native P2P atomic support on links 0->1 and 1->0.",
            "All judging happens on the development side via experiments/interp_gpu/batches/moe-reduce-001/judge.py.",
        ],
        "tests": tests,
    }


def _f32(value):
    if math.isnan(value):
        return float("nan")
    if math.isinf(value):
        return value
    try:
        return struct.unpack("<f", struct.pack("<f", value))[0]
    except OverflowError:
        return math.copysign(math.inf, value)


def _bf16_bits(value):
    if math.isnan(value):
        return 0x7FC0
    if math.isinf(value):
        return 0xFF80 if math.copysign(1.0, value) < 0 else 0x7F80
    f32 = _f32(value)
    if math.isinf(f32):
        return 0xFF80 if math.copysign(1.0, f32) < 0 else 0x7F80
    bits = struct.unpack("<I", struct.pack("<f", f32))[0]
    upper, lower = bits >> 16, bits & 0xFFFF
    if lower > 0x8000 or (lower == 0x8000 and (upper & 1)):
        upper = (upper + 1) & 0xFFFF
    return upper


def _bf16_val(value):
    upper = _bf16_bits(value)
    return struct.unpack("<f", struct.pack("<I", upper << 16))[0]


def _bf16_add(a, b):
    return _bf16_val(_f32(a) + _f32(b))


def _unpack_int32(tensor):
    if tensor.dtype != "int32":
        raise ValueError(f"expected int32 tensor, got {tensor.dtype}")
    count = len(tensor.data) // 4
    return list(struct.unpack(f"<{count}i", tensor.data))


def _pack_bf16_matrix(rows, tok_repeat, col_repeat):
    """Expand logical (R_l, C_l) float values by (tok_repeat, col_repeat) into a bf16 Tensor."""
    out = bytearray()
    for row in rows:
        row_bytes = bytearray()
        for val in row:
            word = _bf16_bits(val).to_bytes(2, "little")
            row_bytes += word * col_repeat
        out += row_bytes * tok_repeat
    return Tensor("bf16", (len(rows) * tok_repeat, len(rows[0]) * col_repeat), bytes(out))


_REF_CACHE = {}


def reference_outputs(test):
    """Compute the deterministic per-rank host reference `reduced` BF16 tensors for `test`."""
    launch = test["launch"]
    row = launch["row"]
    cache_key = (
        row,
        launch["ntokens_logical"],
        launch["tok_repeat"],
        launch["topk"],
        launch["num_experts"],
        launch["K"],
        launch["N_logical"],
        launch["col_repeat"],
        launch["input_scale"],
        tuple((spec["name"], spec["sha256"]) for spec in test["inputs"]),
    )
    if cache_key in _REF_CACHE:
        return _REF_CACHE[cache_key]

    by_name = {spec["name"]: gen_inputs.generate(spec["dtype"], spec["shape"], spec["gen"]) for spec in test["inputs"]}
    for spec in test["inputs"]:
        if by_name[spec["name"]].sha256() != spec["sha256"]:
            raise BundleError(f"{test['id']}: regenerated input {spec['name']} hash mismatch")

    ranks = test["ranks"]
    t_log = int(launch["ntokens_logical"])
    tok_rep = int(launch["tok_repeat"])
    topk = int(launch["topk"])
    num_experts = int(launch["num_experts"])
    k_dim = int(launch["K"])
    n_log = int(launch["N_logical"])
    col_rep = int(launch["col_repeat"])
    scale = float(launch["input_scale"])

    x_vals, _ = interp_compare.decode(by_name["x"])
    w_vals, _ = interp_compare.decode(by_name["weights"])
    ce_vals, _ = interp_compare.decode(by_name["chosen_experts"])
    ew_vals, _ = interp_compare.decode(by_name["expert_weight"])

    # Compute per-rank logical top-k reduced matrix: local_sum[r][t][c]
    local_sum = []
    for r in range(ranks):
        w_rank_base = r * num_experts * k_dim * n_log
        # Pre-extract W[e][k][c] scaled in bf16
        w_scaled = []
        for e in range(num_experts):
            e_base = w_rank_base + e * k_dim * n_log
            mat = []
            for k in range(k_dim):
                k_base = e_base + k * n_log
                mat.append([_bf16_val(w_vals[k_base + c] * scale) for c in range(n_log)])
            w_scaled.append(mat)

        r_rows = []
        for t in range(t_log):
            # Per-slot grouped GEMM outputs C[s][c] narrowed to BF16
            slot_outs = []
            for s in range(topk):
                idx_slot = (r * t_log + t) * topk + s
                expert = ce_vals[idx_slot]
                ew = _f32(ew_vals[idx_slot] * scale)
                x_base = idx_slot * k_dim
                x_row = [_bf16_val(x_vals[x_base + k] * scale) for k in range(k_dim)]
                w_e = w_scaled[expert]
                c_row = []
                for c in range(n_log):
                    acc = 0.0
                    for k in range(k_dim):
                        acc = _f32(acc + _f32(x_row[k] * w_e[k][c]))
                    acc = _f32(acc * ew)
                    c_row.append(_bf16_val(acc))
                slot_outs.append(c_row)

            if row == "D4":
                # D4 a2a and ring both accumulate top-k sum in BF16.
                tok_row = []
                for c in range(n_log):
                    total = slot_outs[0][c]
                    for s in range(1, topk):
                        total = _bf16_add(total, slot_outs[s][c])
                    tok_row.append(total)
            else:
                # D5 reduce_topk_allreduce_kernel accumulates local top-k in FP32 and narrows on store to BF16.
                tok_row = []
                for c in range(n_log):
                    total = 0.0
                    for s in range(topk):
                        total = _f32(total + slot_outs[s][c])
                    tok_row.append(_bf16_val(total))
            r_rows.append(tok_row)
        local_sum.append(r_rows)

    refs = {}
    if row == "D4":
        seg = t_log // ranks
        for r in range(ranks):
            start = r * seg
            mat = []
            for t in range(start, start + seg):
                mat.append([_bf16_add(local_sum[0][t][c], local_sum[1][t][c]) for c in range(n_log)])
            refs[r] = _pack_bf16_matrix(mat, tok_rep, col_rep)
    else:
        mat = []
        for t in range(t_log):
            mat.append([_bf16_add(local_sum[0][t][c], local_sum[1][t][c]) for c in range(n_log)])
        full_tensor = _pack_bf16_matrix(mat, tok_rep, col_rep)
        for r in range(ranks):
            refs[r] = full_tensor

    _REF_CACHE[cache_key] = refs
    return refs


def _check_launch_mode(values, *, test_id, rank, ranks, expect_use_coop, expect_grid_x):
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
    if kw_use != expect_use_coop:
        errors.append(f"{test_id} rank {rank}: observed kwarg use_cooperative={kw_use} != {expect_use_coop}")
    if grid_x != expect_grid_x:
        errors.append(f"{test_id} rank {rank}: observed grid_x={grid_x} != {expect_grid_x}")
    if comp_coop == 0:
        errors.append(f"{test_id} rank {rank}: compiled metadata.launch_cooperative_grid is False")
    elif comp_coop not in (-1, 1):
        errors.append(f"{test_id} rank {rank}: invalid compiled_coop sentinel {comp_coop}")
    return errors


def _max_finite_abs(tensor):
    vals, _ = interp_compare.decode(tensor)
    finite = [abs(v) for v in vals if math.isfinite(v)]
    return max(finite) if finite else 0.0


def _classify_reduced(gpu, ref, sentinel):
    checks = interp_compare.compare(gpu, ref, sentinel=sentinel)
    if checks["passed"]:
        return True, None, {"checks": checks, "ref_sha256": ref.sha256()}
    if (checks["footprint"] or 0) > 0 or (checks["nan_inf"] or 0) > 0:
        category = "semantics"
    elif (checks["gate"] or 0) > 0:
        ref_scale = _max_finite_abs(ref)
        limit = TOLERANCE_BAND[0] + TOLERANCE_BAND[1] * ref_scale
        category = "tolerance" if math.isfinite(checks["max_abs"]) and checks["max_abs"] <= limit else "semantics"
    else:
        category = "semantics"
    return False, category, {"checks": checks, "ref_sha256": ref.sha256()}


def _load_json(path, label):
    _require(path.is_file(), f"missing {label}: {path.name}")
    try:
        return json.loads(path.read_text())
    except json.JSONDecodeError as err:
        raise BundleError(f"corrupt JSON in {label}: {err}") from err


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


def judge_bundle(batch_dir, bundle_dir, request_commit=None):
    """Judge a complete `moe-reduce-001` GPU result bundle."""
    batch, manifest, env_info = validate_and_load_bundle(batch_dir, bundle_dir, request_commit)
    try:
        require_platform(batch, bundle_dir)
    except (OSError, ValueError) as error:
        raise BundleError(str(error)) from error

    bundle_dir = Path(bundle_dir)
    test_reports = []
    group_buckets = defaultdict(list)

    for test in batch["tests"]:
        test_id = test["id"]
        launch = test["launch"]
        row = launch["row"]
        variant = launch["variant"]
        path = launch["path"]
        status = manifest["tests"][test_id]
        meta, loaded = _validate_test_meta(test, bundle_dir / test_id, status)
        pred_info = PREDICTED_VERDICTS[(row, variant, path)]

        if status == "skipped_env":
            entry = {
                "id": test_id,
                "row": row,
                "variant": variant,
                "path": path,
                "gpu_status": status,
                "verdict": "skipped_env",
                "predicted_verdict": pred_info["verdict"],
                "lean_refs": pred_info["lean_refs"],
                "classes": ["environment"],
                "reasons": meta.get("reasons", []),
                "outputs": {},
            }
        elif status == "input_mismatch":
            entry = {
                "id": test_id,
                "row": row,
                "variant": variant,
                "path": path,
                "gpu_status": status,
                "verdict": "mismatch",
                "predicted_verdict": pred_info["verdict"],
                "lean_refs": pred_info["lean_refs"],
                "classes": ["environment"],
                "detail": "GPU side reported input_mismatch",
                "outputs": {},
            }
        elif status == "timeout":
            entry = {
                "id": test_id,
                "row": row,
                "variant": variant,
                "path": path,
                "gpu_status": status,
                "verdict": "mismatch",
                "predicted_verdict": pred_info["verdict"],
                "lean_refs": pred_info["lean_refs"],
                "classes": ["liveness"],
                "detail": "GPU launch timed out",
                "outputs": {},
            }
        elif status != "ok":
            entry = {
                "id": test_id,
                "row": row,
                "variant": variant,
                "path": path,
                "gpu_status": status,
                "verdict": "mismatch",
                "predicted_verdict": pred_info["verdict"],
                "lean_refs": pred_info["lean_refs"],
                "classes": ["runtime"],
                "detail": f"GPU launch ended with {status}",
                "outputs": {},
            }
        else:
            refs = reference_outputs(test)
            expect_use_coop, expect_grid_x = PATH_LAUNCH_EXPECTATIONS[(row, path)]
            classes = set()
            output_reports = {}
            launch_modes = {}
            launch_mode_errors = []

            for rank in range(test["ranks"]):
                for spec in test["outputs"]:
                    name = spec["name"]
                    key = f"rank{rank}/{name}"
                    distinct_map = meta["distinct"][key]
                    flaky = len(distinct_map) > 1
                    if flaky:
                        classes.add("flaky")

                    per_digest = []
                    all_ok = True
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
                                expect_use_coop=expect_use_coop,
                                expect_grid_x=expect_grid_x,
                            )
                            ok = not errs
                            cat = None if ok else "launch_mode"
                            detail = {"launch_mode": lm_vals, "errors": errs}
                            if not ok:
                                all_ok = False
                                classes.add("launch_mode")
                                launch_mode_errors.extend(errs)
                        elif name == "reduced":
                            ok, cat, detail = _classify_reduced(gpu, refs[rank], spec.get("sentinel"))
                            if not ok:
                                all_ok = False
                                classes.add(cat)
                        else:
                            raise BundleError(f"{test_id}: unexpected output {name!r}")

                        per_digest.append({
                            "sha256": digest,
                            "repeats": rep_count,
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
            if not classes:
                verdict = "pass"
            elif classes == {"tolerance"}:
                verdict = "tolerance_discrepancy"
            else:
                verdict = "mismatch"
            entry = {
                "id": test_id,
                "row": row,
                "variant": variant,
                "path": path,
                "gpu_status": status,
                "verdict": verdict,
                "predicted_verdict": pred_info["verdict"],
                "lean_refs": pred_info["lean_refs"],
                "classes": sorted(classes),
                "repeats": test["repeats"],
                "launch_modes": launch_modes,
                "outputs": output_reports,
            }
            if verdict == "tolerance_discrepancy":
                entry["numerical_discrepancy_ref"] = NUMERICAL_DISCREPANCY_REF
                entry["detail"] = (
                    "tolerance-only numerical discrepancy against host reference; "
                    f"referred to {NUMERICAL_DISCREPANCY_REF} (FP accuracy not predicted)"
                )
            if launch_mode_errors:
                entry["launch_mode_errors"] = launch_mode_errors
            if a8_errors:
                entry["a8_failures"] = a8_errors

        test_reports.append(entry)
        group_buckets[(row, variant)].append(entry)

    summary = {}
    for (row, variant), entries in sorted(group_buckets.items()):
        key = f"{row}/{variant}"
        if all(e["verdict"] == "pass" for e in entries):
            summary[key] = {"verdict": "pass", "classes": []}
        elif all(e["verdict"] in PASS_VERDICTS for e in entries):
            summary[key] = {
                "verdict": "tolerance_discrepancy",
                "classes": ["tolerance"],
                "numerical_discrepancy_ref": NUMERICAL_DISCREPANCY_REF,
            }
        elif all(e["verdict"] == "skipped_env" for e in entries):
            summary[key] = {"verdict": "skipped_env", "classes": ["environment"]}
        else:
            summary[key] = {
                "verdict": "mismatch",
                "classes": sorted({c for e in entries for c in e["classes"]}),
            }

    passed = all(e["verdict"] in PASS_VERDICTS for e in test_reports)
    repaired_passed = all(e["verdict"] in PASS_VERDICTS for e in test_reports if e["variant"] == "fixed")
    return {
        "batch_id": BATCH_ID,
        "request_commit": manifest.get("request_commit"),
        "passed": passed,
        "repaired_passed": repaired_passed,
        "summary": summary,
        "tests": test_reports,
        "env": {k: env_info.get(k) for k in ("gpus", "driver", "cuda", "python", "versions")},
    }


def render_markdown(report):
    lines = [
        f"Batch `{report['batch_id']}` (request commit `{report['request_commit']}`)",
        "",
        "| Group | Verdict | Mismatch classes |",
        "| --- | --- | --- |",
    ]
    for group, info in report["summary"].items():
        cls = ", ".join(info["classes"]) if info["classes"] else "—"
        if info.get("numerical_discrepancy_ref"):
            cls = f"{cls} (referred to {info['numerical_discrepancy_ref']})"
        lines.append(f"| {group} | {info['verdict']} | {cls} |")
    lines.extend([
        "",
        "| Test | GPU status | Verdict | Repeat bit-identical | Classes |",
        "| --- | --- | --- | --- | --- |",
    ])
    for entry in report["tests"]:
        cls = ", ".join(entry["classes"]) if entry["classes"] else "—"
        if entry.get("numerical_discrepancy_ref"):
            cls = f"{cls} (referred to {entry['numerical_discrepancy_ref']})"
        outs = entry.get("outputs", {})
        rep_id = (
            "yes"
            if outs and all(o.get("repeat_bit_identical") for o in outs.values())
            else ("no" if outs else "—")
        )
        lines.append(
            f"| {entry['id']} | {entry['gpu_status']} | {entry['verdict']} | {rep_id} | {cls} |"
        )
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", nargs="?", type=Path, help="path to results/moe-reduce-001 bundle")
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
