#!/usr/bin/env python3
"""Deterministic offline judge and manifest generator for `d4-ring-a21-a22-litmus-001` (Issue #1590).

Evaluates a completed protocol-1 GPU result bundle for the D4 ring A21/A22
litmus batch, enforcing DL-03 platform metadata and classifying each test case
deterministically:

- `observed_consistent`: 0 stale initial-sentinel observations and 0 protocol
  errors across all repeats, rounds, trials, and cells. Empirical observation
  only: cannot prove hardware ordering, cannot discharge or narrow A21/A22
  without an owner decision, and shows nothing unless the batch's sensitivity
  is known (if `a21_cumulative_fence/no_fence_control` is also
  `observed_consistent`, the batch has not shown that it can detect reordering
  on that platform).
- `observed_reordering`: > 0 stale initial-sentinel observations
  (`stale_init_sentinel_cells > 0` with `other_mismatch_cells == 0` and
  `warmup_mismatch_cells == 0`) on an `assumption_under_test` or
  `negative_control` case (recorded with exact trial counts, cell counts, and
  first-witness values). A read of the initial value after the signal is a
  counterexample to the litmus pattern's ordering on the recorded GPU, driver,
  and NVSHMEM version; whether and how it bears on A21 or A22 is an owner
  question.
- `control_anomaly`: > 0 stale initial-sentinel observations on
  `a22_signal_wait_acquire/with_post_wait_fence_control` (`role == "strong_control"`).
  With fences on both sides, a stale read there points to a litmus or platform
  fault, not to A22's reader-side ordering (`ok=False`, `counterexample_observed=False`).
- `protocol_error`: any non-initial-sentinel payload mismatch
  (`other_mismatch_cells > 0`, e.g., `-1` fill left by a reader that never
  loaded), warmup mismatch, trial/cell count mismatch, or config/topology/witness
  invariant violation (`ok=False`, `counterexample_observed=False`).

Usage:
    PYTHONPATH=scripts python3 experiments/interp_gpu/batches/d4-ring-a21-a22-litmus-001/judge.py \\
        <bundle-dir> [--batch <batch-dir>] [--request-commit <40-hex>] [--json]

    PYTHONPATH=scripts python3 experiments/interp_gpu/batches/d4-ring-a21-a22-litmus-001/judge.py \\
        --write-batch

Exit codes:
    0  bundle and DL-03 platform checks pass; no assumption-under-test case
       observed reordering, no strong-control case observed a control anomaly,
       and no case had protocol errors or non-ok GPU status
    1  at least one assumption-under-test case observed reordering
       (`stale_init_sentinel_cells > 0`), a strong-control case observed a
       control anomaly, or any case had a protocol error (`other_mismatch > 0`,
       warmup/count/config/invariant mismatch) or non-ok GPU status
    2  the request or result bundle is missing, incomplete, corrupt, or fails
       DL-03 platform metadata validation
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
for _p in (str(SCRIPTS), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from gpurun import run as gpurun_run  # noqa: E402
from gpurun.platform_facts import require_platform  # noqa: E402
from interp import tensorfile  # noqa: E402
import harness  # noqa: E402

BATCH_ID = "d4-ring-a21-a22-litmus-001"
ENTRY = "experiments/interp_gpu/batches/d4-ring-a21-a22-litmus-001/harness.py::run"
HEX40 = re.compile(r"^[0-9a-f]{40}$")
HEX64 = re.compile(r"^[0-9a-f]{64}$")
REQUIRED_VERSIONS = ("torch", "triton", "triton_dist", "nvshmem_library", "nvshmem_bindings")
REQUIRED_MACHINE_FIELDS = ("python", "cuda", "driver")

INTERPRETATION_BOUNDARY = (
    "Empirical GPU litmus observations only. Zero stale observations "
    "('observed_consistent') on the tests under assumption cannot prove "
    "hardware ordering, cannot discharge or narrow A21 or A22 without an "
    "owner decision, and show nothing unless the batch's sensitivity is known: "
    "if a21_cumulative_fence/no_fence_control is also 'observed_consistent', "
    "the batch has not shown that it can detect reordering on that platform. "
    "A read of the initial value after the signal is a counterexample to the "
    "litmus pattern's ordering on the recorded GPU, driver, and NVSHMEM "
    "version; whether and how it bears on A21 or A22 is an owner question. "
    "A stale initial-value read on a22_signal_wait_acquire/with_post_wait_fence_control "
    "('strong_control') is a control anomaly pointing to a litmus or platform "
    "fault rather than A22; any non-initial-sentinel payload mismatch is a "
    "protocol error, not reordering."
)

TEST_CATALOG = (
    {
        "id": "a21_cumulative_fence/fixed",
        "variant": "a21_fixed",
        "role": "assumption_under_test",
        "assumptions": ["A21"],
        "source_ref": "moe_reduce_rs_fixed.py:724-731",
    },
    {
        "id": "a21_cumulative_fence/no_fence_control",
        "variant": "a21_no_fence_control",
        "role": "negative_control",
        "assumptions": ["A21"],
        "source_ref": "moe_reduce_rs.py:724-730",
    },
    {
        "id": "a22_signal_wait_acquire/no_post_wait_fence",
        "variant": "a22_no_post_wait_fence",
        "role": "assumption_under_test",
        "assumptions": ["A22"],
        "source_ref": "moe_reduce_rs_fixed.py:688-691",
    },
    {
        "id": "a22_signal_wait_acquire/with_post_wait_fence_control",
        "variant": "a22_with_post_wait_fence_control",
        "role": "strong_control",
        "assumptions": ["A22"],
        "source_ref": "moe_reduce_rs_fixed.py:688-691 + __fence('acq_rel','sys')",
    },
    {
        "id": "a21_a22_combined_ring/fixed",
        "variant": "a21_a22_combined_fixed",
        "role": "assumption_under_test",
        "assumptions": ["A21", "A22"],
        "source_ref": "moe_reduce_rs_fixed.py:688-731",
    },
)

DEFAULT_BLOCK_SIZE = 128
DEFAULT_N_TRIALS = 1024
DEFAULT_N_ROUNDS = 4
DEFAULT_REPEATS = 3


class BundleError(ValueError):
    """Raised when a protocol-1 request or result bundle is missing, incomplete, or corrupt."""


def _require(condition, message):
    if not condition:
        raise BundleError(message)


def _outputs_schema():
    return [
        {"name": "topology", "dtype": "int32", "shape": [6], "sentinel": "0x80000000"},
        {"name": "config", "dtype": "int32", "shape": [10], "sentinel": "0x80000000"},
        {"name": "stats", "dtype": "int64", "shape": [7], "sentinel": "0x7fffffffffffffff"},
        {"name": "first_witness", "dtype": "int64", "shape": [7], "sentinel": "0x7fffffffffffffff"},
    ]


def build_batch_spec():
    """Construct the canonical protocol-1 `d4-ring-a21-a22-litmus-001` request dictionary."""
    tests = []
    for item in TEST_CATALOG:
        spec = harness.VARIANT_SPECS[item["variant"]]
        tests.append({
            "id": item["id"],
            "frontend": "triton-dist",
            "entry": ENTRY,
            "launch": {
                "variant": item["variant"],
                "role": item["role"],
                "assumptions": list(item["assumptions"]),
                "source_ref": item["source_ref"],
                "writer_ctas": spec["writer_ctas"],
                "reader_ctas": spec["reader_ctas"],
                "block_size": DEFAULT_BLOCK_SIZE,
                "n_trials": DEFAULT_N_TRIALS,
                "n_rounds": DEFAULT_N_ROUNDS,
                "writer_counter_acq_rel": spec["writer_counter_acq_rel"],
                "writer_use_fence": spec["writer_use_fence"],
                "writer_extra_sys_fence": spec["writer_extra_sys_fence"],
                "reader_post_wait_fence": spec["reader_post_wait_fence"],
            },
            "inputs": [],
            "outputs": _outputs_schema(),
            "reference": {"kind": "none"},
            "ranks": 2,
            "launcher": "triton-dist",
            "repeats": DEFAULT_REPEATS,
        })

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
        "timeout_s": 600,
        "notes": [
            "Issue #1590 Part 1: protocol-1 GPU litmus batch testing both sides of the D4 ring cross-rank handoff in bench/dist/moe/moe_reduce_rs/moe_reduce_rs_fixed.py: A21 (d4_ring_signal_fence_cumulative, writer side L724-731) and A22 (d4_ring_signal_wait_acquire, reader side L688-691), plus the combined D4 ring pattern and controls.",
            "Run on one idle NVLink pair of two H800 (sm_90) GPUs (nodes=1, gpus=2, env=triton-dist at 7908e4ea) with 3 fresh 2-rank repeats per test case. Each repeat runs 4 alternating-direction rounds (0->1 and 1->0) x 1024 fresh slots (4096 handoff trials per repeat, 12288 trials across 3 repeats) with a race-free pre-trial reader L1 cache-warming handshake.",
            "a21_cumulative_fence/fixed tests A21 in isolation (6 writer CTAs, sys acq_rel counter, last-arriver libshmem_device.fence() + signal_op, paired with a strong reader using __fence('acq_rel', 'sys')). a21_cumulative_fence/no_fence_control is the negative control matching pinned original moe_reduce_rs.py:724-730 (release counter, no writer fence).",
            "a22_signal_wait_acquire/no_post_wait_fence tests A22 in isolation (strong single-CTA writer with fence() + __fence('acq_rel', 'sys'), paired with a reader running signal_wait_until + __syncthreads() with no post-wait fence). a22_signal_wait_acquire/with_post_wait_fence_control adds an explicit post-wait __fence('acq_rel', 'sys') as a strong control (stale reads there indicate a litmus or platform anomaly, not evidence about A22).",
            "a21_a22_combined_ring/fixed combines both sides directly mirroring moe_reduce_rs_fixed.py:688-731 (6 writer CTAs with acq_rel counter + last-arriver fence() + signal_op; 6 reader CTAs with signal_wait_until + __syncthreads() + multi-thread payload loads).",
            "Empirical GPU observation only: zero stale observations ('observed_consistent') on the tests under assumption cannot prove hardware ordering, cannot discharge or narrow A21 or A22 without an owner decision, and show nothing unless the batch's sensitivity is known (if a21_cumulative_fence/no_fence_control is also 'observed_consistent', the batch has not shown that it can detect reordering on that platform). A read of the initial value after the signal is a counterexample to the litmus pattern's ordering on the recorded GPU, driver, and NVSHMEM version; whether and how it bears on A21 or A22 is an owner question. Non-initial-sentinel payload mismatches are reported as protocol errors, and stale initial-value reads on the strong control are reported as control anomalies.",
            "All judging happens offline via experiments/interp_gpu/batches/d4-ring-a21-a22-litmus-001/judge.py with full DL-03 platform metadata validation.",
        ],
        "tests": tests,
    }


def _unpack_int32(tensor):
    _require(tensor.dtype == "int32", f"expected int32 tensor, got {tensor.dtype}")
    count = len(tensor.data) // 4
    return list(struct.unpack(f"<{count}i", tensor.data))


def _unpack_int64(tensor):
    _require(tensor.dtype == "int64", f"expected int64 tensor, got {tensor.dtype}")
    count = len(tensor.data) // 8
    return list(struct.unpack(f"<{count}q", tensor.data))


def _load_json(path, label):
    _require(path.is_file(), f"missing {label}")
    try:
        data = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as err:
        raise BundleError(f"corrupt {label}: {err}") from err
    _require(isinstance(data, dict), f"{label} must be a JSON object")
    return data


def validate_and_load_bundle(batch_dir, bundle_dir, request_commit=None):
    """Validate protocol-1 bundle structure, env.json metadata, and DL-03 platform facts."""
    batch_dir = Path(batch_dir)
    bundle_dir = Path(bundle_dir)
    try:
        batch = gpurun_run.load_batch(batch_dir)
    except (OSError, ValueError, KeyError) as err:
        raise BundleError(f"invalid batch request: {err}") from err
    _require(batch.get("batch_id") == BATCH_ID, f"unexpected batch_id {batch.get('batch_id')!r}")
    _require((bundle_dir / "DONE").is_file(), "bundle missing DONE marker")

    manifest = _load_json(bundle_dir / "manifest.json", "manifest.json")
    env_info = _load_json(bundle_dir / "env.json", "env.json")

    _require(manifest.get("batch_id") == BATCH_ID, f"manifest batch_id {manifest.get('batch_id')!r} != {BATCH_ID!r}")
    _require(manifest.get("protocol") == 1, f"manifest protocol {manifest.get('protocol')!r} != 1")
    _require(manifest.get("mode") == "dist", f"manifest mode {manifest.get('mode')!r} != 'dist'")
    _require(not manifest.get("limits_exceeded", False), "bundle reported limits_exceeded=true")

    if request_commit is not None:
        _require(bool(HEX40.fullmatch(request_commit)), f"invalid --request-commit {request_commit!r}")
        _require(
            manifest.get("request_commit") == request_commit,
            f"manifest request_commit {manifest.get('request_commit')!r} != expected {request_commit!r}",
        )

    for field in REQUIRED_MACHINE_FIELDS:
        val = env_info.get(field)
        _require(isinstance(val, str) and bool(val.strip()), f"env.json missing {field}")
    versions = env_info.get("versions")
    _require(isinstance(versions, dict), "env.json missing versions object")
    for key in REQUIRED_VERSIONS:
        val = versions.get(key)
        _require(isinstance(val, str) and bool(val.strip()), f"env.json missing versions.{key}")

    gpus = env_info.get("gpus")
    _require(isinstance(gpus, list) and len(gpus) >= batch["requires"]["gpus"], "env.json has insufficient GPUs")
    for idx, gpu in enumerate(gpus):
        _require(isinstance(gpu, dict) and gpu.get("sm") == batch["requires"]["sm"], f"GPU {idx} sm != {batch['requires']['sm']}")

    tests_map = manifest.get("tests")
    expected_ids = [t["id"] for t in batch["tests"]]
    _require(
        isinstance(tests_map, dict) and set(tests_map.keys()) == set(expected_ids),
        "manifest.tests keys disagree with batch.json tests",
    )

    try:
        require_platform(batch, bundle_dir)
    except (OSError, ValueError) as err:
        raise BundleError(str(err)) from err

    return batch, manifest, env_info


def _validate_test_meta(test, test_dir, expected_status):
    meta = _load_json(test_dir / "meta.json", f"{test['id']}/meta.json")
    _require(
        meta.get("status") == expected_status,
        f"{test['id']}: meta status {meta.get('status')!r} != manifest {expected_status!r}",
    )
    if expected_status != "ok":
        return meta, {}

    _require(meta.get("ranks") == test["ranks"], f"{test['id']}: ranks mismatch in meta.json")
    _require(meta.get("launcher") == test["launcher"], f"{test['id']}: launcher mismatch in meta.json")
    _require(meta.get("repeats") == test["repeats"], f"{test['id']}: repeats mismatch in meta.json")

    runs = meta.get("runs")
    _require(isinstance(runs, list) and len(runs) == test["repeats"], f"{test['id']}: expected {test['repeats']} runs")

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
        _require(isinstance(outputs, dict), f"{test['id']}: missing outputs in repeat {rep_idx}")
        for rank in range(test["ranks"]):
            for spec in test["outputs"]:
                key = f"rank{rank}/{spec['name']}"
                digest = outputs.get(key)
                _require(
                    isinstance(digest, str) and bool(HEX64.fullmatch(digest)),
                    f"{test['id']}: invalid sha256 for {key} repeat {rep_idx}",
                )
                seen[key][digest] += 1
                if (key, digest) not in loaded:
                    tpath = test_dir / "out" / key / f"{digest}.tensor"
                    _require(tpath.is_file(), f"{test['id']}: missing tensor file for {key}")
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


def _expected_config(rank, ranks, launch):
    spec = harness.VARIANT_SPECS[launch["variant"]]
    writer_flags, reader_flags = harness.encode_flags(
        launch["writer_use_fence"],
        launch["writer_counter_acq_rel"],
        launch["writer_extra_sys_fence"],
        launch["reader_post_wait_fence"],
    )
    return [
        int(rank),
        int(ranks),
        int(spec["code"]),
        int(launch["writer_ctas"]),
        int(launch["reader_ctas"]),
        int(launch["block_size"]),
        int(launch["n_trials"]),
        int(launch["n_rounds"]),
        int(writer_flags),
        int(reader_flags),
    ]


def _check_rank_record(test, rep_idx, rank, topo, cfg, stats, witness):
    """Validate one rank's output tensors for one repeat; return list of protocol error strings."""
    errors = []
    launch = test["launch"]
    ranks = test["ranks"]
    prefix = f"{test['id']} repeat {rep_idx} rank {rank}"

    if len(topo) != 6 or topo[:5] != [rank, ranks, ranks, 1, rank] or topo[5] < 0:
        errors.append(f"{prefix}: invalid topology {topo}")

    exp_cfg = _expected_config(rank, ranks, launch)
    if cfg != exp_cfg:
        errors.append(f"{prefix}: config {cfg} != expected {exp_cfg}")

    if len(stats) != 7:
        errors.append(f"{prefix}: expected 7 stats entries, got {len(stats)}")
        return errors
    if len(witness) != 7:
        errors.append(f"{prefix}: expected 7 first_witness entries, got {len(witness)}")
        return errors

    n_trials = int(launch["n_trials"])
    n_rounds = int(launch["n_rounds"])
    writer_ctas = int(launch["writer_ctas"])
    block_size = int(launch["block_size"])
    total_cells = writer_ctas * block_size
    exp_trials = (n_rounds // 2) * n_trials
    exp_cells = exp_trials * total_cells

    (
        trials_checked,
        cells_checked,
        stale_trials,
        stale_cells,
        stale_init,
        other_mismatch,
        warmup_mismatch,
    ) = stats

    if trials_checked != exp_trials:
        errors.append(f"{prefix}: total_trials_checked {trials_checked} != expected {exp_trials}")
    if cells_checked != exp_cells:
        errors.append(f"{prefix}: total_cells_checked {cells_checked} != expected {exp_cells}")
    if warmup_mismatch != 0:
        errors.append(f"{prefix}: warmup_mismatch_count={warmup_mismatch} != 0")
    if not (0 <= stale_trials <= exp_trials):
        errors.append(f"{prefix}: out-of-range stale_trial_count={stale_trials}")
    if not (0 <= stale_cells <= exp_cells):
        errors.append(f"{prefix}: out-of-range stale_cell_count={stale_cells}")
    if stale_init < 0 or other_mismatch < 0 or (stale_init + other_mismatch != stale_cells):
        errors.append(
            f"{prefix}: stale breakdown mismatch (init={stale_init}, other={other_mismatch}, total={stale_cells})"
        )
    if other_mismatch > 0:
        errors.append(
            f"{prefix}: other_mismatch_count={other_mismatch} != 0 "
            "(unexpected non-initial-sentinel payload value; protocol error, not reordering)"
        )
    if (stale_cells == 0) != (stale_trials == 0):
        errors.append(f"{prefix}: inconsistent stale_trials={stale_trials} vs stale_cells={stale_cells}")

    if stale_cells == 0:
        if witness != [-1, -1, -1, -1, -1, -1, -1]:
            errors.append(f"{prefix}: expected all -1 first_witness when stale_cells == 0, got {witness}")
    else:
        w_round, w_trial, w_cell, w_cta, w_exp, w_obs, w_init = witness
        if not (0 <= w_round < n_rounds) or (w_round % 2) == rank:
            errors.append(f"{prefix}: invalid witness round_idx={w_round} for reader rank {rank}")
        if not (0 <= w_trial < n_trials):
            errors.append(f"{prefix}: invalid witness trial_idx={w_trial}")
        if not (0 <= w_cell < total_cells):
            errors.append(f"{prefix}: invalid witness cell_idx={w_cell}")
        elif w_cta != w_cell // block_size:
            errors.append(f"{prefix}: witness writer_cta_idx={w_cta} != {w_cell // block_size}")
        if 0 <= w_round < n_rounds and 0 <= w_trial < n_trials and 0 <= w_cell < total_cells:
            flat_offset = w_trial * total_cells + w_cell
            calc_exp = harness.WRITE_TAG_BASE + w_round * harness.ROUND_TAG_STRIDE + flat_offset
            calc_init = harness.INIT_TAG_BASE + w_round * harness.ROUND_TAG_STRIDE + flat_offset
            if w_exp != calc_exp:
                errors.append(f"{prefix}: witness expected_value={w_exp} != calculated {calc_exp}")
            if w_init != calc_init:
                errors.append(f"{prefix}: witness initial_sentinel={w_init} != calculated {calc_init}")
            if w_obs == w_exp:
                errors.append(f"{prefix}: witness observed_value equals expected_value ({w_obs})")
            if other_mismatch == 0 and w_obs != w_init:
                errors.append(
                    f"{prefix}: witness observed_value={w_obs} != initial_sentinel={w_init} "
                    "despite other_mismatch_count=0"
                )

    return errors


def judge_bundle(batch_dir, bundle_dir, request_commit=None):
    """Judge a complete `d4-ring-a21-a22-litmus-001` result bundle. Returns report dict."""
    batch, manifest, env_info = validate_and_load_bundle(batch_dir, bundle_dir, request_commit)
    bundle_dir = Path(bundle_dir)
    test_reports = []

    for test in batch["tests"]:
        tid = test["id"]
        launch = test["launch"]
        role = launch["role"]
        status = manifest["tests"][tid]
        meta, loaded = _validate_test_meta(test, bundle_dir / tid, status)

        if status != "ok":
            test_reports.append({
                "id": tid,
                "variant": launch["variant"],
                "role": role,
                "assumptions": list(launch["assumptions"]),
                "source_ref": launch["source_ref"],
                "gpu_status": status,
                "observation": "skipped_env" if status == "skipped_env" else "non_ok_status",
                "ok": False,
                "counterexample_observed": False,
                "errors": [f"{tid}: GPU status is {status!r} != 'ok'"],
                "totals": {},
                "first_witnesses": [],
            })
            continue

        protocol_errors = []
        tot_trials = 0
        tot_cells = 0
        tot_stale_trials = 0
        tot_stale_cells = 0
        tot_stale_init = 0
        tot_other_mismatch = 0
        tot_warmup_mismatch = 0
        first_witnesses = []

        for rep_idx, rec in enumerate(meta["runs"]):
            outs = rec["outputs"]
            for rank in range(test["ranks"]):
                topo = _unpack_int32(loaded[f"rank{rank}/topology", outs[f"rank{rank}/topology"]])
                cfg = _unpack_int32(loaded[f"rank{rank}/config", outs[f"rank{rank}/config"]])
                stats = _unpack_int64(loaded[f"rank{rank}/stats", outs[f"rank{rank}/stats"]])
                witness = _unpack_int64(loaded[f"rank{rank}/first_witness", outs[f"rank{rank}/first_witness"]])

                protocol_errors.extend(_check_rank_record(test, rep_idx, rank, topo, cfg, stats, witness))
                tot_trials += stats[0]
                tot_cells += stats[1]
                tot_stale_trials += stats[2]
                tot_stale_cells += stats[3]
                tot_stale_init += stats[4]
                tot_other_mismatch += stats[5]
                tot_warmup_mismatch += stats[6]
                if stats[3] > 0:
                    first_witnesses.append({
                        "repeat": rep_idx,
                        "reader_rank": rank,
                        "writer_rank": 1 - rank,
                        "round_idx": witness[0],
                        "trial_idx": witness[1],
                        "cell_idx": witness[2],
                        "writer_cta_idx": witness[3],
                        "expected_value": witness[4],
                        "observed_value": witness[5],
                        "initial_sentinel": witness[6],
                    })

        if protocol_errors or tot_other_mismatch > 0 or tot_warmup_mismatch > 0:
            observation = "protocol_error"
            counterexample_observed = False
            ok = False
        elif tot_stale_init == 0:
            observation = "observed_consistent"
            counterexample_observed = False
            ok = True
        elif role == "strong_control":
            observation = "control_anomaly"
            counterexample_observed = False
            ok = False
            protocol_errors.append(
                f"{tid}: strong_control observed {tot_stale_init} stale initial-sentinel cell(s) "
                "despite fences on both sides (points to a litmus or platform fault, not A22)"
            )
        else:
            observation = "observed_reordering"
            if role == "negative_control":
                counterexample_observed = False
                ok = True
            else:
                counterexample_observed = True
                ok = False

        platform = meta.get("platform", {})
        test_reports.append({
            "id": tid,
            "variant": launch["variant"],
            "role": role,
            "assumptions": list(launch["assumptions"]),
            "source_ref": launch["source_ref"],
            "gpu_status": status,
            "repeats": test["repeats"],
            "observation": observation,
            "ok": ok,
            "counterexample_observed": counterexample_observed,
            "errors": protocol_errors,
            "totals": {
                "trials_checked": tot_trials,
                "cells_checked": tot_cells,
                "stale_trials": tot_stale_trials,
                "stale_cells": tot_stale_cells,
                "stale_init_sentinel_cells": tot_stale_init,
                "other_mismatch_cells": tot_other_mismatch,
                "warmup_mismatch_cells": tot_warmup_mismatch,
            },
            "first_witnesses": first_witnesses,
            "platform": {
                "devices": platform.get("devices"),
                "nvlink": platform.get("nvlink"),
                "cudaDevP2PAttrNativeAtomicSupported": platform.get("cudaDevP2PAttrNativeAtomicSupported"),
            },
        })

    neg_control_id = "a21_cumulative_fence/no_fence_control"
    neg_entry = next((e for e in test_reports if e["id"] == neg_control_id), None)
    neg_obs = neg_entry["observation"] if neg_entry is not None else "missing"
    neg_stale_init = (
        neg_entry["totals"].get("stale_init_sentinel_cells", 0)
        if neg_entry is not None and isinstance(neg_entry.get("totals"), dict)
        else 0
    )
    assumption_observations = {
        e["id"]: e["observation"]
        for e in test_reports
        if e["role"] == "assumption_under_test"
    }
    strong_control_observations = {
        e["id"]: e["observation"]
        for e in test_reports
        if e["role"] == "strong_control"
    }
    sensitivity_demonstrated = neg_obs == "observed_reordering"
    if sensitivity_demonstrated:
        sensitivity_note = (
            f"Negative control {neg_control_id} observed reordering "
            f"({neg_stale_init} stale initial-sentinel cell(s)), showing the batch "
            "can detect reordering on this platform."
        )
    elif neg_obs == "observed_consistent":
        sensitivity_note = (
            f"Negative control {neg_control_id} is also 'observed_consistent' "
            "(0 stale initial-sentinel cells): the batch has not shown that it can "
            "detect reordering on this platform, so 'observed_consistent' on the "
            "tests under assumption shows nothing unless sensitivity is known."
        )
    else:
        sensitivity_note = (
            f"Negative control {neg_control_id} reported '{neg_obs}'; "
            "batch reordering sensitivity is not established on this platform."
        )

    overall_ok = all(entry["ok"] for entry in test_reports)
    return {
        "batch_id": BATCH_ID,
        "request_commit": manifest.get("request_commit"),
        "ok": overall_ok,
        "interpretation_boundary": INTERPRETATION_BOUNDARY,
        "sensitivity": {
            "negative_control_id": neg_control_id,
            "negative_control_observation": neg_obs,
            "negative_control_stale_init_sentinel_cells": neg_stale_init,
            "sensitivity_demonstrated": sensitivity_demonstrated,
            "assumption_under_test_observations": assumption_observations,
            "strong_control_observations": strong_control_observations,
            "note": sensitivity_note,
        },
        "env": {k: env_info.get(k) for k in ("gpus", "driver", "cuda", "python", "versions")},
        "tests": test_reports,
    }


def render_markdown(report):
    sens = report["sensitivity"]
    lines = [
        f"Batch `{report['batch_id']}` (request commit `{report['request_commit']}`)",
        "",
        f"> {report['interpretation_boundary']}",
        "",
        "Sensitivity vs. assumptions under test:",
        f"- Negative control `{sens['negative_control_id']}`: `{sens['negative_control_observation']}` "
        f"(stale_init={sens['negative_control_stale_init_sentinel_cells']}; "
        f"sensitivity_demonstrated={'yes' if sens['sensitivity_demonstrated'] else 'no'})",
    ]
    for tid, obs in sens["assumption_under_test_observations"].items():
        lines.append(f"- Assumption under test `{tid}`: `{obs}`")
    for tid, obs in sens["strong_control_observations"].items():
        lines.append(f"- Strong control `{tid}`: `{obs}`")
    lines.extend([
        f"- Sensitivity note: {sens['note']}",
        "",
        "| Test | Role | Assumptions | Observation | Trials | Stale trials | Stale init | Other mismatch | OK |",
        "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | --- |",
    ])
    for entry in report["tests"]:
        t = entry["totals"]
        assump = ", ".join(entry["assumptions"])
        lines.append(
            f"| `{entry['id']}` | `{entry['role']}` | {assump} | `{entry['observation']}` | "
            f"{t.get('trials_checked', 0)} | {t.get('stale_trials', 0)} | "
            f"{t.get('stale_init_sentinel_cells', 0)} | {t.get('other_mismatch_cells', 0)} | "
            f"{'yes' if entry['ok'] else 'no'} |"
        )
        for w in entry["first_witnesses"]:
            lines.append(
                f"  - witness (repeat {w['repeat']}, {w['writer_rank']}->{w['reader_rank']}, "
                f"round {w['round_idx']}, trial {w['trial_idx']}, cell {w['cell_idx']}, "
                f"writer CTA {w['writer_cta_idx']}): expected={w['expected_value']} "
                f"observed={w['observed_value']} init_sentinel={w['initial_sentinel']}"
            )
        for err in entry["errors"]:
            lines.append(f"  - error: {err}")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", nargs="?", type=Path, help="path to results/d4-ring-a21-a22-litmus-001 bundle")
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
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
