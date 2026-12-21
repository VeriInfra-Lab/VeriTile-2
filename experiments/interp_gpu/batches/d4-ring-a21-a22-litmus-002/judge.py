#!/usr/bin/env python3
"""Deterministic offline sensitivity-gated judge and manifest generator for `d4-ring-a21-a22-litmus-002` (Issue #2440).

Evaluates a completed protocol-1 GPU result bundle for the high-sensitivity
D4 ring A21/A22 litmus batch, enforcing DL-03 platform metadata, full repeat
completion, untouched-sentinel rejection, and strict sensitivity gating:

Batch verdicts (`report["verdict"]`):

- `sensitive_confirmed`: `d4_ring_fenced_positive` observed 0 stale reads
  (`observed_consistent`) AND at least one negative control observed >= 1 stale
  initial-sentinel cell (`observed_reordering`), with 0 protocol errors, 0
  warmup mismatches, full repeats, and valid DL-03 platform metadata. Proves
  reordering sensitivity on the target GPUs; still cannot prove hardware
  ordering or discharge/narrow A21 or A22 without an owner decision.
- `insensitive_negative_control`: `d4_ring_fenced_positive` observed 0 stale
  reads AND all negative controls still observed 0 stale reads
  (`observed_consistent`). Explicitly flagged as NOT sensitive: cannot
  discharge or narrow A21 or A22 (matching owner list 45 item 16 and the
  `-001` / `#2053` claim boundary).
- `positive_control_violation`: `d4_ring_fenced_positive` observed >= 1 stale
  initial-sentinel cell (`observed_reordering`). Forbidden outcome on the
  fenced D4 ring pattern (`ok=False`, `candidate_1709=True`).
- `inconclusive`: short repeats (fewer than the requested `repeats` completed
  ok runs in `meta.json`) on any test (`ok=False`).
- `error`: compile error, runtime error, timeout, skipped_env, untouched
  protocol-1 fill sentinel, or protocol/invariant error (`other_mismatch > 0`,
  warmup mismatch, count/config/topology/witness mismatch) (`ok=False`).

Usage:
    PYTHONPATH=scripts python3 experiments/interp_gpu/batches/d4-ring-a21-a22-litmus-002/judge.py \\
        <bundle-dir> [--batch <batch-dir>] [--request-commit <40-hex>] [--json]

    PYTHONPATH=scripts python3 experiments/interp_gpu/batches/d4-ring-a21-a22-litmus-002/judge.py \\
        --write-batch

Exit codes:
    0  bundle and DL-03 checks pass; verdict is `sensitive_confirmed` or
       `insensitive_negative_control` (no positive-control violation and no
       compile/runtime/short-repeat/sentinel/protocol error)
    1  verdict is `positive_control_violation`, `inconclusive`, or `error`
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

BATCH_ID = harness.BATCH_ID
POSITIVE_CONTROL_ID = "d4_ring_fenced_positive"
SOURCE_A21_UNFENCED_NEGATIVE_ID = "d4_ring_unfenced_negative"
NEGATIVE_CONTROL_IDS = (
    "d4_ring_unfenced_negative",
    "d4_ring_relaxed_signal_negative",
    "d4_ring_relaxed_both_negative",
)
# Dev-side assumption-tag refinement (Refs #2438, review 7887222329):
# `d4_ring_relaxed_signal_negative` keeps the unchanged `signal_wait_until` reader
# and strips only the writer side, so its reported assumption tag is `["A21"]`
# while the announced `#2480` `batch.json` stays immutable on disk.
REPORTED_ASSUMPTIONS_BY_VARIANT = {
    "d4_ring_relaxed_signal_negative": ["A21"],
}


def _reported_assumptions(launch):
    variant = launch.get("variant")
    if variant in REPORTED_ASSUMPTIONS_BY_VARIANT:
        return list(REPORTED_ASSUMPTIONS_BY_VARIANT[variant])
    return list(launch["assumptions"])

HEX40 = re.compile(r"^[0-9a-f]{40}$")
HEX64 = re.compile(r"^[0-9a-f]{64}$")
REQUIRED_VERSIONS = ("torch", "triton", "triton_dist", "nvshmem_library", "nvshmem_bindings")
REQUIRED_MACHINE_FIELDS = ("python", "cuda", "driver")

INT32_SENTINEL = -0x80000000
INT64_SENTINEL = 0x7FFFFFFFFFFFFFFF

INTERPRETATION_BOUNDARY = (
    "Empirical GPU litmus observations only. Zero stale observations "
    "('observed_consistent') on d4_ring_fenced_positive cannot prove hardware "
    "ordering and cannot discharge or narrow A21 or A22 without an owner "
    "decision. If all negative controls also record 0 stale reads "
    "('insensitive_negative_control'), the batch has not demonstrated "
    "reordering sensitivity on this platform and provides no basis to narrow "
    "or discharge A21 or A22 (owner list 45 item 16). Any stale initial-sentinel "
    "read on d4_ring_fenced_positive ('positive_control_violation') is a "
    "forbidden-outcome counterexample (#1709 candidate) on the recorded GPU, "
    "driver, and NVSHMEM version. Any non-initial-sentinel payload mismatch, "
    "warmup mismatch, untouched sentinel, short repeat count, or compile/runtime "
    "failure is reported as error/inconclusive, never as reordering."
)


class BundleError(ValueError):
    """Raised when a protocol-1 request or result bundle is missing, incomplete, or corrupt."""


def _require(condition, message):
    if not condition:
        raise BundleError(message)


def build_batch_spec():
    """Return the canonical protocol-1 `d4-ring-a21-a22-litmus-002` request dictionary."""
    return harness.request()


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
        _require(
            isinstance(gpu, dict) and gpu.get("sm") == batch["requires"]["sm"],
            f"GPU {idx} sm != {batch['requires']['sm']}",
        )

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
    """Load test meta.json and output tensors; return `(meta, loaded, repeat_issue)`."""
    meta = _load_json(test_dir / "meta.json", f"{test['id']}/meta.json")
    _require(
        meta.get("status") == expected_status,
        f"{test['id']}: meta status {meta.get('status')!r} != manifest {expected_status!r}",
    )
    if expected_status != "ok":
        return meta, {}, None

    _require(meta.get("ranks") == test["ranks"], f"{test['id']}: ranks mismatch in meta.json")
    _require(meta.get("launcher") == test["launcher"], f"{test['id']}: launcher mismatch in meta.json")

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
    return meta, loaded, None


def _expected_config(rank, ranks, launch):
    spec = harness.VARIANT_SPECS[launch["variant"]]
    writer_flags, reader_flags = harness.encode_flags(
        launch["writer_use_fence"],
        launch["writer_counter_mode"],
        launch["writer_signal_relaxed"],
        launch["reader_wait_relaxed"],
    )
    return [
        int(rank),
        int(ranks),
        int(spec["code"]),
        int(launch["writer_ctas"]),
        int(launch["reader_ctas"]),
        int(launch["block_size"]),
        int(launch["n_segments"]),
        int(launch["n_trials"]),
        int(launch["n_rounds"]),
        int(launch["window_stride"]),
        int(launch["cta_stride"]),
        int(launch["seg_order_stride"]),
        int(writer_flags),
        int(reader_flags),
    ]


def _check_rank_record(test, rep_idx, rank, topo, cfg, stats, witness):
    """Validate one rank's output tensors for one repeat; return `(errors, sentinel_untouched)`."""
    errors = []
    sentinel_untouched = False
    launch = test["launch"]
    ranks = test["ranks"]
    prefix = f"{test['id']} repeat {rep_idx} rank {rank}"

    if any(v == INT32_SENTINEL for v in topo):
        sentinel_untouched = True
        errors.append(f"{prefix}: topology contains untouched sentinel 0x80000000")
    if any(v == INT32_SENTINEL for v in cfg):
        sentinel_untouched = True
        errors.append(f"{prefix}: config contains untouched sentinel 0x80000000")
    if any(v == INT64_SENTINEL for v in stats):
        sentinel_untouched = True
        errors.append(f"{prefix}: stats contains untouched sentinel 0x7fffffffffffffff")
    if any(v == INT64_SENTINEL for v in witness):
        sentinel_untouched = True
        errors.append(f"{prefix}: first_witness contains untouched sentinel 0x7fffffffffffffff")
    if sentinel_untouched:
        return errors, True

    if len(topo) != 6 or topo[:5] != [rank, ranks, ranks, 1, rank] or topo[5] < 0:
        errors.append(f"{prefix}: invalid topology {topo}")

    exp_cfg = _expected_config(rank, ranks, launch)
    if cfg != exp_cfg:
        errors.append(f"{prefix}: config {cfg} != expected {exp_cfg}")

    if len(stats) != 7:
        errors.append(f"{prefix}: expected 7 stats entries, got {len(stats)}")
        return errors, False
    if len(witness) != 8:
        errors.append(f"{prefix}: expected 8 first_witness entries, got {len(witness)}")
        return errors, False

    n_trials = int(launch["n_trials"])
    n_segments = int(launch["n_segments"])
    n_rounds = int(launch["n_rounds"])
    writer_ctas = int(launch["writer_ctas"])
    block_size = int(launch["block_size"])
    window_stride = int(launch["window_stride"])
    cta_stride = int(launch["cta_stride"])
    buf_cells = n_segments * n_trials * writer_ctas * block_size
    exp_trials = (n_rounds // 2) * n_trials
    exp_cells = (n_rounds // 2) * buf_cells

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
        if witness != [-1, -1, -1, -1, -1, -1, -1, -1]:
            errors.append(f"{prefix}: expected all -1 first_witness when stale_cells == 0, got {witness}")
    else:
        w_round, w_trial, w_seg, w_cta, w_flat, w_exp, w_obs, w_init = witness
        if not (0 <= w_round < n_rounds) or (w_round % 2) == rank:
            errors.append(f"{prefix}: invalid witness round_idx={w_round} for reader rank {rank}")
        if not (0 <= w_flat < buf_cells):
            errors.append(f"{prefix}: invalid witness flat_idx={w_flat}")
        else:
            calc_trial, calc_seg, calc_cta, _calc_lane = harness.decode_flat_index(
                w_flat,
                n_trials=n_trials,
                n_segments=n_segments,
                writer_ctas=writer_ctas,
                block_size=block_size,
                window_stride=window_stride,
                cta_stride=cta_stride,
            )
            if w_trial != calc_trial:
                errors.append(f"{prefix}: witness trial_idx={w_trial} != decoded {calc_trial}")
            if w_seg != calc_seg:
                errors.append(f"{prefix}: witness seg_idx={w_seg} != decoded {calc_seg}")
            if w_cta != calc_cta:
                errors.append(f"{prefix}: witness writer_cta_idx={w_cta} != decoded {calc_cta}")
            if 0 <= w_round < n_rounds:
                calc_exp = harness.WRITE_TAG_BASE + w_round * harness.ROUND_TAG_STRIDE + w_flat
                calc_init = harness.INIT_TAG_BASE + w_round * harness.ROUND_TAG_STRIDE + w_flat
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

    return errors, False


def judge_bundle(batch_dir, bundle_dir, request_commit=None):
    """Judge a complete `d4-ring-a21-a22-litmus-002` result bundle. Returns report dict."""
    batch, manifest, env_info = validate_and_load_bundle(batch_dir, bundle_dir, request_commit)
    bundle_dir = Path(bundle_dir)
    test_reports = []

    for test in batch["tests"]:
        tid = test["id"]
        launch = test["launch"]
        role = launch["role"]
        status = manifest["tests"][tid]
        meta, loaded, repeat_issue = _validate_test_meta(test, bundle_dir / tid, status)

        if status != "ok":
            obs = status if status in ("compile_error", "runtime_error", "timeout", "skipped_env", "input_mismatch") else "non_ok_status"
            test_reports.append({
                "id": tid,
                "variant": launch["variant"],
                "role": role,
                "assumptions": _reported_assumptions(launch),
                "source_ref": launch["source_ref"],
                "gpu_status": status,
                "repeats_requested": test["repeats"],
                "repeats_completed": len(meta.get("runs", [])) if isinstance(meta.get("runs"), list) else 0,
                "observation": obs,
                "ok": False,
                "counterexample_observed": False,
                "sentinel_untouched": False,
                "errors": [f"{tid}: GPU status is {status!r} != 'ok'"],
                "totals": {},
                "first_witnesses": [],
            })
            continue

        if repeat_issue is not None:
            completed_ok = sum(
                1
                for rec in meta.get("runs", [])
                if isinstance(rec, dict)
                and rec.get("status") == "ok"
                and rec.get("exit_code") == 0
                and rec.get("rank_status") == ["ok"] * test["ranks"]
            )
            test_reports.append({
                "id": tid,
                "variant": launch["variant"],
                "role": role,
                "assumptions": _reported_assumptions(launch),
                "source_ref": launch["source_ref"],
                "gpu_status": status,
                "repeats_requested": test["repeats"],
                "repeats_completed": completed_ok,
                "observation": "short_repeats",
                "ok": False,
                "counterexample_observed": False,
                "sentinel_untouched": False,
                "errors": [repeat_issue],
                "totals": {},
                "first_witnesses": [],
            })
            continue

        protocol_errors = []
        any_sentinel_untouched = False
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

                rec_errors, rec_sentinel = _check_rank_record(test, rep_idx, rank, topo, cfg, stats, witness)
                protocol_errors.extend(rec_errors)
                if rec_sentinel:
                    any_sentinel_untouched = True
                    continue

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
                        "seg_idx": witness[2],
                        "writer_cta_idx": witness[3],
                        "flat_idx": witness[4],
                        "expected_value": witness[5],
                        "observed_value": witness[6],
                        "initial_sentinel": witness[7],
                    })

        if any_sentinel_untouched:
            observation = "sentinel_untouched"
            counterexample_observed = False
            ok = False
        elif protocol_errors or tot_other_mismatch > 0 or tot_warmup_mismatch > 0:
            observation = "protocol_error"
            counterexample_observed = False
            ok = False
        elif tot_stale_init == 0:
            observation = "observed_consistent"
            counterexample_observed = False
            ok = True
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
            "assumptions": _reported_assumptions(launch),
            "source_ref": launch["source_ref"],
            "gpu_status": status,
            "repeats_requested": test["repeats"],
            "repeats_completed": test["repeats"],
            "observation": observation,
            "ok": ok,
            "counterexample_observed": counterexample_observed,
            "sentinel_untouched": any_sentinel_untouched,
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

    by_id = {entry["id"]: entry for entry in test_reports}
    pos_entry = by_id.get(POSITIVE_CONTROL_ID)
    neg_entries = [by_id[nid] for nid in NEGATIVE_CONTROL_IDS if nid in by_id]

    error_observations = {
        "compile_error",
        "runtime_error",
        "timeout",
        "skipped_env",
        "input_mismatch",
        "non_ok_status",
        "sentinel_untouched",
        "protocol_error",
    }
    first_error_entry = next((e for e in test_reports if e["observation"] in error_observations), None)
    first_short_entry = next((e for e in test_reports if e["observation"] == "short_repeats"), None)

    triggered_negatives = [
        e["id"] for e in neg_entries if e["observation"] == "observed_reordering"
    ]
    neg_stale_by_id = {
        e["id"]: e["totals"].get("stale_init_sentinel_cells", 0)
        if isinstance(e.get("totals"), dict)
        else 0
        for e in neg_entries
    }
    neg_obs_by_id = {e["id"]: e["observation"] for e in neg_entries}
    sensitivity_demonstrated = len(triggered_negatives) > 0
    unfenced_negative_triggered = SOURCE_A21_UNFENCED_NEGATIVE_ID in triggered_negatives
    unfenced_negative_stale = neg_stale_by_id.get(SOURCE_A21_UNFENCED_NEGATIVE_ID, 0)
    candidate_1709 = False
    error_kind = None

    if first_error_entry is not None:
        verdict = "error"
        error_kind = first_error_entry["observation"]
        overall_ok = False
        sensitivity_note = (
            f"Test {first_error_entry['id']} failed with {error_kind!r}; "
            "sensitivity gating cannot conclude until all tests complete without errors."
        )
    elif first_short_entry is not None:
        verdict = "inconclusive"
        error_kind = "short_repeats"
        overall_ok = False
        sensitivity_note = (
            f"Test {first_short_entry['id']} completed only "
            f"{first_short_entry['repeats_completed']}/{first_short_entry['repeats_requested']} "
            "repeats (short_repeats); batch verdict is inconclusive."
        )
    elif pos_entry is None:
        verdict = "error"
        error_kind = "missing_positive_control"
        overall_ok = False
        sensitivity_note = f"Missing positive control {POSITIVE_CONTROL_ID}."
    elif pos_entry["observation"] == "observed_reordering":
        verdict = "positive_control_violation"
        overall_ok = False
        candidate_1709 = True
        pos_stale = pos_entry["totals"].get("stale_init_sentinel_cells", 0)
        sensitivity_note = (
            f"Positive control {POSITIVE_CONTROL_ID} observed {pos_stale} stale "
            "initial-sentinel cell(s) (forbidden outcome -> #1709 candidate)."
        )
    elif sensitivity_demonstrated:
        verdict = "sensitive_confirmed"
        overall_ok = True
        total_neg_stale = sum(neg_stale_by_id.values())
        if unfenced_negative_triggered:
            unfenced_detail = (
                f" Source-level A21 negative `{SOURCE_A21_UNFENCED_NEGATIVE_ID}` triggered "
                f"({unfenced_negative_stale} stale initial-sentinel cell(s))."
            )
        else:
            unfenced_detail = (
                f" However, source-level A21 negative `{SOURCE_A21_UNFENCED_NEGATIVE_ID}` itself "
                "did NOT trigger (0 stale reads); only more relaxed negative control(s) triggered, "
                "so the run shows harness sensitivity without demonstrating detectability of the "
                "source-level A21 negative."
            )
        sensitivity_note = (
            f"Sensitivity confirmed: {POSITIVE_CONTROL_ID} observed 0 stale reads "
            f"while {len(triggered_negatives)}/{len(neg_entries)} negative control(s) "
            f"({', '.join(triggered_negatives)}) observed {total_neg_stale} stale "
            f"initial-sentinel cell(s).{unfenced_detail} Empirical consistency on the positive "
            "control still cannot prove hardware ordering or discharge/narrow A21 or A22 "
            "without an owner decision."
        )
    else:
        verdict = "insensitive_negative_control"
        overall_ok = True
        sensitivity_note = (
            f"NOT sensitive: {POSITIVE_CONTROL_ID} observed 0 stale reads, but all "
            f"{len(neg_entries)} negative control(s) also observed 0 stale reads "
            "('observed_consistent'). Cannot discharge or narrow A21 or A22 "
            "(owner list 45 item 16)."
        )

    return {
        "batch_id": BATCH_ID,
        "request_commit": manifest.get("request_commit"),
        "verdict": verdict,
        "error_kind": error_kind,
        "ok": overall_ok,
        "candidate_1709": candidate_1709,
        "interpretation_boundary": INTERPRETATION_BOUNDARY,
        "sensitivity": {
            "positive_control_id": POSITIVE_CONTROL_ID,
            "positive_control_observation": pos_entry["observation"] if pos_entry is not None else "missing",
            "positive_control_stale_init_sentinel_cells": (
                pos_entry["totals"].get("stale_init_sentinel_cells", 0)
                if pos_entry is not None and isinstance(pos_entry.get("totals"), dict)
                else 0
            ),
            "negative_control_observations": neg_obs_by_id,
            "negative_control_stale_init_sentinel_cells": neg_stale_by_id,
            "triggered_negative_controls": triggered_negatives,
            "unfenced_negative_triggered": unfenced_negative_triggered,
            "unfenced_negative_stale_init_sentinel_cells": unfenced_negative_stale,
            "sensitivity_demonstrated": sensitivity_demonstrated,
            "can_discharge_or_narrow_a21_a22": False,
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
        f"**Verdict:** `{report['verdict']}`"
        + (f" (`error_kind={report['error_kind']}`)" if report["error_kind"] else "")
        + (f" — `#1709` candidate" if report["candidate_1709"] else ""),
        "",
        f"> {report['interpretation_boundary']}",
        "",
        "Sensitivity gate summary:",
        f"- Positive control `{sens['positive_control_id']}`: `{sens['positive_control_observation']}` "
        f"(stale_init={sens['positive_control_stale_init_sentinel_cells']})",
    ]
    for nid, obs in sens["negative_control_observations"].items():
        stale = sens["negative_control_stale_init_sentinel_cells"].get(nid, 0)
        lines.append(f"- Negative control `{nid}`: `{obs}` (stale_init={stale})")
    lines.extend([
        f"- `sensitivity_demonstrated`: `{'yes' if sens['sensitivity_demonstrated'] else 'no'}`",
        f"- `unfenced_negative_triggered` (`{SOURCE_A21_UNFENCED_NEGATIVE_ID}`): "
        f"`{'yes' if sens['unfenced_negative_triggered'] else 'no'}` "
        f"(stale_init={sens['unfenced_negative_stale_init_sentinel_cells']})",
        f"- `can_discharge_or_narrow_a21_a22`: `no`",
        f"- Note: {sens['note']}",
        "",
        "| Test | Role | Assumptions | Observation | Repeats | Trials | Stale trials | Stale init | Other mismatch | OK |",
        "| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | --- |",
    ])
    for entry in report["tests"]:
        t = entry["totals"]
        assump = ", ".join(entry["assumptions"])
        rep_str = f"{entry['repeats_completed']}/{entry['repeats_requested']}"
        lines.append(
            f"| `{entry['id']}` | `{entry['role']}` | {assump} | `{entry['observation']}` | "
            f"{rep_str} | {t.get('trials_checked', 0)} | {t.get('stale_trials', 0)} | "
            f"{t.get('stale_init_sentinel_cells', 0)} | {t.get('other_mismatch_cells', 0)} | "
            f"{'yes' if entry['ok'] else 'no'} |"
        )
        for w in entry["first_witnesses"]:
            lines.append(
                f"  - witness (repeat {w['repeat']}, {w['writer_rank']}->{w['reader_rank']}, "
                f"round {w['round_idx']}, trial {w['trial_idx']}, seg {w['seg_idx']}, "
                f"writer CTA {w['writer_cta_idx']}, flat_idx {w['flat_idx']}): "
                f"expected={w['expected_value']} observed={w['observed_value']} "
                f"init_sentinel={w['initial_sentinel']}"
            )
        for err in entry["errors"]:
            lines.append(f"  - error: {err}")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", nargs="?", type=Path, help=f"path to results/{BATCH_ID} bundle")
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
