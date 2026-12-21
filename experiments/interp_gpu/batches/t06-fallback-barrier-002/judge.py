#!/usr/bin/env python3
"""Deterministic offline judge and manifest generator for `t06-fallback-barrier-002` (supersedes `t06-fallback-barrier-002` for Issue #2532; original Issue #2496).

Evaluates a completed protocol-1 GPU result bundle testing the K15/K16
non-atomic fallback barrier (`barrier_all_intra_node_non_atomic_block`, `CO:184`,
and `_barrier_all_intra_node_non_atomic_once_block`, `CO:172`) under the pinned
T06 host's `n`-word `symm_barrier` allocation (`T06:223`, `CO:241`) versus K15's
documented `2n`-word allocation precondition (`CO:187-191`):

- `t06_fallback_barrier/n_word_oob_repro`: passes an `n`-word view (`n = 2`)
  backed by a contiguous `n + 6 = 8`-word symmetric `int32` buffer whose
  trailing 6 guard words hold `[999001..999006]`. Across 2 rounds of
  `barrier_all_on_stream` with harness-only `supports_p2p_native_atomic -> False`,
  K15 bank 1 (`symm_flags + num_ranks`) is predicted to overwrite guard words
  `0..1` (buffer offsets `[2, 3]`) to `2` while leaving guard words `2..5`
  untouched (`k15_host_n_word_allocation_oob`).
- `t06_fallback_barrier/two_n_word_control`: passes a `2n`-word view (`2n = 4`)
  backed by `2n + 6 = 10` symmetric `int32` words through the identical 2-round
  sequence; all 6 guard words immediately after `2n` are predicted to stay
  untouched at `[999001..999006]` with zero flakiness across all 10 repeats.

Batch verdicts (`report["verdict"]`):

- `oob_reproduced_with_clean_control` (exit `0`): `n_word_oob_repro` reproduced
  the modeled bank-1 guard-word overwrite (`[0, n)` overwritten to `rounds`,
  `[n, guard_words)` untouched) across all 10 repeats x 2 ranks AND
  `two_n_word_control` passed cleanly with zero guard-word corruption and zero
  flakiness across all 10 repeats x 2 ranks, with valid DL-03 platform metadata
  and verified K15 fallback dispatch. Supplies `#1709` observed-failure evidence
  for `k15_host_n_word_allocation_oob` on the recorded H800 (`sm_90`) platform.
- `oob_not_reproduced` (exit `1`): `two_n_word_control` passed cleanly and
  `n_word_oob_repro` completed cleanly with verified K15 fallback dispatch, but
  0 guard words were overwritten in `n_word_oob_repro`.
- `control_violation` (exit `1`): `two_n_word_control` observed guard-word
  corruption or flakiness across repeats.
- `inconclusive` (exit `1`): any test completed fewer than the requested 10
  clean repeats (`short_repeats`).
- `error` (exit `1`): any test failed with compile/runtime error, timeout,
  `skipped_env`, `input_mismatch`, untouched protocol-1 sentinel (`0x80000000`),
  dispatch/flag/topology protocol error, or unexpected corruption beyond `2n`.

Usage:
    PYTHONPATH=scripts python3 experiments/interp_gpu/batches/t06-fallback-barrier-002/judge.py \\
        <bundle-dir> [--batch <batch-dir>] [--request-commit <40-hex>] [--json]

    PYTHONPATH=scripts python3 experiments/interp_gpu/batches/t06-fallback-barrier-002/judge.py \\
        --write-batch

Exit codes:
    0  bundle and DL-03 checks pass; verdict is `oob_reproduced_with_clean_control`
    1  verdict is `oob_not_reproduced`, `control_violation`, `inconclusive`, or `error`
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

from gpurun import env as gpurun_env, run as gpurun_run  # noqa: E402
from gpurun.platform_facts import require_platform  # noqa: E402
from interp import tensorfile  # noqa: E402
import harness  # noqa: E402

BATCH_ID = harness.BATCH_ID
ENTRY = "experiments/interp_gpu/batches/t06-fallback-barrier-002/harness.py::run"
REPRO_TEST_ID = "t06_fallback_barrier/n_word_oob_repro"
CONTROL_TEST_ID = "t06_fallback_barrier/two_n_word_control"

HEX40 = re.compile(r"^[0-9a-f]{40}$")
HEX64 = re.compile(r"^[0-9a-f]{64}$")
REQUIRED_VERSIONS = ("torch", "triton", "triton_dist", "nvshmem_library", "nvshmem_bindings")
REQUIRED_MACHINE_FIELDS = ("python", "cuda", "driver")

INT32_SENTINEL = -0x80000000
REPEATS = 10
RANKS = 2
ROUNDS = harness.DEFAULT_ROUNDS
GUARD_WORDS = harness.GUARD_WORDS
BATCH_TIMEOUT_S = 1800
TEST_TIMEOUT_S = 900

PREDICTED_VERDICTS = {
    REPRO_TEST_ID: {
        "predicted": (
            "guard_overwritten_as_modeled (bank-1 writes past n=2 overwrite guard words 0..1 "
            "(offsets [2, 3]) from [999001, 999002] to [2, 2] on both ranks across all 10 repeats; "
            "trailing guard words 2..5 stay [999003..999006])"
        ),
        "reference": (
            "TargetLedger K15/K16 (CO:184, CO:172), Finding F05, and Lean theorems "
            "k15_host_n_word_allocation_oob / k15Round_bank1_oob_host_n / k15RoundN_bank1_oob_host_n: "
            "pinned T06 host BarrierAllContext(True) (T06:223, CO:241) allocates n=2 int32 words "
            "while K15 bank 1 accesses symm_flags + num_ranks (offsets [2, 3])"
        ),
    },
    CONTROL_TEST_ID: {
        "predicted": (
            "pass (clean 2-round K15 fallback completion with flags_final=[2, 2, 2, 2], "
            "all 6 guard words immediately after 2n=4 untouched at [999001..999006], "
            "and 0 flakiness across all 10 repeats)"
        ),
        "reference": (
            "TargetLedger K15/K16 documented 2n-word precondition (CO:187-191) and Lean theorems "
            "k15TwoRound_barrier_hb / k15Round_flags_within_2n / k15RoundN_flags_within_2n"
        ),
    },
}

INTERPRETATION_BOUNDARY = (
    "Empirical GPU evidence on the recorded H800 (sm_90) platform with harness-only in-memory "
    "supports_p2p_native_atomic -> False dispatch override (no repository or installed file edited "
    "on disk). An `oob_reproduced_with_clean_control` verdict supplies `#1709` observed-failure "
    "evidence for `k15_host_n_word_allocation_oob` (TargetLedger K15/K16, Finding F05), showing that "
    "K15 bank-1 writes land past the pinned T06 host's n-word symm_barrier view into the harness-"
    "allocated symmetric guard words while a 2n-word allocation keeps all trailing guard words intact. "
    "The out-of-bounds stores are intentionally contained inside a harness-allocated symmetric "
    "guard region (no claim of live heap corruption under the upstream host is made), and a clean "
    "2n-word control on H800 does not discharge A8 or establish correctness of any T06 configuration "
    "running K15 on a platform without native P2P atomics."
)


class BundleError(ValueError):
    """Raised when a protocol-1 request or result bundle is missing, incomplete, or corrupt."""


def _require(condition, message):
    if not condition:
        raise BundleError(message)


def build_batch_spec():
    """Return the canonical protocol-1 `t06-fallback-barrier-002` request dictionary."""
    cases = (
        (REPRO_TEST_ID, "n_word_oob_repro", RANKS),
        (CONTROL_TEST_ID, "two_n_word_control", 2 * RANKS),
    )
    tests = []
    for test_id, variant, alloc_words in cases:
        tests.append({
            "id": test_id,
            "frontend": "triton-dist",
            "entry": ENTRY,
            "ledger_rows": ["K15", "K16"],
            "launch": {
                "variant": variant,
                "alloc_words": alloc_words,
                "guard_words": GUARD_WORDS,
                "rounds": ROUNDS,
                "guard_canary_base": harness.GUARD_CANARY_BASE,
                "t06_fallback_sha256": harness.T06_FALLBACK_SHA256,
                "t06_host_sha256": harness.T06_HOST_SHA256,
                "utils_sha256": harness.UTILS_SHA256,
                "common_ops_sha256": harness.COMMON_OPS_SHA256,
            },
            "inputs": [],
            "outputs": [
                {
                    "name": "topology",
                    "dtype": "int32",
                    "shape": [6],
                    "sentinel": "0x80000000",
                },
                {
                    "name": "dispatch",
                    "dtype": "int32",
                    "shape": [10],
                    "sentinel": "0x80000000",
                },
                {
                    "name": "flags_final",
                    "dtype": "int32",
                    "shape": [alloc_words],
                    "sentinel": "0x80000000",
                },
                {
                    "name": "guard_final",
                    "dtype": "int32",
                    "shape": [GUARD_WORDS],
                    "sentinel": "0x80000000",
                },
            ],
            "reference": {"kind": "none"},
            "ranks": RANKS,
            "launcher": "triton-dist",
            "repeats": REPEATS,
            "timeout_s": TEST_TIMEOUT_S,
        })

    return {
        "protocol": 1,
        "batch_id": BATCH_ID,
        "mode": "dist",
        "supersedes": "t06-fallback-barrier-001",
        "requires": {
            "sm": 90,
            "gpus": RANKS,
            "nodes": 1,
            "env": "triton-dist",
        },
        "timeout_s": BATCH_TIMEOUT_S,
        "notes": [
            "Issue #2532 (superseding t06-fallback-barrier-001, judgement 7910214146; original Issue #2496, owner list 63 item 7): protocol-1 distributed GPU batch testing K15 (barrier_all_intra_node_non_atomic_block, CO:184) and inlined helper K16 (_barrier_all_intra_node_non_atomic_once_block, CO:172) in documents/TargetLedger.md for the pinned T06 host n-word allocation finding k15_host_n_word_allocation_oob (Finding F05).",
            "Exclusive pair: no, no timing (<1 GiB per GPU; may run on a partially occupied H800 sm_90 NVLink pair per owner list 63 item 5). Identical to t06-fallback-barrier-001 except per-test timeout_s=900 (batch timeout_s=1800) because repeat 10 of two_n_word_control hit the 300 s cumulative per-test deadline in #2532 (judgement 7910214146). Runs 2 ranks x 10 fresh repeats per test under env=triton-dist (7908e4ea) and launcher=triton-dist.",
            "Harness-only in-memory patch: before launch, harness.py verifies exact SHA-256 digests of bench/dist/tutorials/T06/common_ops_fallback.py, bench/dist/tutorials/T06/06-inter-node-reduce-scatter.py, triton_dist/utils.py, and triton_dist/kernels/nvidia/common_ops.py, then monkeypatches supports_p2p_native_atomic -> False in memory only (restored on exit; zero files modified on disk) so barrier_all_on_stream takes the K15/K16 fallback path on H800. The dispatch output tensor verifies unmodified BarrierAllContext(True) allocates n=2 words, patched supports_p2p_native_atomic returns 0, K15 executes 2 rounds, K11 atomic CAS executes 0 times, and ctx.target_value advances 1 -> 3.",
            "Pre-run predictions: (a) t06_fallback_barrier/n_word_oob_repro passes an n=2 word view followed by 6 symmetric int32 guard words [999001..999006] and is predicted to overwrite guard words 0..1 (offsets [2, 3]) to [2, 2] via K15 bank 1 while leaving guard words 2..5 untouched (k15_host_n_word_allocation_oob); (b) t06_fallback_barrier/two_n_word_control passes a 2n=4 word view followed by 6 symmetric int32 guard words [999001..999006] through the identical 2-round sequence and is predicted to pass with flags_final=[2, 2, 2, 2], zero guard corruption, and zero flakiness across all 10 repeats.",
            "#1709 candidate boundary: empirical GPU evidence only. Reproducing the modeled bank-1 guard overwrite on n_word_oob_repro with a clean two_n_word_control supplies #1709 observed-failure evidence for k15_host_n_word_allocation_oob on the recorded platform without claiming live heap corruption outside the harness guard buffer or discharging A8. All judging happens offline via experiments/interp_gpu/batches/t06-fallback-barrier-002/judge.py.",
        ],
        "tests": tests,
    }


def _unpack_int32(tensor):
    _require(tensor.dtype == "int32", f"expected int32 tensor, got {tensor.dtype}")
    count = len(tensor.data) // 4
    return list(struct.unpack(f"<{count}i", tensor.data))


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
    _require(
        type(batch.get("timeout_s")) is int and batch["timeout_s"] > 0,
        f"batch timeout_s must be positive int, got {batch.get('timeout_s')!r}",
    )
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

    tests_map = manifest.get("tests")
    expected_ids = [t["id"] for t in batch["tests"]]
    _require(
        isinstance(tests_map, dict) and set(tests_map.keys()) == set(expected_ids),
        "manifest.tests keys disagree with batch.json tests",
    )

    if "ok" in tests_map.values():
        _require(not manifest.get("env_mismatch"), f"env_mismatch non-empty: {manifest.get('env_mismatch')}")
        reasons = gpurun_env.mismatches(batch["requires"], env_info)
        _require(not reasons, f"env.json fails batch requires: {reasons}")
        _require(env_info.get("nodes") == 1, f"single-host batch requires env.nodes == 1, got {env_info.get('nodes')!r}")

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
                f"{test['id']}: short repeats - repeat {rep_idx} did not complete cleanly "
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


def _evaluate_guard_words(guard, *, variant, ranks, alloc_words, guard_words, rounds):
    """Compare observed guard words against expected canaries `[999001..]`."""
    expected_guard = harness.guard_canaries(guard_words)
    changed_indices = [idx for idx in range(guard_words) if guard[idx] != expected_guard[idx]]
    changed_offsets = [alloc_words + idx for idx in changed_indices]
    changed_values = [guard[idx] for idx in changed_indices]

    if variant == "n_word_oob_repro":
        expected_oob_indices = list(range(ranks))
        beyond_2n_indices = [idx for idx in changed_indices if idx >= ranks]
        matches_modeled_bank1_oob = (
            changed_indices == expected_oob_indices
            and all(guard[idx] == rounds for idx in expected_oob_indices)
            and not beyond_2n_indices
        )
    else:
        expected_oob_indices = []
        beyond_2n_indices = list(changed_indices)
        matches_modeled_bank1_oob = False

    return {
        "changed_count": len(changed_indices),
        "changed_guard_indices": changed_indices,
        "changed_buffer_offsets": changed_offsets,
        "changed_values": changed_values,
        "expected_oob_guard_indices": expected_oob_indices,
        "beyond_2n_indices": beyond_2n_indices,
        "matches_modeled_bank1_oob": matches_modeled_bank1_oob,
    }


def _check_rank_record(test, rep_idx, rank, topo, dispatch, flags_final, guard_final):
    """Validate one rank's tensors for one repeat.

    Returns `(protocol_errors, sentinel_untouched, guard_eval)`.
    """
    errors = []
    sentinel_untouched = False
    launch = test["launch"]
    ranks = int(test["ranks"])
    variant = launch["variant"]
    alloc_words = int(launch["alloc_words"])
    guard_words = int(launch["guard_words"])
    rounds = int(launch["rounds"])
    prefix = f"{test['id']} repeat {rep_idx} rank {rank}"

    for name, values in (
        ("topology", topo),
        ("dispatch", dispatch),
        ("flags_final", flags_final),
        ("guard_final", guard_final),
    ):
        if any(v == INT32_SENTINEL for v in values):
            sentinel_untouched = True
            errors.append(f"{prefix}: {name} contains untouched sentinel 0x80000000")
    if sentinel_untouched:
        return errors, True, None

    if len(topo) != 6 or topo[:5] != [rank, ranks, ranks, 1, rank] or topo[5] < 0:
        errors.append(f"{prefix}: invalid topology {topo}")

    if len(dispatch) != 10:
        errors.append(f"{prefix}: expected 10 dispatch entries, got {len(dispatch)}")
    else:
        (
            d_rank,
            d_ranks,
            host_alloc,
            d_alloc,
            d_guard,
            orig_p2p,
            patched_p2p,
            non_atomic_calls,
            atomic_cas_calls,
            target_after,
        ) = dispatch
        if (d_rank, d_ranks) != (rank, ranks):
            errors.append(f"{prefix}: dispatch rank/ranks {(d_rank, d_ranks)} != {(rank, ranks)}")
        if host_alloc != ranks:
            errors.append(f"{prefix}: unmodified BarrierAllContext alloc {host_alloc} != {ranks}")
        if d_alloc != alloc_words:
            errors.append(f"{prefix}: dispatch alloc_words {d_alloc} != {alloc_words}")
        if d_guard != guard_words:
            errors.append(f"{prefix}: dispatch guard_words {d_guard} != {guard_words}")
        if orig_p2p not in (0, 1):
            errors.append(f"{prefix}: invalid orig_supports_p2p_native_atomic={orig_p2p}")
        if patched_p2p != 0:
            errors.append(
                f"{prefix}: patched_supports_p2p_native_atomic={patched_p2p} != 0 "
                "(fallback monkeypatch not active)"
            )
        if non_atomic_calls != rounds:
            errors.append(f"{prefix}: non_atomic_calls={non_atomic_calls} != expected {rounds}")
        if atomic_cas_calls != 0:
            errors.append(f"{prefix}: atomic_cas_calls={atomic_cas_calls} != 0 (atomic CAS path taken)")
        if target_after != 1 + rounds:
            errors.append(f"{prefix}: target_value_after={target_after} != expected {1 + rounds}")

    expected_flags = [rounds] * alloc_words
    if flags_final != expected_flags:
        errors.append(f"{prefix}: flags_final {flags_final} != expected {expected_flags}")

    if len(guard_final) != guard_words:
        errors.append(f"{prefix}: expected {guard_words} guard words, got {len(guard_final)}")
        return errors, False, None

    guard_eval = _evaluate_guard_words(
        guard_final,
        variant=variant,
        ranks=ranks,
        alloc_words=alloc_words,
        guard_words=guard_words,
        rounds=rounds,
    )
    return errors, False, guard_eval


def judge_bundle(batch_dir, bundle_dir, request_commit=None):
    """Judge a complete `t06-fallback-barrier-002` result bundle. Returns report dict."""
    batch, manifest, env_info = validate_and_load_bundle(batch_dir, bundle_dir, request_commit)
    bundle_dir = Path(bundle_dir)
    test_reports = []

    for test in batch["tests"]:
        tid = test["id"]
        launch = test["launch"]
        variant = launch["variant"]
        status = manifest["tests"][tid]
        pred_info = PREDICTED_VERDICTS.get(tid, {})
        meta, loaded, repeat_issue = _validate_test_meta(test, bundle_dir / tid, status)

        if status != "ok":
            obs = (
                status
                if status in ("compile_error", "runtime_error", "timeout", "skipped_env", "input_mismatch")
                else "non_ok_status"
            )
            test_reports.append({
                "id": tid,
                "variant": variant,
                "ledger_rows": list(test.get("ledger_rows", [])),
                "gpu_status": status,
                "repeats_requested": test["repeats"],
                "repeats_completed": len(meta.get("runs", [])) if isinstance(meta.get("runs"), list) else 0,
                "observation": obs,
                "ok": False,
                "sentinel_untouched": False,
                "repeat_bit_identical": False,
                "predicted": pred_info.get("predicted"),
                "reference": pred_info.get("reference"),
                "errors": [f"{tid}: GPU status is {status!r} != 'ok'"],
                "guard_summary": {},
                "witnesses": [],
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
                "variant": variant,
                "ledger_rows": list(test.get("ledger_rows", [])),
                "gpu_status": status,
                "repeats_requested": test["repeats"],
                "repeats_completed": completed_ok,
                "observation": "short_repeats",
                "ok": False,
                "sentinel_untouched": False,
                "repeat_bit_identical": False,
                "predicted": pred_info.get("predicted"),
                "reference": pred_info.get("reference"),
                "errors": [repeat_issue],
                "guard_summary": {},
                "witnesses": [],
            })
            continue

        protocol_errors = []
        any_sentinel_untouched = False
        records_checked = 0
        records_with_guard_overwrite = 0
        records_matching_modeled_oob = 0
        records_beyond_2n_corrupted = 0
        total_changed_guard_words = 0
        orig_p2p_values = set()
        witnesses = []

        flaky_keys = [
            key
            for key, digest_map in sorted(meta["distinct"].items())
            if len(digest_map) != 1
        ]
        repeat_bit_identical = len(flaky_keys) == 0

        for rep_idx, rec in enumerate(meta["runs"]):
            outs = rec["outputs"]
            for rank in range(test["ranks"]):
                topo = _unpack_int32(loaded[f"rank{rank}/topology", outs[f"rank{rank}/topology"]])
                dispatch = _unpack_int32(loaded[f"rank{rank}/dispatch", outs[f"rank{rank}/dispatch"]])
                flags_final = _unpack_int32(loaded[f"rank{rank}/flags_final", outs[f"rank{rank}/flags_final"]])
                guard_final = _unpack_int32(loaded[f"rank{rank}/guard_final", outs[f"rank{rank}/guard_final"]])

                rec_errors, rec_sentinel, guard_eval = _check_rank_record(
                    test, rep_idx, rank, topo, dispatch, flags_final, guard_final
                )
                protocol_errors.extend(rec_errors)
                if rec_sentinel:
                    any_sentinel_untouched = True
                    continue
                if len(dispatch) == 10 and dispatch[5] in (0, 1):
                    orig_p2p_values.add(dispatch[5])
                if guard_eval is None:
                    continue

                records_checked += 1
                total_changed_guard_words += guard_eval["changed_count"]
                if guard_eval["changed_count"] > 0:
                    records_with_guard_overwrite += 1
                    witnesses.append({
                        "repeat": rep_idx,
                        "rank": rank,
                        "changed_guard_indices": guard_eval["changed_guard_indices"],
                        "changed_buffer_offsets": guard_eval["changed_buffer_offsets"],
                        "changed_values": guard_eval["changed_values"],
                        "matches_modeled_bank1_oob": guard_eval["matches_modeled_bank1_oob"],
                    })
                if guard_eval["matches_modeled_bank1_oob"]:
                    records_matching_modeled_oob += 1
                if guard_eval["beyond_2n_indices"]:
                    records_beyond_2n_corrupted += 1

        expected_records = int(test["repeats"]) * int(test["ranks"])

        if any_sentinel_untouched:
            observation = "sentinel_untouched"
            ok = False
        elif protocol_errors:
            observation = "protocol_error"
            ok = False
        elif variant == "n_word_oob_repro":
            if records_beyond_2n_corrupted > 0:
                observation = "unexpected_guard_corruption"
                ok = False
                protocol_errors.append(
                    f"{tid}: guard word(s) beyond 2n were overwritten in "
                    f"{records_beyond_2n_corrupted}/{expected_records} rank-repeat records"
                )
            elif records_matching_modeled_oob == expected_records and records_checked == expected_records:
                observation = "guard_overwritten_as_modeled"
                ok = True
            elif records_with_guard_overwrite > 0:
                observation = "guard_overwritten_other"
                ok = False
                protocol_errors.append(
                    f"{tid}: guard overwrite did not match uniform modeled bank-1 OOB "
                    f"(modeled={records_matching_modeled_oob}/{expected_records}, "
                    f"any_overwrite={records_with_guard_overwrite}/{expected_records})"
                )
            else:
                observation = "guard_unchanged"
                ok = False
        else:
            if records_with_guard_overwrite > 0:
                observation = "guard_overwritten"
                ok = False
            elif not repeat_bit_identical:
                observation = "flaky"
                ok = False
            else:
                observation = "pass"
                ok = True

        platform = meta.get("platform", {})
        test_reports.append({
            "id": tid,
            "variant": variant,
            "ledger_rows": list(test.get("ledger_rows", [])),
            "gpu_status": status,
            "repeats_requested": test["repeats"],
            "repeats_completed": test["repeats"],
            "observation": observation,
            "ok": ok,
            "sentinel_untouched": any_sentinel_untouched,
            "repeat_bit_identical": repeat_bit_identical,
            "flaky_keys": flaky_keys,
            "predicted": pred_info.get("predicted"),
            "reference": pred_info.get("reference"),
            "errors": protocol_errors,
            "guard_summary": {
                "alloc_words": int(launch["alloc_words"]),
                "guard_words": int(launch["guard_words"]),
                "rounds": int(launch["rounds"]),
                "rank_repeat_records_checked": records_checked,
                "records_with_guard_overwrite": records_with_guard_overwrite,
                "records_matching_modeled_bank1_oob": records_matching_modeled_oob,
                "records_beyond_2n_corrupted": records_beyond_2n_corrupted,
                "total_changed_guard_words": total_changed_guard_words,
                "observed_orig_supports_p2p_native_atomic": sorted(orig_p2p_values),
            },
            "witnesses": witnesses,
            "platform": {
                "devices": platform.get("devices"),
                "nvlink": platform.get("nvlink"),
                "cudaDevP2PAttrNativeAtomicSupported": platform.get("cudaDevP2PAttrNativeAtomicSupported"),
            },
        })

    by_id = {entry["id"]: entry for entry in test_reports}
    repro_entry = by_id.get(REPRO_TEST_ID)
    control_entry = by_id.get(CONTROL_TEST_ID)

    error_observations = {
        "compile_error",
        "runtime_error",
        "timeout",
        "skipped_env",
        "input_mismatch",
        "non_ok_status",
        "sentinel_untouched",
        "protocol_error",
        "unexpected_guard_corruption",
        "guard_overwritten_other",
    }
    first_error = next((e for e in test_reports if e["observation"] in error_observations), None)
    first_short = next((e for e in test_reports if e["observation"] == "short_repeats"), None)

    evidence_1709_observed_failure = False
    error_kind = None

    if first_error is not None:
        verdict = "error"
        error_kind = first_error["observation"]
        overall_ok = False
        summary_note = (
            f"Test {first_error['id']} ended with {error_kind!r}; batch verdict is error."
        )
    elif first_short is not None:
        verdict = "inconclusive"
        error_kind = "short_repeats"
        overall_ok = False
        summary_note = (
            f"Test {first_short['id']} completed only "
            f"{first_short['repeats_completed']}/{first_short['repeats_requested']} "
            "repeats (short_repeats); batch verdict is inconclusive."
        )
    elif repro_entry is None or control_entry is None:
        verdict = "error"
        error_kind = "missing_test"
        overall_ok = False
        summary_note = "Missing expected repro or control test entry."
    elif control_entry["observation"] in ("guard_overwritten", "flaky"):
        verdict = "control_violation"
        error_kind = control_entry["observation"]
        overall_ok = False
        summary_note = (
            f"Control {CONTROL_TEST_ID} failed with {control_entry['observation']!r}; "
            "2n-word control must remain clean across all 10 repeats."
        )
    elif repro_entry["observation"] == "guard_unchanged":
        verdict = "oob_not_reproduced"
        overall_ok = False
        summary_note = (
            f"Control {CONTROL_TEST_ID} passed cleanly, but {REPRO_TEST_ID} observed 0 "
            "overwritten guard words; k15_host_n_word_allocation_oob was not reproduced."
        )
    elif repro_entry["observation"] == "guard_overwritten_as_modeled" and control_entry["observation"] == "pass":
        verdict = "oob_reproduced_with_clean_control"
        overall_ok = True
        evidence_1709_observed_failure = True
        gs = repro_entry["guard_summary"]
        summary_note = (
            f"Reproduced k15_host_n_word_allocation_oob (#1709 observed-failure evidence): "
            f"{REPRO_TEST_ID} overwrote bank-1 guard words [0..{RANKS - 1}] (offsets [{RANKS}..{2 * RANKS - 1}]) "
            f"to {ROUNDS} in {gs['records_matching_modeled_bank1_oob']}/{gs['rank_repeat_records_checked']} "
            f"rank-repeat records with 0 writes beyond 2n, while {CONTROL_TEST_ID} passed cleanly "
            f"with 0 guard-word overwrites and 0 flakiness across all {REPEATS} repeats."
        )
    else:
        verdict = "error"
        error_kind = "unexpected_state"
        overall_ok = False
        summary_note = (
            f"Unexpected test observations: repro={repro_entry['observation']!r}, "
            f"control={control_entry['observation']!r}."
        )

    return {
        "batch_id": BATCH_ID,
        "request_commit": manifest.get("request_commit"),
        "verdict": verdict,
        "error_kind": error_kind,
        "ok": overall_ok,
        "evidence_1709_observed_failure": evidence_1709_observed_failure,
        "finding_id": "F05",
        "lean_theorem": "k15_host_n_word_allocation_oob",
        "ledger_rows": ["K15", "K16"],
        "summary_note": summary_note,
        "interpretation_boundary": INTERPRETATION_BOUNDARY,
        "env": {k: env_info.get(k) for k in ("gpus", "driver", "cuda", "python", "versions")},
        "tests": test_reports,
    }


def render_markdown(report):
    lines = [
        f"Batch `{report['batch_id']}` (request commit `{report['request_commit']}`)",
        "",
        f"**Verdict:** `{report['verdict']}`"
        + (f" (`error_kind={report['error_kind']}`)" if report["error_kind"] else "")
        + (
            f" — `#1709` observed-failure evidence for `{report['lean_theorem']}`"
            if report["evidence_1709_observed_failure"]
            else ""
        ),
        "",
        f"> {report['interpretation_boundary']}",
        "",
        f"- Summary: {report['summary_note']}",
        "",
        "| Test | Alloc | Guard | Observation | Repeats | Modeled OOB records | Changed guard words | Bit-identical | OK |",
        "| --- | ---: | ---: | --- | --- | --- | ---: | --- | --- |",
    ]
    for entry in report["tests"]:
        gs = entry.get("guard_summary", {})
        rep_str = f"{entry['repeats_completed']}/{entry['repeats_requested']}"
        modeled_str = (
            f"{gs.get('records_matching_modeled_bank1_oob', 0)}/{gs.get('rank_repeat_records_checked', 0)}"
            if gs
            else "0/0"
        )
        lines.append(
            f"| `{entry['id']}` | {gs.get('alloc_words', '-')} | {gs.get('guard_words', '-')} | "
            f"`{entry['observation']}` | {rep_str} | {modeled_str} | "
            f"{gs.get('total_changed_guard_words', 0)} | "
            f"{'yes' if entry.get('repeat_bit_identical') else 'no'} | "
            f"{'yes' if entry['ok'] else 'no'} |"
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
        print(json.dumps(report, indent=2))
    else:
        print(render_markdown(report))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
