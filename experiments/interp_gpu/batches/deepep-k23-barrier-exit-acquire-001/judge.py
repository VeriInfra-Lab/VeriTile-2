#!/usr/bin/env python3
"""Deterministic offline judge and manifest generator for `deepep-k23-barrier-exit-acquire-001` (Issue #2164).

Evaluates a completed protocol-1 GPU result bundle for the K23-shaped DeepEP
`T.barrier_blocks` exit-acquire batch (owner list 48 item 2, K23 `DD:70`
in-kernel handoff, zero helper CTAs beyond K23's own `num_ranks + 1 = 3` blocks),
enforcing DL-03 platform metadata and A8 P2P native-atomic support, computing
exact rule-of-three (`3 / N`) and exact binomial 95% confidence upper bounds
when zero stale reads are observed, and emitting neutral protocol-1 verdicts in
`{observed_consistent, observed_inconsistent, unavailable}`:

- `observed_consistent`: 0 stale prior-value reads and 0 protocol, self-write,
  metadata-clear, channel-prefix, or A8 errors across all repeats, rounds,
  trials, and peer cells. Empirical observation only: 0 stale reads cannot prove
  hardware ordering; the judge reports the 95% confidence upper bound (`3 / N`)
  for this GPU/driver/TileScale pin, and class 甲 (`undocumented reliance`)
  remains in effect unless the coordinator records otherwise.
- `observed_inconsistent`: > 0 stale prior-value observations
  (`stale_prior_cells > 0` with `other_mismatch_cells == 0`,
  `self_mismatch_cells == 0`, `aux_mismatch_cells == 0`, and no A8 or protocol
  errors) on `k23_dd70/plain_exit` (while `k23_dd70/acquire_exit_control` is
  `observed_consistent`) or on `k23_dd70/sync_blocks_control`. Records exact
  trial counts, cell counts, observed rate, and first-witness values. Class 甲
  (`undocumented reliance`) still remains unless the coordinator records
  otherwise from the judged result.
- `unavailable`: any non-`ok` GPU status (`skipped_env`, `compile_error`,
  `runtime_error`, `timeout`, `input_mismatch`), any A8 link failure
  (`cudaDevP2PAttrNativeAtomicSupported != True`), any protocol/invariant
  violation (`other_mismatch_cells > 0`, `self_mismatch_cells > 0`,
  `aux_mismatch_cells > 0`, or count/config/topology/witness error), or a
  strong-control anomaly (`stale_prior_cells > 0` on `k23_dd70/acquire_exit_control`,
  which invalidates paired comparison).

Usage:
    PYTHONPATH=scripts python3 experiments/interp_gpu/batches/deepep-k23-barrier-exit-acquire-001/judge.py \\
        <bundle-dir> [--batch <batch-dir>] [--request-commit <40-hex>] [--json]

    PYTHONPATH=scripts python3 experiments/interp_gpu/batches/deepep-k23-barrier-exit-acquire-001/judge.py \\
        --write-batch

Exit codes:
    0  bundle, DL-03, and A8 checks pass; strong control is `observed_consistent`;
       and `k23_dd70/plain_exit` observed 0 stale reads (`batch_verdict == "observed_consistent"`)
    1  `batch_verdict == "observed_inconsistent"` (stale prior-value reads in K23
       3-CTA shape while strong control is consistent) or `batch_verdict == "unavailable"`
       (control anomaly, protocol error, A8 failure, or non-ok GPU status)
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

from gpurun import env as gpurun_env  # noqa: E402
from gpurun import run as gpurun_run  # noqa: E402
from gpurun.platform_facts import a8_link_failures, require_platform  # noqa: E402
from interp import tensorfile  # noqa: E402
import harness  # noqa: E402

BATCH_ID = "deepep-k23-barrier-exit-acquire-001"
ENTRY = "experiments/interp_gpu/batches/deepep-k23-barrier-exit-acquire-001/harness.py::run"
HEX40 = re.compile(r"^[0-9a-f]{40}$")
HEX64 = re.compile(r"^[0-9a-f]{64}$")
REQUIRED_VERSIONS = ("torch", "tilelang")
REQUIRED_MACHINE_FIELDS = ("python", "cuda", "driver")
VALID_VERDICTS = ("observed_consistent", "observed_inconsistent", "unavailable")

CLASSIFICATION_BOUNDARY = (
    "Class 甲 (undocumented reliance) remains in effect for K23 DD:70 unless "
    "the coordinator records otherwise from the judged result."
)

INTERPRETATION_BOUNDARY = (
    "Empirical protocol-1 GPU observations only (Issue #2164, owner list 48 "
    "item 2; K23-shaped notify_dispatch_main DD:70 handoff with exact 3-CTA "
    "geometry and zero helper CTAs). Zero stale observations "
    "('observed_consistent') on k23_dd70/plain_exit cannot prove hardware "
    "ordering; it supplies an empirical 95% confidence upper bound (rule of "
    "three: 3 / N) on this GPU, driver, and pinned TileScale 9ba8a605 template. "
    "Non-zero stale prior-value reads ('observed_inconsistent') on "
    "k23_dd70/plain_exit while k23_dd70/acquire_exit_control reports "
    "'observed_consistent' (0 stale reads) reproduces the missing-exit-acquire "
    "weak outcome in K23's own 3-CTA geometry on this platform. Any stale read "
    "on k23_dd70/acquire_exit_control, any non-prior-value mismatch, any "
    "self-write/metadata-clear/channel-prefix mismatch, or any A8/DL-03/GPU "
    "execution failure is reported as 'unavailable' and invalidates comparison. "
    "No outcome of this batch is called a DeepEP or TileScale issue, and no "
    "ledger rows are changed by this batch. "
    + CLASSIFICATION_BOUNDARY
    + " Scope: exercises only the in-kernel K23 DD:70 handoff shape "
    "(per_rank_buffer and per_expert_buffer across T.barrier_blocks). The "
    "cross-kernel handoffs K23 DD:99 -> K25 and K24 DD:208 -> K26 are not "
    "exercised and remain stated boundaries whatever this batch observes."
)

TEST_CATALOG = (
    {
        "id": "k23_dd70/plain_exit",
        "variant": "k23_plain_exit",
        "family": "k23_dd70",
        "role": "candidate_under_test",
        "paired_control": "k23_dd70/acquire_exit_control",
        "prediction": "observed_consistent_expected_or_observed_inconsistent_possible",
        "source_ref": "dispatch.py:37-120 (K23 DD:70); sync.h:156-185 (tl::barrier_blocks<true> plain exit)",
    },
    {
        "id": "k23_dd70/acquire_exit_control",
        "variant": "k23_acquire_exit_control",
        "family": "k23_dd70",
        "role": "strong_control",
        "paired_control": None,
        "prediction": "observed_consistent",
        "source_ref": "dispatch.py:37-120 (K23 DD:70) + T.fence_sys() + T.sync_threads()",
    },
    {
        "id": "k23_dd70/sync_blocks_control",
        "variant": "k23_sync_blocks_control",
        "family": "k23_dd70",
        "role": "negative_control",
        "paired_control": "k23_dd70/acquire_exit_control",
        "prediction": "observed_inconsistent_expected_sensitivity_check",
        "source_ref": "dispatch.py:37-120 (K23 DD:70 replaced by T.sync_blocks = tl::barrier_blocks<false>, 3 CTAs)",
    },
)

DEFAULT_THREADS = 128
DEFAULT_NUM_LOCAL_EXPERTS = 32
DEFAULT_NUM_CHANNELS = 10
DEFAULT_TOKENS_PER_CHANNEL = 64
DEFAULT_N_TRIALS = 50000
DEFAULT_N_ROUNDS = 4
DEFAULT_REPEATS = 5


class BundleError(ValueError):
    """Raised when a protocol-1 request or result bundle is missing, incomplete, or corrupt."""


def _require(condition, message):
    if not condition:
        raise BundleError(message)


def _outputs_schema():
    return [
        {"name": "topology", "dtype": "int32", "shape": [6], "sentinel": "0x80000000"},
        {"name": "config", "dtype": "int32", "shape": [11], "sentinel": "0x80000000"},
        {"name": "stats", "dtype": "int64", "shape": [10], "sentinel": "0x7fffffffffffffff"},
        {"name": "first_witness", "dtype": "int64", "shape": [8], "sentinel": "0x7fffffffffffffff"},
    ]


def compute_zero_stale_bounds(directed_trials, bidirectional_steps, stale_trials):
    """Compute rule-of-three (`3 / N`) and exact binomial 95% confidence upper bounds."""
    if directed_trials <= 0 or bidirectional_steps <= 0:
        return {
            "directed_trials": directed_trials,
            "bidirectional_steps": bidirectional_steps,
            "stale_trials": stale_trials,
            "observed_stale_trial_rate": None,
            "rule_of_three_95_upper_bound_per_directed_trial": None,
            "rule_of_three_95_upper_bound_per_k23_step": None,
            "exact_binomial_95_upper_bound_per_directed_trial": None,
            "exact_binomial_95_upper_bound_per_k23_step": None,
        }
    if stale_trials == 0:
        return {
            "directed_trials": directed_trials,
            "bidirectional_steps": bidirectional_steps,
            "stale_trials": 0,
            "observed_stale_trial_rate": 0.0,
            "rule_of_three_95_upper_bound_per_directed_trial": 3.0 / directed_trials,
            "rule_of_three_95_upper_bound_per_k23_step": 3.0 / bidirectional_steps,
            "exact_binomial_95_upper_bound_per_directed_trial": 1.0 - (0.05 ** (1.0 / directed_trials)),
            "exact_binomial_95_upper_bound_per_k23_step": 1.0 - (0.05 ** (1.0 / bidirectional_steps)),
        }
    return {
        "directed_trials": directed_trials,
        "bidirectional_steps": bidirectional_steps,
        "stale_trials": stale_trials,
        "observed_stale_trial_rate": stale_trials / directed_trials,
        "rule_of_three_95_upper_bound_per_directed_trial": None,
        "rule_of_three_95_upper_bound_per_k23_step": None,
        "exact_binomial_95_upper_bound_per_directed_trial": None,
        "exact_binomial_95_upper_bound_per_k23_step": None,
    }


def build_batch_spec():
    """Construct the canonical protocol-1 `deepep-k23-barrier-exit-acquire-001` request dictionary."""
    tests = []
    for item in TEST_CATALOG:
        spec = harness.VARIANT_SPECS[item["variant"]]
        tests.append({
            "id": item["id"],
            "frontend": "tilescale",
            "entry": ENTRY,
            "launch": {
                "variant": item["variant"],
                "family": item["family"],
                "role": item["role"],
                "prediction": item["prediction"],
                "source_ref": item["source_ref"],
                "tilescale_commit": harness.TILESCALE_COMMIT,
                "sync_h_sha256": harness.SYNC_H_SHA256,
                "num_ctas": spec["num_ctas"],
                "threads": DEFAULT_THREADS,
                "num_local_experts": DEFAULT_NUM_LOCAL_EXPERTS,
                "num_channels": DEFAULT_NUM_CHANNELS,
                "tokens_per_channel": DEFAULT_TOKENS_PER_CHANNEL,
                "n_trials": DEFAULT_N_TRIALS,
                "n_rounds": DEFAULT_N_ROUNDS,
                "use_barrier_blocks": spec["use_barrier_blocks"],
                "exit_acquire_fence": spec["exit_acquire_fence"],
            },
            "inputs": [],
            "outputs": _outputs_schema(),
            "reference": {"kind": "none"},
            "ranks": 2,
            "launcher": "tilescale-deepep",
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
            "env": "tilescale-deepep",
        },
        "timeout_s": 900,
        "notes": [
            "Issue #2164 (owner list 48 item 2): protocol-1 K23-shaped GPU batch testing the in-kernel notify_dispatch_main DD:70 T.barrier_blocks exit-acquire handoff with K23 CTA geometry (num_ranks + 1 = 3 CTAs, 128 threads, zero helper CTAs beyond K23 itself). Cross-kernel handoffs K23 DD:99 -> K25 and K24 DD:208 -> K26 are not exercised.",
            "Deviations from K23 notify_dispatch_main (dispatch.py): (a) three barrier tensors (start_barrier, handoff_barrier, end_barrier) instead of K23's single barrier_signal for DD:61/DD:70/DD:99; (b) DD:75 reads per_rank_buffer and writes the sum to a sink rather than writing back to per_rank_buffer, and leaves out the DD:76-77 host-polled counter write; (c) loops 50000 steps per launch with T.fence_sys() + T.sync_threads() after DD:99 as a trial boundary, whereas K23 runs once per launch with a kernel boundary before the next handoff; (d) kernels were transcribed from repository DD: line references (no local dispatch.py on dev host), so the GPU-side SHA-256 check verifies the TileScale checkout, not transcription fidelity.",
            f"Pinned TileScale commit: {harness.TILESCALE_COMMIT} (env=tilescale-deepep, launcher=tilescale-deepep, src/tl_templates/cuda/sync.h SHA-256={harness.SYNC_H_SHA256}, ldst.h SHA-256={harness.LDST_H_SHA256}, intranode/dispatch.py SHA-256={harness.DISPATCH_PY_SHA256}).",
            "Run on one idle NVLink pair of two H800 (sm_90) GPUs (nodes=1, gpus=2) with 5 fresh 2-rank repeats per test case. Each repeat executes 4 rounds x 50000 bidirectional K23 steps (200000 K23 steps/repeat = 400000 directed peer handoffs/repeat) across per_rank_buffer (2x2) and per_expert_buffer (2x32) = 1000000 bidirectional K23 steps (2000000 directed peer handoff trials, 66000000 peer-written cell observations) per test. If 0 stale reads are observed, the per-trial rule-of-three 95% confidence upper bound (assuming independent trials) is 3 / 2000000 = 1.50e-6 per directed peer handoff (3 / 1000000 = 3.00e-6 per bidirectional K23 step), compared to 49152 trials in LIT-b11; because the 50000 steps in a round share one launch, SM placement, and timing, the 20 fresh launches (5 repeats x 4 rounds) are the only independent units, giving a launch-level 95% upper bound of 3 / 20 = 0.15.",
            "Pre-run prediction (committed before GPU execution): (1) k23_dd70/plain_exit uses pinned T.barrier_blocks with plain exit and K23's own 3-CTA geometry (no helper CTAs touching count buffers): 0 stale reads (observed_consistent) is plausible/expected, giving a 95% upper bound of 1.50e-6 per directed handoff (3.00e-6 per K23 step), while > 0 stale prior-value reads (observed_inconsistent) with a clean control would reproduce the weak outcome directly in K23's geometry. (2) k23_dd70/acquire_exit_control inserts T.fence_sys() + T.sync_threads() immediately after DD:70 T.barrier_blocks: predicted 0 stale reads (observed_consistent); any stale read is reported as unavailable (control_anomaly) and invalidates comparison. (3) k23_dd70/sync_blocks_control replaces DD:70 T.barrier_blocks with T.sync_blocks (tl::barrier_blocks<false>, 3 CTAs, no helper CTAs) as a sensitivity control where stale reads (observed_inconsistent) are expected.",
            "GPU runner command: PYTHONPATH=scripts python -m gpurun run experiments/interp_gpu/batches/deepep-k23-barrier-exit-acquire-001 --out <work>/results/deepep-k23-barrier-exit-acquire-001",
            "Offline judge commands: PYTHONPATH=scripts python3 -m gpurun check-platform experiments/interp_gpu/batches/deepep-k23-barrier-exit-acquire-001 <bundle-dir> && PYTHONPATH=scripts python3 experiments/interp_gpu/batches/deepep-k23-barrier-exit-acquire-001/judge.py <bundle-dir> --request-commit <40-hex>",
            "CPU self-test command: python3 -B -m unittest discover -s experiments/interp_gpu/batches/deepep-k23-barrier-exit-acquire-001 -p 'test_*.py' -v",
            "Neutral claim boundary: empirical GPU observations only; no outcome is called a DeepEP or TileScale issue; class 甲 (undocumented reliance) remains in effect unless the coordinator records otherwise from the judged result; no ledger row changes until the result is judged.",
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

    env_reasons = gpurun_env.mismatches(batch.get("requires", {}), env_info)
    _require(not env_reasons, f"env.json does not satisfy batch.requires: {'; '.join(env_reasons)}")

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
    _require(
        isinstance(runs, list) and len(runs) == test["repeats"],
        f"{test['id']}: expected {test['repeats']} runs",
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
    flags = harness.encode_flags(
        launch["use_barrier_blocks"],
        launch["exit_acquire_fence"],
    )
    return [
        int(rank),
        int(ranks),
        int(spec["code"]),
        int(launch["num_ctas"]),
        int(launch["threads"]),
        int(launch["num_local_experts"]),
        int(launch["num_channels"]),
        int(launch["tokens_per_channel"]),
        int(launch["n_trials"]),
        int(launch["n_rounds"]),
        int(flags),
    ]


def _check_rank_record(test, rep_idx, rank, topo, cfg, stats, witness):
    """Validate one rank's output tensors for one repeat; return list of protocol error strings."""
    errors = []
    launch = test["launch"]
    ranks = test["ranks"]
    peer = 1 - rank
    prefix = f"{test['id']} repeat {rep_idx} rank {rank}"

    if len(topo) != 6 or topo[:5] != [rank, ranks, ranks, 1, rank] or topo[5] < 0:
        errors.append(f"{prefix}: invalid topology {topo}")

    exp_cfg = _expected_config(rank, ranks, launch)
    if cfg != exp_cfg:
        errors.append(f"{prefix}: config {cfg} != expected {exp_cfg}")

    if len(stats) != 10:
        errors.append(f"{prefix}: expected 10 stats entries, got {len(stats)}")
        return errors
    if len(witness) != 8:
        errors.append(f"{prefix}: expected 8 first_witness entries, got {len(witness)}")
        return errors

    n_trials = int(launch["n_trials"])
    n_rounds = int(launch["n_rounds"])
    num_local_experts = int(launch["num_local_experts"])
    slots_per_trial = 1 + num_local_experts
    exp_trials = n_rounds * n_trials
    exp_cells = exp_trials * slots_per_trial

    (
        trials_checked,
        cells_checked,
        stale_trials,
        stale_cells,
        stale_prior,
        stale_init,
        stale_prev_trial,
        other_mismatch,
        self_mismatch,
        aux_mismatch,
    ) = stats

    if trials_checked != exp_trials:
        errors.append(f"{prefix}: total_trials_checked {trials_checked} != expected {exp_trials}")
    if cells_checked != exp_cells:
        errors.append(f"{prefix}: total_peer_cells_checked {cells_checked} != expected {exp_cells}")
    if self_mismatch != 0:
        errors.append(f"{prefix}: self_mismatch_count={self_mismatch} != 0")
    if aux_mismatch != 0:
        errors.append(f"{prefix}: aux_mismatch_count={aux_mismatch} != 0")
    if not (0 <= stale_trials <= exp_trials):
        errors.append(f"{prefix}: out-of-range stale_trial_count={stale_trials}")
    if not (0 <= stale_cells <= exp_cells):
        errors.append(f"{prefix}: out-of-range stale_cell_count={stale_cells}")
    if stale_init < 0 or stale_prev_trial < 0 or stale_prior != stale_init + stale_prev_trial:
        errors.append(
            f"{prefix}: stale_prior breakdown mismatch "
            f"(init={stale_init}, prev_trial={stale_prev_trial}, prior={stale_prior})"
        )
    if other_mismatch < 0 or (stale_prior + other_mismatch != stale_cells):
        errors.append(
            f"{prefix}: stale cell breakdown mismatch "
            f"(prior={stale_prior}, other={other_mismatch}, total={stale_cells})"
        )
    if other_mismatch > 0:
        errors.append(
            f"{prefix}: other_mismatch_count={other_mismatch} != 0 "
            "(unexpected non-prior-value payload mismatch; protocol error, not stale read)"
        )
    if (stale_cells == 0) != (stale_trials == 0):
        errors.append(f"{prefix}: inconsistent stale_trials={stale_trials} vs stale_cells={stale_cells}")

    if stale_cells == 0:
        if witness != [-1, -1, -1, -1, -1, -1, -1, -1]:
            errors.append(f"{prefix}: expected all -1 first_witness when stale_cells == 0, got {witness}")
    else:
        w_round, w_trial, w_buf, w_slot, w_exp, w_obs, w_prior_trial, w_exp_prev = witness
        if not (0 <= w_round < n_rounds):
            errors.append(f"{prefix}: invalid witness round_idx={w_round}")
        if not (0 <= w_trial < n_trials):
            errors.append(f"{prefix}: invalid witness trial_idx={w_trial}")
        if w_buf not in (0, 1):
            errors.append(f"{prefix}: invalid witness buffer_kind={w_buf} (expected 0 or 1)")
        elif w_buf == 0 and w_slot != 0:
            errors.append(f"{prefix}: per_rank_buffer witness must have slot_idx=0, got {w_slot}")
        elif w_buf == 1 and not (0 <= w_slot < num_local_experts):
            errors.append(f"{prefix}: per_expert_buffer witness slot_idx={w_slot} out of range")

        if 0 <= w_round < n_rounds and 0 <= w_trial < n_trials and w_buf in (0, 1):
            slot_offset = 0 if w_buf == 0 else (1 + w_slot)
            calc_exp = harness.write_tag_value(w_round, peer, w_trial, slot_offset, slots_per_trial)
            calc_init = harness.init_tag_value(w_round, peer, slot_offset)
            calc_prev = calc_init if w_trial == 0 else (calc_exp - slots_per_trial)
            if w_exp != calc_exp:
                errors.append(f"{prefix}: witness expected_value={w_exp} != calculated {calc_exp}")
            if w_exp_prev != calc_prev:
                errors.append(f"{prefix}: witness expected_prev_value={w_exp_prev} != calculated {calc_prev}")
            if w_obs == w_exp:
                errors.append(f"{prefix}: witness observed_value equals expected_value ({w_obs})")
            if w_prior_trial == -1:
                if w_obs != calc_init:
                    errors.append(
                        f"{prefix}: witness prior_trial=-1 requires observed_value==init ({calc_init}), got {w_obs}"
                    )
            elif w_prior_trial >= 0:
                if w_prior_trial >= w_trial:
                    errors.append(
                        f"{prefix}: witness prior_trial={w_prior_trial} must be < trial_idx={w_trial}"
                    )
                else:
                    calc_prior = harness.write_tag_value(
                        w_round, peer, w_prior_trial, slot_offset, slots_per_trial
                    )
                    if w_obs != calc_prior:
                        errors.append(
                            f"{prefix}: witness observed_value={w_obs} != prior trial value {calc_prior}"
                        )
            elif w_prior_trial == -2:
                if other_mismatch == 0:
                    errors.append(f"{prefix}: witness prior_trial=-2 despite other_mismatch_count=0")
            else:
                errors.append(f"{prefix}: invalid witness prior_trial={w_prior_trial}")

    return errors


def judge_bundle(batch_dir, bundle_dir, request_commit=None):
    """Judge a complete `deepep-k23-barrier-exit-acquire-001` result bundle. Returns report dict."""
    batch, manifest, env_info = validate_and_load_bundle(batch_dir, bundle_dir, request_commit)
    bundle_dir = Path(bundle_dir)
    test_reports = []

    for test in batch["tests"]:
        tid = test["id"]
        launch = test["launch"]
        role = launch["role"]
        family = launch["family"]
        status = manifest["tests"][tid]
        meta, loaded = _validate_test_meta(test, bundle_dir / tid, status)

        if status != "ok":
            test_reports.append({
                "id": tid,
                "variant": launch["variant"],
                "family": family,
                "role": role,
                "prediction": launch["prediction"],
                "source_ref": launch["source_ref"],
                "gpu_status": status,
                "verdict": "unavailable",
                "detail": "skipped_env" if status == "skipped_env" else "non_ok_status",
                "ok": False,
                "stale_observed": False,
                "control_anomaly": False,
                "a8_failures": [],
                "errors": [f"{tid}: GPU status is {status!r} != 'ok'"],
                "totals": {},
                "statistical_bounds": compute_zero_stale_bounds(0, 0, 0),
                "first_witnesses": [],
            })
            continue

        a8_errors = a8_link_failures(batch, test, meta)
        protocol_errors = []
        tot_trials = 0
        tot_cells = 0
        tot_stale_trials = 0
        tot_stale_cells = 0
        tot_stale_prior = 0
        tot_stale_init = 0
        tot_stale_prev_trial = 0
        tot_other_mismatch = 0
        tot_self_mismatch = 0
        tot_aux_mismatch = 0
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
                tot_stale_prior += stats[4]
                tot_stale_init += stats[5]
                tot_stale_prev_trial += stats[6]
                tot_other_mismatch += stats[7]
                tot_self_mismatch += stats[8]
                tot_aux_mismatch += stats[9]
                if stats[3] > 0:
                    first_witnesses.append({
                        "repeat": rep_idx,
                        "reader_rank": rank,
                        "writer_rank": 1 - rank,
                        "round_idx": witness[0],
                        "trial_idx": witness[1],
                        "buffer_kind": "per_rank_buffer" if witness[2] == 0 else "per_expert_buffer",
                        "slot_idx": witness[3],
                        "expected_value": witness[4],
                        "observed_value": witness[5],
                        "prior_trial": witness[6],
                        "expected_prev_value": witness[7],
                    })

        control_anomaly = False
        stale_observed = False
        if a8_errors:
            verdict = "unavailable"
            detail = "a8_failure"
            ok = False
            protocol_errors = list(a8_errors) + protocol_errors
        elif (
            protocol_errors
            or tot_other_mismatch > 0
            or tot_self_mismatch > 0
            or tot_aux_mismatch > 0
        ):
            verdict = "unavailable"
            detail = "protocol_error"
            ok = False
        elif tot_stale_prior == 0:
            verdict = "observed_consistent"
            detail = "no_stale_reads"
            ok = True
        elif role == "strong_control":
            verdict = "unavailable"
            detail = "control_anomaly"
            control_anomaly = True
            ok = False
            protocol_errors.append(
                f"{tid}: strong_control observed {tot_stale_prior} stale prior-value cell(s) "
                "despite T.fence_sys() + T.sync_threads() after DD:70 T.barrier_blocks "
                "(invalidates paired comparison)"
            )
        else:
            verdict = "observed_inconsistent"
            stale_observed = True
            if role == "negative_control":
                detail = "sensitivity_triggered"
                ok = True
            else:
                detail = "candidate_stale_observed"
                ok = False

        bidir_steps = tot_trials // test["ranks"]
        bounds = compute_zero_stale_bounds(tot_trials, bidir_steps, tot_stale_trials)
        platform = meta.get("platform", {})
        test_reports.append({
            "id": tid,
            "variant": launch["variant"],
            "family": family,
            "role": role,
            "prediction": launch["prediction"],
            "source_ref": launch["source_ref"],
            "gpu_status": status,
            "repeats": test["repeats"],
            "verdict": verdict,
            "detail": detail,
            "ok": ok,
            "stale_observed": stale_observed,
            "control_anomaly": control_anomaly,
            "a8_failures": a8_errors,
            "errors": protocol_errors,
            "totals": {
                "directed_trials_checked": tot_trials,
                "bidirectional_steps_checked": bidir_steps,
                "peer_cells_checked": tot_cells,
                "stale_trials": tot_stale_trials,
                "stale_cells": tot_stale_cells,
                "stale_prior_cells": tot_stale_prior,
                "stale_init_cells": tot_stale_init,
                "stale_prev_trial_cells": tot_stale_prev_trial,
                "other_mismatch_cells": tot_other_mismatch,
                "self_mismatch_cells": tot_self_mismatch,
                "aux_mismatch_cells": tot_aux_mismatch,
            },
            "statistical_bounds": bounds,
            "first_witnesses": first_witnesses,
            "platform": {
                "devices": platform.get("devices"),
                "nvlink": platform.get("nvlink"),
                "cudaDevP2PAttrNativeAtomicSupported": platform.get("cudaDevP2PAttrNativeAtomicSupported"),
            },
        })

    by_id = {entry["id"]: entry for entry in test_reports}

    cand_id = "k23_dd70/plain_exit"
    ctrl_id = "k23_dd70/acquire_exit_control"
    cand = by_id.get(cand_id)
    ctrl = by_id.get(ctrl_id)
    if cand is None or ctrl is None:
        pair_verdict = "unavailable"
        pair_note = "k23_dd70: missing candidate or control entry"
    elif ctrl["verdict"] != "observed_consistent":
        pair_verdict = "unavailable"
        pair_note = (
            f"k23_dd70: acquire-exit control {ctrl_id} reported {ctrl['verdict']!r} "
            f"({ctrl['detail']}); paired comparison is unavailable."
        )
    elif cand["verdict"] == "unavailable":
        pair_verdict = "unavailable"
        pair_note = f"k23_dd70: plain-exit test {cand_id} reported 'unavailable' ({cand['detail']})."
    elif cand["verdict"] == "observed_inconsistent":
        pair_verdict = "observed_inconsistent"
        pair_note = (
            f"k23_dd70: plain-exit test {cand_id} observed "
            f"{cand['totals']['stale_prior_cells']} stale prior-value cell(s) across "
            f"{cand['totals']['stale_trials']} directed trial(s) in K23 3-CTA geometry "
            f"while paired control {ctrl_id} observed 0 stale reads. {CLASSIFICATION_BOUNDARY}"
        )
    else:
        pair_verdict = "observed_consistent"
        ub_dir = cand["statistical_bounds"]["rule_of_three_95_upper_bound_per_directed_trial"]
        ub_step = cand["statistical_bounds"]["rule_of_three_95_upper_bound_per_k23_step"]
        pair_note = (
            f"k23_dd70: both {cand_id} and {ctrl_id} observed 0 stale reads across "
            f"{cand['totals']['directed_trials_checked']} directed peer handoffs "
            f"({cand['totals']['bidirectional_steps_checked']} bidirectional K23 steps; "
            f"rule-of-three 95% upper bound {ub_dir:.3e} per directed handoff, "
            f"{ub_step:.3e} per K23 step). {CLASSIFICATION_BOUNDARY}"
        )

    pairs = {
        "k23_dd70": {
            "candidate_id": cand_id,
            "control_id": ctrl_id,
            "verdict": pair_verdict,
            "statistical_bounds": cand["statistical_bounds"] if cand is not None else compute_zero_stale_bounds(0, 0, 0),
            "note": pair_note,
        }
    }

    neg_control_id = "k23_dd70/sync_blocks_control"
    neg_entry = by_id.get(neg_control_id)
    neg_verdict = neg_entry["verdict"] if neg_entry is not None else "unavailable"
    neg_stale_prior = (
        neg_entry["totals"].get("stale_prior_cells", 0)
        if neg_entry is not None and isinstance(neg_entry.get("totals"), dict)
        else 0
    )
    sensitivity_demonstrated = neg_verdict == "observed_inconsistent"
    if sensitivity_demonstrated:
        sensitivity_note = (
            f"Negative control {neg_control_id} (3 CTAs, no helper CTAs) observed "
            f"{neg_stale_prior} stale prior-value cell(s) ('observed_inconsistent'), "
            "showing this K23-shaped harness can detect stale reads on this platform "
            "(note: T.sync_blocks also removes the writer's entry release)."
        )
    elif neg_verdict == "observed_consistent":
        sensitivity_note = (
            f"Negative control {neg_control_id} reported 'observed_consistent' (0 stale reads): "
            "stale-read sensitivity in 3-CTA geometry was not triggered on this platform."
        )
    else:
        sensitivity_note = (
            f"Negative control {neg_control_id} reported 'unavailable'; "
            "stale-read sensitivity is not established on this platform."
        )

    all_controls_consistent = all(
        e["verdict"] == "observed_consistent" for e in test_reports if e["role"] == "strong_control"
    )
    any_unavailable = any(e["verdict"] == "unavailable" for e in test_reports)
    any_candidate_reproduced = any(p["verdict"] == "observed_inconsistent" for p in pairs.values())

    if not all_controls_consistent or any_unavailable:
        batch_verdict = "unavailable"
        overall_ok = False
    elif any_candidate_reproduced:
        batch_verdict = "observed_inconsistent"
        overall_ok = False
    else:
        batch_verdict = "observed_consistent"
        overall_ok = True

    return {
        "batch_id": BATCH_ID,
        "request_commit": manifest.get("request_commit"),
        "tilescale_commit": harness.TILESCALE_COMMIT,
        "sync_h_sha256": harness.SYNC_H_SHA256,
        "batch_verdict": batch_verdict,
        "ok": overall_ok,
        "candidate_reproduced": batch_verdict == "observed_inconsistent",
        "classification_boundary": CLASSIFICATION_BOUNDARY,
        "interpretation_boundary": INTERPRETATION_BOUNDARY,
        "pairs": pairs,
        "sensitivity": {
            "negative_control_id": neg_control_id,
            "negative_control_verdict": neg_verdict,
            "negative_control_stale_prior_cells": neg_stale_prior,
            "sensitivity_demonstrated": sensitivity_demonstrated,
            "note": sensitivity_note,
        },
        "env": {k: env_info.get(k) for k in ("gpus", "driver", "cuda", "python", "versions")},
        "tests": test_reports,
    }


def render_markdown(report):
    sens = report["sensitivity"]
    lines = [
        f"Batch `{report['batch_id']}` (request commit `{report['request_commit']}`, "
        f"TileScale `{report['tilescale_commit']}`)",
        f"Batch verdict: `{report['batch_verdict']}`",
        "",
        f"> {report['interpretation_boundary']}",
        "",
        "Paired K23 `DD:70` plain-exit vs. acquire-exit control summary:",
    ]
    for family, pair in report["pairs"].items():
        lines.append(f"- `{family}`: `{pair['verdict']}` — {pair['note']}")
    lines.extend([
        f"- Negative control `{sens['negative_control_id']}`: `{sens['negative_control_verdict']}` "
        f"(stale_prior={sens['negative_control_stale_prior_cells']}; "
        f"sensitivity_demonstrated={'yes' if sens['sensitivity_demonstrated'] else 'no'})",
        f"- Sensitivity note: {sens['note']}",
        "",
        "| Test | Role | Verdict | Detail | Directed trials | K23 steps | Stale trials | Stale prior (init / prev) | Other / Self / Aux | 95% UB (3/N directed) | OK |",
        "| --- | --- | --- | --- | ---: | ---: | ---: | --- | --- | ---: | --- |",
    ])
    for entry in report["tests"]:
        t = entry["totals"]
        b = entry["statistical_bounds"]
        ub_dir = b.get("rule_of_three_95_upper_bound_per_directed_trial")
        ub_str = f"{ub_dir:.3e}" if ub_dir is not None else "n/a"
        lines.append(
            f"| `{entry['id']}` | `{entry['role']}` | `{entry['verdict']}` | `{entry['detail']}` | "
            f"{t.get('directed_trials_checked', 0)} | {t.get('bidirectional_steps_checked', 0)} | "
            f"{t.get('stale_trials', 0)} | "
            f"{t.get('stale_prior_cells', 0)} ({t.get('stale_init_cells', 0)} / {t.get('stale_prev_trial_cells', 0)}) | "
            f"{t.get('other_mismatch_cells', 0)} / {t.get('self_mismatch_cells', 0)} / {t.get('aux_mismatch_cells', 0)} | "
            f"{ub_str} | {'yes' if entry['ok'] else 'no'} |"
        )
        for w in entry["first_witnesses"]:
            lines.append(
                f"  - witness (repeat {w['repeat']}, {w['writer_rank']}->{w['reader_rank']}, "
                f"round {w['round_idx']}, trial {w['trial_idx']}, {w['buffer_kind']}[{w['slot_idx']}], "
                f"prior_trial={w['prior_trial']}): expected={w['expected_value']} "
                f"observed={w['observed_value']} expected_prev={w['expected_prev_value']}"
            )
        for err in entry["errors"]:
            lines.append(f"  - error: {err}")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "bundle",
        nargs="?",
        type=Path,
        help="Path to the completed protocol-1 GPU result bundle directory",
    )
    parser.add_argument(
        "--batch",
        type=Path,
        default=HERE,
        help="Path to the batch request directory (default: directory containing judge.py)",
    )
    parser.add_argument(
        "--request-commit",
        default=None,
        help="Optional 40-hex commit SHA expected in manifest.json.request_commit",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit the full machine-readable judgement report as JSON",
    )
    parser.add_argument(
        "--write-batch",
        action="store_true",
        help="Write canonical batch.json into --batch and exit 0",
    )
    args = parser.parse_args(argv)

    if args.write_batch:
        target = args.batch / "batch.json"
        target.write_text(json.dumps(build_batch_spec(), indent=2) + "\n")
        print(f"wrote {target}")
        return 0

    if args.bundle is None:
        parser.error("the following arguments are required: bundle (unless --write-batch is set)")

    try:
        report = judge_bundle(args.batch, args.bundle, request_commit=args.request_commit)
    except BundleError as err:
        print(f"judge: BundleError: {err}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print(render_markdown(report))

    return 0 if report["batch_verdict"] == "observed_consistent" else 1


if __name__ == "__main__":
    raise SystemExit(main())
