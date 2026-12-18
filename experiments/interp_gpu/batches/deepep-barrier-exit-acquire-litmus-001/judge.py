#!/usr/bin/env python3
"""Deterministic offline judge and manifest generator for `deepep-barrier-exit-acquire-litmus-001` (Issue #2132).

Evaluates a completed protocol-1 GPU result bundle for the DeepEP
`T.barrier_blocks` exit-acquire litmus batch (K23/K24 candidate, owner list 46
item 5), enforcing DL-03 platform metadata and A8 P2P native-atomic support,
and emitting neutral protocol-1 verdicts in
`{observed_consistent, observed_inconsistent, unavailable}`:

- `observed_consistent`: 0 stale initial-sentinel observations and 0 protocol,
  anchor, warmup, or A8 errors across all repeats, rounds, trials, and cells.
  Empirical observation only: 0 stale reads on the plain-exit variants cannot
  prove hardware ordering and leaves the missing acquire at `barrier_blocks`
  exit as an unconfirmed candidate finding (K22-K28 stay stated boundaries).
- `observed_inconsistent`: > 0 stale initial-sentinel observations
  (`stale_init_sentinel_cells > 0` with `other_mismatch_cells == 0`,
  `warmup_mismatch_cells == 0`, `anchor_mismatch_cells == 0`, and no A8 or
  protocol errors) on a `candidate_under_test` plain-exit variant (while its
  paired `strong_control` is `observed_consistent`) or on the
  `negative_control` (`sync_blocks`). Records exact trial counts, cell counts,
  and first-witness values.
- `unavailable`: any non-`ok` GPU status (`skipped_env`, `compile_error`,
  `runtime_error`, `timeout`, `input_mismatch`), any A8 link failure
  (`cudaDevP2PAttrNativeAtomicSupported != True`), any protocol/invariant
  violation (`other_mismatch_cells > 0`, `warmup_mismatch_cells > 0`,
  `anchor_mismatch_cells > 0`, count/config/topology/witness error), or a
  strong-control anomaly (`stale_init_sentinel_cells > 0` on an
  `acquire_exit_control` variant, which invalidates comparisons for its paired
  plain-exit variant).

Usage:
    PYTHONPATH=scripts python3 experiments/interp_gpu/batches/deepep-barrier-exit-acquire-litmus-001/judge.py \\
        <bundle-dir> [--batch <batch-dir>] [--request-commit <40-hex>] [--json]

    PYTHONPATH=scripts python3 experiments/interp_gpu/batches/deepep-barrier-exit-acquire-litmus-001/judge.py \\
        --write-batch

Exit codes:
    0  bundle, DL-03, and A8 checks pass; all strong controls are
       `observed_consistent`; and no candidate plain-exit test observed stale
       reads (`batch_verdict == "observed_consistent"`)
    1  `batch_verdict == "observed_inconsistent"` (candidate reproduction while
       controls are consistent) or `batch_verdict == "unavailable"` (control
       anomaly, protocol error, A8 failure, or non-ok GPU status)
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

BATCH_ID = "deepep-barrier-exit-acquire-litmus-001"
ENTRY = "experiments/interp_gpu/batches/deepep-barrier-exit-acquire-litmus-001/harness.py::run"
HEX40 = re.compile(r"^[0-9a-f]{40}$")
HEX64 = re.compile(r"^[0-9a-f]{64}$")
REQUIRED_VERSIONS = ("torch", "tilelang")
REQUIRED_MACHINE_FIELDS = ("python", "cuda", "driver")
VALID_VERDICTS = ("observed_consistent", "observed_inconsistent", "unavailable")

INTERPRETATION_BOUNDARY = (
    "Empirical protocol-1 GPU litmus observations only (Issue #2132, owner list "
    "46 item 5). Zero stale observations ('observed_consistent') on the "
    "plain-exit variants cannot prove hardware ordering and leaves the missing "
    "acquire at DeepEP T.barrier_blocks exit as a candidate finding rather than "
    "a confirmed finding (K22-K28 remain stated boundaries). Non-zero stale "
    "initial-sentinel reads ('observed_inconsistent') on a plain-exit variant "
    "while its paired acquire-exit control reports 'observed_consistent' (0 "
    "stale reads) reproduces the LIT-b11 weak outcome on the recorded GPU, "
    "driver, and pinned TileScale 9ba8a605 template. Any stale read on an "
    "acquire-exit strong control, any non-initial-sentinel payload mismatch, "
    "any warmup/anchor mismatch, or any A8/DL-03/GPU execution failure is "
    "reported as 'unavailable' and invalidates comparison. No ledger rows are "
    "changed by this batch. Scope: every test hands data over inside one kernel "
    "launch, as at K23 DD:70 (the LIT-b11 shape). The cross-kernel handoffs K23 "
    "DD:99 → K25 and K24 DD:208 → K26 are not exercised: a kernel boundary lies "
    "between their barrier exit and the later accesses. A reproduction here "
    "confirms the missing exit acquire for the in-kernel handoff of K23 DD:70 "
    "only. The DD:99 and DD:208 handoffs, and with them K24, stay candidate "
    "findings whatever this batch observes."
)

TEST_CATALOG = (
    {
        "id": "lit_b11_direct/plain_exit",
        "variant": "direct_plain_exit",
        "family": "lit_b11_direct",
        "role": "candidate_under_test",
        "paired_control": "lit_b11_direct/acquire_exit_control",
        "prediction": "observed_inconsistent_possible_or_observed_consistent",
        "source_ref": "tests/dist_litmus/b11_barrier_blocks_then_load.py; dispatch.py:66-75,99,208; sync.h:156-185",
    },
    {
        "id": "lit_b11_direct/acquire_exit_control",
        "variant": "direct_acquire_exit_control",
        "family": "lit_b11_direct",
        "role": "strong_control",
        "paired_control": None,
        "prediction": "observed_consistent",
        "source_ref": "sync.h:156-185 + T.fence_sys() + T.sync_threads()",
    },
    {
        "id": "lit_b11_l1_stress/plain_exit",
        "variant": "l1_stress_plain_exit",
        "family": "lit_b11_l1_stress",
        "role": "candidate_under_test",
        "paired_control": "lit_b11_l1_stress/acquire_exit_control",
        "prediction": "observed_inconsistent_possible_or_observed_consistent",
        "source_ref": "sync.h:156-185 + co-resident non-racing sector-anchor L1 warming",
    },
    {
        "id": "lit_b11_l1_stress/acquire_exit_control",
        "variant": "l1_stress_acquire_exit_control",
        "family": "lit_b11_l1_stress",
        "role": "strong_control",
        "paired_control": None,
        "prediction": "observed_consistent",
        "source_ref": "sync.h:156-185 + T.fence_sys() + T.sync_threads() + co-resident non-racing sector-anchor L1 warming",
    },
    {
        "id": "lit_b11_l1_stress/sync_blocks_control",
        "variant": "l1_stress_sync_blocks_control",
        "family": "lit_b11_l1_stress",
        "role": "negative_control",
        "paired_control": "lit_b11_l1_stress/acquire_exit_control",
        "prediction": "observed_inconsistent_expected_sensitivity_check",
        "source_ref": "sync.h:156-185 tl::barrier_blocks<false> (T.sync_blocks sensitivity control)",
    },
)

DEFAULT_THREADS = 128
DEFAULT_N_SECTORS = 32
DEFAULT_SECTOR_WORDS = 8
DEFAULT_N_TRIALS = 4096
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
        {"name": "config", "dtype": "int32", "shape": [11], "sentinel": "0x80000000"},
        {"name": "stats", "dtype": "int64", "shape": [8], "sentinel": "0x7fffffffffffffff"},
        {"name": "first_witness", "dtype": "int64", "shape": [7], "sentinel": "0x7fffffffffffffff"},
    ]


def build_batch_spec():
    """Construct the canonical protocol-1 `deepep-barrier-exit-acquire-litmus-001` request dictionary."""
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
                "n_sectors": DEFAULT_N_SECTORS,
                "sector_words": DEFAULT_SECTOR_WORDS,
                "n_trials": DEFAULT_N_TRIALS,
                "n_rounds": DEFAULT_N_ROUNDS,
                "writer_delay_step": spec["writer_delay_step"],
                "use_barrier_blocks": spec["use_barrier_blocks"],
                "exit_acquire_fence": spec["exit_acquire_fence"],
                "enable_l1_stress": spec["enable_l1_stress"],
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
            "Issue #2132 (owner list 46 item 5): protocol-1 GPU litmus batch testing the candidate finding on DeepEP T.barrier_blocks exit acquire (LIT-b11; in-kernel handoff of K23 DD:70 only; the cross-kernel handoffs K23 DD:99 and K24 DD:208 are not exercised).",
            f"Pinned TileScale commit: {harness.TILESCALE_COMMIT} (env=tilescale-deepep, launcher=tilescale-deepep, src/tl_templates/cuda/sync.h SHA-256={harness.SYNC_H_SHA256}, ldst.h SHA-256={harness.LDST_H_SHA256}, intranode/dispatch.py SHA-256={harness.DISPATCH_PY_SHA256}).",
            "Run on one idle NVLink pair of two H800 (sm_90) GPUs (nodes=1, gpus=2) with 3 fresh 2-rank repeats per test case. Each repeat executes 4 alternating-direction rounds (0->1 and 1->0) x 4096 fresh non-reused trials x 32 32-byte L1 sectors (7 payload words + 1 read-only anchor word per sector) = 16384 handoff trials per repeat (49152 trials, 11010048 payload cell observations across 3 repeats).",
            "Pre-run prediction (committed before GPU execution): (1) lit_b11_direct/plain_exit and lit_b11_l1_stress/plain_exit use pinned T.barrier_blocks with plain exit (no exit acquire fence): stale initial-sentinel reads are possible -> observed_inconsistent if stale_init > 0 while paired acquire_exit_control has 0 stale reads (reproduces candidate), or observed_consistent if stale_init == 0 (leaves candidate unconfirmed). (2) lit_b11_direct/acquire_exit_control and lit_b11_l1_stress/acquire_exit_control insert T.fence_sys() + T.sync_threads() immediately after T.barrier_blocks: predicted 0 stale reads (observed_consistent); any stale read is reported as unavailable (control_anomaly) and invalidates paired comparison. (3) lit_b11_l1_stress/sync_blocks_control replaces T.barrier_blocks with T.sync_blocks (tl::barrier_blocks<false>, no entry or exit fence) as a sensitivity control where stale reads (observed_inconsistent) are expected.",
            "GPU runner command: PYTHONPATH=scripts python -m gpurun run experiments/interp_gpu/batches/deepep-barrier-exit-acquire-litmus-001 --out <work>/results/deepep-barrier-exit-acquire-litmus-001",
            "Offline judge commands: PYTHONPATH=scripts python3 -m gpurun check-platform experiments/interp_gpu/batches/deepep-barrier-exit-acquire-litmus-001 <bundle-dir> && PYTHONPATH=scripts python3 experiments/interp_gpu/batches/deepep-barrier-exit-acquire-litmus-001/judge.py <bundle-dir> --request-commit <40-hex>",
            "CPU self-test command: python3 -B -m unittest discover -s experiments/interp_gpu/batches/deepep-barrier-exit-acquire-litmus-001 -p 'test_*.py' -v",
            "Neutral claim boundary: empirical GPU observations only; no ledger row changes until the result is judged.",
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
        launch["enable_l1_stress"],
    )
    return [
        int(rank),
        int(ranks),
        int(spec["code"]),
        int(launch["num_ctas"]),
        int(launch["threads"]),
        int(launch["n_sectors"]),
        int(launch["sector_words"]),
        int(launch["n_trials"]),
        int(launch["n_rounds"]),
        int(launch["writer_delay_step"]),
        int(flags),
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

    if len(stats) != 8:
        errors.append(f"{prefix}: expected 8 stats entries, got {len(stats)}")
        return errors
    if len(witness) != 7:
        errors.append(f"{prefix}: expected 7 first_witness entries, got {len(witness)}")
        return errors

    n_trials = int(launch["n_trials"])
    n_rounds = int(launch["n_rounds"])
    n_sectors = int(launch["n_sectors"])
    sector_words = int(launch["sector_words"])
    total_words = n_sectors * sector_words
    payload_words_per_trial = n_sectors * (sector_words - 1)
    exp_trials = (n_rounds // 2) * n_trials
    exp_cells = exp_trials * payload_words_per_trial

    (
        trials_checked,
        cells_checked,
        stale_trials,
        stale_cells,
        stale_init,
        other_mismatch,
        warmup_mismatch,
        anchor_mismatch,
    ) = stats

    if trials_checked != exp_trials:
        errors.append(f"{prefix}: total_trials_checked {trials_checked} != expected {exp_trials}")
    if cells_checked != exp_cells:
        errors.append(f"{prefix}: total_payload_cells_checked {cells_checked} != expected {exp_cells}")
    if warmup_mismatch != 0:
        errors.append(f"{prefix}: warmup_mismatch_count={warmup_mismatch} != 0")
    if anchor_mismatch != 0:
        errors.append(f"{prefix}: anchor_mismatch_count={anchor_mismatch} != 0")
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
            "(unexpected non-initial-sentinel payload value; protocol error, not stale read)"
        )
    if (stale_cells == 0) != (stale_trials == 0):
        errors.append(f"{prefix}: inconsistent stale_trials={stale_trials} vs stale_cells={stale_cells}")

    if stale_cells == 0:
        if witness != [-1, -1, -1, -1, -1, -1, -1]:
            errors.append(f"{prefix}: expected all -1 first_witness when stale_cells == 0, got {witness}")
    else:
        w_round, w_trial, w_word, w_sector, w_exp, w_obs, w_init = witness
        if not (0 <= w_round < n_rounds) or (w_round % 2) == rank:
            errors.append(f"{prefix}: invalid witness round_idx={w_round} for reader rank {rank}")
        if not (0 <= w_trial < n_trials):
            errors.append(f"{prefix}: invalid witness trial_idx={w_trial}")
        if not (0 <= w_word < total_words) or (w_word % sector_words) == 0:
            errors.append(f"{prefix}: invalid payload witness word_idx={w_word}")
        elif w_sector != w_word // sector_words:
            errors.append(f"{prefix}: witness sector_idx={w_sector} != {w_word // sector_words}")
        if 0 <= w_round < n_rounds and 0 <= w_trial < n_trials and 0 <= w_word < total_words:
            flat_offset = w_trial * total_words + w_word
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
    """Judge a complete `deepep-barrier-exit-acquire-litmus-001` result bundle. Returns report dict."""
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
                "first_witnesses": [],
            })
            continue

        a8_errors = a8_link_failures(batch, test, meta)
        protocol_errors = []
        tot_trials = 0
        tot_cells = 0
        tot_stale_trials = 0
        tot_stale_cells = 0
        tot_stale_init = 0
        tot_other_mismatch = 0
        tot_warmup_mismatch = 0
        tot_anchor_mismatch = 0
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
                tot_anchor_mismatch += stats[7]
                if stats[3] > 0:
                    first_witnesses.append({
                        "repeat": rep_idx,
                        "reader_rank": rank,
                        "writer_rank": 1 - rank,
                        "round_idx": witness[0],
                        "trial_idx": witness[1],
                        "word_idx": witness[2],
                        "sector_idx": witness[3],
                        "expected_value": witness[4],
                        "observed_value": witness[5],
                        "initial_sentinel": witness[6],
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
            or tot_warmup_mismatch > 0
            or tot_anchor_mismatch > 0
        ):
            verdict = "unavailable"
            detail = "protocol_error"
            ok = False
        elif tot_stale_init == 0:
            verdict = "observed_consistent"
            detail = "no_stale_reads"
            ok = True
        elif role == "strong_control":
            verdict = "unavailable"
            detail = "control_anomaly"
            control_anomaly = True
            ok = False
            protocol_errors.append(
                f"{tid}: strong_control observed {tot_stale_init} stale initial-sentinel cell(s) "
                "despite T.fence_sys() after T.barrier_blocks (invalidates paired comparison)"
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
                "trials_checked": tot_trials,
                "payload_cells_checked": tot_cells,
                "stale_trials": tot_stale_trials,
                "stale_cells": tot_stale_cells,
                "stale_init_sentinel_cells": tot_stale_init,
                "other_mismatch_cells": tot_other_mismatch,
                "warmup_mismatch_cells": tot_warmup_mismatch,
                "anchor_mismatch_cells": tot_anchor_mismatch,
            },
            "first_witnesses": first_witnesses,
            "platform": {
                "devices": platform.get("devices"),
                "nvlink": platform.get("nvlink"),
                "cudaDevP2PAttrNativeAtomicSupported": platform.get("cudaDevP2PAttrNativeAtomicSupported"),
            },
        })

    by_id = {entry["id"]: entry for entry in test_reports}

    pairs = {}
    for family in ("lit_b11_direct", "lit_b11_l1_stress"):
        cand_id = f"{family}/plain_exit"
        ctrl_id = f"{family}/acquire_exit_control"
        cand = by_id.get(cand_id)
        ctrl = by_id.get(ctrl_id)
        if cand is None or ctrl is None:
            pair_verdict = "unavailable"
            pair_note = f"{family}: missing candidate or control entry"
        elif ctrl["verdict"] != "observed_consistent":
            pair_verdict = "unavailable"
            pair_note = (
                f"{family}: acquire-exit control {ctrl_id} reported {ctrl['verdict']!r} "
                f"({ctrl['detail']}); paired comparison is unavailable."
            )
        elif cand["verdict"] == "unavailable":
            pair_verdict = "unavailable"
            pair_note = f"{family}: plain-exit test {cand_id} reported 'unavailable' ({cand['detail']})."
        elif cand["verdict"] == "observed_inconsistent":
            pair_verdict = "observed_inconsistent"
            pair_note = (
                f"{family}: plain-exit test {cand_id} observed "
                f"{cand['totals']['stale_init_sentinel_cells']} stale initial-sentinel cell(s) "
                f"across {cand['totals']['stale_trials']} trial(s) while paired control {ctrl_id} "
                "observed 0 stale reads."
            )
        else:
            pair_verdict = "observed_consistent"
            pair_note = (
                f"{family}: both {cand_id} and {ctrl_id} observed 0 stale reads "
                "(no reproduction in this family)."
            )
        pairs[family] = {
            "candidate_id": cand_id,
            "control_id": ctrl_id,
            "verdict": pair_verdict,
            "note": pair_note,
        }

    neg_control_id = "lit_b11_l1_stress/sync_blocks_control"
    neg_entry = by_id.get(neg_control_id)
    neg_verdict = neg_entry["verdict"] if neg_entry is not None else "unavailable"
    neg_stale_init = (
        neg_entry["totals"].get("stale_init_sentinel_cells", 0)
        if neg_entry is not None and isinstance(neg_entry.get("totals"), dict)
        else 0
    )
    sensitivity_demonstrated = neg_verdict == "observed_inconsistent"
    if sensitivity_demonstrated:
        sensitivity_note = (
            f"Negative control {neg_control_id} observed {neg_stale_init} stale initial-sentinel "
            "cell(s) ('observed_inconsistent'), showing this batch can observe stale reads on this platform."
        )
    elif neg_verdict == "observed_consistent":
        sensitivity_note = (
            f"Negative control {neg_control_id} reported 'observed_consistent' (0 stale reads): "
            "this batch has not demonstrated stale-read sensitivity on this platform."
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
        "interpretation_boundary": INTERPRETATION_BOUNDARY,
        "pairs": pairs,
        "sensitivity": {
            "negative_control_id": neg_control_id,
            "negative_control_verdict": neg_verdict,
            "negative_control_stale_init_sentinel_cells": neg_stale_init,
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
        "Paired plain-exit vs. acquire-exit control summary:",
    ]
    for family, pair in report["pairs"].items():
        lines.append(f"- `{family}`: `{pair['verdict']}` — {pair['note']}")
    lines.extend([
        f"- Negative control `{sens['negative_control_id']}`: `{sens['negative_control_verdict']}` "
        f"(stale_init={sens['negative_control_stale_init_sentinel_cells']}; "
        f"sensitivity_demonstrated={'yes' if sens['sensitivity_demonstrated'] else 'no'})",
        f"- Sensitivity note: {sens['note']}",
        "",
        "| Test | Role | Verdict | Detail | Trials | Stale trials | Stale init | Other | Warmup | Anchor | OK |",
        "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ])
    for entry in report["tests"]:
        t = entry["totals"]
        lines.append(
            f"| `{entry['id']}` | `{entry['role']}` | `{entry['verdict']}` | `{entry['detail']}` | "
            f"{t.get('trials_checked', 0)} | {t.get('stale_trials', 0)} | "
            f"{t.get('stale_init_sentinel_cells', 0)} | {t.get('other_mismatch_cells', 0)} | "
            f"{t.get('warmup_mismatch_cells', 0)} | {t.get('anchor_mismatch_cells', 0)} | "
            f"{'yes' if entry['ok'] else 'no'} |"
        )
        for w in entry["first_witnesses"]:
            lines.append(
                f"  - witness (repeat {w['repeat']}, {w['writer_rank']}->{w['reader_rank']}, "
                f"round {w['round_idx']}, trial {w['trial_idx']}, word {w['word_idx']}, "
                f"sector {w['sector_idx']}): expected={w['expected_value']} "
                f"observed={w['observed_value']} init_sentinel={w['initial_sentinel']}"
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
        help="path to results/deepep-barrier-exit-acquire-litmus-001 bundle",
    )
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
