"""Offline histogram and verdict judge for S8.3 TileLang & TileScale GPU litmus bundles (Refs #281).

Follows the #2289 (`scripts/interp/litmus_check.py`) Protocol-1 litmus judging contract:
- Reads every allowed outcome set, mark, classification, and A8 requirement directly
  from the SHA-256-pinned S8.3 table (`documents/dist/LitmusTileLang.md` +
  `tests/lean/dist/LitmusTileLang.lean`); zero allowed sets are hand-copied.
- Validates the complete Protocol-1 bundle envelope (`DONE`, no `TIMEOUT`, commit SHA,
  `env.json`, `gpurun.platform_facts.require_platform`, A8 P-ATOM + NVLink checks on
  A8-citing rows, tensor SHA-256 integrity, histogram-vs-runs integrity, and sentinels).
- For every DRF row: checks `observed ⊆ allowed`. Any value outside `allowed` is
  classified as `model_finding` (CLI exit 1) for model review.
- For every UB / racing row: records full observed outcome histogram with verdict
  `race, observations only` (no hardware conformance failure).
- Exit codes: `0` = all DRF rows pass (zero model findings), `1` = at least one
  `model_finding` observed on a DRF row, `2` = invalid/incomplete/tampered evidence.
"""
import argparse
from collections import Counter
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

from gpurun import env as gpurun_env, platform_facts, run as gpurun_run  # noqa: E402
from interp import tensorfile  # noqa: E402

from . import harness, table  # noqa: E402

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")
SENTINEL_I32_VALUE = harness.SENTINEL_I32_VALUE


def require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def _read_json(path: Path) -> dict:
    if not path.is_file():
        raise ValueError(f"missing JSON file: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _unpack_i32_tensor(path: Path, expected_sha256: str, expected_shape: tuple[int, ...]) -> tuple[int, ...]:
    require(bool(_SHA256_RE.fullmatch(expected_sha256)), f"invalid tensor sha256 {expected_sha256!r}")
    tensor = tensorfile.read(path, expected_sha256)
    require(
        tensor.dtype == "int32" and tensor.shape == expected_shape,
        f"{path.name}: expected int32{expected_shape}, got {tensor.dtype}{tensor.shape}",
    )
    count = 1
    for dim in expected_shape:
        count *= dim
    return struct.unpack(f"<{count}i", tensor.data)


def _format_outcome(outcome: tuple[int, ...]) -> str:
    if len(outcome) == 1:
        return str(outcome[0])
    return "[" + ", ".join(str(v) for v in outcome) + "]"


def _format_allowed(allowed: frozenset[tuple[int, ...]] | None) -> str:
    if allowed is None:
        return "UB"
    return "{" + ", ".join(_format_outcome(o) for o in sorted(allowed)) + "}"


def _format_histogram(hist: Counter) -> str:
    if not hist:
        return "none"
    return ", ".join(f"{_format_outcome(o)} × {n}" for o, n in sorted(hist.items()))


def evaluate_row(row: table.LitmusRow, histogram: Counter, *, d2_reach: str | None = None) -> dict:
    """Evaluate an observed outcome histogram against an S8.3 `LitmusRow`."""
    require(bool(histogram), f"{row.row_id}: empty observation histogram")
    hist_json = {_format_outcome(k): v for k, v in sorted(histogram.items())}
    total_trials = sum(histogram.values())

    if row.classification == "drf":
        assert row.allowed is not None
        unexpected = sorted(set(histogram) - row.allowed)
        finding = bool(unexpected)
        return {
            "row_id": row.row_id,
            "frontend": row.frontend,
            "mark": row.mark,
            "classification": row.classification,
            "requires_a8": row.requires_a8,
            "allowed": [_format_outcome(o) for o in sorted(row.allowed)],
            "total_trials": total_trials,
            "histogram": hist_json,
            "unexpected": [_format_outcome(o) for o in unexpected],
            "model_finding": finding,
            "verdict": "model_finding" if finding else "PASS",
        }

    if row.classification == "ub":
        return {
            "row_id": row.row_id,
            "frontend": row.frontend,
            "mark": row.mark,
            "classification": row.classification,
            "requires_a8": row.requires_a8,
            "allowed": None,
            "total_trials": total_trials,
            "histogram": hist_json,
            "unexpected": [],
            "model_finding": False,
            "verdict": "race, observations only",
        }

    if row.classification == "d2_split":
        if d2_reach not in ("global", "ownRank"):
            raise ValueError(f"{row.row_id}: D2 evaluation requires d2_reach in ('global', 'ownRank')")
        if d2_reach == "ownRank":
            return {
                "row_id": row.row_id,
                "frontend": row.frontend,
                "mark": row.mark,
                "classification": "d2_split",
                "d2_reach": "ownRank",
                "requires_a8": row.requires_a8,
                "allowed": None,
                "total_trials": total_trials,
                "histogram": hist_json,
                "unexpected": [],
                "model_finding": False,
                "verdict": "race, observations only (.ownRank)",
            }
        assert row.allowed_global is not None
        unexpected = sorted(set(histogram) - row.allowed_global)
        finding = bool(unexpected)
        return {
            "row_id": row.row_id,
            "frontend": row.frontend,
            "mark": row.mark,
            "classification": "d2_split",
            "d2_reach": "global",
            "requires_a8": row.requires_a8,
            "allowed": [_format_outcome(o) for o in sorted(row.allowed_global)],
            "total_trials": total_trials,
            "histogram": hist_json,
            "unexpected": [_format_outcome(o) for o in unexpected],
            "model_finding": finding,
            "verdict": "model_finding" if finding else "PASS (.global)",
        }

    raise ValueError(f"{row.row_id}: unsupported classification {row.classification!r}")


def _check_envelope(batch: dict, bundle: Path, commit: str) -> tuple[dict, dict]:
    require(bool(_COMMIT_RE.fullmatch(commit)), f"invalid 40-hex request commit {commit!r}")
    require((bundle / "DONE").is_file(), "bundle missing DONE marker")
    require(not (bundle / "TIMEOUT").exists(), "bundle terminated with TIMEOUT")
    manifest = _read_json(bundle / "manifest.json")
    require(not manifest.get("limits_exceeded"), "bundle exceeded size limits")
    require(manifest.get("env_mismatch") == [], f"bundle env_mismatch: {manifest.get('env_mismatch')}")
    require(
        manifest.get("request_commit") == commit,
        f"request_commit mismatch: expected {commit}, got {manifest.get('request_commit')!r}",
    )
    for key in ("protocol", "mode", "batch_id"):
        require(
            manifest.get(key) == batch.get(key),
            f"manifest {key} mismatch: expected {batch.get(key)!r}, got {manifest.get(key)!r}",
        )
    expected_ids = [t["id"] for t in batch["tests"]]
    require(
        set(manifest.get("tests", {})) == set(expected_ids),
        "manifest test set differs from batch.json",
    )
    machine = _read_json(bundle / "env.json")
    env_reasons = gpurun_env.mismatches(batch.get("requires", {}), machine)
    require(not env_reasons, f"env.json mismatches requires: {env_reasons}")
    require(
        all(machine.get(k) for k in ("driver", "cuda", "python", "os", "kernel"))
        and bool(machine.get("versions", {}).get("torch")),
        "env.json missing required host/runtime fields",
    )
    platform_facts.require_platform(batch, bundle)
    return manifest, machine


def _observe_compare_case(case_dir: Path, test: dict, row: table.LitmusRow) -> Counter:
    meta = _read_json(case_dir / "meta.json")
    require(meta.get("status") == "ok", f"{row.row_id}: non-ok status {meta.get('status')!r}")
    require(meta.get("inputs") == {}, f"{row.row_id}: unexpected inputs metadata")
    outputs_map = meta.get("outputs", {})
    expected_keys = {"out/outcomes.tensor", "out/meta_counts.tensor"}
    require(set(outputs_map) == expected_keys, f"{row.row_id}: unexpected output keys {sorted(outputs_map)}")
    actual_files = {p.relative_to(case_dir).as_posix() for p in (case_dir / "out").glob("*.tensor")}
    require(actual_files == expected_keys, f"{row.row_id}: tensor file set differs from meta.json")

    trials = test["launch"]["trials"]
    width = row.output_width
    counts = _unpack_i32_tensor(
        case_dir / "out/meta_counts.tensor", outputs_map["out/meta_counts.tensor"], (2,)
    )
    require(counts == (trials, width), f"{row.row_id}: meta_counts {counts} != {(trials, width)}")
    raw_words = _unpack_i32_tensor(
        case_dir / "out/outcomes.tensor", outputs_map["out/outcomes.tensor"], (trials, width)
    )
    require(SENTINEL_I32_VALUE not in raw_words, f"{row.row_id}: sentinel leaked into outcomes")

    hist: Counter = Counter()
    for t in range(trials):
        vec = tuple(raw_words[t * width : (t + 1) * width])
        hist[vec] += 1
    return hist


def _check_tilescale_a8_platform(batch: dict, test: dict, meta: dict, row: table.LitmusRow) -> None:
    if not row.requires_a8:
        return
    a8_failures = platform_facts.a8_link_failures(batch, test, meta)
    require(not a8_failures, f"{row.row_id}: {'; '.join(a8_failures)}")
    facts = meta.get("platform")
    require(isinstance(facts, dict), f"{row.row_id}: missing platform facts")
    atomic = facts.get("cudaDevP2PAttrNativeAtomicSupported", {})
    nvlink = facts.get("nvlink", {})
    for direction in ("0->1", "1->0"):
        require(
            atomic.get(direction) is True and isinstance(nvlink.get(direction), int) and nvlink[direction] > 0,
            f"{row.row_id}: A8 P-ATOM or NVLink missing on {direction}",
        )


def _observe_dist_case(batch: dict, case_dir: Path, test: dict, row: table.LitmusRow) -> Counter:
    meta = _read_json(case_dir / "meta.json")
    require(meta.get("status") == "ok", f"{row.row_id}: non-ok status {meta.get('status')!r}")
    require(
        meta.get("inputs") == {}
        and all(meta.get(k) == test[k] for k in ("ranks", "launcher", "repeats"))
        and len(meta.get("runs", [])) == test["repeats"],
        f"{row.row_id}: incomplete dist runs metadata",
    )
    _check_tilescale_a8_platform(batch, test, meta, row)

    trials = test["launch"]["trials"]
    keys = ("rank0/outcomes", "rank0/meta_counts", "rank1/outcomes", "rank1/meta_counts")
    counts = {k: Counter() for k in keys}
    for run in meta["runs"]:
        require(
            run.get("status") == "ok"
            and run.get("exit_code") == 0
            and run.get("rank_status") == ["ok", "ok"]
            and set(run.get("outputs", {})) == set(keys),
            f"{row.row_id}: invalid repeat result",
        )
        for key, digest in run["outputs"].items():
            require(bool(_SHA256_RE.fullmatch(digest)), f"{row.row_id}: invalid digest {digest!r}")
            counts[key][digest] += 1

    require(
        meta.get("distinct") == {k: dict(c) for k, c in counts.items()},
        f"{row.row_id}: distinct histogram differs from runs",
    )
    expected_files = {
        case_dir / "out" / key / f"{digest}.tensor"
        for key, hist_map in counts.items()
        for digest in hist_map
    }
    actual_files = set((case_dir / "out").rglob("*.tensor"))
    require(actual_files == expected_files, f"{row.row_id}: tensor file set differs from distinct")

    hist: Counter = Counter()
    both_ranks = row.observing_ranks == (0, 1)
    for run in meta["runs"]:
        r0_out = _unpack_i32_tensor(
            case_dir / "out/rank0/outcomes" / f"{run['outputs']['rank0/outcomes']}.tensor",
            run["outputs"]["rank0/outcomes"],
            (trials, 1),
        )
        r0_cnt = _unpack_i32_tensor(
            case_dir / "out/rank0/meta_counts" / f"{run['outputs']['rank0/meta_counts']}.tensor",
            run["outputs"]["rank0/meta_counts"],
            (2,),
        )
        r1_out = _unpack_i32_tensor(
            case_dir / "out/rank1/outcomes" / f"{run['outputs']['rank1/outcomes']}.tensor",
            run["outputs"]["rank1/outcomes"],
            (trials, 1),
        )
        r1_cnt = _unpack_i32_tensor(
            case_dir / "out/rank1/meta_counts" / f"{run['outputs']['rank1/meta_counts']}.tensor",
            run["outputs"]["rank1/meta_counts"],
            (2,),
        )
        require(r1_cnt == (trials, 1), f"{row.row_id}: rank 1 meta_counts {r1_cnt} != {(trials, 1)}")
        require(SENTINEL_I32_VALUE not in r1_out, f"{row.row_id}: sentinel leaked on rank 1")

        if both_ranks:
            require(r0_cnt == (trials, 1), f"{row.row_id}: rank 0 meta_counts {r0_cnt} != {(trials, 1)}")
            require(SENTINEL_I32_VALUE not in r0_out, f"{row.row_id}: sentinel leaked on rank 0")
            for t in range(trials):
                hist[(r0_out[t], r1_out[t])] += 1
        else:
            require(
                all(v == SENTINEL_I32_VALUE for v in r0_out)
                and r0_cnt == (SENTINEL_I32_VALUE, SENTINEL_I32_VALUE),
                f"{row.row_id}: rank 0 sentinel changed on rank-1-only test",
            )
            for t in range(trials):
                hist[(r1_out[t],)] += 1
    return hist


def judge_batch(batch_dir: Path, bundle_dir: Path, commit: str, *, root: Path = ROOT) -> dict:
    """Validate and judge a complete Protocol-1 TileLang or TileScale litmus bundle."""
    batch_dir, bundle_dir = Path(batch_dir), Path(bundle_dir)
    batch = gpurun_run.load_batch(batch_dir)
    frontend = batch["requires"]["env"]
    require(frontend in ("tilelang", "tilescale"), f"unsupported litmus batch env {frontend!r}")
    rows = table.load_frontend_table(frontend, root=root)

    manifest, _ = _check_envelope(batch, bundle_dir, commit)
    expected_runnable = [r.row_id for r in rows.values() if r.batch_runnable]
    actual_ids = [t["id"] for t in batch["tests"]]
    require(actual_ids == expected_runnable, f"batch test list {actual_ids} != {expected_runnable}")
    require(
        manifest["tests"] == dict.fromkeys(expected_runnable, "ok"),
        f"incomplete or failing test statuses: {manifest['tests']}",
    )

    test_by_id = {t["id"]: t for t in batch["tests"]}
    evaluations = {}
    model_findings = []
    for row_id, row in rows.items():
        if not row.batch_runnable:
            evaluations[row_id] = {
                "row_id": row_id,
                "frontend": row.frontend,
                "mark": row.mark,
                "classification": row.classification,
                "requires_a8": row.requires_a8,
                "allowed": None,
                "total_trials": 0,
                "histogram": {},
                "unexpected": [],
                "model_finding": False,
                "verdict": "deferred",
                "deferral_reason": row.deferral_reason,
            }
            continue
        test = test_by_id[row_id]
        launch = test.get("launch", {})
        require(
            launch.get("row_id") == row_id
            and launch.get("frontend") == frontend
            and launch.get("table_sha256") == table.LITMUS_TABLE_SHA256
            and launch.get("lean_sha256") == table.LITMUS_LEAN_SHA256,
            f"{row_id}: launch metadata differs from pinned S8.3 table",
        )
        if batch["mode"] == "compare":
            hist = _observe_compare_case(bundle_dir / row_id, test, row)
        elif batch["mode"] == "dist":
            hist = _observe_dist_case(batch, bundle_dir / row_id, test, row)
        else:
            raise ValueError(f"unsupported batch mode {batch['mode']!r}")
        ev = evaluate_row(row, hist)
        evaluations[row_id] = ev
        if ev["model_finding"]:
            model_findings.append(row_id)

    return {
        "batch_id": batch["batch_id"],
        "frontend": frontend,
        "request_commit": commit,
        "table_sha256": table.LITMUS_TABLE_SHA256,
        "lean_sha256": table.LITMUS_LEAN_SHA256,
        "model_findings": model_findings,
        "passed": not model_findings,
        "rows": evaluations,
    }


def render_markdown(report: dict) -> str:
    """Render a judged report in the #2289 Markdown table convention."""
    lines = [
        f"# {report['batch_id']} litmus observations",
        "",
        f"Request commit `{report['request_commit']}`. "
        f"S8.3 table pin `{report['table_sha256'][:12]}` "
        f"(`documents/dist/LitmusTileLang.md`), Lean pin `{report['lean_sha256'][:12]}`.",
        "",
        "| Row | Mark | S8.3 allowed | Observed (value × count) | Verdict |",
        "| --- | --- | --- | --- | --- |",
    ]
    for row_id, ev in report["rows"].items():
        if ev["verdict"] == "deferred":
            allowed_str = "D2 split"
            obs_str = "deferred"
            verdict_str = "deferred (3 ranks + NVSHMEM required)"
        else:
            allowed_str = "{" + ", ".join(ev["allowed"]) + "}" if ev["allowed"] is not None else "UB"
            obs_str = ", ".join(f"{k} × {v}" for k, v in ev["histogram"].items())
            if ev["model_finding"]:
                verdict_str = f"MODEL_FINDING {ev['unexpected']}"
            else:
                verdict_str = ev["verdict"]
        lines.append(f"| {row_id} | `{ev['mark']}` | {allowed_str} | {obs_str} | {verdict_str} |")
    lines += [
        "",
        "DRF rows check `observed ⊆ allowed` (under A8 P-ATOM where marked). "
        "An allowed value need not be observed; any value outside `allowed` is flagged "
        "as a `MODEL_FINDING` (exit 1). Racing / UB rows record observations only with no "
        "hardware conformance verdict. Exit 2 means invalid or incomplete evidence.",
    ]
    return "\n".join(lines) + "\n"


def main(argv=None, *, default_batch_dir: Path | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    if default_batch_dir is None:
        parser.add_argument("batch_dir", type=Path)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--request-commit", required=True)
    parser.add_argument("--format", choices=("markdown", "json"), default="markdown")
    args = parser.parse_args(argv)
    batch_dir = default_batch_dir if default_batch_dir is not None else args.batch_dir
    try:
        report = judge_batch(batch_dir, args.bundle, args.request_commit)
    except (ValueError, KeyError, TypeError, OSError, IndexError) as exc:
        parser.error(str(exc))
    if args.format == "json":
        print(json.dumps(report, indent=2))
    else:
        print(render_markdown(report), end="")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
