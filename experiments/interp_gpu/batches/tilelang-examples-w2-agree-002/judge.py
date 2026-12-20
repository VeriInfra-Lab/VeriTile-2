"""Development-side bundle judge for `tilelang-examples-w2-agree-002` (Issue #235 / #2372 Wave 2).

Supersedes `tilelang-examples-w2-agree-001` (#2369). Validates the raw Protocol 1
`agree` bundle (manifest, request commit, DONE marker, DL-03 platform facts,
environment pins, compile_options echo, input/output SHA-256 digests), scores
every original/candidate pair via `interp.compare_pair.build`, and classifies the
two stated `welford/online_vs_twopass/{single_row, multi_row}` TileLang layout-
inference refusals apart from agree and disagree as `compile_refusal` (#1709
candidate) only when `stderr.log` carries both `TL_RUNNER.COMPILE_ERROR_TAG` and
the pinned `ones_f` LayoutInference signature. Any disagreement or unexpected
compile error on any other entry still fails.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from gpurun import env, run  # noqa: E402
from interp import compare_pair  # noqa: E402


def _load_runner():
    spec = importlib.util.spec_from_file_location("tilelang_examples_w2_agree_002_runner", HERE / "runner.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


RUNNER = _load_runner()
TL_RUNNER = RUNNER.TL_RUNNER
CASES = RUNNER.CASES
HEX40_RE = re.compile(r"[0-9a-f]{40}")

AGREE_CLASSIFICATIONS = ("agree_bit_identical", "agree_within_tolerance")
BOUNDARY_CLASSIFICATIONS = ("compile_refusal",)
CLASSIFICATION_ORDER = (
    "agree_bit_identical",
    "agree_within_tolerance",
    "compile_refusal",
    "compile_rejected",
    "compile_error",
    "footprint_mismatch",
    "numerical_mismatch",
    "runtime_error",
    "timeout",
    "input_mismatch",
    "skipped_env",
    "other_failure",
)


DIAGNOSTIC_SNIPPET_RE = re.compile(r"^(?:-->|\||\d+\s*\||[\^~]+)")


def _extract_error_summary(stderr_path: Path) -> str | None:
    if not stderr_path.is_file():
        return None
    lines = [line.strip() for line in stderr_path.read_text(encoding="utf-8", errors="replace").splitlines()]
    non_empty = [line for line in lines if line]
    if not non_empty:
        return None
    marker = "The above exception was the direct cause of the following exception:"
    candidates = non_empty[: non_empty.index(marker)] if marker in non_empty else non_empty
    for line in reversed(candidates):
        if not DIAGNOSTIC_SNIPPET_RE.match(line):
            return line[:240]
    return candidates[-1][:240] if candidates else non_empty[-1][:240]


def judge(raw: Path | str, request_commit: str, *, references: Path | None = None) -> dict:
    """Judge a raw `tilelang-examples-w2-agree-002` bundle."""
    raw = Path(raw)
    batch = run.load_batch(HERE)
    if batch != RUNNER.build_batch():
        raise ValueError("batch.json drift against runner.build_batch()")
    if not isinstance(request_commit, str) or not HEX40_RE.fullmatch(request_commit):
        raise ValueError("request_commit must be a 40-hex SHA")
    if not (raw / "DONE").is_file():
        raise ValueError("incomplete bundle: missing DONE marker")

    manifest = json.loads((raw / "manifest.json").read_text(encoding="utf-8"))
    if (
        manifest.get("request_commit") != request_commit
        or any(manifest.get(k) != batch[k] for k in ("batch_id", "protocol", "mode"))
        or manifest.get("limits_exceeded")
        or set(manifest.get("tests", ())) != {t["id"] for t in batch["tests"]}
    ):
        raise ValueError("wrong commit, batch identity, test set, or oversized bundle")

    machine = json.loads((raw / "env.json").read_text(encoding="utf-8"))
    if any(status != "skipped_env" for status in manifest["tests"].values()):
        if (
            manifest.get("env_mismatch")
            or env.mismatches(batch["requires"], machine)
            or not machine.get("gpus")
            or machine["gpus"][0].get("sm") != 90
        ):
            raise ValueError("wrong GPU platform or tilelang environment pin")

    compile_refusal_info: dict[str, tuple[str, str | None]] = {}
    for test in batch["tests"]:
        directory = raw / test["id"]
        meta = json.loads((directory / "meta.json").read_text(encoding="utf-8"))
        if meta.get("status") != manifest["tests"][test["id"]]:
            raise ValueError(f"{test['id']}: meta.json status disagrees with manifest.json")
        if meta.get("compile_options") != test["launch"]["compile_options"]:
            raise ValueError(f"{test['id']}: missing or mismatched compile_options in meta.json")
        expected_inputs = {
            inp["name"]: {
                "match": True,
                "sha256": inp["sha256"],
                "expected_sha256": inp["sha256"],
            }
            for inp in test["inputs"]
        }
        if meta.get("status") == "ok":
            if meta.get("inputs") != expected_inputs or meta.get("repeats") != 1:
                raise ValueError(f"{test['id']}: missing input evidence or wrong repeat count")
        elif meta.get("status") == "compile_error":
            if (
                meta.get("inputs") != expected_inputs
                or meta.get("repeats") != 1
                or meta.get("outputs")
                or meta.get("exit_code") != run.COMPILE_ERROR_EXIT
            ):
                raise ValueError(f"{test['id']}: inconsistent compile_error metadata")
            stderr_path = directory / "stderr.log"
            if not stderr_path.is_file():
                raise ValueError(f"{test['id']}: missing stderr.log for compile_error")
            stderr_text = stderr_path.read_text(encoding="utf-8", errors="replace")
            tagged = TL_RUNNER.COMPILE_ERROR_TAG in stderr_text
            if (
                tagged
                and test["id"] in CASES.STATED_COMPILE_REFUSAL_PAIR_IDS
                and CASES.WELFORD_TWOPASS_COMPILE_REFUSAL_SIGNATURE in stderr_text
            ):
                cls = "compile_refusal"
            else:
                cls = "compile_rejected" if tagged else "compile_error"
            compile_refusal_info[test["id"]] = (cls, _extract_error_summary(stderr_path))

    result = compare_pair.build(HERE, raw, references=references)
    counts = {name: 0 for name in CLASSIFICATION_ORDER}
    rows = []
    for raw_row in result["rows"]:
        row = dict(raw_row)
        tid = row["test"]
        if row["passed"]:
            cls = "agree_bit_identical" if row.get("bit_identical") else "agree_within_tolerance"
            row["stated_boundary"] = False
        elif tid in compile_refusal_info:
            cls, summary = compile_refusal_info[tid]
            row["stated_boundary"] = cls == "compile_refusal"
            row["error_summary"] = summary
        elif row.get("footprint"):
            cls = "footprint_mismatch"
            row["stated_boundary"] = False
        elif row["status"] == "ok" and row.get("gate") is not None:
            cls = "numerical_mismatch"
            row["stated_boundary"] = False
        elif row["status"] in counts:
            cls = row["status"]
            row["stated_boundary"] = False
        else:
            cls = "other_failure"
            row["stated_boundary"] = False
        row["classification"] = cls
        counts[cls] += 1
        rows.append(row)

    agree_count = sum(counts[name] for name in AGREE_CLASSIFICATIONS)
    boundary_count = sum(counts[name] for name in BOUNDARY_CLASSIFICATIONS)
    disagree_count = len(rows) - agree_count - boundary_count
    passed = bool(rows) and disagree_count == 0
    return {
        "batch_id": batch["batch_id"],
        "supersedes": batch.get("supersedes"),
        "protocol": batch["protocol"],
        "mode": batch["mode"],
        "request_commit": request_commit,
        "tilelang_pin": CASES.TILELANG_PIN,
        "reference_requested": result["reference_requested"],
        "total_pairs": len(batch["tests"]),
        "agree_count": agree_count,
        "boundary_count": boundary_count,
        "disagree_count": disagree_count,
        "counts": counts,
        "passed": passed,
        "rows": rows,
    }


def _fmt_float(value) -> str:
    if value is None:
        return "-"
    if value == 0:
        return "0"
    return f"{value:.3g}"


def render_markdown(report: dict) -> str:
    """Render deterministic Markdown summary for an `agree` bundle."""
    lines = [
        f"# `{report['batch_id']}` Development-Side Agree Verdict",
        "",
        f"- Request commit: `{report['request_commit']}`",
        f"- Total pairs: {report['total_pairs']}",
        f"- Agree rows: {report['agree_count']}",
        f"- Stated boundary rows (`compile_refusal`): {report['boundary_count']}",
        f"- Disagree / failed rows: {report['disagree_count']}",
        f"- Reference requested: `{report['reference_requested']}`",
        f"- Passed: `{report['passed']}`",
        "",
        "| Pair | Output | Against | Status | Classification | Passed | Bit-identical | Footprint | Gate 1e-2 | Max abs | Max rel | Max ULP |",
        "| --- | --- | --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in report["rows"]:
        out = "-" if row["output"] is None else f"`{row['output']}`"
        against = "-" if row["against"] is None else f"`{row['against']}`"
        bit_id = "-" if "bit_identical" not in row else f"`{row['bit_identical']}`"
        fp = "-" if row.get("footprint") is None else str(row["footprint"])
        gate = "-" if row.get("gate") is None else str(row["gate"])
        max_abs = _fmt_float(row.get("max_abs"))
        max_rel = _fmt_float(row.get("max_rel"))
        max_ulp = "-" if row.get("max_ulp") is None else str(row["max_ulp"])
        lines.append(
            f"| `{row['test']}` | {out} | {against} | `{row['status']}` | `{row['classification']}` | `{row['passed']}` "
            f"| {bit_id} | {fp} | {gate} | {max_abs} | {max_rel} | {max_ulp} |"
        )
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path, help="Path to raw results/tilelang-examples-w2-agree-002/ directory.")
    parser.add_argument("--request-commit", required=True, help="Full 40-hex commit SHA from announcement.")
    parser.add_argument("--references", type=Path, default=None, help="Optional interpreter reference directory.")
    parser.add_argument(
        "--format",
        choices=("json", "markdown"),
        default="json",
        help="Output format (default: json).",
    )
    args = parser.parse_args(argv)
    try:
        report = judge(args.bundle, args.request_commit, references=args.references)
    except (OSError, ValueError, TypeError, AttributeError, KeyError, IndexError, json.JSONDecodeError) as error:
        print(f"invalid evidence: {error}", file=sys.stderr)
        return 2
    if args.format == "markdown":
        sys.stdout.write(render_markdown(report))
    else:
        print(json.dumps(report, indent=2, allow_nan=False))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
