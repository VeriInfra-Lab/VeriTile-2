"""Development-side bundle judge for `tilelang-examples-agree-001` (Issue #235 Wave 1).

Validates a raw Protocol 1 `agree` result bundle via `interp.compare_pair.build`,
additionally checking request commit, environment pin (`tilelang` `git35850c0`,
`sm == 90`), `compile_options` echo, and per-test input SHA-256 digests, and emits
deterministic JSON or Markdown summaries.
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
    spec = importlib.util.spec_from_file_location("tilelang_examples_agree_runner", HERE / "runner.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


RUNNER = _load_runner()
CASES = RUNNER.CASES
HEX40_RE = re.compile(r"[0-9a-f]{40}")


def judge(raw: Path | str, request_commit: str, references: Path | str | None = None) -> dict:
    """Judge a complete raw `tilelang-examples-agree-001` result bundle."""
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

    for test in batch["tests"]:
        directory = raw / test["id"]
        meta = json.loads((directory / "meta.json").read_text(encoding="utf-8"))
        if meta.get("status") != manifest["tests"][test["id"]]:
            raise ValueError(f"{test['id']}: meta.json status disagrees with manifest.json")
        if meta.get("compile_options") != test["launch"]["compile_options"]:
            raise ValueError(f"{test['id']}: missing or mismatched compile_options in meta.json")
        if meta.get("status") == "ok":
            expected_inputs = {
                inp["name"]: {
                    "match": True,
                    "sha256": inp["sha256"],
                    "expected_sha256": inp["sha256"],
                }
                for inp in test["inputs"]
            }
            if meta.get("inputs") != expected_inputs or meta.get("repeats") != 1:
                raise ValueError(f"{test['id']}: missing input evidence or wrong repeat count")

    result = compare_pair.build(HERE, raw, references=references)
    return {
        "batch_id": batch["batch_id"],
        "protocol": batch["protocol"],
        "mode": batch["mode"],
        "request_commit": request_commit,
        "tilelang_pin": CASES.TILELANG_PIN,
        "reference_requested": result["reference_requested"],
        "passed": result["passed"],
        "total_pairs": len(batch["tests"]),
        "rows": result["rows"],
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
        f"- Reference requested: `{report['reference_requested']}`",
        f"- Passed: `{report['passed']}`",
        "",
        "| Pair | Output | Against | Status | Passed | Bit-identical | Footprint | Gate 1e-2 | Max abs | Max rel | Max ULP |",
        "| --- | --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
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
            f"| `{row['test']}` | {out} | {against} | `{row['status']}` | `{row['passed']}` "
            f"| {bit_id} | {fp} | {gate} | {max_abs} | {max_rel} | {max_ulp} |"
        )
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path, help="Path to raw results/tilelang-examples-agree-001/ directory.")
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
