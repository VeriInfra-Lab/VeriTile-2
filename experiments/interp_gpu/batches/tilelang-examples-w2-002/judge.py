"""Development-side bundle judge for `tilelang-examples-w2-002` (Issue #235 / #2372 Wave 2).

Supersedes `tilelang-examples-w2-001` (#2368). Validates a raw Protocol 1 `compare`
result bundle (manifest, request commit, DONE marker, DL-03 platform facts,
environment pins, compile_options echo, input/output SHA-256 digests, shapes, and
dtypes), scores every positive/variant case against its unchanged Torch reference
via `interp.compare.compare`, and enforces strict negative-control and stated-boundary
scoring:

- Stated out-of-model-scope entry (`reduce/row_wise_max/special`, #2372 candidate A):
  NaN inputs lie outside the real-valued Lean model. Footprint violations and any
  disagreement on non-NaN reference elements still fail (`footprint_mismatch` /
  `numerical_mismatch`). When footprint is clean and every non-NaN element agrees,
  the entry is reported apart from agree and disagree as `out_of_model_scope`.
- Stated TileLang compile-refusal entries (`welford/welford_twopass/*`, #2372
  candidate B): reported apart from agree and disagree as `compile_refusal` only
  when `status == "compile_error"` carries both `RUNNER.COMPILE_ERROR_TAG` and the
  pinned `ones_f` LayoutInference signature. Any untagged or different compile
  failure fails; if a future TileLang version compiles and executes the kernel, it
  is scored normally against the Torch reference.
- Deterministic semantic negatives (`control_kind == "negative_disagree"`):
  PASS (`expected_negative_disagreement`) only when every `must_disagree_outputs`
  entry disagrees with the positive Torch reference AND every output matches the
  expected mutated-kernel formula (`cases.negative_expected_tensors`). A matching
  output on a negative fails with `unexpected_positive_match`; an arbitrary corrupted
  output fails with `negative_output_mismatch` or `footprint_mismatch`.
- Compile-refusal / wrong-axis negative (`control_kind == "negative_refusal_or_disagree"`):
  PASS when TileLang rejects compilation with `RUNNER.COMPILE_ERROR_TAG`
  (`expected_compile_rejected`), OR when it runs and both disagrees with the positive
  reference and matches the expected wrong-axis lane-0 slice
  (`expected_negative_disagreement`). A forced-positive match fails with
  `unexpected_positive_match`; an untagged compile error fails with `compile_error`;
  an arbitrary corrupted output fails with `negative_output_mismatch`.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from gpurun import env, run  # noqa: E402
from gpurun.platform_facts import require_platform  # noqa: E402
from interp import tensorfile  # noqa: E402
from interp.compare import compare, decode  # noqa: E402


def _load_runner():
    spec = importlib.util.spec_from_file_location("tilelang_examples_w2_002_runner", HERE / "runner.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


RUNNER = _load_runner()
CASES = RUNNER.CASES

HEX40_RE = re.compile(r"[0-9a-f]{40}")
HEX64_RE = re.compile(r"[0-9a-f]{64}")

PASSING_CLASSIFICATIONS = (
    "match_bit_identical",
    "match_within_tolerance",
    "expected_negative_disagreement",
    "expected_compile_rejected",
)
BOUNDARY_CLASSIFICATIONS = (
    "out_of_model_scope",
    "compile_refusal",
)
ACCEPTABLE_CLASSIFICATIONS = PASSING_CLASSIFICATIONS + BOUNDARY_CLASSIFICATIONS
CLASSIFICATION_ORDER = (
    "match_bit_identical",
    "match_within_tolerance",
    "expected_negative_disagreement",
    "expected_compile_rejected",
    "out_of_model_scope",
    "compile_refusal",
    "compile_rejected",
    "compile_error",
    "unexpected_positive_match",
    "negative_output_mismatch",
    "numerical_mismatch",
    "footprint_mismatch",
    "runtime_error",
    "timeout",
    "input_mismatch",
    "skipped_env",
)


def _non_nan_reference_matches(out_tensor, ref_tensor, cmp_row: dict) -> bool:
    """Return True iff `ref_tensor` contains NaN and every non-NaN reference cell matches `out_tensor`."""
    if cmp_row["footprint"] or cmp_row["gate"]:
        return False
    out_values = decode(out_tensor)[0]
    ref_values = decode(ref_tensor)[0]
    if len(out_values) != len(ref_values):
        return False
    saw_nan = False
    for out_val, ref_val in zip(out_values, ref_values):
        if math.isnan(ref_val):
            saw_nan = True
            continue
        if math.isinf(ref_val):
            if out_val != ref_val:
                return False
        elif not math.isfinite(out_val):
            return False
    return saw_nan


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


def _read_case_tensors(test: dict, meta: dict, directory: Path) -> tuple[dict, dict]:
    expected_keys = {
        f"{kind}/{out_spec['name']}.tensor"
        for kind in ("out", "ref")
        for out_spec in test["outputs"]
    }
    if set(meta.get("outputs", ())) != expected_keys:
        raise ValueError(f"{test['id']}: unexpected output keys {sorted(meta.get('outputs', ()))}")

    out_tensors = {}
    ref_tensors = {}
    for out_spec in test["outputs"]:
        name = out_spec["name"]
        for kind, dest in (("out", out_tensors), ("ref", ref_tensors)):
            rel_name = f"{kind}/{name}.tensor"
            digest = meta["outputs"][rel_name]
            if not isinstance(digest, str) or not HEX64_RE.fullmatch(digest):
                raise ValueError(f"{test['id']}: invalid output hash for {rel_name}")
            tensor = tensorfile.read(directory / rel_name, digest)
            if tensor.dtype != out_spec["dtype"] or list(tensor.shape) != out_spec["shape"]:
                raise ValueError(f"{test['id']}: wrong output dtype or shape for {rel_name}")
            dest[name] = tensor
    return out_tensors, ref_tensors


def _validate_ref_nondegenerate(test: dict, spec: dict, ref_tensors: dict) -> None:
    for out_spec in test["outputs"]:
        name = out_spec["name"]
        ref_values = decode(ref_tensors[name])[0]
        if not spec["allow_nonfinite"]:
            if not all(map(math.isfinite, ref_values)):
                raise ValueError(f"{test['id']}: non-finite reference tensor for {name}")
            if not any(ref_values):
                raise ValueError(f"{test['id']}: all-zero reference tensor for {name}")
        elif not any(v != 0 for v in ref_values if math.isfinite(v)):
            raise ValueError(f"{test['id']}: degenerate special reference tensor for {name}")


def inspect_test(test: dict, spec: dict, raw: Path) -> dict:
    """Validate and classify one test directory from a raw result bundle."""
    directory = raw / test["id"]
    meta = json.loads((directory / "meta.json").read_text(encoding="utf-8"))
    status = meta["status"]
    control_kind = spec["control_kind"]
    row = {
        "id": test["id"],
        "wave_group": spec["wave_group"],
        "family": spec["family"],
        "op": spec["op"],
        "control_kind": control_kind,
        "kl7_pair": spec["kl7_pair"],
        "gpu_status": status,
        "classification": None,
        "vs_torch": None,
        "vs_negative_expected": None,
        "error_summary": None,
    }

    expected_opts = test["launch"].get("compile_options")
    if expected_opts is not None and meta.get("compile_options") != expected_opts:
        raise ValueError(f"{test['id']}: missing or mismatched compile_options in meta.json")

    if status in ("skipped_env", "input_mismatch", "timeout", "runtime_error"):
        row["classification"] = status
        row["error_summary"] = _extract_error_summary(directory / "stderr.log")
        return row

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

    if status == "compile_error":
        if meta.get("outputs") or meta.get("exit_code") != run.COMPILE_ERROR_EXIT:
            raise ValueError(f"{test['id']}: inconsistent compile_error metadata")
        stderr_path = directory / "stderr.log"
        if not stderr_path.is_file():
            raise ValueError(f"{test['id']}: missing stderr.log for compile_error")
        stderr_text = stderr_path.read_text(encoding="utf-8", errors="replace")
        tagged = RUNNER.COMPILE_ERROR_TAG in stderr_text
        if tagged and control_kind == "negative_refusal_or_disagree":
            row["classification"] = "expected_compile_rejected"
        elif (
            tagged
            and test["id"] in CASES.STATED_COMPILE_REFUSAL_CASE_IDS
            and CASES.WELFORD_TWOPASS_COMPILE_REFUSAL_SIGNATURE in stderr_text
        ):
            row["classification"] = "compile_refusal"
        else:
            row["classification"] = "compile_rejected" if tagged else "compile_error"
        row["error_summary"] = _extract_error_summary(stderr_path)
        return row

    if status != "ok":
        raise ValueError(f"{test['id']}: unexpected status {status!r}")

    out_tensors, ref_tensors = _read_case_tensors(test, meta, directory)
    _validate_ref_nondegenerate(test, spec, ref_tensors)

    vs_torch = {}
    for out_spec in test["outputs"]:
        name = out_spec["name"]
        vs_torch[name] = compare(out_tensors[name], ref_tensors[name], out_spec["sentinel"])
    row["vs_torch"] = vs_torch

    if any(cmp_row["footprint"] for cmp_row in vs_torch.values()):
        row["classification"] = "footprint_mismatch"
        return row

    if control_kind in CASES.NEGATIVE_CONTROL_KINDS:
        must_disagree = spec["must_disagree_outputs"]
        if not must_disagree:
            raise ValueError(f"{test['id']}: negative control missing must_disagree_outputs")
        if any(vs_torch[name]["passed"] for name in must_disagree):
            row["classification"] = "unexpected_positive_match"
            return row
        expected_neg = CASES.negative_expected_tensors(test, spec)
        vs_neg = {}
        for out_spec in test["outputs"]:
            name = out_spec["name"]
            vs_neg[name] = compare(out_tensors[name], expected_neg[name], out_spec["sentinel"])
        row["vs_negative_expected"] = vs_neg
        if all(cmp_row["passed"] for cmp_row in vs_neg.values()):
            row["classification"] = "expected_negative_disagreement"
        elif any(cmp_row["footprint"] for cmp_row in vs_neg.values()):
            row["classification"] = "footprint_mismatch"
        else:
            row["classification"] = "negative_output_mismatch"
        return row

    if test["id"] in CASES.OUT_OF_MODEL_SCOPE_CASE_IDS:
        if all(
            _non_nan_reference_matches(out_tensors[out_spec["name"]], ref_tensors[out_spec["name"]], vs_torch[out_spec["name"]])
            for out_spec in test["outputs"]
        ):
            row["classification"] = "out_of_model_scope"
        else:
            row["classification"] = "numerical_mismatch"
        return row

    if all(cmp_row["passed"] for cmp_row in vs_torch.values()):
        row["classification"] = (
            "match_bit_identical"
            if all(cmp_row["bit_identical"] for cmp_row in vs_torch.values())
            else "match_within_tolerance"
        )
    else:
        row["classification"] = "numerical_mismatch"
    return row


def judge(raw: Path | str, request_commit: str) -> dict:
    """Judge a complete raw `tilelang-examples-w2-002` result bundle."""
    raw = Path(raw)
    batch = run.load_batch(HERE)
    expected_batch = RUNNER.build_batch()
    if batch != expected_batch:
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

    require_platform(batch, raw)

    machine = json.loads((raw / "env.json").read_text(encoding="utf-8"))
    if any(status != "skipped_env" for status in manifest["tests"].values()):
        if (
            manifest.get("env_mismatch")
            or env.mismatches(batch["requires"], machine)
            or not machine.get("gpus")
            or machine["gpus"][0].get("sm") != 90
        ):
            raise ValueError("wrong GPU platform or tilelang environment pin")

    tests_by_id = {test["id"]: test for test in batch["tests"]}
    rows = []
    for spec in CASES.WAVE2_CASES:
        test = tests_by_id[spec["id"]]
        row = inspect_test(test, spec, raw)
        if row["gpu_status"] != manifest["tests"][spec["id"]]:
            raise ValueError(f"{spec['id']}: meta.json status disagrees with manifest.json")
        rows.append(row)

    counts = {name: 0 for name in CLASSIFICATION_ORDER}
    by_wave = {}
    for row in rows:
        cls = row["classification"]
        counts[cls] += 1
        bucket = by_wave.setdefault(
            row["wave_group"],
            {"total": 0, "counts": {name: 0 for name in CLASSIFICATION_ORDER}},
        )
        bucket["total"] += 1
        bucket["counts"][cls] += 1

    agree_count = sum(counts[name] for name in PASSING_CLASSIFICATIONS)
    boundary_count = sum(counts[name] for name in BOUNDARY_CLASSIFICATIONS)
    disagree_count = len(rows) - agree_count - boundary_count
    all_passed = disagree_count == 0
    return {
        "batch_id": batch["batch_id"],
        "supersedes": batch.get("supersedes"),
        "protocol": batch["protocol"],
        "mode": batch["mode"],
        "request_commit": request_commit,
        "tilelang_pin": CASES.TILELANG_PIN,
        "total_cases": len(rows),
        "agree_count": agree_count,
        "boundary_count": boundary_count,
        "disagree_count": disagree_count,
        "counts": counts,
        "by_wave": by_wave,
        "all_passed": all_passed,
        "rows": rows,
    }


def _fmt_float(value) -> str:
    if value is None:
        return "-"
    if value == 0:
        return "0"
    return f"{value:.3g}"


def _summary_metrics(vs_map: dict | None) -> tuple[str, str, str]:
    if not vs_map:
        return "-", "-", "-"
    max_abs = max(m["max_abs"] for m in vs_map.values())
    max_rel = max(m["max_rel"] for m in vs_map.values())
    max_ulp = max(m["max_ulp"] for m in vs_map.values())
    return _fmt_float(max_abs), _fmt_float(max_rel), str(max_ulp)


def render_markdown(report: dict) -> str:
    """Render deterministic Markdown summary for a judged Wave 2 TileLang bundle."""
    lines = [
        f"# `{report['batch_id']}` Development-Side Verdict",
        "",
        f"- Request commit: `{report['request_commit']}`",
        f"- TileLang pin: `{report['tilelang_pin']}`",
        f"- Total cases: {report['total_cases']}",
        f"- Agree: {report['agree_count']}",
        f"- Stated boundaries (`out_of_model_scope` / `compile_refusal`): {report['boundary_count']}",
        f"- Disagree / failed: {report['disagree_count']}",
        f"- All passed: `{report['all_passed']}`",
        "",
        "## Classification counts",
        "",
        "| Classification | Count |",
        "| --- | ---: |",
    ]
    for name in CLASSIFICATION_ORDER:
        count = report["counts"][name]
        if count:
            lines.append(f"| `{name}` | {count} |")
    lines.extend([
        "",
        "## Per-case results",
        "",
        "| Case | Wave | Control | GPU status | Classification | Max abs | Max rel | Max ULP |",
        "| --- | --- | --- | --- | --- | ---: | ---: | ---: |",
    ])
    for row in report["rows"]:
        max_abs, max_rel, max_ulp = _summary_metrics(row["vs_torch"])
        lines.append(
            f"| `{row['id']}` | `{row['wave_group']}` | `{row['control_kind']}` | "
            f"`{row['gpu_status']}` | `{row['classification']}` | {max_abs} | {max_rel} | {max_ulp} |"
        )
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path, help="Path to raw results/tilelang-examples-w2-002/ directory.")
    parser.add_argument("--request-commit", required=True, help="Full 40-hex commit SHA from announcement.")
    parser.add_argument(
        "--format",
        choices=("json", "markdown"),
        default="json",
        help="Output format (default: json).",
    )
    args = parser.parse_args(argv)
    try:
        report = judge(args.bundle, args.request_commit)
    except (OSError, ValueError, TypeError, AttributeError, KeyError, IndexError, json.JSONDecodeError) as error:
        print(f"invalid evidence: {error}", file=sys.stderr)
        return 2
    if args.format == "markdown":
        sys.stdout.write(render_markdown(report))
    else:
        print(json.dumps(report, indent=2, allow_nan=False))
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
