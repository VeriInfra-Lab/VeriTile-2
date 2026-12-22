"""Development-side bundle judge for `tilelang-examples-l71-triton-001` and Triton <-> TileLang agreement (#2585).

Supports two offline modes:
1. Single-bundle Triton compare mode:
   `python3 -B judge.py <triton-bundle> --request-commit <sha>`
2. Cross-front-end Triton <-> TileLang comparison mode (1 to 5 per-source TileLang bundles):
   `python3 -B judge.py <triton-bundle> --request-commit <triton-sha> \
       --tilelang-bundle <tilelang-bundle-1> [--tilelang-bundle <tilelang-bundle-2> ...] \
       [--tilelang-request-commit <tl-sha>]`

In cross-front-end mode:
- Each supplied per-source TileLang bundle (`tilelang-l71-<family>-001`) and the Triton
  bundle (`tilelang-examples-l71-triton-001`) are validated independently (DONE marker,
  manifest, request commit, DL-03 platform facts, environment pins, input/output SHA-256s).
- For every supplied source family, BOTH:
  - its 4 positive/variant Triton-vs-TileLang pairs (`control_kind in ("positive", "variant")`),
    counted in `agree_count` when they match (`agree_bit_identical` / `agree_within_tolerance`),
  - AND its 1 expected-to-disagree negative-control cross-front-end pair
    (`control_kind == "negative"`, comparing the mutated TileLang negative control against the
    positive Triton counterpart on byte-identical input SHA-256 digests)
  are scored!
- A negative-control cross-front-end pair passes ONLY when every `must_disagree_outputs`
  tensor disagrees between TileLang and Triton beyond tolerance AND every TileLang output
  matches `cases.negative_expected_tensors`. It is classified as
  `expected_negative_disagreement`, counted in `expected_disagreement_count`, and NEVER
  counted in `agree_count`. If the mutated TileLang output unexpectedly agrees with Triton's
  positive output, the judge classifies it as `unexpected_negative_agreement` and FAILS.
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


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


TRITON_RUNNER = _load_module("tilelang_examples_l71_triton_001_runner", HERE / "runner.py")
TL_COMMON = _load_module("tilelang_examples_l71_common", HERE / "tilelang_common.py")
CASES = TRITON_RUNNER.CASES

HEX40_RE = re.compile(r"[0-9a-f]{40}")
HEX64_RE = re.compile(r"[0-9a-f]{64}")
DIAGNOSTIC_SNIPPET_RE = re.compile(r"^(?:-->|\||\d+\s*\||[\^~]+)")

PASSING_CLASSIFICATIONS = ("match_bit_identical", "match_within_tolerance")
SINGLE_CLASSIFICATIONS = (
    "match_bit_identical",
    "match_within_tolerance",
    "compile_error",
    "numerical_mismatch",
    "footprint_mismatch",
    "runtime_error",
    "timeout",
    "input_mismatch",
    "skipped_env",
)
PAIR_AGREE_CLASSIFICATIONS = ("agree_bit_identical", "agree_within_tolerance")
PAIR_NEGATIVE_PASS_CLASSIFICATIONS = ("expected_negative_disagreement",)
PAIR_CLASSIFICATIONS = (
    "agree_bit_identical",
    "agree_within_tolerance",
    "expected_negative_disagreement",
    "unexpected_negative_agreement",
    "negative_output_mismatch",
    "tilelang_compile_rejected",
    "triton_failed",
    "tilelang_failed",
    "reference_drift",
    "footprint_mismatch",
    "numerical_mismatch",
)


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


def _validate_bundle_header(batch_dir: Path, expected_batch: dict, raw: Path, request_commit: str):
    batch = run.load_batch(batch_dir)
    if batch != expected_batch:
        raise ValueError(f"{batch_dir.name}: batch.json drift against runner.build_batch()")
    if not isinstance(request_commit, str) or not HEX40_RE.fullmatch(request_commit):
        raise ValueError("request_commit must be a 40-hex SHA")
    if not (raw / "DONE").is_file():
        raise ValueError(f"{raw}: incomplete bundle: missing DONE marker")
    manifest = json.loads((raw / "manifest.json").read_text(encoding="utf-8"))
    if (
        manifest.get("request_commit") != request_commit
        or any(manifest.get(k) != batch[k] for k in ("batch_id", "protocol", "mode"))
        or manifest.get("limits_exceeded")
        or set(manifest.get("tests", ())) != {t["id"] for t in batch["tests"]}
    ):
        raise ValueError(f"{batch['batch_id']}: wrong commit, identity, test set, or oversized bundle")
    require_platform(batch, raw)
    machine = json.loads((raw / "env.json").read_text(encoding="utf-8"))
    if any(status != "skipped_env" for status in manifest["tests"].values()):
        if (
            manifest.get("env_mismatch")
            or env.mismatches(batch["requires"], machine)
            or not machine.get("gpus")
            or machine["gpus"][0].get("sm") != 90
        ):
            raise ValueError(f"{batch['batch_id']}: wrong GPU platform or environment pin")
    return batch, manifest


def _inspect_compare_test(
    test: dict,
    spec: dict,
    raw: Path,
    *,
    compile_tag: str | None = None,
    score_negative_against_torch: bool = False,
):
    directory = raw / test["id"]
    meta = json.loads((directory / "meta.json").read_text(encoding="utf-8"))
    status = meta["status"]
    info = {
        "gpu_status": status,
        "classification": None,
        "vs_torch": None,
        "error_summary": None,
    }
    expected_opts = test["launch"].get("compile_options")
    if expected_opts is not None and meta.get("compile_options") != expected_opts:
        raise ValueError(f"{test['id']}: missing or mismatched compile_options in meta.json")

    if status in ("skipped_env", "input_mismatch", "timeout", "runtime_error"):
        info["classification"] = status
        info["error_summary"] = _extract_error_summary(directory / "stderr.log")
        return info, None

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
        tagged = bool(compile_tag and compile_tag in stderr_text)
        info["classification"] = "compile_rejected" if tagged else "compile_error"
        info["error_summary"] = _extract_error_summary(stderr_path)
        return info, None

    expected_keys = {
        f"{kind}/{out_spec['name']}.tensor"
        for kind in ("out", "ref")
        for out_spec in test["outputs"]
    }
    if status != "ok" or set(meta.get("outputs", ())) != expected_keys:
        raise ValueError(f"{test['id']}: unexpected status {status!r} or output keys")

    out_tensors = {}
    ref_tensors = {}
    vs_torch = {}
    for out_spec in test["outputs"]:
        name = out_spec["name"]
        for kind, dest in (("out", out_tensors), ("ref", ref_tensors)):
            rel = f"{kind}/{name}.tensor"
            digest = meta["outputs"][rel]
            if not isinstance(digest, str) or not HEX64_RE.fullmatch(digest):
                raise ValueError(f"{test['id']}: invalid hash for {rel}")
            tensor = tensorfile.read(directory / rel, digest)
            if tensor.dtype != out_spec["dtype"] or list(tensor.shape) != out_spec["shape"]:
                raise ValueError(f"{test['id']}: wrong dtype or shape for {rel}")
            dest[name] = tensor

        ref_values = decode(ref_tensors[name])[0]
        if not spec["allow_nonfinite"]:
            if not all(map(math.isfinite, ref_values)) or not any(ref_values):
                raise ValueError(f"{test['id']}: non-finite or all-zero reference tensor for {name}")
        elif not any(v != 0 for v in ref_values if math.isfinite(v)):
            raise ValueError(f"{test['id']}: degenerate special reference tensor for {name}")

        vs_torch[name] = compare(out_tensors[name], ref_tensors[name], out_spec["sentinel"])

    info["vs_torch"] = vs_torch
    if any(cmp_row["footprint"] for cmp_row in vs_torch.values()):
        info["classification"] = "footprint_mismatch"
    elif score_negative_against_torch and spec["control_kind"] in CASES.NEGATIVE_CONTROL_KINDS:
        must_disagree = spec["must_disagree_outputs"]
        if any(vs_torch[name]["passed"] for name in must_disagree):
            info["classification"] = "unexpected_positive_match"
        else:
            expected_neg = CASES.negative_expected_tensors(test, spec)
            vs_neg = {
                out_spec["name"]: compare(out_tensors[out_spec["name"]], expected_neg[out_spec["name"]], out_spec["sentinel"])
                for out_spec in test["outputs"]
            }
            if all(cmp_row["passed"] for cmp_row in vs_neg.values()):
                info["classification"] = "expected_negative_disagreement"
            else:
                info["classification"] = "negative_output_mismatch"
    elif all(cmp_row["passed"] for cmp_row in vs_torch.values()):
        info["classification"] = (
            "match_bit_identical"
            if all(cmp_row["bit_identical"] for cmp_row in vs_torch.values())
            else "match_within_tolerance"
        )
    else:
        info["classification"] = "numerical_mismatch"
    return info, (out_tensors, ref_tensors)


def judge_triton(raw: Path | str, request_commit: str) -> dict:
    """Judge a standalone `tilelang-examples-l71-triton-001` raw bundle."""
    raw = Path(raw)
    batch, manifest = _validate_bundle_header(HERE, TRITON_RUNNER.build_batch(), raw, request_commit)
    tests_by_id = {test["id"]: test for test in batch["tests"]}
    rows = []
    counts = {name: 0 for name in SINGLE_CLASSIFICATIONS}
    for spec in TRITON_RUNNER.PAIRED_CASES:
        test = tests_by_id[spec["id"]]
        info, _ = _inspect_compare_test(test, spec, raw)
        if info["gpu_status"] != manifest["tests"][spec["id"]]:
            raise ValueError(f"{spec['id']}: meta.json status disagrees with manifest.json")
        row = {
            "id": spec["id"],
            "family": spec["family"],
            "op": spec["op"],
            "control_kind": spec["control_kind"],
            **info,
        }
        rows.append(row)
        counts[row["classification"]] += 1

    passed_count = sum(counts[name] for name in PASSING_CLASSIFICATIONS)
    failed_count = len(rows) - passed_count
    all_passed = failed_count == 0
    return {
        "mode": "triton_compare",
        "batch_id": batch["batch_id"],
        "protocol": batch["protocol"],
        "request_commit": request_commit,
        "triton_pin": CASES.TRITON_PIN,
        "total_cases": len(rows),
        "passed_count": passed_count,
        "failed_count": failed_count,
        "counts": counts,
        "all_passed": all_passed,
        "rows": rows,
    }


def _resolve_tilelang_bundle_spec(tl_raw: Path) -> tuple[str, str, Path, dict]:
    manifest_path = tl_raw / "manifest.json"
    if not manifest_path.is_file():
        raise ValueError(f"{tl_raw}: missing manifest.json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    batch_id = manifest.get("batch_id")
    if batch_id not in CASES.BATCH_ID_TO_FAMILY:
        raise ValueError(
            f"{tl_raw}: unexpected TileLang batch_id {batch_id!r}; expected one of {sorted(CASES.BATCH_ID_TO_FAMILY)}"
        )
    family = CASES.BATCH_ID_TO_FAMILY[batch_id]
    batch_dir = HERE.parent / batch_id
    runner_mod = _load_module(f"l71_tl_runner_{family}", batch_dir / "runner.py")
    return family, batch_id, batch_dir, runner_mod.build_batch()


def judge_cross_frontend(
    triton_raw: Path | str,
    triton_commit: str,
    tilelang_bundles: Path | str | list[Path | str] | tuple[Path | str, ...],
    tilelang_commits: str | list[str] | tuple[str, ...] | None = None,
) -> dict:
    """Judge Triton <-> TileLang agreement + expected negative-control disagreements.

    Accepts either a single per-source TileLang bundle (evaluates that family's 4 positive/variant
    pairs + 1 negative control cross-front-end pair = 5 pairs) or a list of up to all 5 per-source
    TileLang bundles (up to 20 positive/variant pairs + 5 negative control pairs = 25 pairs).
    """
    triton_raw = Path(triton_raw)
    if isinstance(tilelang_bundles, (str, Path)):
        tl_paths = [Path(tilelang_bundles)]
    else:
        tl_paths = [Path(p) for p in tilelang_bundles]
    if not tl_paths:
        raise ValueError("at least one --tilelang-bundle is required")

    if tilelang_commits is None:
        tl_commits = [triton_commit] * len(tl_paths)
    elif isinstance(tilelang_commits, str):
        tl_commits = [tilelang_commits] * len(tl_paths)
    else:
        tl_commits = list(tilelang_commits)
        if len(tl_commits) == 1 and len(tl_paths) > 1:
            tl_commits = tl_commits * len(tl_paths)
        elif len(tl_commits) != len(tl_paths):
            raise ValueError(
                f"number of --tilelang-request-commit values ({len(tl_commits)}) must be 1 or match --tilelang-bundle count ({len(tl_paths)})"
            )

    tr_batch, tr_manifest = _validate_bundle_header(
        HERE, TRITON_RUNNER.build_batch(), triton_raw, triton_commit
    )
    tr_by_id = {test["id"]: test for test in tr_batch["tests"]}

    # Validate each supplied per-source TileLang bundle and prevent duplicates.
    tl_bundles_by_family: dict[str, dict] = {}
    for tl_raw, tl_commit in zip(tl_paths, tl_commits):
        family, batch_id, batch_dir, expected_tl_batch = _resolve_tilelang_bundle_spec(tl_raw)
        if family in tl_bundles_by_family:
            raise ValueError(f"duplicate TileLang bundle supplied for family {family!r} ({batch_id})")
        tl_batch, tl_manifest = _validate_bundle_header(batch_dir, expected_tl_batch, tl_raw, tl_commit)
        tl_bundles_by_family[family] = {
            "batch_id": batch_id,
            "request_commit": tl_commit,
            "raw": tl_raw,
            "batch": tl_batch,
            "manifest": tl_manifest,
            "tests_by_id": {test["id"]: test for test in tl_batch["tests"]},
        }

    # Cache inspected Triton tests so a Triton positive test shared with a negative pair is read once.
    tr_inspected: dict[str, tuple[dict, tuple | None]] = {}

    def _get_triton(cid: str):
        if cid not in tr_inspected:
            tr_test = tr_by_id[cid]
            spec = CASES.CASE_BY_ID[cid]
            tr_info, tr_tensors = _inspect_compare_test(tr_test, spec, triton_raw)
            if tr_info["gpu_status"] != tr_manifest["tests"][cid]:
                raise ValueError(f"{cid}: Triton meta.json status disagrees with manifest.json")
            tr_inspected[cid] = (tr_info, tr_tensors)
        return tr_inspected[cid]

    rows = []
    counts = {name: 0 for name in PAIR_CLASSIFICATIONS}
    positive_pairs = 0
    negative_pairs = 0

    for family in CASES.FAMILY_ORDER:
        if family not in tl_bundles_by_family:
            continue
        tl_entry = tl_bundles_by_family[family]
        tl_raw = tl_entry["raw"]
        tl_manifest = tl_entry["manifest"]
        tl_by_id = tl_entry["tests_by_id"]

        # 1. Score all 4 positive/variant Triton <-> TileLang pairs for this source family.
        for spec in CASES.PAIRED_BY_FAMILY[family]:
            positive_pairs += 1
            cid = spec["id"]
            tr_test = tr_by_id[cid]
            tl_test = tl_by_id[cid]
            if tr_test["inputs"] != tl_test["inputs"] or tr_test["outputs"] != tl_test["outputs"]:
                raise ValueError(f"{cid}: Triton and TileLang input/output specs are not byte-identical")

            tr_info, tr_tensors = _get_triton(cid)
            tl_info, tl_tensors = _inspect_compare_test(
                tl_test,
                spec,
                tl_raw,
                compile_tag=TL_COMMON.COMPILE_ERROR_TAG,
            )
            if tl_info["gpu_status"] != tl_manifest["tests"][cid]:
                raise ValueError(f"{cid}: TileLang meta.json status disagrees with manifest.json")

            row = {
                "id": cid,
                "family": family,
                "tilelang_batch_id": tl_entry["batch_id"],
                "tilelang_case_id": cid,
                "triton_case_id": cid,
                "op": spec["op"],
                "control_kind": spec["control_kind"],
                "triton": tr_info,
                "tilelang": tl_info,
                "tilelang_vs_triton": None,
                "ref_agreement": None,
                "vs_negative_expected": None,
                "classification": None,
            }
            if tr_tensors is None or tr_info["classification"] not in PASSING_CLASSIFICATIONS:
                row["classification"] = "triton_failed"
            elif tl_info["classification"] == "compile_rejected":
                row["classification"] = "tilelang_compile_rejected"
            elif tl_tensors is None:
                row["classification"] = "tilelang_failed"
            else:
                tr_out_map, tr_ref_map = tr_tensors
                tl_out_map, tl_ref_map = tl_tensors
                ref_agreement = {}
                pair_agreement = {}
                for out_spec in tr_test["outputs"]:
                    name = out_spec["name"]
                    sentinel = out_spec["sentinel"]
                    ref_agreement[name] = compare(tl_ref_map[name], tr_ref_map[name], sentinel)
                    pair_agreement[name] = compare(tl_out_map[name], tr_out_map[name], sentinel)
                row["ref_agreement"] = ref_agreement
                row["tilelang_vs_triton"] = pair_agreement

                if not all(cmp_row["passed"] for cmp_row in ref_agreement.values()):
                    row["classification"] = "reference_drift"
                elif not all(cmp_row["passed"] for cmp_row in pair_agreement.values()):
                    row["classification"] = (
                        "footprint_mismatch"
                        if any(cmp_row["footprint"] for cmp_row in pair_agreement.values())
                        else "numerical_mismatch"
                    )
                elif tl_info["classification"] not in PASSING_CLASSIFICATIONS:
                    row["classification"] = "tilelang_failed"
                else:
                    row["classification"] = (
                        "agree_bit_identical"
                        if all(cmp_row["bit_identical"] for cmp_row in pair_agreement.values())
                        else "agree_within_tolerance"
                    )

            rows.append(row)
            counts[row["classification"]] += 1

        # 2. Score the expected-to-disagree negative-control cross-front-end pair for this source family.
        neg_pair = CASES.NEGATIVE_XFE_BY_FAMILY[family]
        negative_pairs += 1
        tl_cid = neg_pair["tilelang_case_id"]
        tr_cid = neg_pair["triton_case_id"]
        tl_spec = CASES.CASE_BY_ID[tl_cid]
        tl_test = tl_by_id[tl_cid]
        tr_test = tr_by_id[tr_cid]
        if tr_test["inputs"] != tl_test["inputs"] or tr_test["outputs"] != tl_test["outputs"]:
            raise ValueError(
                f"{neg_pair['id']}: negative control TileLang ({tl_cid}) and Triton ({tr_cid}) "
                f"input/output specs are not byte-identical"
            )

        tr_info, tr_tensors = _get_triton(tr_cid)
        tl_info, tl_tensors = _inspect_compare_test(
            tl_test,
            tl_spec,
            tl_raw,
            compile_tag=TL_COMMON.COMPILE_ERROR_TAG,
            score_negative_against_torch=True,
        )
        if tl_info["gpu_status"] != tl_manifest["tests"][tl_cid]:
            raise ValueError(f"{tl_cid}: TileLang meta.json status disagrees with manifest.json")

        row = {
            "id": neg_pair["id"],
            "family": family,
            "tilelang_batch_id": tl_entry["batch_id"],
            "tilelang_case_id": tl_cid,
            "triton_case_id": tr_cid,
            "op": tl_spec["op"],
            "control_kind": "negative",
            "triton": tr_info,
            "tilelang": tl_info,
            "tilelang_vs_triton": None,
            "ref_agreement": None,
            "vs_negative_expected": None,
            "classification": None,
        }
        if tr_tensors is None or tr_info["classification"] not in PASSING_CLASSIFICATIONS:
            row["classification"] = "triton_failed"
        elif tl_info["classification"] == "compile_rejected":
            row["classification"] = "tilelang_compile_rejected"
        elif tl_tensors is None:
            row["classification"] = "tilelang_failed"
        else:
            tr_out_map, tr_ref_map = tr_tensors
            tl_out_map, tl_ref_map = tl_tensors
            ref_agreement = {}
            pair_cmp = {}
            for out_spec in tr_test["outputs"]:
                name = out_spec["name"]
                sentinel = out_spec["sentinel"]
                ref_agreement[name] = compare(tl_ref_map[name], tr_ref_map[name], sentinel)
                pair_cmp[name] = compare(tl_out_map[name], tr_out_map[name], sentinel)
            row["ref_agreement"] = ref_agreement
            row["tilelang_vs_triton"] = pair_cmp

            if not all(cmp_row["passed"] for cmp_row in ref_agreement.values()):
                row["classification"] = "reference_drift"
            elif any(cmp_row["footprint"] for cmp_row in pair_cmp.values()):
                row["classification"] = "footprint_mismatch"
            elif any(pair_cmp[name]["passed"] for name in neg_pair["must_disagree_outputs"]):
                row["classification"] = "unexpected_negative_agreement"
            else:
                expected_neg = CASES.negative_expected_tensors(tl_test, tl_spec)
                vs_neg = {
                    out_spec["name"]: compare(
                        tl_out_map[out_spec["name"]],
                        expected_neg[out_spec["name"]],
                        out_spec["sentinel"],
                    )
                    for out_spec in tl_test["outputs"]
                }
                row["vs_negative_expected"] = vs_neg
                if all(cmp_row["passed"] for cmp_row in vs_neg.values()):
                    row["classification"] = "expected_negative_disagreement"
                elif any(cmp_row["footprint"] for cmp_row in vs_neg.values()):
                    row["classification"] = "footprint_mismatch"
                else:
                    row["classification"] = "negative_output_mismatch"

        rows.append(row)
        counts[row["classification"]] += 1

    agree_count = sum(counts[name] for name in PAIR_AGREE_CLASSIFICATIONS)
    expected_disagreement_count = sum(counts[name] for name in PAIR_NEGATIVE_PASS_CLASSIFICATIONS)
    failed_count = len(rows) - agree_count - expected_disagreement_count
    all_passed = failed_count == 0
    return {
        "mode": "cross_frontend_agree",
        "triton_batch_id": tr_batch["batch_id"],
        "triton_request_commit": triton_commit,
        "tilelang_batches": [
            {
                "family": family,
                "batch_id": tl_bundles_by_family[family]["batch_id"],
                "request_commit": tl_bundles_by_family[family]["request_commit"],
            }
            for family in CASES.FAMILY_ORDER
            if family in tl_bundles_by_family
        ],
        "triton_pin": CASES.TRITON_PIN,
        "tilelang_pin": CASES.TILELANG_PIN,
        "total_pairs": len(rows),
        "positive_pairs": positive_pairs,
        "negative_pairs": negative_pairs,
        "agree_count": agree_count,
        "expected_disagreement_count": expected_disagreement_count,
        "failed_count": failed_count,
        "counts": counts,
        "all_positive_agreed": agree_count == positive_pairs,
        "all_negative_disagreed": expected_disagreement_count == negative_pairs,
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
    """Render deterministic Markdown for standalone Triton or cross-front-end reports."""
    if report["mode"] == "cross_frontend_agree":
        tl_list = ", ".join(
            f"`{b['batch_id']}` (`{b['request_commit']}`)" for b in report["tilelang_batches"]
        )
        lines = [
            f"# List 71 Cross-Front-End Comparison vs `{report['triton_batch_id']}`",
            "",
            f"- Triton batch: `{report['triton_batch_id']}` at `{report['triton_request_commit']}` (`triton=={report['triton_pin']}`)",
            f"- TileLang batch(es): {tl_list} (`tilelang@{report['tilelang_pin']}`)",
            f"- Total pairs: {report['total_pairs']} ({report['positive_pairs']} positive/variant + {report['negative_pairs']} negative control)",
            f"- Positive/variant agreed: {report['agree_count']} / {report['positive_pairs']}",
            f"- Negative controls expected disagreement (not counted as agreement): {report['expected_disagreement_count']} / {report['negative_pairs']}",
            f"- Failed: {report['failed_count']}",
            f"- All passed: `{report['all_passed']}`",
            "",
            "| Pair | Family | Kind | Triton | TileLang | Cross-FE verdict | Max abs | Max rel | Max ULP |",
            "| --- | --- | --- | --- | --- | --- | ---: | ---: | ---: |",
        ]
        for row in report["rows"]:
            max_abs, max_rel, max_ulp = _summary_metrics(row["tilelang_vs_triton"])
            lines.append(
                f"| `{row['id']}` | `{row['family']}` | `{row['control_kind']}` | "
                f"`{row['triton']['classification']}` | `{row['tilelang']['classification']}` | "
                f"`{row['classification']}` | {max_abs} | {max_rel} | {max_ulp} |"
            )
        return "\n".join(lines) + "\n"

    lines = [
        f"# `{report['batch_id']}` Development-Side Verdict",
        "",
        f"- Request commit: `{report['request_commit']}` (`triton=={report['triton_pin']}`)",
        f"- Total cases: {report['total_cases']}",
        f"- Passed: {report['passed_count']}",
        f"- Failed: {report['failed_count']}",
        f"- All passed: `{report['all_passed']}`",
        "",
        "| Case | Family | Control | GPU status | Classification | Max abs | Max rel | Max ULP |",
        "| --- | --- | --- | --- | --- | ---: | ---: | ---: |",
    ]
    for row in report["rows"]:
        max_abs, max_rel, max_ulp = _summary_metrics(row["vs_torch"])
        lines.append(
            f"| `{row['id']}` | `{row['family']}` | `{row['control_kind']}` | "
            f"`{row['gpu_status']}` | `{row['classification']}` | {max_abs} | {max_rel} | {max_ulp} |"
        )
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path, help="Path to raw results/tilelang-examples-l71-triton-001/ directory.")
    parser.add_argument("--request-commit", required=True, help="Full 40-hex commit SHA for the Triton batch.")
    parser.add_argument(
        "--tilelang-bundle",
        type=Path,
        action="append",
        default=None,
        help="Raw per-source TileLang bundle directory (repeatable for up to all 5 List 71 TileLang batches).",
    )
    parser.add_argument(
        "--tilelang-request-commit",
        action="append",
        default=None,
        help="Full 40-hex commit SHA for the TileLang bundle(s) (pass once for all, or once per --tilelang-bundle; defaults to --request-commit).",
    )
    parser.add_argument(
        "--format",
        choices=("json", "markdown"),
        default="json",
        help="Output format (default: json).",
    )
    args = parser.parse_args(argv)
    try:
        if args.tilelang_bundle is not None:
            report = judge_cross_frontend(
                args.bundle,
                args.request_commit,
                args.tilelang_bundle,
                args.tilelang_request_commit,
            )
            ok = report["all_passed"]
        else:
            report = judge_triton(args.bundle, args.request_commit)
            ok = report["all_passed"]
    except (OSError, ValueError, TypeError, AttributeError, KeyError, IndexError, json.JSONDecodeError) as error:
        print(f"invalid evidence: {error}", file=sys.stderr)
        return 2
    if args.format == "markdown":
        sys.stdout.write(render_markdown(report))
    else:
        print(json.dumps(report, indent=2, allow_nan=False))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
