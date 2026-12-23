"""Development-side bundle judge for `tilelang-l71-fused-layernorm-002` (#2585, #2710)."""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

DEPARTURE_NOTE = (
    "Departs from Lean-verified project source `bench/tilelang/examples/fused_layernorm/kernels.py` "
    "(project-authored counterpart to Triton `FusedLayerNorm.py`, not an upstream TileLang example) "
    "solely at `1.0 / ((var + Eps[0]) ** 0.5)` -> `T.rsqrt(var + Eps[0])`."
)


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


RUNNER = _load("tilelang_l71_fused_layernorm_002_runner", HERE / "runner.py")
COMMON = RUNNER.COMMON
CASES = RUNNER.CASES
TRITON_DIR = HERE.parent / CASES.TRITON_BATCH_ID
TRITON_JUDGE = _load("tilelang_examples_l71_triton_judge_for_002", TRITON_DIR / "judge.py")
TRITON_RUNNER = TRITON_JUDGE.TRITON_RUNNER


def judge(raw: Path | str, request_commit: str) -> dict:
    """Judge a raw `tilelang-l71-fused-layernorm-002` result bundle."""
    report = COMMON.judge_tilelang_bundle(HERE, RUNNER.FAMILY, RUNNER.build_batch(), raw, request_commit)
    report["supersedes"] = RUNNER.SUPERSEDES
    report["source_departure"] = DEPARTURE_NOTE
    return report


def judge_cross_frontend(
    triton_raw: Path | str,
    triton_commit: str,
    tl_raw: Path | str,
    tl_commit: str,
) -> dict:
    """Judge Triton (`tilelang-examples-l71-triton-001`) <-> TileLang (`tilelang-l71-fused-layernorm-002`)."""
    from interp.compare import compare

    triton_raw = Path(triton_raw)
    tl_raw = Path(tl_raw)
    tr_batch, tr_manifest = TRITON_JUDGE._validate_bundle_header(
        TRITON_DIR, TRITON_RUNNER.build_batch(), triton_raw, triton_commit
    )
    tl_batch, tl_manifest = TRITON_JUDGE._validate_bundle_header(
        HERE, RUNNER.build_batch(), tl_raw, tl_commit
    )

    tr_by_id = {test["id"]: test for test in tr_batch["tests"]}
    tl_by_id = {test["id"]: test for test in tl_batch["tests"]}
    tr_inspected: dict[str, tuple[dict, tuple | None]] = {}

    def _get_triton(cid: str):
        if cid not in tr_inspected:
            tr_test = tr_by_id[cid]
            spec = CASES.CASE_BY_ID[cid]
            tr_info, tr_tensors = TRITON_JUDGE._inspect_compare_test(tr_test, spec, triton_raw)
            if tr_info["gpu_status"] != tr_manifest["tests"][cid]:
                raise ValueError(f"{cid}: Triton meta.json status disagrees with manifest.json")
            tr_inspected[cid] = (tr_info, tr_tensors)
        return tr_inspected[cid]

    rows = []
    counts = {name: 0 for name in TRITON_JUDGE.PAIR_CLASSIFICATIONS}
    positive_pairs = 0
    negative_pairs = 0

    for spec in CASES.PAIRED_BY_FAMILY[RUNNER.FAMILY]:
        positive_pairs += 1
        cid = spec["id"]
        tr_test = tr_by_id[cid]
        tl_test = tl_by_id[cid]
        if tr_test["inputs"] != tl_test["inputs"] or tr_test["outputs"] != tl_test["outputs"]:
            raise ValueError(f"{cid}: Triton and TileLang input/output specs are not byte-identical")

        tr_info, tr_tensors = _get_triton(cid)
        tl_info, tl_tensors = TRITON_JUDGE._inspect_compare_test(
            tl_test,
            spec,
            tl_raw,
            compile_tag=COMMON.COMPILE_ERROR_TAG,
        )
        if tl_info["gpu_status"] != tl_manifest["tests"][cid]:
            raise ValueError(f"{cid}: TileLang meta.json status disagrees with manifest.json")

        row = {
            "id": cid,
            "family": RUNNER.FAMILY,
            "tilelang_batch_id": RUNNER.BATCH_ID,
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
        if tr_tensors is None or tr_info["classification"] not in TRITON_JUDGE.PASSING_CLASSIFICATIONS:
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
            elif tl_info["classification"] not in TRITON_JUDGE.PASSING_CLASSIFICATIONS:
                row["classification"] = "tilelang_failed"
            else:
                row["classification"] = (
                    "agree_bit_identical"
                    if all(cmp_row["bit_identical"] for cmp_row in pair_agreement.values())
                    else "agree_within_tolerance"
                )

        rows.append(row)
        counts[row["classification"]] += 1

    neg_pair = CASES.NEGATIVE_XFE_BY_FAMILY[RUNNER.FAMILY]
    negative_pairs += 1
    tl_cid = neg_pair["tilelang_case_id"]
    tr_cid = neg_pair["triton_case_id"]
    tl_spec = CASES.CASE_BY_ID[tl_cid]
    tl_test = tl_by_id[tl_cid]
    tr_test = tr_by_id[tr_cid]
    if tr_test["inputs"] != tl_test["inputs"] or tr_test["outputs"] != tl_test["outputs"]:
        raise ValueError(
            f"{neg_pair['id']}: negative control TileLang ({tl_cid}) and Triton ({tr_cid}) "
            "input/output specs are not byte-identical"
        )

    tr_info, tr_tensors = _get_triton(tr_cid)
    tl_info, tl_tensors = TRITON_JUDGE._inspect_compare_test(
        tl_test,
        tl_spec,
        tl_raw,
        compile_tag=COMMON.COMPILE_ERROR_TAG,
        score_negative_against_torch=True,
    )
    if tl_info["gpu_status"] != tl_manifest["tests"][tl_cid]:
        raise ValueError(f"{tl_cid}: TileLang meta.json status disagrees with manifest.json")

    row = {
        "id": neg_pair["id"],
        "family": RUNNER.FAMILY,
        "tilelang_batch_id": RUNNER.BATCH_ID,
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
    if tr_tensors is None or tr_info["classification"] not in TRITON_JUDGE.PASSING_CLASSIFICATIONS:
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

    agree_count = sum(counts[name] for name in TRITON_JUDGE.PAIR_AGREE_CLASSIFICATIONS)
    expected_disagreement_count = sum(counts[name] for name in TRITON_JUDGE.PAIR_NEGATIVE_PASS_CLASSIFICATIONS)
    failed_count = len(rows) - agree_count - expected_disagreement_count
    return {
        "mode": "cross_frontend_agree",
        "supersedes": RUNNER.SUPERSEDES,
        "source_departure": DEPARTURE_NOTE,
        "triton_batch_id": tr_batch["batch_id"],
        "triton_request_commit": triton_commit,
        "tilelang_batches": [
            {
                "family": RUNNER.FAMILY,
                "batch_id": RUNNER.BATCH_ID,
                "request_commit": tl_commit,
            }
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
        "all_passed": failed_count == 0,
        "rows": rows,
    }


def render_markdown(report: dict) -> str:
    """Render deterministic Markdown with supersedes and departure disclosure."""
    if report.get("mode") == "cross_frontend_agree":
        base = TRITON_JUDGE.render_markdown(report)
    else:
        base = COMMON.render_tilelang_markdown(report)
    lines = base.splitlines()
    extra = [
        f"- Supersedes: `{RUNNER.SUPERSEDES}`",
        f"- Source departure: {DEPARTURE_NOTE}",
    ]
    insert_at = 2 if len(lines) >= 2 else len(lines)
    return "\n".join(lines[:insert_at] + extra + lines[insert_at:]) + "\n"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            f"Development-side bundle judge for {RUNNER.BATCH_ID} "
            f"(and optional cross-front-end comparison against {CASES.TRITON_BATCH_ID})."
        )
    )
    parser.add_argument("bundle", type=Path, help=f"Path to raw results/{RUNNER.BATCH_ID}/ directory.")
    parser.add_argument("--request-commit", required=True, help="Full 40-hex commit SHA from announcement.")
    parser.add_argument(
        "--triton-bundle",
        type=Path,
        default=None,
        help=f"Optional raw results/{CASES.TRITON_BATCH_ID}/ directory for cross-front-end scoring.",
    )
    parser.add_argument(
        "--triton-request-commit",
        default=None,
        help="Full 40-hex commit SHA for the Triton bundle (defaults to --request-commit when omitted).",
    )
    parser.add_argument(
        "--format",
        choices=("json", "markdown"),
        default="json",
        help="Output format (default: json).",
    )
    args = parser.parse_args(argv)
    try:
        if args.triton_bundle is not None:
            tr_commit = args.triton_request_commit or args.request_commit
            report = judge_cross_frontend(args.triton_bundle, tr_commit, args.bundle, args.request_commit)
        else:
            report = judge(args.bundle, args.request_commit)
        rendered_md = render_markdown(report)
        ok = report["all_passed"]
    except (OSError, ValueError, TypeError, AttributeError, KeyError, IndexError, json.JSONDecodeError) as error:
        print(f"invalid evidence: {error}", file=sys.stderr)
        return 2
    if args.format == "markdown":
        sys.stdout.write(rendered_md)
    else:
        print(json.dumps(report, indent=2, allow_nan=False))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
