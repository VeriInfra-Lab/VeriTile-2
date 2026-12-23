"""Shared per-source TileLang batch harness and judge helpers for Issue #2585 (List 71 10.3a).

Each of the five newly authored List 71 TileLang sources gets its own Protocol 1
`compare` batch directory (Owner List 71 Rule 10.6):
- `tilelang-l71-flat-vector-add-002`
- `tilelang-l71-float-dtype-add-002`
- `tilelang-l71-adam-update-002`
- `tilelang-l71-float-dtype-softmax-001`
- `tilelang-l71-fused-layernorm-001`

This module performs no top-level `torch`, `triton`, or `tilelang` imports so CPU-only
unit tests and manifest generators run with stdlib Python 3 alone.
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

COMPILE_ERROR_TAG = "TileLangCompileError: TileLang compile/lowering failed"

HEX40_RE = re.compile(r"[0-9a-f]{40}")
HEX64_RE = re.compile(r"[0-9a-f]{64}")
DIAGNOSTIC_SNIPPET_RE = re.compile(r"^(?:-->|\||\d+\s*\||[\^~]+)")

PASSING_CLASSIFICATIONS = (
    "match_bit_identical",
    "match_within_tolerance",
    "expected_negative_disagreement",
)
CLASSIFICATION_ORDER = (
    "match_bit_identical",
    "match_within_tolerance",
    "expected_negative_disagreement",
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


def load_cases():
    path = HERE / "cases.py"
    spec = importlib.util.spec_from_file_location("tilelang_examples_l71_cases", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


CASES = load_cases()


class TileLangCompileError(Exception):
    """Exception tagged so `gpurun.child_main` maps it to `COMPILE_ERROR_EXIT` (3)."""


def expected_launch(spec: dict) -> dict:
    """Return the exact pinned `launch` dictionary for a List 71 TileLang compare case."""
    source_path = spec["tilelang_source"]
    return {
        "case_id": spec["id"],
        "family": spec["family"],
        "op": spec["op"],
        "control_kind": spec["control_kind"],
        "source_path": source_path,
        "source_sha256": CASES.SOURCE_PINS[source_path],
        "compile_options": {"tl.enable_fast_math": False},
        **spec["params"],
    }


def _family_notes(family: str, batch_id: str) -> list[str]:
    title = CASES.FAMILY_TITLES[family]
    neg_pair = CASES.NEGATIVE_XFE_BY_FAMILY[family]
    neg_case = neg_pair["tilelang_case_id"]
    tr_pos_case = neg_pair["triton_case_id"]
    notes = [
        f"Issue #2585 (List 71 10.3a / Rule 10.6): per-source TileLang compare batch `{batch_id}` for `{title}` on one H800 with TileLang 35850c0.",
        "Every TileLang kernel disables fast math (TL_ENABLE_FAST_MATH: False). Compile rejections are tagged with TileLangCompileError and must not stop the batch.",
        f"Expected-to-fail negative control `{neg_case}` emits a positive-spec Torch reference and shares byte-identical inputs with Triton `{tr_pos_case}` so both single-bundle and cross-front-end judges verify expected disagreement and mutated-kernel fidelity.",
        f"Cross-front-end Triton <-> TileLang agreement (4 positive/variant pairs + 1 expected-to-disagree negative control pair) is scored offline against `{CASES.TRITON_BATCH_ID}` because Protocol 1 environments separate Triton (3.5.1) and TileLang (35850c0).",
    ]
    if family == "float_dtype_softmax":
        notes.append(
            "FloatDTypeSoftmax FP64-vs-FP32 boundary: Triton widens internally to tl.float64 while TileLang computes in T.float32 because T.float64 is outside the admitted TileLang subset; both emit FP32 outputs."
        )
    return notes


def build_family_batch(family: str, batch_id: str, entry_prefix: str) -> dict:
    """Return the complete Protocol 1 `batch.json` dictionary for one per-source TileLang batch."""
    if CASES.FAMILY_BATCH_IDS.get(family) != batch_id:
        raise ValueError(f"family {family!r} does not match batch_id {batch_id!r}")
    tests = []
    sha_cache = {}
    for spec in CASES.CASES_BY_FAMILY[family]:
        tests.append({
            "id": spec["id"],
            "frontend": "tilelang",
            "entry": f"{entry_prefix}::run",
            "launch": expected_launch(spec),
            "inputs": CASES.materialize_inputs(spec["inputs"], sha_cache),
            "outputs": [dict(out) for out in spec["outputs"]],
            "reference": {
                "kind": "torch",
                "entry": f"{entry_prefix}::reference",
            },
            "repeats": 1,
        })
    return {
        "protocol": 1,
        "batch_id": batch_id,
        "mode": "compare",
        "supersedes": f"{batch_id[:-4]}-001" if batch_id.endswith("-002") else None,
        "requires": {
            "sm": 90,
            "gpus": 1,
            "nodes": 1,
            "env": "tilelang",
        },
        "timeout_s": 600,
        "notes": _family_notes(family, batch_id),
        "tests": tests,
    }


def validate_family_launch(family: str, launch: dict) -> dict:
    case_id = launch.get("case_id")
    if case_id not in CASES.CASE_BY_ID:
        raise ValueError(f"unknown case_id {case_id!r}")
    spec = CASES.CASE_BY_ID[case_id]
    if spec["family"] != family:
        raise ValueError(f"case {case_id!r} does not belong to family {family!r}")
    if launch != expected_launch(spec):
        raise ValueError(f"launch parameters drift for case {case_id!r}")
    return spec


def _load_pinned_module(rel_path: str, expected_sha256: str, module_name: str, root: Path = ROOT):
    path = CASES.verify_pinned_source(rel_path, expected_sha256, root=root)
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def _compile_eager(jit_fn, *args, label: str):
    try:
        return jit_fn.compile(*args)
    except Exception as exc:
        raise TileLangCompileError(f"TileLang compile/lowering failed for {label}") from exc


def execute_tilelang_case(spec: dict, inputs: dict, outputs: dict, root: Path = ROOT) -> None:
    """Compile and execute one List 71 TileLang case against its pinned repo source."""
    import torch

    op = spec["op"]
    params = spec["params"]
    source_path = spec["tilelang_source"]
    source_sha256 = CASES.SOURCE_PINS[source_path]
    mod_name = f"l71_tilelang_{spec['family']}"
    mod = _load_pinned_module(source_path, source_sha256, mod_name, root=root)

    if op in ("flat_vector_add", "flat_vector_add_commuted", "flat_vector_sub"):
        x, y = inputs["x"], inputs["y"]
        m, n = params["m"], params["n"]
        jit_fn = getattr(mod, op)
        kernel = _compile_eager(jit_fn, x, y, m, n, label=spec["id"])
        res = kernel(x, y)
        outputs["out"].copy_(res[:n])
        return

    if op in ("float_add", "float_add_commuted", "float_sub"):
        x, y = inputs["x"], inputs["y"]
        n = params["n"]
        jit_fn = getattr(mod, op)
        kernel = _compile_eager(jit_fn, x, y, n, label=spec["id"])
        outputs["out"].copy_(kernel(x, y))
        return

    if op in ("adam_update", "adam_update_commuted", "adam_update_wrong_sign"):
        # Clone in-place inputs so `run` and `reference` never alias or mutate shared inputs.
        p_buf = inputs["p"].clone()
        grad = inputs["grad"]
        ea_buf = inputs["exp_avg"].clone()
        m, n = params["m"], params["n"]
        hp = torch.tensor(
            [params["lr"], params["wd"], params["beta1"], params["beta2"]],
            dtype=torch.float32,
            device=p_buf.device,
        )
        jit_fn = getattr(mod, op)
        kernel = _compile_eager(jit_fn, p_buf, grad, ea_buf, hp, m, n, label=spec["id"])
        p_res = kernel(p_buf, grad, ea_buf, hp)
        outputs["p_out"].copy_(p_res)
        outputs["exp_avg_out"].copy_(ea_buf)
        return

    if op in ("stable_softmax_fp32", "reciprocal_softmax_fp32", "unnormalized_softmax_fp32"):
        x = inputs["x"]
        m, b = params["m"], params["b"]
        consts = torch.tensor([CASES.LOG2_E], dtype=torch.float32, device=x.device)
        jit_fn = getattr(mod, op)
        kernel = _compile_eager(jit_fn, x, consts, m, b, label=spec["id"])
        outputs["out"].copy_(kernel(x, consts))
        return

    if op in ("two_pass_layernorm", "fused_layernorm", "layernorm_no_beta"):
        x = inputs["x"]
        gamma = inputs["gamma"]
        beta = inputs["beta"]
        m, n, s = params["m"], params["n"], params["s"]
        eps_t = torch.tensor([params["eps"]], dtype=torch.float32, device=x.device)
        jit_fn = getattr(mod, op)
        kernel = _compile_eager(jit_fn, x, gamma, beta, eps_t, m, n, s, label=spec["id"])
        res = kernel(x, gamma, beta, eps_t)
        outputs["out"].copy_(res[:, :n])
        return

    raise ValueError(f"unsupported TileLang op {op!r}")


def run_cli_runner(batch_dir: Path, family: str, batch_id: str, entry_prefix: str, argv=None) -> int:
    parser = argparse.ArgumentParser(
        description=f"Generate or verify batch.json for {batch_id}."
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true", help="Write batch.json deterministically (default).")
    mode.add_argument("--check", action="store_true", help="Exit non-zero if batch.json differs.")
    args = parser.parse_args(argv)
    rendered = json.dumps(build_family_batch(family, batch_id, entry_prefix), indent=2) + "\n"
    target = batch_dir / "batch.json"
    if args.check:
        if not target.is_file() or target.read_text(encoding="utf-8") != rendered:
            print(f"{target.name} is out of date; re-run runner.py --write", file=sys.stderr)
            return 1
        return 0
    target.write_text(rendered, encoding="utf-8")
    return 0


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
    from interp import tensorfile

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
    from interp.compare import decode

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


def inspect_tilelang_test(test: dict, spec: dict, raw: Path) -> dict:
    """Validate and classify one test directory from a per-source TileLang raw bundle."""
    from gpurun import run
    from interp.compare import compare

    directory = raw / test["id"]
    meta = json.loads((directory / "meta.json").read_text(encoding="utf-8"))
    status = meta["status"]
    control_kind = spec["control_kind"]
    row = {
        "id": test["id"],
        "family": spec["family"],
        "op": spec["op"],
        "control_kind": control_kind,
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
        tagged = COMPILE_ERROR_TAG in stderr_text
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

    if all(cmp_row["passed"] for cmp_row in vs_torch.values()):
        row["classification"] = (
            "match_bit_identical"
            if all(cmp_row["bit_identical"] for cmp_row in vs_torch.values())
            else "match_within_tolerance"
        )
    else:
        row["classification"] = "numerical_mismatch"
    return row


def judge_tilelang_bundle(
    batch_dir: Path,
    family: str,
    expected_batch: dict,
    raw: Path | str,
    request_commit: str,
) -> dict:
    """Judge a complete raw per-source List 71 TileLang result bundle."""
    from gpurun import env, run
    from gpurun.platform_facts import require_platform

    raw = Path(raw)
    batch = run.load_batch(batch_dir)
    if batch != expected_batch:
        raise ValueError(f"{batch_dir.name}: batch.json drift against runner.build_batch()")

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
    counts = {name: 0 for name in CLASSIFICATION_ORDER}
    for spec in CASES.CASES_BY_FAMILY[family]:
        test = tests_by_id[spec["id"]]
        row = inspect_tilelang_test(test, spec, raw)
        if row["gpu_status"] != manifest["tests"][spec["id"]]:
            raise ValueError(f"{spec['id']}: meta.json status disagrees with manifest.json")
        rows.append(row)
        counts[row["classification"]] += 1

    positive_passed = counts["match_bit_identical"] + counts["match_within_tolerance"]
    negative_disagreed = counts["expected_negative_disagreement"]
    passed_count = positive_passed + negative_disagreed
    failed_count = len(rows) - passed_count
    all_passed = failed_count == 0
    return {
        "batch_id": batch["batch_id"],
        "family": family,
        "protocol": batch["protocol"],
        "mode": batch["mode"],
        "request_commit": request_commit,
        "tilelang_pin": CASES.TILELANG_PIN,
        "total_cases": len(rows),
        "positive_passed": positive_passed,
        "negative_disagreed": negative_disagreed,
        "passed_count": passed_count,
        "failed_count": failed_count,
        "counts": counts,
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


def render_tilelang_markdown(report: dict) -> str:
    """Render deterministic Markdown summary for a judged per-source TileLang bundle."""
    lines = [
        f"# `{report['batch_id']}` Development-Side Verdict",
        "",
        f"- Family: `{report['family']}`",
        f"- Request commit: `{report['request_commit']}`",
        f"- TileLang pin: `{report['tilelang_pin']}`",
        f"- Total cases: {report['total_cases']} (positive/variant passed: {report['positive_passed']}, expected negative disagreements: {report['negative_disagreed']})",
        f"- Failed: {report['failed_count']}",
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
        "| Case | Control | GPU status | Classification | Max abs | Max rel | Max ULP |",
        "| --- | --- | --- | --- | ---: | ---: | ---: |",
    ])
    for row in report["rows"]:
        max_abs, max_rel, max_ulp = _summary_metrics(row["vs_torch"])
        lines.append(
            f"| `{row['id']}` | `{row['control_kind']}` | "
            f"`{row['gpu_status']}` | `{row['classification']}` | {max_abs} | {max_rel} | {max_ulp} |"
        )
    return "\n".join(lines) + "\n"


def _load_triton_judge():
    path = HERE / "judge.py"
    spec = importlib.util.spec_from_file_location("tilelang_examples_l71_triton_judge", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run_cli_judge(batch_dir: Path, family: str, batch_id: str, expected_batch_fn, argv=None) -> int:
    parser = argparse.ArgumentParser(
        description=f"Development-side bundle judge for {batch_id} (and optional cross-front-end comparison against {CASES.TRITON_BATCH_ID})."
    )
    parser.add_argument("bundle", type=Path, help=f"Path to raw results/{batch_id}/ directory.")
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
            triton_judge = _load_triton_judge()
            tr_commit = args.triton_request_commit or args.request_commit
            report = triton_judge.judge_cross_frontend(
                args.triton_bundle,
                tr_commit,
                [args.bundle],
                [args.request_commit],
            )
            rendered_md = triton_judge.render_markdown(report)
            ok = report["all_passed"]
        else:
            report = judge_tilelang_bundle(
                batch_dir, family, expected_batch_fn(), args.bundle, args.request_commit
            )
            rendered_md = render_tilelang_markdown(report)
            ok = report["all_passed"]
    except (OSError, ValueError, TypeError, AttributeError, KeyError, IndexError, json.JSONDecodeError) as error:
        print(f"invalid evidence: {error}", file=sys.stderr)
        return 2
    if args.format == "markdown":
        sys.stdout.write(rendered_md)
    else:
        print(json.dumps(report, indent=2, allow_nan=False))
    return 0 if ok else 1
