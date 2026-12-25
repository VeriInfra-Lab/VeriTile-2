"""Judge a `tilelang-nanogpt-fusion-001` bundle (#2673).

`interp.report` compares each output with the bundle's torch reference. The four positive
cases must pass; the two controls must write every cell and fail the 1e-2 gate.
Usage: python3 -B judge.py <bundle> --request-commit <40-hex sha> [--format markdown]
"""
import argparse
import importlib.util
import json
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[3] / "scripts"))
_spec = importlib.util.spec_from_file_location("tilelang_nanogpt_fusion_001_runner", HERE / "runner.py")
runner = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(runner)

CONTROLS = {case for case, *_, control in runner.CASES if control}


def judge(bundle, request_commit):
    from interp import report
    if not re.fullmatch(r"[0-9a-f]{40}", request_commit):
        raise ValueError("request_commit must be a 40-hex sha")
    if json.loads((HERE / "batch.json").read_text()) != runner.build_batch():
        raise ValueError("batch.json drift against runner.build_batch()")
    manifest = json.loads((Path(bundle) / "manifest.json").read_text())
    if manifest.get("request_commit") != request_commit:
        raise ValueError("bundle was run at another commit")
    rows = report.build(HERE, bundle, {})["rows"]
    verdicts = []
    for case, *_ in runner.CASES:
        mine = [r for r in rows if r["test"] == case]
        if len(mine) != 1 or mine[0].get("against") != "torch":
            ok = False
        elif case in CONTROLS:
            ok = mine[0]["footprint"] == 0 and mine[0]["nan_inf"] == 0 and mine[0]["gate"] > 0
        else:
            ok = mine[0]["passed"]
        verdicts.append({"test": case, "control": case in CONTROLS, "ok": ok,
                         **({k: mine[0].get(k) for k in ("status", "gate", "max_abs", "max_ulp")} if mine else {})})
    return {"batch_id": runner.BATCH_ID, "request_commit": request_commit,
            "passed": all(v["ok"] for v in verdicts), "rows": verdicts}


def markdown(result):
    lines = [f"## `{result['batch_id']}` at `{result['request_commit'][:9]}`: "
             f"{'PASS' if result['passed'] else 'FAIL'}", "",
             "| Test | Control | Gate | Max abs | Max ULP | Result |", "| --- | --- | --- | --- | --- | --- |"]
    for v in result["rows"]:
        lines.append(f"| `{v['test']}` | {'yes' if v['control'] else 'no'} | {v.get('gate')} | "
                     f"{v.get('max_abs')} | {v.get('max_ulp')} | {'ok' if v['ok'] else 'FAIL'} |")
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle")
    parser.add_argument("--request-commit", required=True)
    parser.add_argument("--format", choices=["json", "markdown"], default="json")
    args = parser.parse_args()
    result = judge(args.bundle, args.request_commit)
    print(markdown(result) if args.format == "markdown" else json.dumps(result, indent=2))
    sys.exit(0 if result["passed"] else 1)
