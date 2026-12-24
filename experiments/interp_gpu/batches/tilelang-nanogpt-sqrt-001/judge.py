"""Development-side judge for `tilelang-nanogpt-sqrt-001` (#2782), on a raw result bundle.

PASS needs every `restated` test to pass the protocol comparison against its Torch reference,
on every output, and every `original` test to end in a tagged compile rejection that names the
pin's `**` TypeError. Exit 0 on PASS, 1 on FAIL, 2 on invalid evidence.
"""
import argparse
import json
import math
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[3] / "scripts")]

from gpurun import env, run
from gpurun.platform_facts import require_platform
from interp import tensorfile
from interp.compare import compare, decode
import runner


def _inputs_ok(test, meta):
    inputs = {spec["name"]: dict(match=True, sha256=spec["sha256"], expected_sha256=spec["sha256"])
              for spec in test["inputs"]}
    if meta["inputs"] != inputs or meta["repeats"] != 1:
        raise ValueError(f"{test['id']}: missing input evidence or wrong repeat count")


def judge_restated(test, directory, meta):
    if meta["status"] != "ok":
        return {"verdict": "FAIL", "status": meta["status"]}
    _inputs_ok(test, meta)
    names = {f"{kind}/{spec['name']}.tensor" for spec in test["outputs"] for kind in ("out", "ref")}
    if set(meta["outputs"]) != names:
        raise ValueError(f"{test['id']}: unexpected outputs")
    rows = {}
    for spec in test["outputs"]:
        def read(kind):
            name = f"{kind}/{spec['name']}.tensor"
            digest = meta["outputs"][name]
            if not re.fullmatch("[0-9a-f]{64}", digest):
                raise ValueError("invalid output hash")
            tensor = tensorfile.read(directory / name, digest)
            if tensor.dtype != spec["dtype"] or list(tensor.shape) != spec["shape"]:
                raise ValueError("wrong output dtype or shape")
            return tensor
        out, ref = read("out"), read("ref")
        values = decode(ref)[0]
        if not all(map(math.isfinite, values)) or not any(values):
            raise ValueError(f"{test['id']}: non-finite or empty reference {spec['name']}")
        rows[spec["name"]] = compare(out, ref, spec["sentinel"])
    passed = all(r["passed"] for r in rows.values())
    return {"verdict": "PASS" if passed else "FAIL", "status": "ok", "vs_torch": rows}


def judge_original(test, directory, meta):
    if meta["status"] != "compile_error":
        return {"verdict": "FAIL", "status": meta["status"], "reason": "the original was not rejected"}
    _inputs_ok(test, meta)
    if meta["outputs"] or meta.get("exit_code") != run.COMPILE_ERROR_EXIT:
        raise ValueError(f"{test['id']}: inconsistent compile failure")
    stderr = (directory / "stderr.log").read_text()
    tagged = f"{runner.TAG}: {test['launch']['kernel']}: TypeError" in stderr and runner.POW_ERROR in stderr
    return {"verdict": "PASS" if tagged else "FAIL", "status": "compile_rejected" if tagged else "compile_error"}


def judge(raw, request_commit):
    raw = Path(raw)
    batch = run.load_batch(HERE)
    if batch != runner.build_batch():
        raise ValueError("request drift: batch.json differs from runner.py")
    manifest = json.loads((raw / "manifest.json").read_text())
    if (not re.fullmatch("[0-9a-f]{40}", request_commit) or manifest["request_commit"] != request_commit
            or any(manifest[k] != batch[k] for k in ("batch_id", "protocol", "mode"))
            or manifest["limits_exceeded"] or set(manifest["tests"]) != {t["id"] for t in batch["tests"]}):
        raise ValueError("wrong commit, identity, incomplete or oversized bundle")
    require_platform(batch, raw)
    machine = json.loads((raw / "env.json").read_text())
    if (manifest["env_mismatch"] or env.mismatches(batch["requires"], machine)
            or machine["gpus"][0]["sm"] != 90):
        raise ValueError("wrong platform or environment")
    tests = {}
    for test in batch["tests"]:
        directory = raw / test["id"]
        meta = json.loads((directory / "meta.json").read_text())
        kind = test["launch"]["kind"]
        tests[test["id"]] = (judge_restated if kind == "restated" else judge_original)(test, directory, meta)
    verdict = "PASS" if all(t["verdict"] == "PASS" for t in tests.values()) else "FAIL"
    return {"batch_id": batch["batch_id"], "request_commit": request_commit, "verdict": verdict, "tests": tests}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--request-commit", required=True)
    args = parser.parse_args(argv)
    try:
        report = judge(args.bundle, args.request_commit)
    except (OSError, ValueError, TypeError, KeyError, IndexError) as error:
        print(f"invalid evidence: {error}", file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0 if report["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
