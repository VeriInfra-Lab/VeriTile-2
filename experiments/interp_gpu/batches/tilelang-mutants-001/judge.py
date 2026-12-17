"""Judge paired E.1 controls and mutants on the development host, using raw bundles."""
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
import tile_request


def inspect_test(test, raw):
    directory = raw / test["id"]
    meta = json.loads((directory / "meta.json").read_text())
    status = meta["status"]
    if status in ("skipped_env", "input_mismatch", "timeout", "runtime_error"):
        return {"status": status}, None
    inputs = {spec["name"]: dict(match=True, sha256=spec["sha256"], expected_sha256=spec["sha256"])
              for spec in test["inputs"]}
    if meta["inputs"] != inputs or meta["repeats"] != 1:
        raise ValueError("missing input evidence or wrong repeat count")
    if status == "compile_error":
        if meta["outputs"] or meta["exit_code"] != run.COMPILE_ERROR_EXIT:
            raise ValueError("inconsistent compile failure")
        # The protocol infers compile_error from the exception name. Attribute only
        # tagged preparation failures, never a crash or a failure in the reference.
        stderr = (directory / "stderr.log").read_text()
        tagged = "E1CompileRejected: TileLang preparation failed" in stderr
        return {"status": "compile_rejected" if tagged else status}, None
    if status != "ok" or set(meta["outputs"]) != {"out/out.tensor", "ref/out.tensor"}:
        raise ValueError("unexpected status or outputs")

    spec, = test["outputs"]

    def read(kind):
        name = kind + "/out.tensor"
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
        raise ValueError("non-finite or empty reference signal")
    return {"status": status, "vs_torch": compare(out, ref, spec["sentinel"])}, (out, ref)


def judge(raw, request_commit):
    batch = run.load_batch(HERE)
    expected, patches = tile_request.request()
    if batch != expected or (HERE / "entries.diff").read_text() != patches:
        raise ValueError("request or entry diff drift")
    manifest = json.loads((raw / "manifest.json").read_text())
    if (not re.fullmatch("[0-9a-f]{40}", request_commit) or manifest["request_commit"] != request_commit
            or any(manifest[k] != batch[k] for k in ("batch_id", "protocol", "mode"))
            or manifest["limits_exceeded"] or set(manifest["tests"]) != {t["id"] for t in batch["tests"]}):
        raise ValueError("wrong commit, identity, incomplete or oversized bundle")
    require_platform(batch, raw)
    machine = json.loads((raw / "env.json").read_text())
    if any(s != "skipped_env" for s in manifest["tests"].values()):
        if (manifest["env_mismatch"] or env.mismatches(batch["requires"], machine)
                or machine["gpus"][0]["sm"] != 90):
            raise ValueError("wrong platform or environment")
    tests = {test["id"]: test for test in batch["tests"]}
    rows = {}
    for op in (tile_request.STAGE, tile_request.GLOBAL):
        control, base = inspect_test(tests[op + "/control"], raw)
        candidate = tests[op + "/mutant"]
        mutant, changed = inspect_test(candidate, raw)
        row = rows[op] = dict(control=control, mutant=mutant, compared=0, triggers=None)
        if not base or not control["vs_torch"]["passed"]:
            row["status"] = "control_failed"
        elif not changed:
            row["status"] = mutant["status"]
        elif base[1] != changed[1]:
            row["status"] = "reference_drift"
        else:
            pair = compare(changed[0], base[0], candidate["outputs"][0]["sentinel"])
            row["vs_control"] = pair
            # A disagreement in attribution needs manual review, even if both
            # kernels separately fit the tolerance scaled by the torch result.
            if pair["passed"] != mutant["vs_torch"]["passed"]:
                row["status"] = "ambiguous"
            else:
                failure = "footprint_trigger" if pair["footprint"] else "numerical_trigger"
                row.update(compared=1, triggers=int(not pair["passed"]),
                           status="no_trigger" if pair["passed"] else failure)
    return dict(batch_id=batch["batch_id"], request_commit=request_commit, rows=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--request-commit", required=True)
    args = parser.parse_args()
    try:
        report = judge(args.bundle, args.request_commit)
    except (OSError, ValueError, TypeError, AttributeError, KeyError, IndexError) as error:
        print(f"invalid evidence: {error}", file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0 if all(r["status"] == "no_trigger" for r in report["rows"].values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
