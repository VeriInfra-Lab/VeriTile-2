"""Compare raw seq-full-001 outputs against the local interpreter replay."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import matrix

from gpurun import env, run
from interp import report, tensorfile


def require(condition, message):
    if not condition:
        raise ValueError(message)


def judge(work, raw, commit):
    source = matrix.HERE
    batch = run.load_batch(source)
    manifest = json.loads((raw / "manifest.json").read_text())
    require(manifest["request_commit"] == commit, "wrong request revision")
    for field in ("batch_id", "protocol", "mode"):
        require(manifest[field] == batch[field], f"wrong {field}")
    require(not manifest["limits_exceeded"] and not manifest["env_mismatch"], "invalid run environment or size")
    reasons = env.mismatches(batch["requires"], json.loads((raw / "env.json").read_text()))
    require(not reasons, str(reasons))
    tests = batch["tests"]
    ids = {t["id"] for t in tests}
    require(len(ids) == len(tests) and set(manifest["tests"]) == ids, "incomplete or unexpected test inventory")
    hashes = json.loads((source / "references.json").read_text())
    refs = {}
    for test in tests:
        key = test["id"]
        spec, case = key.rsplit("/", 1)
        review = matrix.BINDINGS[spec]
        require(review["bound"] and case in matrix.cases(spec, review), key)
        _, expected, _ = matrix.plan(spec, review, case)
        require(test == expected, f"{key}: altered inputs or launch")
        result = raw / key
        meta = json.loads((result / "meta.json").read_text())
        require(meta["status"] == manifest["tests"][key], f"{key}: inconsistent status")
        if meta["status"] != "ok":
            continue
        inputs = {d["name"]: d["sha256"] for d in test["inputs"]}
        require(set(inputs) == set(meta["inputs"]), f"{key}: incorrect input ports")
        for name, digest in inputs.items():
            got = meta["inputs"][name]
            require(got["match"] and got["expected_sha256"] == got["sha256"] == digest,
                    f"{key}: input digest for {name}")
        expected_files = {"out/" + d["name"] + ".tensor" for d in test["outputs"]}
        require(set(meta["outputs"]) == expected_files and not (result / "ref").exists(),
                f"{key}: unexpected output manifest")
        refs[key] = {}
        for desc in test["outputs"]:
            name = desc["name"]
            file = "out/" + name + ".tensor"
            value = tensorfile.read(result / file, meta["outputs"][file])
            require((value.dtype, list(value.shape)) == (desc["dtype"], desc["shape"]),
                    f"{key}: invalid layout for {name}")
            refs[key][name] = tensorfile.read(work / key / file, hashes[key][name])
    return report.build(source, raw, refs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("raw", type=Path)
    args = parser.parse_args()
    commit = subprocess.check_output(["git", "-C", matrix.ROOT, "rev-parse", "HEAD"], text=True).strip()
    result = judge(args.work, args.raw, commit)
    print(report.render(result))
    sys.exit(0 if result["passed"] else 1)
