"""Offline judge for the D1 receiver probe (#1936).

Run python3 judge.py BUNDLE [--request-commit SHA] [--json] in this directory.
Exit 0 confirms a sampled skip against a copying control, 1 denotes a
refutation or inconclusive observations, and 2 rejects invalid evidence.
No conclusion extends to unsampled rows or to an end-to-end exchange.
"""

import argparse
import json
import math
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT / "scripts"))

from gpurun import env, run
from gpurun.platform_facts import require_platform
from interp import tensorfile
from interp.compare import decode

CONTROL = "receiver/control"
CANDIDATE = "receiver/candidate"
COPY = "copy observed"
SKIP = "skip observed"
REFUTED = "candidate refuted on hardware"
INCONCLUSIVE = "inconclusive"


def _observations(test, directory, meta):
    """Check the five raw tensor files against the request and transport hashes."""
    values = {}
    for spec in test["outputs"]:
        name = spec["name"]
        path = f"out/{name}.tensor"
        digest = meta["outputs"][path]
        if not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest):
            raise ValueError(f"invalid hash for {path}")
        tensor = tensorfile.read(directory / path, digest)
        if (tensor.dtype, tensor.shape) != (spec["dtype"], tuple(spec["shape"])):
            raise ValueError(f"wrong dtype or shape for {path}")
        if not all(tensorfile.written_mask(tensor, spec["sentinel"])):
            return {"verdict": INCONCLUSIVE, "reason": f"unwritten sentinel in {name}"}
        values[name] = decode(tensor)[0]

    launch = test["launch"]
    sample_rows = run.load_entry("harness.py::sample_rows", HERE)
    rows = values["rows"]
    if rows != sample_rows(launch["count"], launch["hidden_dim"]):
        return {"verdict": INCONCLUSIVE, "reason": "rows differ from request"}
    if values["splits"] != (launch["count"], 0):
        return {"verdict": INCONCLUSIVE, "reason": "splits differ from request"}

    source, before, after = (values[name] for name in ("source", "before", "after"))
    # Every expected tag and -127 are exactly representable in BF16.
    # Without a distinct first tag a copy and a skip are indistinguishable.
    if before[:2] != (-127, -127) or source[:2] == before[:2]:
        return {"verdict": INCONCLUSIVE, "reason": "invalid row-zero baseline"}
    verdict = INCONCLUSIVE
    if after[:2] == source[:2]:
        verdict = COPY if test["id"] == CONTROL else REFUTED
    elif test["id"] == CANDIDATE and after == before:
        verdict = SKIP

    def sample(j):
        # Keep non-finite observations printable as strict JSON, too.
        return {"row": rows[j], **{
            name: [v if math.isfinite(v) else str(v) for v in values[name][2 * j:2 * j + 2]]
            for name in ("source", "before", "after")
        }}

    return {"verdict": verdict, "row_zero": sample(0), "informational": {
        "first_tile_edge": [sample(1), sample(2)],
        "sign_boundary": [sample(3), sample(4)],
        "tail": [sample(5), sample(6)],
        "negative_padding": [sample(i) for i in range(7, 12)],
    }}


def judge_bundle(bundle_dir, request_commit=None):
    """Inspect one protocol-1 result directory without executing the kernel."""
    raw = Path(bundle_dir)
    batch = run.load_batch(HERE)
    manifest = json.loads((raw / "manifest.json").read_text())
    if any(manifest.get(k) != batch[k] for k in ("batch_id", "protocol", "mode")):
        raise ValueError("manifest differs from request")
    if manifest.get("limits_exceeded") or set(manifest["tests"]) != {CONTROL, CANDIDATE}:
        raise ValueError("oversized or incomplete bundle")
    sha = manifest["request_commit"]
    if not re.fullmatch("[0-9a-f]{40}", sha) or (request_commit is not None and sha != request_commit):
        raise ValueError("missing or incorrect request commit")
    require_platform(batch, raw)
    if "ok" in manifest["tests"].values():
        machine = json.loads((raw / "env.json").read_text())
        if manifest.get("env_mismatch") or env.mismatches(batch["requires"], machine):
            raise ValueError("environment differs from request")

    tests = {}
    for test in batch["tests"]:
        directory = raw / test["id"]
        meta = json.loads((directory / "meta.json").read_text())
        status = meta["status"]
        observation = (_observations(test, directory, meta) if status == "ok" else
                       {"verdict": INCONCLUSIVE, "reason": status})
        tests[test["id"]] = {"status": status, **observation}
    verdict = INCONCLUSIVE
    if tests[CONTROL]["verdict"] == COPY:
        candidate = tests[CANDIDATE]["verdict"]
        if candidate == SKIP:
            verdict = "confirmed"
        elif candidate == REFUTED:
            verdict = REFUTED
    return {"batch_id": batch["batch_id"], "request_commit": sha, "tests": tests, "verdict": verdict}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--request-commit", help="expected full request commit SHA")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    try:
        report = judge_bundle(args.bundle, args.request_commit)
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        print(f"inconclusive (invalid bundle): {error}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(report, indent=2, allow_nan=False))
    else:
        print(report["batch_id"], report["request_commit"], report["verdict"])
        for name, test in report["tests"].items():
            print(name, test["verdict"], test.get("reason", test.get("row_zero")))
            for group, samples in test.get("informational", {}).items():
                print("  informational", group, samples)
    return 0 if report["verdict"] == "confirmed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
