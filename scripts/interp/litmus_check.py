"""Judge dist-litmus-001 on the development host. Emit Markdown to stdout."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import struct
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from experiments.interp_gpu.dist_tutorials.judge import _check_bundle_envelope, require
from gpurun.platform_facts import require_platform
from gpurun.run import load_batch
from interp.tensorfile import read

BATCH = ROOT / "experiments/interp_gpu/batches/dist-litmus-001"
# Both finalValues guards project rank 1. The S8 guard also reports the race on b02.
MODEL = {"LIT-b01": ({42}, False), "LIT-b02": ({42}, True)}
KEYS = ("rank0/out", "rank1/out")


def observations(case, test):
    meta = json.loads((case / "meta.json").read_text())
    require(meta["inputs"] == {} and meta["status"] == "ok" and
            all(meta[k] == test[k] for k in ("ranks", "launcher", "repeats")) and
            len(meta["runs"]) == test["repeats"], f"{case.name}: incomplete runs")
    facts = meta["platform"]
    for direction in ("0->1", "1->0"):
        require(facts["cudaDevP2PAttrNativeAtomicSupported"][direction] is True and
                facts["nvlink"][direction] > 0, f"{case.name}: A8 or NVLink missing {direction}")
    counts = {key: Counter() for key in KEYS}
    for run in meta["runs"]:
        require(run["status"] == "ok" and run["exit_code"] == 0 and
                run["rank_status"] == ["ok", "ok"] and set(run["outputs"]) == set(KEYS),
                f"{case.name}: invalid rank result")
        for key, digest in run["outputs"].items():
            require(re.fullmatch("[0-9a-f]{64}", digest), "invalid output digest")
            counts[key][digest] += 1
    require(meta["distinct"] == {key: dict(c) for key, c in counts.items()},
            f"{case.name}: histogram differs from runs")
    files = {case / "out" / key / (h + ".tensor") for key, c in counts.items() for h in c}
    require(files == set((case / "out").rglob("*.tensor")), f"{case.name}: tensor set differs")
    seen = Counter()
    for key, hist in counts.items():
        for digest, count in hist.items():
            tensor = read(case / "out" / key / (digest + ".tensor"), digest)
            require((tensor.dtype, tensor.shape) == ("int32", (1,)), "expected one int32")
            value, = struct.unpack("<i", tensor.data)
            if key == KEYS[0]:
                require(value == -2147483648, "rank 0 sentinel changed")
            else:
                seen[value] += count
    return seen


def judge(bundle, commit):
    request = load_batch(BATCH)
    manifest, _ = _check_bundle_envelope(request, bundle, commit)
    require(not (bundle / "TIMEOUT").exists() and manifest["tests"] == dict.fromkeys(MODEL, "ok")
            and [t["id"] for t in request["tests"]] == list(MODEL), "incomplete test set")
    require_platform(request, bundle)
    results = {}
    for test in request["tests"]:
        name = test["id"]
        require((test["ranks"], test["repeats"], test["launcher"], test["launch"]) ==
                (2, 3, "triton-dist", {"case": name}) and test["inputs"] == [] and
                test["outputs"] == [dict(name="out", shape=[1], dtype="int32", sentinel="0x80000000")],
                f"{name}: request differs from model binding")
        results[name] = observations(bundle / name, test)
    return results


def report(results=None, commit=None):
    lines = ["# Cross-rank notification observations", "",
             "The [request](../batches/dist-litmus-001/batch.json) records rank 1 only. "
             "Rank 0 must keep its sentinel. The [Lean guards](../litmus/triton_dist/Kernels.lean) "
             "check both projections and classify the device-scope race separately.", "",
             f"Request commit `{commit}`." if results is not None else "Awaiting the two-rank GPU bundle.",
             "", "| Test | C-I2 projection | Observed on rank 1 (value × count) | Verdict |",
             "| --- | --- | --- | --- |"]
    escalate = False
    for name, (allowed, race) in MODEL.items():
        projected = "{" + ", ".join(map(str, sorted(allowed))) + "}"
        observed, verdict = "pending", "pending"
        if results is not None:
            seen = results[name]
            observed = ", ".join(f"{v} × {n}" for v, n in sorted(seen.items()))
            if not race:
                unexpected = set(seen) - allowed
                escalate |= bool(unexpected)
                verdict = f"ESCALATE {sorted(unexpected)}" if unexpected else "PASS"
        if race:
            verdict = "race, observations only"
        lines.append(f"| {name} | {projected} | {observed} | {verdict} |")
    lines += ["", "The system-scope case checks observed ⊆ allowed under A8. "
              "An allowed value need not be observed. A value outside the set requires model review. "
              "The racing case has no hardware conformance verdict.", "",
              "Run on the development host after checking the platform. Exit 1 flags a model mismatch. "
              "Exit 2 means invalid evidence.", "", "```sh",
              "PYTHONPATH=scripts python3 -m gpurun check-platform experiments/interp_gpu/batches/dist-litmus-001 BUNDLE",
              "python3 scripts/interp/litmus_check.py BUNDLE --request-commit SHA", "```"]
    return "\n".join(lines) + "\n", escalate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--request-commit", required=True)
    args = parser.parse_args()
    try:
        text, escalate = report(judge(args.bundle, args.request_commit), args.request_commit)
    except (ValueError, KeyError, TypeError, OSError, IndexError) as exc:
        parser.error(str(exc))
    print(text, end="")
    return int(escalate)


if __name__ == "__main__":
    raise SystemExit(main())
