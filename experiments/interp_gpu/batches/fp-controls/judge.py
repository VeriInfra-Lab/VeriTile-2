"""Judge the FP controls at the request commit, never on the GPU host."""
import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess
import sys

import controls as ctl

ROOT = ctl.HERE.parents[3]
sys.path.insert(0, str(ROOT / "scripts"))
from gpurun import bundle, env, run
from gpurun.platform_facts import require_platform
from interp import tensorfile
from interp.compare import compare


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_stages(test, folder):
    cfg = test["launch"]
    mode = cfg.get("control", "default")
    if "spec" in cfg:
        key = cfg["spec"]
        spec = json.loads((ctl.BATCHES.parent / "specs" / (key + ".json")).read_text())
        src = spec["kernel"]["source"]
        names = [s.split("::")[1] for s in ([src] if isinstance(src, str) else src)]
        if key == "C2/spinning_lock_reduction":
            names *= 2
        if key == "C2/streamk_matmul":
            names += ["reduce_streamk", "full_tiles"]
    else:
        names = ["_probe"]
    records = [json.loads(line[len(ctl.PREFIX):])
               for line in (folder / "stdout.log").read_text().splitlines()
               if line.startswith(ctl.PREFIX)]
    require([x["kernel"] for x in records] == names, "wrong stage sequence")
    for item in records:
        require(item["mode"] == mode and item["enable_fp_fusion"] is (mode != "no-fusion"),
                "fusion option missing or overridden")
        # This is the compiler default even for an explicit tl.dot keyword.
        require(item["default_dot_input_precision"] == "tf32", "unexpected dot default")
        for field in ("num_stages", "num_warps"):
            value = item[field]
            require(type(value) is int and value > 0 and
                    value == cfg["compile_options"].get(field, value), "bad " + field)
    return records


def read_case(test, raw, status):
    key = test["id"]
    folder = raw / key
    meta = json.loads((folder / "meta.json").read_text())
    require(meta["status"] == status, key + ": inconsistent status")
    require(meta["compile_options"] == test["launch"]["compile_options"],
            key + ": changed options")
    require(status in ("ok", "compile_error", "runtime_error", "timeout"), key + ": " + status)
    expected = {d["name"]: dict(expected_sha256=d["sha256"], sha256=d["sha256"], match=True)
                for d in test["inputs"]}
    require(meta["inputs"] == expected, key + ": input hashes")
    files = {"out/" + d["name"] + ".tensor" for d in test["outputs"]} if status == "ok" else set()
    actual = {p.relative_to(folder).as_posix() for p in folder.rglob("*.tensor")}
    require(actual == set(meta["outputs"]) == files, key + ": output inventory")
    if status != "ok":
        return None, []
    result = {}
    for d in test["outputs"]:
        file = "out/" + d["name"] + ".tensor"
        value = tensorfile.read(folder / file, meta["outputs"][file])
        require((value.dtype, list(value.shape)) == (d["dtype"], d["shape"]), key + ": layout")
        result[d["name"]] = value
    return result, check_stages(test, folder)


def judge(name, raw, work, commit):
    batch = run.load_batch(ctl.BATCHES / name)
    require(batch == ctl.request(name), "request differs from paired controls")
    manifest = json.loads((raw / "manifest.json").read_text())
    require((raw / "DONE").is_file() and not (raw / "TIMEOUT").exists(), "incomplete bundle")
    require(manifest["request_commit"] == commit, "wrong request revision")
    for field in ("batch_id", "protocol", "mode"):
        require(manifest[field] == batch[field], "wrong " + field)
    require(not manifest["limits_exceeded"] and not bundle.over_limits(raw), "oversized bundle")
    system = json.loads((raw / "env.json").read_text())
    require(not manifest["env_mismatch"] and not env.mismatches(batch["requires"], system),
            "incompatible environment")
    require("H800" in system["gpus"][0]["name"] and system["gpus"][0]["sm"] == 90,
            "not the requested H800")
    ids = [test["id"] for test in batch["tests"]]
    require(len(set(ids)) == len(ids) and set(ids) == set(manifest["tests"]), "wrong test set")
    require_platform(batch, raw)
    hashes = json.loads(ctl.pinned("references.json"))
    totals, cases, stages = {}, {}, {}
    for test in batch["tests"]:
        key = test["id"]
        status = manifest["tests"][key]
        values, records = read_case(test, raw, status)
        if name == ctl.TINY:
            import subnormal
            require(values is not None, "subnormal probe failed: " + status)
            observations = subnormal.classify(values)
            return {"batch": name, "passed": "unexpected" not in json.dumps(observations),
                    "stages": records, "observed": observations}
        mode, case = key.split("/", 1)
        counts = totals.setdefault(mode, Counter(cases=0, mismatches=0, failed_tensors=0,
                                                  failed_cells=0, unavailable=0))
        counts["cases"] += 1
        if values is None:
            counts["unavailable"] += 1
            cases[key] = {"status": status}
            continue
        stages[key] = records
        diffs = {}
        for d in test["outputs"]:
            port = d["name"]
            ref = tensorfile.read(work / case / "out" / (port + ".tensor"), hashes[case][port])
            result = compare(values[port], ref, d.get("sentinel"))
            if not result["passed"]:
                diffs[port] = {k: result[k] for k in ("footprint", "exact", "nan_inf", "gate")}
                counts["failed_tensors"] += 1
                counts["failed_cells"] += sum(v or 0 for v in diffs[port].values())
        if diffs:
            counts["mismatches"] += 1
            cases[key] = {"status": "mismatch", "ports": diffs}
    # A changed launch configuration would confound the comparison.
    for key, logs in stages.items():
        mode, case = key.split("/", 1)
        baseline = stages.get("default/" + case)
        if baseline and mode != "default":
            for x, y in zip(baseline, logs):
                require((x["num_stages"], x["num_warps"]) == (y["num_stages"], y["num_warps"]),
                        key + ": stage or warp count changed")
    return {"batch": name, "passed": not cases, "per_setting": totals, "failures": cases}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", choices=(ctl.FUSION, ctl.DOT, ctl.TINY))
    parser.add_argument("raw", type=Path)
    parser.add_argument("--refs", type=Path, help="seq-full-001 interpreter replay directory")
    args = parser.parse_args()
    if args.batch != ctl.TINY and not args.refs:
        parser.error("--refs is required for comparisons")
    head = subprocess.check_output(["git", "-C", ROOT, "rev-parse", "HEAD"], text=True).strip()
    try:
        result = judge(args.batch, args.raw, args.refs, head)
    except (ValueError, KeyError, OSError, TypeError, IndexError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, sort_keys=True))
    sys.exit(0 if result["passed"] else 1)
