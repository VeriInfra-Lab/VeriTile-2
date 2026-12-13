"""Build the #138 request and replay its interpreter references from the repository root."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import launch

HERE = launch.HERE
ROOT = launch.ROOT
sys.path.insert(0, str(ROOT / "scripts"))
from interp import gen_inputs, tensorfile

BINDINGS = launch.BINDINGS
ENTRY = str(HERE.relative_to(ROOT) / "launch.py") + "::run"


def cases(key, review):
    # The generator does not change shapes. Never call an aligned shape a tail test.
    if key == "B1/bmm_chunk_fwd_clear_upper" or "spinning_lock_reduction" in key:
        return ["boundary"]
    if key == "A1/uniform_sampling":
        return ["seed42", "seed43", "seed44"]
    return ["normal", "boundary" if review["boundary"] else "normal2", "special"]


def specialization(key, review):
    if review["bound"]:
        return launch.binding(key)[0]
    return json.loads((launch.SPECS / (key + ".json")).read_text())


def generator(key, name, desc, case):
    kind = "normal" if case == "normal2" else case
    seed = int.from_bytes(hashlib.sha256(f"{key}/{name}/{case}".encode()).digest()[:4], "big")
    if case == "special":
        # Guarantee a special selector even for one-element payloads.
        while next(gen_inputs.stream(seed, kind, desc["dtype"], desc["shape"])) % 4:
            seed += 1
    return {"class": kind, "seed": seed}


def plan(key, review, case):
    spec = specialization(key, review)
    ports = spec["input_classes"][0]["inputs"]
    initial = set(review.get("fixed", []))
    payload = set(review.get("payload", []))
    if initial & payload or not (initial | payload) <= ports.keys():
        raise ValueError(f"{key}: invalid input partition")
    config = {"spec": key, "initial": {}}
    if case.startswith("seed"):
        config["philox_seed"] = int(case[4:])
    inputs, tensors = [], {}
    for name, desc in ports.items():
        x = tensorfile.read(ROOT / desc["file"])
        if (x.dtype, list(x.shape)) != (desc["dtype"], desc["shape"]):
            raise ValueError(f"{key}: wrong layout for {name}")
        if name in initial or (name not in payload and x.dtype not in gen_inputs.FLOATS):
            config["initial"][name] = x.sha256()
        else:
            rule = generator(key, name, desc, case)
            x = gen_inputs.generate(x.dtype, x.shape, rule)
            inputs.append(dict(name=name, dtype=x.dtype, shape=list(x.shape), gen=rule,
                               sha256=x.sha256()))
        tensors[name] = x
    outputs = [dict(o, dtype="uint8") if o["dtype"] == "bool" else o for o in spec["output_buffers"]]
    test = dict(id=f"{key}/{case}", frontend="triton", entry=ENTRY, launch=config,
                inputs=inputs, outputs=outputs, reference={"kind": "none"}, repeats=1)
    return spec, test, tensors


def encode(value):
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, str):
        return {"sigmoid": 1, "relu": 0}[value]
    return value


def execute(job):
    root, key, review, case = job
    spec, test, tensors = plan(key, review, case)
    kernel = spec["kernel"]["name"]
    work = root / test["id"]
    work.mkdir(parents=True)
    args = ["--carrier", spec["launch"]["carrier"], "--grid", ",".join(map(str, spec["grid"]))]
    if kernel not in ("VectorAdd", "OnlineSoftmax"):
        for name, value in spec["constexpr"].items():
            args += ["--constexpr", f"{name}={encode(value)}"]
    files = []
    for arg in spec["arguments"]:
        if "value" in arg:
            name = arg["parameter"]
            value = test["launch"].get(name, arg["value"])
            args += ["--scalar", f"{name}={encode(value)}"]
        elif arg["buffer"] in tensors:
            name = arg["buffer"]
            files.append(work / (name + ".tensor"))
            tensorfile.write(files[-1], tensors[name])
    outputs = spec["output_buffers"]
    out = work / "out"
    out.mkdir()
    dest = out if len(outputs) > 1 else out / (outputs[0]["name"] + ".tensor")
    subprocess.run([ROOT / ".lake/build/bin/veritile-run", *args, kernel, *files, dest], check=True)
    hashes = {}
    for desc in outputs:
        name = desc["name"]
        y = tensorfile.read(out / (name + ".tensor"))
        if (y.dtype, list(y.shape)) != (desc["dtype"], desc["shape"]):
            raise ValueError(f"{key}: invalid interpreter output {name}")
        if desc["dtype"] == "bool":
            y = tensorfile.Tensor("uint8", y.shape, y.data)
            tensorfile.write(out / (name + ".tensor"), y)
        hashes[name] = y.sha256()
    return test, hashes


def batch(tests):
    return dict(protocol=1, batch_id=HERE.name, mode="compare", supersedes=None,
                requires=dict(sm=90, gpus=1, env="triton"), timeout_s=120,
                notes=["Fixed initial state is loaded from hashed fixtures at the request revision.",
                       "normal2 uses a second normal seed at a shape without a partial tile."],
                tests=tests)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path, help="fresh directory for interpreter tensors")
    parser.add_argument("--write", action="store_true", help="regenerate tracked request and digests")
    options = parser.parse_args()
    jobs = [(options.work, k, r, c) for k, r in BINDINGS.items() for c in cases(k, r)]
    with ThreadPoolExecutor(5) as pool:
        results = list(pool.map(execute, jobs))
    tests = [test for test, _ in results if BINDINGS[test["launch"]["spec"]]["bound"]]
    hashes = {test["id"]: values for test, values in results}
    for name, data in [("batch.json", batch(tests)), ("references.json", hashes)]:
        path = HERE / name
        if options.write:
            path.write_text(json.dumps(data, indent=2) + "\n")
        elif json.loads(path.read_text()) != data:
            raise ValueError(f"{name} differs from replay")
    print(f"{len(hashes)} references, {sum(map(len, hashes.values()))} tensors, {len(tests)} GPU cases")


if __name__ == "__main__":
    main()
