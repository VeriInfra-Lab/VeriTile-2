# /// script
# requires-python = ">=3.10"
# dependencies = ["jsonschema==4.25.1"]
# ///
"""Check that a mutated input dtype tag fails loudly in every benchmark family.

For each input of each family launch spec, the input file is rewritten with its
dtype code swapped to another storage class of the same element width, and the
launch is run through veritile-run. Every such run must exit with an error
message instead of silently reading other storage. Run it after building
veritile-run.

Each family entry's `checkInput` compares the file with the declared port dtype,
and that check rejects every retagged input here. The codec's own
`resolveInputTags` is a second line: it catches a float/int swap, or FP16 and
BF16 loaded with the other typed tag (a `.real` load accepts either), but it
cannot tell int8 from uint8, because an integer load records neither width nor
sign. An entry that skips
`checkInput` would therefore read an int8/uint8 swap silently.
"""
from concurrent.futures import ThreadPoolExecutor
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.interp import tensorfile

FAMILIES = ("A1", "A2", "B1", "B2", "C1", "C2")
# Same width, different storage class (float, integer or bool) or a storage the codec rejects.
MUTATION = {"fp32": "int32", "int32": "fp32", "fp64": "int64", "int64": "fp64", "fp16": "int16",
            "bf16": "int16", "int8": "f8e4", "uint8": "f8e4", "bool": "uint8"}
RUNNER = ROOT / ".lake/build/bin/veritile-run"
# Family A1 writes Boolean and string launch settings as numbers; reuse its encoder.
_a1 = importlib.util.spec_from_file_location("a1_run", ROOT / "experiments/interp_gpu/specs/A1/run.py")
A1_RUN = importlib.util.module_from_spec(_a1)
_a1.loader.exec_module(A1_RUN)


def launch_flags(spec):
    task = spec["kernel"]["name"]
    flags = []
    for key, value in spec["constexpr"].items():
        flags.extend(["--constexpr", f"{key}={A1_RUN.encode_cli_setting(task, key, value)}"])
    for arg in spec["arguments"]:
        if "value" in arg:
            flags.extend(["--scalar", f"{arg['parameter']}={A1_RUN.encode_cli_setting(task, arg['parameter'], arg['value'])}"])
    return ["--carrier", spec["launch"]["carrier"], "--grid", ",".join(map(str, spec["grid"])), *flags]


def mutated_run(path, spec, port, work):
    """Run the first input class of `spec` with `port` retagged (none: unchanged, which must
    succeed); return the failure or None."""
    case = spec["input_classes"][0]
    ports = [arg["buffer"] for arg in spec["arguments"] if "buffer" in arg and arg["buffer"] in case["inputs"]]
    files = []
    for name in ports:
        source = ROOT / case["inputs"][name]["file"]
        if name == port:
            tensor = tensorfile.read(source)
            target = work / f"{name}.tensor"
            tensorfile.write(target, tensorfile.Tensor(MUTATION[tensor.dtype], tensor.shape, tensor.data))
            source = target
        files.append(source)
    destination = work / ("result.tensor" if len(spec["output_buffers"]) == 1 else "results")
    done = subprocess.run([RUNNER, *launch_flags(spec), spec["kernel"]["name"], *files, destination],
                          capture_output=True, text=True)
    if port is None:
        return None if done.returncode == 0 else f"{path.relative_to(ROOT)}: unchanged launch failed: {done.stderr}"
    if done.returncode == 0:
        return f"{path.relative_to(ROOT)}: retagged input {port} ran without an error"
    if not done.stderr.strip():
        return f"{path.relative_to(ROOT)}: retagged input {port} failed without a message"
    return None


def check(item):
    path, spec, port = item
    with tempfile.TemporaryDirectory(prefix="veritile-tag-") as work:
        return mutated_run(path, spec, port, Path(work))


def main():
    items = []
    for family in FAMILIES:
        for path in sorted((ROOT / "experiments/interp_gpu/specs" / family).glob("*.json")):
            spec = json.loads(path.read_text())
            items.extend((path, spec, port) for port in [None, *spec["input_classes"][0]["inputs"]])
    with ThreadPoolExecutor(max_workers=12) as pool:
        failures = [f for f in pool.map(check, items) if f]
    if failures:
        raise SystemExit("\n".join(failures))
    print(f"{len(items)} launches and retagged inputs across {len(FAMILIES)} families all fail loudly")


if __name__ == "__main__":
    main()
