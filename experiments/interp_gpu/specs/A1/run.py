# /// script
# requires-python = ">=3.10"
# dependencies = ["jsonschema==4.25.1"]
# ///
"""Validate and execute all Family A1 benchmark specs through veritile-run."""
import argparse
import ast
import csv
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile

from jsonschema import Draft7Validator, ValidationError

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT))
from scripts.interp import tensorfile

SECONDARY_TASKS = {
    "fifth_order_sph_harmonics_bwd": "fifth_order_sph_harmonics",
    "geglu_tanh_triton_bwd": "geglu_tanh_triton",
    "swiglu_triton_bwd": "swiglu_triton",
    "triton_mul2_inplace": "triton_mul2",
}


def parse_unsupported(path):
    """Extract backtick-quoted task names from the UNSUPPORTED.md table."""
    tasks = []
    for line in path.read_text(encoding="utf-8").splitlines():
        m = re.match(r"^\|\s*`([a-z0-9_]+)`\s*\|", line)
        if m:
            tasks.append(m.group(1))
    return tasks


def assigned_a1_tasks():
    path = HERE.parent / "ASSIGNMENT.tsv"
    tasks = []
    with path.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            if row["family"] == "A1":
                tasks.append((row["task"], row["source_at_39f6669c"]))
    return tasks


def source_arguments(name, location):
    source, function = location.rsplit("::", 1)
    path = Path(source)
    if path.is_absolute() or not (ROOT / path).resolve().is_relative_to(ROOT):
        raise ValueError(f"{name}: kernel.source must be repository-relative: {source}")
    if not (ROOT / path).is_file():
        raise ValueError(f"{name}: kernel.source file does not exist: {source}")
    module = ast.parse((ROOT / path).read_text(encoding="utf-8"), filename=source)
    functions = [node for node in module.body if isinstance(node, ast.FunctionDef) and node.name == function]
    decorators = [dec.func if isinstance(dec, ast.Call) else dec
                  for node in functions for dec in node.decorator_list]
    if not any(ast.unparse(dec) == "triton.jit" for dec in decorators):
        raise ValueError(f"{name}: kernel.source is not a top-level @triton.jit function: {location}")
    runtime = [arg.arg for arg in functions[0].args.args
               if not arg.annotation or ast.unparse(arg.annotation) != "tl.constexpr"]
    constexpr = [arg.arg for arg in functions[0].args.args
                 if arg.annotation and ast.unparse(arg.annotation) == "tl.constexpr"]
    return path, runtime, constexpr


def check_kernel(spec_name, kernel, arguments, constexpr_map, registered_sources, expected_source_file):
    if kernel["name"] != spec_name:
        raise ValueError(f"{spec_name}: kernel.name must match spec filename, got {kernel['name']}")
    source = kernel["source"]
    if not isinstance(source, str):
        raise ValueError(f"{spec_name}: Family A1 specs must name a single kernel.source")
    path, runtime, constexpr = source_arguments(spec_name, source)
    if expected_source_file is not None and str(path) != expected_source_file:
        raise ValueError(f"{spec_name}: kernel.source path {path} differs from ASSIGNMENT.tsv {expected_source_file}")
    if runtime != [arg["parameter"] for arg in arguments]:
        raise ValueError(f"{spec_name}: runtime arguments must follow source order {runtime}")
    if set(constexpr) != set(constexpr_map.keys()):
        raise ValueError(f"{spec_name}: constexpr keys {sorted(constexpr_map)} differ from source {sorted(constexpr)}")

    lean_name = kernel["lean"]
    registered = registered_sources.get(spec_name)
    if registered is None:
        raise ValueError(f"{spec_name}: no such Family A1 registration in veritile-run --family-sources")
    if lean_name != registered:
        raise ValueError(f"{spec_name}: kernel.lean must name registered mirror source "
                         f"{registered}, got {lean_name}")
    prefix = "VeriTile.Bench.Repairs."
    if not lean_name.startswith(prefix):
        raise ValueError(f"{spec_name}: invalid VeriTile.Bench.Repairs lean name: {lean_name}")
    base_task = SECONDARY_TASKS.get(spec_name, spec_name)
    kernels_lean = ROOT / "bench" / "tritonbench_g" / base_task / "Kernels.lean"
    if not kernels_lean.is_file():
        raise ValueError(f"{spec_name}: vendored Kernels.lean missing: {kernels_lean}")
    decl_short = lean_name.rsplit(".", 1)[1]
    lean_text = kernels_lean.read_text(encoding="utf-8")
    if not re.search(rf"^\s*(?:noncomputable\s+)?def\s+{re.escape(decl_short)}\b", lean_text, re.MULTILINE):
        raise ValueError(f"{spec_name}: declaration {decl_short} not found in {kernels_lean}")


def encode_cli_setting(task_name, key, value):
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, str):
        if task_name == "fused_activation" and key == "activation":
            if value == "sigmoid":
                return "1"
            if value == "relu":
                return "0"
        raise ValueError(f"{task_name}: unsupported string setting {key}={value!r}")
    raise ValueError(f"{task_name}: unsupported setting type for {key}: {type(value).__name__}")


def check_layout(path, descriptor):
    tensor = tensorfile.read(path)
    if (tensor.dtype, list(tensor.shape)) != (descriptor["dtype"], descriptor["shape"]):
        raise ValueError(f"{path}: dtype or shape differs from spec")


def run_case(spec, case, runner, work):
    kernel = spec["kernel"]["name"]
    outputs = spec["output_buffers"]
    names = [out["name"] for out in outputs]
    inputs = case["inputs"]
    ports = [arg["buffer"] for arg in spec["arguments"] if "buffer" in arg]
    if (len(set(ports)) != len(ports) or len(set(names)) != len(names)
            or set(ports) != inputs.keys() | set(names) or set(names) != case["expected"].keys()):
        raise ValueError(f"{kernel}: file arguments must match all declared inputs and outputs")
    input_ports = [port for port in ports if port in inputs]
    paths = [ROOT / inputs[port]["file"] for port in input_ports]
    for port, path in zip(input_ports, paths):
        check_layout(path, inputs[port])
    flags = []
    for key, value in spec["constexpr"].items():
        flags.extend(["--constexpr", f"{key}={encode_cli_setting(kernel, key, value)}"])
    for arg in spec["arguments"]:
        if "value" in arg:
            flags.extend(["--scalar", f"{arg['parameter']}={encode_cli_setting(kernel, arg['parameter'], arg['value'])}"])
    grid = spec["grid"]
    destination = work / ("result.tensor" if len(outputs) == 1 else "results")
    subprocess.run([str(runner), "--carrier", spec["launch"]["carrier"], "--grid",
                    ",".join(map(str, grid)), *flags, kernel, *[str(p) for p in paths], str(destination)],
                   check=True)
    if len(outputs) > 1 and {p.name for p in destination.iterdir()} != {name + ".tensor" for name in names}:
        raise ValueError(f"{kernel}: result files differ from declared outputs")
    for out in outputs:
        name = out["name"]
        actual = destination if len(outputs) == 1 else destination / (name + ".tensor")
        check_layout(actual, out)
        expected = ROOT / case["expected"][name]
        check_layout(expected, out)
        if actual.read_bytes() != expected.read_bytes():
            raise ValueError(f"{kernel} ({case['class']}): output {name} differs from {expected}")
        print(f"{kernel} {case['class']} {name} {tensorfile.read(actual).sha256()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("spec", type=Path, nargs="*", help="defaults to all Family A1 JSON files")
    parser.add_argument("--runner", type=Path, default=ROOT / ".lake/build/bin/veritile-run")
    args = parser.parse_args()
    validator = Draft7Validator(json.loads((HERE.parent / "schema.json").read_text(encoding="utf-8")))
    runner = args.runner.resolve()
    try:
        registered_sources = json.loads(subprocess.check_output(
            [str(runner), "--family-sources"], text=True))
        if not isinstance(registered_sources, dict):
            raise ValueError("expected a JSON object of family bindings")
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"cannot read family bindings from {runner}: {exc}\n")

    assigned = dict(assigned_a1_tasks())
    unsupported_path = HERE / "UNSUPPORTED.md"
    if not unsupported_path.is_file():
        parser.exit(1, f"missing {unsupported_path}\n")
    unsupported = parse_unsupported(unsupported_path)

    specs = []
    for path in args.spec or sorted(HERE.glob("*.json")):
        try:
            spec = json.loads(path.read_text(encoding="utf-8"))
            validator.validate(spec)
            specs.append((path, spec))
        except (ValueError, OSError, ValidationError) as exc:
            parser.exit(1, f"{path}: {exc}\n")

    if not args.spec:
        spec_names = {path.stem for path, _ in specs}
        primary_specs = spec_names - set(SECONDARY_TASKS.keys())
        missing_secondary = sorted(set(SECONDARY_TASKS.keys()) - spec_names)
        if missing_secondary:
            parser.exit(1, f"Missing secondary A1 specs: {', '.join(missing_secondary)}\n")
        unsup_set = set(unsupported)
        if len(unsup_set) != len(unsupported):
            parser.exit(1, "duplicate entries in UNSUPPORTED.md\n")
        overlap = sorted(primary_specs & unsup_set)
        if overlap:
            parser.exit(1, f"tasks listed in both specs and UNSUPPORTED.md: {', '.join(overlap)}\n")
        covered = primary_specs | unsup_set
        missing = sorted(set(assigned.keys()) - covered)
        extra = sorted(covered - set(assigned.keys()))
        if missing:
            parser.exit(1, f"Family A1 tasks missing from specs and UNSUPPORTED.md: {', '.join(missing)}\n")
        if extra:
            parser.exit(1, f"Non-A1 tasks found under specs/A1: {', '.join(extra)}\n")
        missing_reg = sorted(spec_names - set(registered_sources.keys()))
        if missing_reg:
            parser.exit(1, f"A1 specs missing from --family-sources: {', '.join(missing_reg)}\n")
        vendored_dirs = {p.name for p in (ROOT / "bench/tritonbench_g").iterdir() if p.is_dir()}
        unwanted_vendored = sorted(vendored_dirs & unsup_set)
        if unwanted_vendored:
            parser.exit(1, f"unsupported tasks must not remain vendored: {', '.join(unwanted_vendored)}\n")

    for path, spec in specs:
        spec_name = path.stem
        base_task = SECONDARY_TASKS.get(spec_name, spec_name)
        try:
            check_kernel(spec_name, spec["kernel"], spec["arguments"], spec["constexpr"],
                         registered_sources, assigned.get(base_task))
            for case in spec["input_classes"]:
                with tempfile.TemporaryDirectory(prefix="veritile-a1-") as work:
                    run_case(spec, case, runner, Path(work))
        except (ValueError, OSError, SyntaxError, ValidationError, subprocess.CalledProcessError) as exc:
            parser.exit(1, f"{path}: {exc}\n")


if __name__ == "__main__":
    main()
